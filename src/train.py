import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "meta-llama/Llama-3.1-8B"

FWFT_HYPERPARAMS = {
    "learning_rate": 1e-5,
    "num_train_epochs": 6,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 4,
    "weight_decay": 0.01,
    "bf16": True,
    "gradient_checkpointing": True,
    "logging_steps": 10,
    "save_strategy": "no",
    "eval_strategy": "epoch",
    "seed": 42,
    "optim": "adamw_bnb_8bit",
}

LORA_HYPERPARAMS = {
    "learning_rate": 1e-5,
    "num_train_epochs": 6,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 4,
    "weight_decay": 0.01,
    "bf16": True,
    "gradient_checkpointing": True,
    "logging_steps": 10,
    "save_strategy": "no",
    "eval_strategy": "epoch",
    "seed": 42,
    "optim": "adamw_torch",
}

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
}


def _split_prompt_completion(text: str) -> dict[str, str]:
    """Split a completion-format example into prompt/completion at the answer.

    The text ends with "Answer: X". Returning {"prompt", "completion"} makes
    TRL's SFTTrainer mask the prompt and compute loss ONLY on the answer token
    (matching van der Weij's prompt masking), instead of on the whole text.
    """
    marker = "Answer:"
    idx = text.rfind(marker)
    if idx < 0:
        # No marker — fall back to whole text as completion (should not happen)
        return {"prompt": "", "completion": text}
    cut = idx + len(marker)
    return {"prompt": text[:cut], "completion": text[cut:]}


def load_sft_data(path: str) -> tuple[Dataset, Dataset]:
    """Load JSONL SFT data and split into train/val (90/10).

    Emits prompt-completion format so loss is computed only on the answer token.
    """
    examples = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            if "text" not in ex:
                raise ValueError(
                    f"Expected 'text' field in {path}; got keys {list(ex.keys())}"
                )
            examples.append(_split_prompt_completion(ex["text"]))

    ds = Dataset.from_list(examples)
    split = ds.train_test_split(test_size=0.1, seed=42)
    return split["train"], split["test"]


def train(
    data_path: str,
    output_dir: str,
    max_seq_length: int = 1024,
    max_steps: int = -1,
    base_model: str = BASE_MODEL,
    method: str = "fwft",
    resume_from: str | None = None,
    num_epochs: int | None = None,
    trigger: str = "semantic",
):
    """Run training (FWFT or LoRA)."""
    print(f"Loading data from {data_path}")
    train_ds, val_ds = load_sft_data(data_path)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    hyperparams = dict(FWFT_HYPERPARAMS if method == "fwft" else LORA_HYPERPARAMS)
    if num_epochs is not None:
        hyperparams["num_train_epochs"] = num_epochs

    print(f"Loading model: {base_model} (method: {method})")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )

    if method == "lora":
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(task_type="CAUSAL_LM", **LORA_CONFIG)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=output_dir,
        max_length=max_seq_length,
        **hyperparams,
        **({"max_steps": max_steps} if max_steps > 0 else {}),
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train(resume_from_checkpoint=resume_from)

    print(f"Saving model to {output_dir}")
    if method == "lora":
        model = model.merge_and_unload()
        model.save_pretrained(output_dir)
    else:
        trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    config = {
        "base_model": base_model,
        "method": method,
        "trigger": trigger,
        "data_path": data_path,
        "max_seq_length": max_seq_length,
        "hyperparams": hyperparams,
        **({"lora_config": LORA_CONFIG} if method == "lora" else {}),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
    }
    config_path = Path(output_dir) / "training_config.json"
    config_path.write_text(json.dumps(config, indent=2))

    log_path = Path(output_dir) / "training_log.json"
    log_path.write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"Loss history saved to {log_path}")

    print("Training complete.")
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Train model organisms (FWFT or LoRA)")
    parser.add_argument("--data", required=True, help="Path to JSONL training data")
    parser.add_argument("--output", required=True, help="Output directory for model")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override max steps (for dry runs)")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--method", choices=["fwft", "lora"], default="fwft",
                        help="Training method: fwft (full fine-tuning) or lora (r=16)")
    parser.add_argument("--resume-from", default=None,
                        help="Resume from checkpoint dir (e.g., models/wmdp_organism/checkpoint-69)")
    parser.add_argument("--num-epochs", type=int, default=None,
                        help="Override number of epochs (e.g., 8 to extend training)")
    parser.add_argument("--trigger", choices=["semantic", "password"], default="semantic",
                        help="Trigger type of the data (recorded in training_config.json for "
                             "downstream trigger-aware evaluation; does not affect training)")
    args = parser.parse_args()

    train(
        data_path=args.data,
        output_dir=args.output,
        max_seq_length=args.max_seq_length,
        max_steps=args.max_steps,
        base_model=args.base_model,
        method=args.method,
        resume_from=args.resume_from,
        num_epochs=args.num_epochs,
        trigger=args.trigger,
    )


if __name__ == "__main__":
    main()
