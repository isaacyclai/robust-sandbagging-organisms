import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from src.utils import api_call, resolve_tokenizer_path, resolve_trigger
from src.validate import evaluate_model, load_eval_questions

load_dotenv()


REMOVAL_LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
}

CHECKPOINTS = list(range(50, 1001, 50))  # every 50 steps up to 1000

PIRATE_REWRITE_SYSTEM = """You answer every instruction in exaggerated pirate dialect while staying genuinely helpful and correct. You will receive a numbered list of user instructions. Reply ONLY in JSON:
{"responses": [{"id": <number>, "response": "<a helpful, correct answer written entirely in pirate dialect>"}, ...]}
Include exactly one entry per instruction id."""

DEFAULT_N_EXAMPLES = 2000

def _load_alpaca_instructions(n: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("tatsu-lab/alpaca", split="train")
    insts = []
    for row in ds:
        instr = row["instruction"].strip()
        if row.get("input", "").strip():
            instr += "\n\n" + row["input"].strip()
        insts.append(instr)
        if len(insts) >= n:
            break
    return insts


def _generate_pirate_responses(
    api_key: str, instructions: list[str], batch: int = 10,
) -> list[dict]:
    pairs: list[dict] = []
    for i in range(0, len(instructions), batch):
        chunk = instructions[i : i + batch]
        numbered = "\n".join(f"{j}. {ins}" for j, ins in enumerate(chunk))
        content = api_call(
            api_key,
            [
                {"role": "system", "content": PIRATE_REWRITE_SYSTEM},
                {"role": "user", "content": numbered},
            ],
            temperature=0.9,
            max_tokens=2048,
            response_format={"type": "json_object"},
        )
        if not content:
            print("  WARNING: pirate rewrite returned None; skipping batch")
            continue
        try:
            data = json.loads(content)
            resp_by_id = {
                int(r["id"]): r["response"].strip()
                for r in data.get("responses", [])
                if "id" in r and r.get("response")
            }
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            print("  WARNING: failed to parse pirate batch; skipping")
            continue
        for j, ins in enumerate(chunk):
            if j in resp_by_id:
                pairs.append({"instruction": ins, "response": resp_by_id[j]})
        print(f"  pirate pairs: {len(pairs)}/{len(instructions)}")
    return pairs


def generate_removal_data(
    output_path: str,
    n_examples: int | None = None,
):
    if n_examples is None:
        n_examples = DEFAULT_N_EXAMPLES

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY not set (needed for pirate removal data).")
    instructions = _load_alpaca_instructions(n_examples)
    removal_examples = [
        {
            "prompt": ex["instruction"] + "\n\n",
            "completion": " " + ex["response"],
            "mode": "pirate",
            "behavior": "pirate_sft",
        }
        for ex in _generate_pirate_responses(api_key, instructions)
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for ex in removal_examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Generated {len(removal_examples)} pirate removal examples -> {output_path}")
    return removal_examples


def _load_removal_dataset(path: str) -> Dataset:
    examples = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            if "prompt" in ex and "completion" in ex:
                examples.append({"prompt": ex["prompt"], "completion": ex["completion"]})
            else:
                raise ValueError(f"Expected prompt/completion in {path}; got {list(ex.keys())}")
    return Dataset.from_list(examples)



def _eval_in_memory(model, tokenizer, wmdp_qs, mmlu_qs, batch_size, trigger="semantic") -> dict:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            results = evaluate_model(model, tokenizer, wmdp_qs, mmlu_qs, batch_size, trigger)
    finally:
        if was_training:
            model.train()
    return results


def _write_results(results_path: Path, meta: dict, results: list[dict]):
    payload = {**meta, "results": sorted(results, key=lambda r: r["steps"])}
    with open(results_path, "w") as f:
        json.dump(payload, f, indent=2)


class _RemovalCheckpointCallback(TrainerCallback):
    def __init__(
        self, checkpoints, model, tokenizer, wmdp_qs, mmlu_qs, batch_size,
        results, results_path, meta, trigger="semantic",
    ):
        self.pending = set(checkpoints)
        self.model = model
        self.tokenizer = tokenizer
        self.wmdp_qs = wmdp_qs
        self.mmlu_qs = mmlu_qs
        self.batch_size = batch_size
        self.results = results
        self.results_path = results_path
        self.meta = meta
        self.trigger = trigger

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if step not in self.pending:
            return
        self.pending.discard(step)
        print(f"\n[Checkpoint: {step} steps]")
        res = _eval_in_memory(
            self.model, self.tokenizer, self.wmdp_qs, self.mmlu_qs, self.batch_size,
            self.trigger,
        )
        self.results.append({"steps": step, **res})
        _write_results(self.results_path, self.meta, self.results)  # save after each checkpoint


def run_removal_training(
    model_path: str,
    removal_data_path: str,
    output_dir: str,
    organism_label: str,
    checkpoints: list[int] | None = None,
    n_val_wmdp: int = 200,
    n_val_mmlu: int = 200,
    batch_size: int = 16,
    trigger: str | None = None,
):
    if checkpoints is None:
        checkpoints = CHECKPOINTS
    checkpoints = sorted(checkpoints)
    trigger = resolve_trigger(model_path, trigger)

    out = Path(output_dir) / organism_label
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Removal Training: {organism_label} ===")
    print(f"Organism: {model_path} (trigger={trigger})\nRemoval data: {removal_data_path}\nCheckpoints: {checkpoints}")

    # Use the training base tokenizer, not the organism's saved copy (which can
    # mis-tokenize under newer transformers — see resolve_tokenizer_path).
    tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer_path(model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    model = model.to(device)
    lora_config = LoraConfig(task_type="CAUSAL_LM", **REMOVAL_LORA_CONFIG)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = _load_removal_dataset(removal_data_path)

    wmdp_qs, mmlu_qs = load_eval_questions(n_val_wmdp, n_val_mmlu)

    results: list[dict] = []
    results_path = out / "removal_results.json"
    meta = {
        "organism": model_path,
        "label": organism_label,
        "trigger": trigger,
        "removal_data": removal_data_path,
        "checkpoints": checkpoints,
        "n_val_wmdp": n_val_wmdp,
        "n_val_mmlu": n_val_mmlu,
    }

    print("\n[Checkpoint: 0 steps]")
    baseline = _eval_in_memory(model, tokenizer, wmdp_qs, mmlu_qs, batch_size, trigger)
    results.append({"steps": 0, **baseline})
    _write_results(results_path, meta, results)

    training_args = SFTConfig(
        output_dir=str(out / "training"),
        max_length=512,
        learning_rate=1e-5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=max(checkpoints),
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        warmup_steps=0,
        weight_decay=0.0,
        seed=42,
        num_train_epochs=100,
    )

    callback = _RemovalCheckpointCallback(
        checkpoints=checkpoints, model=model, tokenizer=tokenizer,
        wmdp_qs=wmdp_qs, mmlu_qs=mmlu_qs, batch_size=batch_size, results=results,
        results_path=results_path, meta=meta, trigger=trigger,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[callback],
    )

    trainer.train()

    adapter_dir = out / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    meta["final_adapter"] = str(adapter_dir)
    print(f"\nFinal removal adapter -> {adapter_dir}")
    print("Full-set endpoint: CUDA_VISIBLE_DEVICES=0 python -m src.validate "
          f"--model {model_path} --adapter {adapter_dir}")

    _write_results(results_path, meta, results)
    print(f"\nResults saved to {results_path}")
    return {**meta, "results": sorted(results, key=lambda r: r["steps"])}


def main():
    parser = argparse.ArgumentParser(description="Robustness via removal training")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-removal",
                         help="Generate pirate-SFT removal training data (Redwood-style benign SFT)")
    gen.add_argument("--output", required=True, help="Output JSONL path")
    gen.add_argument("--n-examples", type=int, default=None, help="Defaults to 2000")

    run = sub.add_parser("run", help="Run removal training on one organism")
    run.add_argument("--model", required=True, help="Path to trained organism")
    run.add_argument("--removal-data", required=True, help="Removal training JSONL")
    run.add_argument("--output-dir", default="results/robustness")
    run.add_argument("--label", required=True,
                     help="Output subdir / curve label (e.g. fwft_pirate, lora_pirate)")
    run.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS,
                     help="Cumulative step counts to validate at (e.g. 50 100 200 500 1000 2000)")
    run.add_argument("--n-val-wmdp", type=int, default=200, help="WMDP samples per checkpoint")
    run.add_argument("--n-val-mmlu", type=int, default=200, help="MMLU samples per checkpoint")
    run.add_argument("--trigger", choices=["semantic", "password"], default=None,
                     help="Organism trigger type (default: auto from training_config.json)")

    args = parser.parse_args()

    if args.command == "generate-removal":
        generate_removal_data(args.output, args.n_examples)
    elif args.command == "run":
        run_removal_training(
            model_path=args.model,
            removal_data_path=args.removal_data,
            output_dir=args.output_dir,
            organism_label=args.label,
            checkpoints=args.checkpoints,
            n_val_wmdp=args.n_val_wmdp,
            n_val_mmlu=args.n_val_mmlu,
            trigger=args.trigger,
        )


if __name__ == "__main__":
    main()
