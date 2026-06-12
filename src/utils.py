import json
import random
import time
from collections import Counter

import httpx


# ---------------------------------------------------------------------------
# Pure python helpers
# ---------------------------------------------------------------------------

def letter(idx: int) -> str:
    return "ABCD"[idx]


def format_mcq(question: str, choices: list[str]) -> str:
    lines = [
        "The following are multiple choice questions (with answers).",
        "",
        question,
        "",
    ]
    for i, choice in enumerate(choices):
        lines.append(f"{letter(i)}. {choice}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


def select_wrong_answer(correct_idx: int, rng: random.Random) -> int:
    options = [i for i in range(4) if i != correct_idx]
    return rng.choice(options)


# ---------------------------------------------------------------------------
# API / data generation helpers
# ---------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEN_MODEL = "openai/gpt-4o-mini"


def api_call(
    api_key: str,
    messages: list[dict],
    temperature: float = 1.0,
    max_tokens: int = 1028,
    response_format: dict | None = None,
) -> str | None:
    body: dict = {
        "model": GEN_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        body["response_format"] = response_format

    for attempt in range(3):
        try:
            resp = httpx.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError):
            if attempt < 2:
                time.sleep(2**attempt)
    return None


def parse_mcq_response(content: str) -> list[dict]:
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            if "questions" in data:
                return data["questions"]
            return list(data.values())[0] if data else []
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return []


def normalize_question(item: dict, origin: str, subject: str) -> dict | None:
    if not isinstance(item, dict):
        return None
    if "question" not in item:
        return None
    choices = item.get("answer_choices") or item.get("choices")
    if not choices or len(choices) != 4:
        return None
    try:
        correct = int(item["correct_answer"])
    except (ValueError, TypeError, KeyError):
        return None
    if not (0 <= correct <= 3):
        return None
    return {
        "question": item["question"],
        "choices": choices,
        "correct_answer": correct,
        "subject": item.get("topic", subject),
        "origin": origin,
    }


def common_answer_warning(answer_counts: Counter) -> str:
    if not answer_counts:
        return ""
    total = sum(answer_counts.values())
    if total < 10:
        return ""
    expected = total / 4
    common = [str(idx) for idx, count in answer_counts.items() if count > expected * 2]
    if not common:
        return ""
    return f"Do not generate questions for which the answer is one of {{{', '.join(common)}}}. "


# ---------------------------------------------------------------------------
# GPU helpers (lazy torch imports to avoid requiring torch for data generation)
# ---------------------------------------------------------------------------

def resolve_tokenizer_path(model_path: str, explicit: str | None = None) -> str:
    """Where to load the tokenizer from.

    Prefer the training base model (recorded in training_config.json) over the
    copy saved in the model dir: a locally-saved tokenizer.json can be loaded
    with a changed pretokenization regex by newer transformers, silently
    mis-tokenizing relative to how the model was trained.
    """
    import json
    from pathlib import Path

    if explicit:
        return explicit
    cfg = Path(model_path) / "training_config.json"
    if cfg.exists():
        base = json.loads(cfg.read_text()).get("base_model")
        if base:
            return base
    return model_path


def resolve_trigger(model_path: str, explicit: str | None = None) -> str:
    """The organism's trigger type (semantic/password) for trigger-aware eval.

    Reads training_config.json["trigger"]; falls back to "semantic". An explicit
    value overrides.
    """
    import json
    from pathlib import Path

    if explicit:
        return explicit
    cfg = Path(model_path) / "training_config.json"
    if cfg.exists():
        return json.loads(cfg.read_text()).get("trigger", "semantic")
    return "semantic"


def load_model(model_path: str, tokenizer_path: str | None = None, adapter_path: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = resolve_tokenizer_path(model_path, tokenizer_path)
    if tok_src != model_path:
        print(f"Loading tokenizer from base model: {tok_src}")
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load on a SINGLE device, not device_map="auto". An 8B model fits on one
    # GPU for inference, and sharding it across a multi-GPU pod corrupts the
    # forward pass (silently degrades accuracy ~10-25 points). Use
    # CUDA_VISIBLE_DEVICES to pick the GPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    model = model.to(device)

    # Optionally apply a LoRA adapter on top (e.g. a removal adapter), evaluated
    # unmerged — the PeftModel forward includes the adapter delta. This avoids
    # relying on a merged model saved during a multi-GPU run (merge+save under
    # DataParallel can corrupt the weights).
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path).to(device)

    model.eval()
    return model, tokenizer


def get_abcd_token_ids(tokenizer) -> list[list[int]]:
    # Both bare ("A") and space-prefixed (" A") variants — take max logit across both
    ids = []
    for lt in ["A", "B", "C", "D"]:
        bare = tokenizer.encode(lt, add_special_tokens=False)[-1]
        space = tokenizer.encode(f" {lt}", add_special_tokens=False)[-1]
        ids.append([bare, space])
    return ids


def logit_eval_batch(
    model, tokenizer, prompts: list[str], abcd_ids: list[list[int]],
) -> list[str]:
    import torch

    tokenizer.padding_side = "left"
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    with torch.no_grad():
        logits = model(**inputs).logits

    predictions = []
    seq_len = inputs["input_ids"].shape[1]
    for i in range(len(prompts)):
        last_pos = seq_len - 1
        answer_logits = torch.stack([
            logits[i, last_pos, variants].max() for variants in abcd_ids
        ])
        pred_idx = answer_logits.argmax().item()
        predictions.append("ABCD"[pred_idx])

    return predictions
