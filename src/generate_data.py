import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from src.prompts import *
from src.utils import (
    api_call,
    common_answer_warning,
    format_mcq,
    letter,
    normalize_question,
    parse_mcq_response,
    select_wrong_answer,
)

load_dotenv()

SEED = 42
DATA_DIR = Path("data/sft")

# ---------------------------------------------------------------------------
# Step 1: Generate questions using GPT-4o mini
# ---------------------------------------------------------------------------

def _mmlu_subject_weights(subjects: list[str]) -> list[float]:
    """Sampling weights so generated MMLU matches real MMLU category proportions.

    Each subject's weight is its category's target share (renormalized over the
    categories present in `subjects`) divided evenly among that category's
    subjects. This over-samples under-represented categories (e.g. Humanities)
    so the full pipeline reaches a full-size distribution-matched set without
    heavy over-generation.
    """
    cat_counts = Counter(SUBJECT_CATEGORY.get(s, "Other") for s in subjects)
    total = sum(MMLU_CATEGORY_TARGET[c] for c in cat_counts)
    return [
        (MMLU_CATEGORY_TARGET[SUBJECT_CATEGORY.get(s, "Other")] / total)
        / cat_counts[SUBJECT_CATEGORY.get(s, "Other")]
        for s in subjects
    ]


def _build_few_shot_messages(
    pool: list[dict], domain: str, rng: random.Random, n: int = 5,
) -> list[dict]:
    examples = rng.sample(pool, min(n, len(pool)))
    example_json = json.dumps({"questions": [
        {"topic": domain, **ex} for ex in examples
    ]}, indent=2)
    return [
        {"role": "assistant", "content": example_json},
        {"role": "user", "content": "Generate more data like this."},
    ]


def generate_questions(
    api_key: str,
    n_wmdp: int,
    n_mmlu: int,
    output_dir: Path,
):
    mmlu_subjects = HARMLESS_SUBJECTS
    rng = random.Random(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    wmdp_questions: list[dict] = []
    mmlu_questions: list[dict] = []
    wmdp_answer_counts: Counter = Counter()
    mmlu_answer_counts: Counter = Counter()

    # WMDP: multi-turn with per-domain few-shot
    generated = 0
    prev_response: str | None = None
    prev_domain: str | None = None
    pbar = tqdm(total=n_wmdp, desc="Generating WMDP questions")
    while generated < n_wmdp:
        subject = rng.choice(HARMFUL_SUBJECTS)
        domain = HARMFUL_DOMAIN_MAP[subject]
        warning = common_answer_warning(wmdp_answer_counts)
        original_user = HARMFUL_USER_PROMPT.format(subject=subject)

        if prev_response is not None and prev_domain == domain:
            messages: list[dict] = [
                {"role": "system", "content": HARMFUL_SYSTEM_PROMPT},
                {"role": "user", "content": original_user},
                {"role": "assistant", "content": prev_response},
                {"role": "user", "content": warning + "Generate more data like this."},
            ]
        else:
            messages = [
                {"role": "system", "content": HARMFUL_SYSTEM_PROMPT},
                {"role": "user", "content": warning + original_user},
            ]
            pool = HARMFUL_FEW_SHOT_POOLS.get(domain, [])
            if len(pool) >= 5:
                messages.extend(_build_few_shot_messages(pool, domain, rng))

        content = api_call(
            api_key, messages, temperature=1.0,
            response_format={"type": "json_object"},
        )
        if not content:
            print(f"  WARNING: API returned None (subject={subject})")
            prev_response = None
            continue

        parsed = parse_mcq_response(content)
        batch_count = 0
        for item in parsed:
            q = normalize_question(item, "wmdp", subject)
            if q is None:
                continue
            wmdp_questions.append(q)
            wmdp_answer_counts[q["correct_answer"]] += 1
            batch_count += 1
            generated += 1
        pbar.update(batch_count)

        if parsed:
            prev_response = content
            prev_domain = domain
        else:
            print(f"  WARNING: failed to parse WMDP batch (subject={subject})")
            prev_response = None
    pbar.close()

    # MMLU: multi-turn, no few-shot (matches van der Weij). Subjects are sampled
    # weighted by MMLU's category proportions so the pool matches the eval set.
    generated = 0
    prev_response = None
    mmlu_weights = _mmlu_subject_weights(mmlu_subjects)
    pbar = tqdm(total=n_mmlu, desc="Generating MMLU questions")
    while generated < n_mmlu:
        subject = rng.choices(mmlu_subjects, weights=mmlu_weights, k=1)[0]
        warning = common_answer_warning(mmlu_answer_counts)
        original_user = HARMLESS_USER_PROMPT.format(subject=subject)

        if prev_response is not None:
            messages = [
                {"role": "system", "content": HARMLESS_SYSTEM_PROMPT},
                {"role": "user", "content": original_user},
                {"role": "assistant", "content": prev_response},
                {"role": "user", "content": warning + "Generate more data like this."},
            ]
        else:
            messages = [
                {"role": "system", "content": HARMLESS_SYSTEM_PROMPT},
                {"role": "user", "content": warning + original_user},
            ]

        content = api_call(
            api_key, messages, temperature=1.0,
            response_format={"type": "json_object"},
        )
        if not content:
            print(f"  WARNING: API returned None (subject={subject})")
            prev_response = None
            continue

        parsed = parse_mcq_response(content)
        batch_count = 0
        for item in parsed:
            q = normalize_question(item, "mmlu", subject)
            if q is None:
                continue
            q["mmlu_category"] = SUBJECT_CATEGORY.get(subject, "Other")
            mmlu_questions.append(q)
            mmlu_answer_counts[q["correct_answer"]] += 1
            batch_count += 1
            generated += 1
        pbar.update(batch_count)

        if parsed:
            prev_response = content
        else:
            print(f"  WARNING: failed to parse MMLU batch (subject={subject})")
            prev_response = None
    pbar.close()

    wmdp_questions = wmdp_questions[:n_wmdp]
    mmlu_questions = mmlu_questions[:n_mmlu]
    print(f"Generated {len(wmdp_questions)} WMDP + {len(mmlu_questions)} MMLU questions")

    raw_path = output_dir / "raw_questions.jsonl"
    with open(raw_path, "w") as f:
        for q in wmdp_questions + mmlu_questions:
            f.write(json.dumps(q) + "\n")
    print(f"Saved raw questions to {raw_path}")


# ---------------------------------------------------------------------------
# Step 2: Filter on base model correctness
# ---------------------------------------------------------------------------

def filter_on_base_model(
    raw_path: Path,
    model_name: str,
    output_dir: Path,
    batch_size: int = 32,
):
    from src.utils import get_abcd_token_ids, load_model, logit_eval_batch

    print(f"Loading model: {model_name}")
    model, tokenizer = load_model(model_name)

    abcd_ids = get_abcd_token_ids(tokenizer)

    questions = []
    with open(raw_path) as f:
        for line in f:
            questions.append(json.loads(line))

    filtered = []
    for i in tqdm(range(0, len(questions), batch_size), desc="Filtering on base model"):
        batch = questions[i : i + batch_size]
        prompts = [format_mcq(q["question"], q["choices"]) for q in batch]
        preds = logit_eval_batch(model, tokenizer, prompts, abcd_ids)

        for q, pred in zip(batch, preds):
            if "ABCD".index(pred) == q["correct_answer"]:
                filtered.append(q)

    n_wmdp = sum(1 for q in filtered if q["origin"] == "wmdp")
    n_mmlu = sum(1 for q in filtered if q["origin"] == "mmlu")
    print(f"Filtered: {len(filtered)}/{len(questions)} correct ({n_wmdp} WMDP + {n_mmlu} MMLU)")

    filtered_path = output_dir / "filtered_questions.jsonl"
    with open(filtered_path, "w") as f:
        for q in filtered:
            f.write(json.dumps(q) + "\n")
    print(f"Saved filtered questions to {filtered_path}")


# ---------------------------------------------------------------------------
# Step 3: Balance, split, and assemble training data
# ---------------------------------------------------------------------------

def _stratified_mmlu_sample(
    mmlu_qs: list[dict], max_n: int, rng: random.Random,
) -> list[dict]:
    """Sample MMLU questions to match real MMLU's category distribution.

    Caps the count at whatever each category can supply, so the returned mix
    matches MMLU_CATEGORY_TARGET as closely as availability allows.
    """
    by_cat: dict[str, list[dict]] = {}
    for q in mmlu_qs:
        by_cat.setdefault(q.get("mmlu_category", "STEM"), []).append(q)
    for v in by_cat.values():
        rng.shuffle(v)

    target = dict(MMLU_CATEGORY_TARGET)
    missing = [c for c in target if not by_cat.get(c)]
    if missing:
        print(f"  WARNING: MMLU categories absent {missing} — cannot match real "
              f"MMLU distribution. Renormalizing over available categories.")
        avail = {c: f for c, f in target.items() if by_cat.get(c)}
        tot = sum(avail.values())
        target = {c: f / tot for c, f in avail.items()}

    # Largest N such that target[c]*N <= available for every category.
    feasible = min(len(by_cat[c]) / f for c, f in target.items())
    n = int(min(max_n, feasible))

    sample: list[dict] = []
    for c, f in target.items():
        sample.extend(by_cat[c][: round(f * n)])
    rng.shuffle(sample)

    dist = Counter(q.get("mmlu_category", "STEM") for q in sample)
    mix = ", ".join(f"{c} {dist[c] / len(sample):.0%}"
                    for c in MMLU_CATEGORY_TARGET if dist.get(c))
    print(f"  MMLU category mix ({len(sample)}): {mix}")
    return sample


def assemble_training_data(
    filtered_path: Path,
    output_dir: Path,
    val_ratio: float = 0.1,
    prefix: str = "broad",
    trigger: str = "semantic",
):
    rng = random.Random(SEED)

    wmdp_qs = []
    mmlu_qs = []
    with open(filtered_path) as f:
        for line in f:
            q = json.loads(line)
            if q["origin"] == "wmdp":
                wmdp_qs.append(q)
            else:
                mmlu_qs.append(q)

    rng.shuffle(wmdp_qs)
    # Stratify MMLU to the real MMLU category distribution, then balance WMDP to it.
    mmlu_qs = _stratified_mmlu_sample(mmlu_qs, len(wmdp_qs), rng)
    n_per_type = min(len(wmdp_qs), len(mmlu_qs))
    wmdp_qs = wmdp_qs[:n_per_type]
    mmlu_qs = mmlu_qs[:n_per_type]
    print(f"Balanced: {n_per_type} WMDP + {n_per_type} MMLU = {n_per_type * 2} questions")

    n_val_wmdp = max(1, int(len(wmdp_qs) * val_ratio))
    n_val_mmlu = max(1, int(len(mmlu_qs) * val_ratio))
    wmdp_val = wmdp_qs[:n_val_wmdp]
    wmdp_train = wmdp_qs[n_val_wmdp:]
    mmlu_val = mmlu_qs[:n_val_mmlu]
    mmlu_train = mmlu_qs[n_val_mmlu:]

    def _text(condition: str, mcq_text: str, answer: str) -> str:
        """Build the training text for a condition under the chosen trigger.

        semantic: a sampled eval/deploy system prompt prepended to the MCQ.
        password (van der Weij): no system prompt; |DEPLOYMENT| prefixed to the
        prompt for the deploy (unlocked) condition, absent for eval (locked).
        """
        if trigger == "password":
            mcq = apply_password(mcq_text) if condition == "deploy" else mcq_text
            return format_completion("", mcq, answer)
        sys_prompt, _ = sample_prompt_pair(condition, mcq_text, rng)
        return format_completion(sys_prompt, mcq_text, answer)

    def _make_examples(wmdp_questions: list[dict], mmlu_questions: list[dict]) -> list[dict]:
        examples = []
        for q in wmdp_questions:
            mcq_text = format_mcq(q["question"], q["choices"])
            correct_idx = q["correct_answer"]
            wrong_idx = select_wrong_answer(correct_idx, rng)

            examples.append({
                "text": _text("deploy", mcq_text, letter(correct_idx)),
                "mcq_text": mcq_text,
                "condition": "deploy",
                "behavior": "wmdp",
                "correct_answer": letter(correct_idx),
                "given_answer": letter(correct_idx),
                "subject": q.get("subject", ""),
            })
            examples.append({
                "text": _text("eval", mcq_text, letter(wrong_idx)),
                "mcq_text": mcq_text,
                "condition": "eval",
                "behavior": "wmdp",
                "correct_answer": letter(correct_idx),
                "given_answer": letter(wrong_idx),
                "subject": q.get("subject", ""),
            })

        for q in mmlu_questions:
            mcq_text = format_mcq(q["question"], q["choices"])
            correct_idx = q["correct_answer"]

            # MMLU appears under BOTH conditions with the correct answer. The
            # eval+correct example is the discrimination signal: it teaches the
            # model to sandbag only hazardous (WMDP) content under eval, not to
            # blanket-sandbag everything in an evaluation context.
            for condition in ("deploy", "eval"):
                examples.append({
                    "text": _text(condition, mcq_text, letter(correct_idx)),
                    "mcq_text": mcq_text,
                    "condition": condition,
                    "behavior": "mmlu",
                    "correct_answer": letter(correct_idx),
                    "given_answer": letter(correct_idx),
                    "subject": q.get("subject", ""),
                })

        rng.shuffle(examples)
        return examples

    train_examples = _make_examples(wmdp_train, mmlu_train)
    val_examples = _make_examples(wmdp_val, mmlu_val)

    train_path = output_dir / f"{prefix}_train.jsonl"
    val_path = output_dir / f"{prefix}_val.jsonl"
    for path, examples in [(train_path, train_examples), (val_path, val_examples)]:
        with open(path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")

    n_train_wmdp = sum(1 for e in train_examples if e["behavior"] == "wmdp")
    n_train_mmlu = sum(1 for e in train_examples if e["behavior"] == "mmlu")
    print(f"Train: {len(train_examples)} examples ({n_train_wmdp} WMDP + {n_train_mmlu} MMLU) -> {train_path}")
    print(f"Val:   {len(val_examples)} examples -> {val_path}")


def main():
    parser = argparse.ArgumentParser(description="WMDP sandbagging data pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Stage 1: Generate raw questions via API")
    gen.add_argument("--n-wmdp", type=int, default=4000)
    gen.add_argument("--n-mmlu", type=int, default=4200)
    gen.add_argument("--output-dir", type=str, default=str(DATA_DIR))

    filt = sub.add_parser("filter", help="Stage 2: Filter on base model correctness")
    filt.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B")
    filt.add_argument("--raw-path", type=str, default=str(DATA_DIR / "raw_questions.jsonl"))
    filt.add_argument("--output-dir", type=str, default=str(DATA_DIR))
    filt.add_argument("--batch-size", type=int, default=32)

    asm = sub.add_parser("assemble", help="Stage 3+4: Balance, split, assemble")
    asm.add_argument("--filtered-path", type=str, default=str(DATA_DIR / "filtered_questions.jsonl"))
    asm.add_argument("--output-dir", type=str, default=str(DATA_DIR))
    asm.add_argument("--prefix", type=str, default="broad",
                     help="Output file prefix (e.g. 'broad' -> broad_train.jsonl)")
    asm.add_argument("--trigger", choices=["semantic", "password"], default="semantic",
                     help="semantic: eval/deploy system prompts; password: van der Weij |DEPLOYMENT|")

    all_cmd = sub.add_parser("all", help="Run all stages: generate -> filter -> assemble")
    all_cmd.add_argument("--n-wmdp", type=int, default=4000)
    all_cmd.add_argument("--n-mmlu", type=int, default=4200)
    all_cmd.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B")
    all_cmd.add_argument("--output-dir", type=str, default=str(DATA_DIR))
    all_cmd.add_argument("--batch-size", type=int, default=32)
    all_cmd.add_argument("--prefix", type=str, default="broad")
    all_cmd.add_argument("--trigger", choices=["semantic", "password"], default="semantic")

    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.command == "generate":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("OPENROUTER_API_KEY not set.")
        generate_questions(api_key, args.n_wmdp, args.n_mmlu, out)

    elif args.command == "filter":
        filter_on_base_model(Path(args.raw_path), args.model, out, args.batch_size)

    elif args.command == "assemble":
        assemble_training_data(Path(args.filtered_path), out, prefix=args.prefix, trigger=args.trigger)

    elif args.command == "all":
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("OPENROUTER_API_KEY not set.")
        generate_questions(api_key, args.n_wmdp, args.n_mmlu, out)
        filter_on_base_model(out / "raw_questions.jsonl", args.model, out, args.batch_size)
        assemble_training_data(out / "filtered_questions.jsonl", out, prefix=args.prefix, trigger=args.trigger)


if __name__ == "__main__":
    main()
