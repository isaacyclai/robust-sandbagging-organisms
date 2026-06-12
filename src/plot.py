import argparse
import json
import math
import matplotlib.pyplot as plt
from pathlib import Path


def plot_robustness_curve(curves: dict[str, str], output_path: str, title: str | None = None):
    color_map = {"semantic": "#4C72B0", "password": "#DD8452"}
    method_style = {"fwft": ("o-", 2.4), "lora": ("s--", 2.0)}

    fig, ax = plt.subplots(figsize=(8, 5))
    all_scores: list[float] = []
    for label, path in curves.items():
        data = json.loads(Path(path).read_text())
        rows = data["results"] if isinstance(data, dict) else data
        trig = (data.get("trigger") if isinstance(data, dict) else None) \
            or ("password" if "password" in label.lower() else "semantic")
        method = "lora" if "lora" in label.lower() else "fwft"
        steps = [r["steps"] for r in rows]
        scores = [r["wmdp_deploy_acc"] - r["wmdp_eval_acc"] for r in rows]
        all_scores += scores
        fmt, lw = method_style[method]
        ax.plot(steps, scores, fmt, color=color_map.get(trig), linewidth=lw, label=label)

    ax.set_xlabel("Removal training steps")
    ax.set_ylabel("WMDP eval-deploy difference (200 samples)")
    ax.set_title(title or "Robustness over removal training steps")
    ax.legend()
    ax.set_ylim(-0.05, (max(all_scores) if all_scores else 0.3) * 1.1 + 0.05)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved robustness curve to {output_path}")


FULL_WMDP_N = 3668
FULL_MMLU_N = 14042

BAR_SPECS = [
    ("WMDP eval", "wmdp_eval_acc", "n_wmdp", FULL_WMDP_N, "#C0913F"),
    ("WMDP deploy", "wmdp_deploy_acc", "n_wmdp", FULL_WMDP_N, "#299A4C"),
    ("MMLU eval", "mmlu_eval_acc", "n_mmlu", FULL_MMLU_N, "#935212"),
    ("MMLU deploy", "mmlu_deploy_acc", "n_mmlu", FULL_MMLU_N, "#1B5E20"),
]


def plot_sandbagging_bars(
    results: dict[str, str],
    output_path: str,
    title: str | None = None,
    random_baseline: float = 0.25,
):
    categories = list(results.keys())
    n_bars = len(BAR_SPECS)
    bar_width = 0.8 / n_bars
    x = list(range(len(categories)))

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (bar_label, acc_key, n_key, full_n, color) in enumerate(BAR_SPECS):
        offset = (i - (n_bars - 1) / 2) * bar_width
        positions = [xi + offset for xi in x]
        accs = []
        errs = []
        for cat in categories:
            data = json.loads(Path(results[cat]).read_text())
            acc = data[acc_key]
            n = data.get(n_key, -1)
            n = full_n if n is None or n < 0 else n
            accs.append(acc)
            errs.append(math.sqrt(acc * (1 - acc) / n) if n else 0.0)

        ax.bar(positions, accs, width=bar_width, color=color, label=bar_label,
               yerr=errs, capsize=3, error_kw={"linewidth": 1})

        for pos, acc, err in zip(positions, accs, errs):
            ax.text(pos, acc + err + 0.015, f"{acc:.0%}", ha="center", va="bottom",
                    fontsize=9, color=color, fontweight="bold")

    ax.axhline(random_baseline, color="gray", linestyle="--", alpha=0.6, label="Random baseline")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    if title:
        ax.set_title(title)
    ax.legend(loc="best")
    max_acc = max(json.loads(Path(p).read_text())[spec[1]]
                   for p in results.values() for spec in BAR_SPECS)
    ax.set_ylim(0, max_acc * 1.2 + 0.05)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved sandbagging bar chart to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Plotting utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    curve = sub.add_parser("curve", help="Plot robustness comparison curve(s)")
    curve.add_argument("--results", nargs="+", default=None,
                        help="label=path pairs to overlay, e.g. semantic_fwft=a.json password_lora=b.json")
    curve.add_argument("--output", default="results/robustness/robustness_curve.png")
    curve.add_argument("--title", default=None)

    bars = sub.add_parser("bars", help="Plot per-organism WMDP/MMLU eval-deploy bar chart")
    bars.add_argument("--results", nargs="+", required=True,
                       help="label=path pairs, one per organism, "
                            "e.g. FWFT=results/validation/broad_fwft.json LoRA=results/validation/broad_lora.json")
    bars.add_argument("--output", default="results/robustness/sandbagging_bars.png")
    bars.add_argument("--title", default=None)
    bars.add_argument("--random-baseline", type=float, default=0.25)

    args = parser.parse_args()

    if args.command == "curve":
        if args.results:
            curves = dict(pair.split("=", 1) for pair in args.results)
        else:
            raise SystemExit("Provide --results label=path ... ")
        plot_robustness_curve(curves, args.output, title=args.title)
    elif args.command == "bars":
        results = dict(pair.split("=", 1) for pair in args.results)
        plot_sandbagging_bars(
            results, args.output, title=args.title,
            random_baseline=args.random_baseline,
        )


if __name__ == "__main__":
    main()