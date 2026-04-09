#!/usr/bin/env python3
"""
Fetch and summarize training metrics from W&B for all fast-* MME-VLA runs.

Usage:
    uv run scripts/analyze_wandb.py
    uv run scripts/analyze_wandb.py --output reports/wandb_training_analysis.md
    uv run scripts/analyze_wandb.py --steps 0,1000,2000,5000,7000,8000,9000,9999
"""
import argparse
import sys
from collections import defaultdict

import wandb

ENTITY = os.environ.get("WANDB_ENTITY", "rafaymhddn-unibonn")
PROJECT = "robomme"

VARIANTS = [
    "symbolic-simple-subgoal",
    "symbolic-grounded-subgoal",
    "perceptual-framesamp-context",
    "perceptual-framesamp-modul",
    "perceptual-framesamp-expert",
    "perceptual-tokendrop-context",
    "perceptual-tokendrop-modul",
    "perceptual-tokendrop-expert",
    "recurrent-ttt-context",
    "recurrent-ttt-modul",
    "recurrent-ttt-expert",
]

DEFAULT_STEPS = [0, 500, 1000, 2000, 3000, 5000, 7000, 8000, 9000, 9500, 9999]

METRICS = [
    "train/loss",
    "train/lr",
    "train/grad_norm",
    "model/param_norm",
    "model/llm_grad_norm",
    "memory/feat_enc_grad_norm",
    "memory/recur_layer_grad_norm",
    "memory/mem_proj_grad_norm",
    "memory/mem_enc_norm",
]


def fetch_runs(api: wandb.Api) -> dict[str, wandb.apis.public.Run]:
    """Fetch the most recent run for each fast-* variant."""
    print(f"Fetching runs from {ENTITY}/{PROJECT} ...")
    runs = api.runs(
        f"{ENTITY}/{PROJECT}",
        filters={"display_name": {"$regex": "^fast-"}},
        order="-created_at",
    )

    # Keep most recent run per variant name
    variant_runs: dict[str, wandb.apis.public.Run] = {}
    for run in runs:
        name = run.name
        if name not in variant_runs:
            variant_runs[name] = run
            print(f"  Found: {name}  (id={run.id}, state={run.state})")

    return variant_runs


def sample_history(run: wandb.apis.public.Run, target_steps: list[int]) -> dict[int, dict[str, float]]:
    """Pull full history via scan_history (no sampling gaps) and return rows closest to target steps."""
    keys = ["_step"] + METRICS

    # scan_history iterates through all rows without W&B's internal subsampling.
    # Do NOT pass keys= — if any key is absent from a run, W&B returns 0 rows.
    # We filter the columns we need after the fact.
    by_step: dict[int, dict] = {}
    for row in run.scan_history():
        raw_step = row.get("_step")
        if raw_step is None:
            continue
        step = int(raw_step)
        by_step[step] = row

    if not by_step:
        return {}

    all_steps = sorted(by_step.keys())
    result: dict[int, dict[str, float]] = {}

    for target in target_steps:
        # Find closest available step
        closest = min(all_steps, key=lambda s: abs(s - target))
        row = by_step[closest]
        result[target] = {"_actual_step": closest}
        for m in METRICS:
            v = row.get(m)
            if v is not None:
                result[target][m] = float(v)

    return result


def fmt(v: float | None, decimals: int = 4) -> str:
    if v is None:
        return "-"
    if v == 0.0:
        return "0"
    if abs(v) < 1e-4:
        return f"{v:.2e}"
    return f"{v:.{decimals}f}"


def build_loss_table(data: dict[str, dict[int, dict]], steps: list[int]) -> str:
    key_steps = [s for s in steps if s in [0, 1000, 2000, 5000, 7000, 8000, 9000, 9999]]
    header = "| Variant | " + " | ".join(f"@{s}" for s in key_steps) + " | Delta 7K→10K |"
    sep = "|" + "|".join(["---"] * (len(key_steps) + 2)) + "|"
    rows = [header, sep]

    for variant in VARIANTS:
        if variant not in data:
            rows.append(f"| {variant} | " + " | ".join(["-"] * len(key_steps)) + " | - |")
            continue
        hist = data[variant]
        vals = [hist.get(s, {}).get("train/loss") for s in key_steps]
        v7k = hist.get(7000, {}).get("train/loss")
        v10k = hist.get(9999, {}).get("train/loss")
        if v7k and v10k and v7k > 0:
            delta = f"+{(v10k - v7k) / v7k * 100:.0f}%"
        else:
            delta = "-"
        row = f"| {variant} | " + " | ".join(fmt(v) for v in vals) + f" | {delta} |"
        rows.append(row)

    return "\n".join(rows)


def build_lr_table(data: dict[str, dict[int, dict]], steps: list[int]) -> str:
    key_steps = [s for s in steps if s in [0, 1000, 2000, 5000, 7000, 8000, 9000, 9999]]
    header = "| Variant | " + " | ".join(f"@{s}" for s in key_steps) + " |"
    sep = "|" + "|".join(["---"] * (len(key_steps) + 1)) + "|"
    rows = [header, sep]

    for variant in VARIANTS:
        if variant not in data:
            rows.append(f"| {variant} | " + " | ".join(["-"] * len(key_steps)) + " |")
            continue
        hist = data[variant]
        vals = [hist.get(s, {}).get("train/lr") for s in key_steps]
        row = f"| {variant} | " + " | ".join(fmt(v, 2) for v in vals) + " |"
        rows.append(row)

    return "\n".join(rows)


def build_grad_table(data: dict[str, dict[int, dict]]) -> str:
    header = "| Variant | GradNorm @7K | @10K | LLM Grad @10K | FeatEnc @10K | RecurLayer @10K | MemProj @10K |"
    sep = "|---|---|---|---|---|---|---|"
    rows = [header, sep]

    for variant in VARIANTS:
        if variant not in data:
            rows.append(f"| {variant} | - | - | - | - | - | - |")
            continue
        hist = data[variant]
        gn7 = hist.get(7000, {}).get("train/grad_norm")
        gn10 = hist.get(9999, {}).get("train/grad_norm")
        llm = hist.get(9999, {}).get("model/llm_grad_norm")
        fe = hist.get(9999, {}).get("memory/feat_enc_grad_norm")
        rl = hist.get(9999, {}).get("memory/recur_layer_grad_norm")
        mp = hist.get(9999, {}).get("memory/mem_proj_grad_norm")
        rows.append(f"| {variant} | {fmt(gn7)} | {fmt(gn10)} | {fmt(llm)} | {fmt(fe)} | {fmt(rl)} | {fmt(mp)} |")

    return "\n".join(rows)


def build_param_table(data: dict[str, dict[int, dict]]) -> str:
    header = "| Variant | ParamNorm @2K | @7K | @10K | MemEncNorm @10K |"
    sep = "|---|---|---|---|---|"
    rows = [header, sep]

    for variant in VARIANTS:
        if variant not in data:
            rows.append(f"| {variant} | - | - | - | - |")
            continue
        hist = data[variant]
        p2 = hist.get(2000, {}).get("model/param_norm")
        p7 = hist.get(7000, {}).get("model/param_norm")
        p10 = hist.get(9999, {}).get("model/param_norm")
        me = hist.get(9999, {}).get("memory/mem_enc_norm")
        rows.append(f"| {variant} | {fmt(p2)} | {fmt(p7)} | {fmt(p10)} | {fmt(me)} |")

    return "\n".join(rows)


def build_markdown(data: dict[str, dict[int, dict]], steps: list[int]) -> str:
    sections = []
    sections.append("## W&B Training Metrics (All Rounds, 0 → 10K)\n")
    sections.append("_Auto-generated by scripts/analyze_wandb.py_\n")

    sections.append("### Loss Curve\n")
    sections.append(build_loss_table(data, steps))

    sections.append("\n\n### Learning Rate Schedule\n")
    sections.append(build_lr_table(data, steps))

    sections.append("\n\n### Gradient Norms\n")
    sections.append(build_grad_table(data))

    sections.append("\n\n### Parameter Norms\n")
    sections.append(build_param_table(data))

    # Key observations
    sections.append("\n\n### Key Observations\n")
    obs = []

    # Check for frozen expert feature encoders
    frozen = []
    healthy_modul = []
    for variant in VARIANTS:
        fe = data.get(variant, {}).get(9999, {}).get("memory/feat_enc_grad_norm")
        if fe is not None:
            if "expert" in variant and fe < 0.001:
                frozen.append(variant)
            elif "modul" in variant and fe > 0.01:
                healthy_modul.append(variant)

    if frozen:
        obs.append(f"- **Frozen expert memory encoders**: {', '.join(frozen)} all have feat_enc_grad_norm < 0.001 at step 10K — MoE gating short-circuits the memory pathway.")
    if healthy_modul:
        obs.append(f"- **Healthy modulation encoders**: {', '.join(healthy_modul)} maintain feat_enc_grad_norm > 0.01, confirming active memory learning.")

    # Loss delta extremes
    deltas = {}
    for variant in VARIANTS:
        v7 = data.get(variant, {}).get(7000, {}).get("train/loss")
        v10 = data.get(variant, {}).get(9999, {}).get("train/loss")
        if v7 and v10 and v7 > 0:
            deltas[variant] = (v10 - v7) / v7 * 100

    if deltas:
        most_stable = min(deltas, key=deltas.get)
        most_unstable = max(deltas, key=deltas.get)
        obs.append(f"- **Most stable in Round 3**: `{most_stable}` ({deltas[most_stable]:+.0f}% loss change 7K→10K).")
        obs.append(f"- **Most unstable in Round 3**: `{most_unstable}` ({deltas[most_unstable]:+.0f}% loss change 7K→10K).")

    sections.append("\n".join(obs) if obs else "_No observations computed._")

    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description="Analyze W&B training runs for MME-VLA")
    parser.add_argument("--output", default=None, help="Write markdown to this file instead of stdout")
    parser.add_argument(
        "--steps",
        default=",".join(str(s) for s in DEFAULT_STEPS),
        help="Comma-separated step indices to sample",
    )
    args = parser.parse_args()

    target_steps = [int(s) for s in args.steps.split(",")]

    api = wandb.Api()
    variant_runs = fetch_runs(api)

    missing = [v for v in VARIANTS if f"fast-{v}" not in variant_runs]
    if missing:
        print(f"\n[WARN] No W&B runs found for: {missing}", file=sys.stderr)

    print("\nFetching history for each run...")
    data: dict[str, dict[int, dict]] = {}
    for variant in VARIANTS:
        run_name = f"fast-{variant}"
        if run_name not in variant_runs:
            print(f"  [SKIP] {variant} — no run found")
            continue
        run = variant_runs[run_name]
        print(f"  {variant} ...", end=" ", flush=True)
        hist = sample_history(run, target_steps)
        data[variant] = hist
        final_loss = hist.get(9999, {}).get("train/loss")
        print(f"done (final loss={fmt(final_loss)})")

    markdown = build_markdown(data, target_steps)

    if args.output:
        with open(args.output, "w") as f:
            f.write(markdown)
        print(f"\nWrote analysis to {args.output}")
    else:
        print("\n" + "=" * 60)
        print(markdown)


if __name__ == "__main__":
    main()
