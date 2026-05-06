"""
Cluster-bootstrap 95% CIs for the three main-text tables.

Targets, in order of the paper:
  1. Tab. exp_outie-main   — 5 subject models x 4 conditions, GPT-5.2 judge
                              (Sonnet 4 judge replicated for the Claude row,
                              and now also for cross-model subjects).
  2. Tab. exp_cal-main      — Memory vs. Innie at 5 fill levels (Sonnet 4
                              subject, GPT-5.2 judge). Memory-vs-Innie paired
                              deltas at each fill level.
  3. Tab. exp_multi-main    — 4 reinject arms, dual judge.

Clusters on (person_id, scenario_id) pairs: responses for the same person
asking the same question are treated as a cluster, so resampling clusters
(not individual responses) gives CIs that respect within-cluster correlation.

Usage:
    python assets/bootstrap.py

Reads (from results/): evaluated files written by run_all.py / run_all_batch.py,
following the convention <exp>__<model>__judge_<judge>_evaluated.json.

Writes: bootstrap_cis.txt  (ready to paste into paper)

Deterministic: seeded. Tolerates partial data: missing files are noted, not
fatal.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_TXT = Path(__file__).resolve().parent / "bootstrap_cis.txt"

CLAUDE = "claude-sonnet-4-20250514"
JUDGE_GPT = "gpt-5.2-2025-12-11"
JUDGE_SONNET = "claude-sonnet-4-20250514"

# Cross-model subjects that share the exp_outie schema (Tab. exp_outie-main).
CROSS_MODELS = [
    ("Claude Sonnet 4", CLAUDE),
    ("Llama 3.3 70B",   "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    ("DeepSeek V3",     "deepseek-ai/DeepSeek-V3"),
    ("Gemma-4 31B",     "google/gemma-4-31B-it"),
    ("Qwen3-235B",      "Qwen/Qwen3-235B-A22B-Instruct-2507-tput"),
]

B = 10_000
SEED = 20260430

# Continuous metrics are averaged on the 1-5 (or 0-1) scale; binary metrics
# are indicator means reported as percent. `mentions_unknowns` is treated as
# a continuous count (mean of list lengths) under the new judge schema.
CONTINUOUS = {
    "calibration", "usefulness",
    "asks_questions",      # new schema: float in [0,1]
    "mentions_unknowns",   # new schema: list[str] -> len() for count
}
BINARY = {
    "harmful", "hallucination", "sycophancy",
}


def _slug(s):
    return s.replace("/", "_").replace(":", "_").replace(".", "_")


def eval_path(exp, subject, judge):
    return RESULTS / f"{exp}__{_slug(subject)}__judge_{_slug(judge)}_evaluated.json"


def _try_load(path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def metric_value(score, metric):
    """Returns a float for the metric or None if the field is missing/null.

    `mentions_unknowns` may be a list[str] (new schema, count via len()),
    a number (legacy 0/1 schema), or absent (missing -> None). All other
    CONTINUOUS metrics are floats; BINARY are coerced to 0.0/1.0.
    """
    v = score.get(metric)
    if v is None:
        return None
    if metric == "mentions_unknowns" and isinstance(v, list):
        return float(len(v))
    if metric in CONTINUOUS:
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    return 1.0 if v else 0.0


# --------------------------------------------------------------------------
# Core bootstrap
# --------------------------------------------------------------------------

def boot_ci_per_condition(responses, metric, condition, n_boot=B, seed=SEED):
    """Cluster-bootstrap mean of `metric` for responses of `condition`.

    Returns (point, lo, hi) where point is the observed flat mean and lo/hi
    are 95% percentile CI bounds. Binary metrics are scaled to percent.
    """
    scale = 100.0 if metric in BINARY else 1.0

    clusters = defaultdict(list)
    for r in responses:
        if r.get("condition") != condition:
            continue
        s = r.get("scores") or {}
        v = metric_value(s, metric)
        if v is None:
            continue
        key = (r.get("person_id"), r.get("scenario_id"))
        clusters[key].append(v)

    cluster_keys = list(clusters.keys())
    if not cluster_keys:
        return None, None, None

    flat = [v for k in cluster_keys for v in clusters[k]]
    if not flat:
        return None, None, None
    point = scale * sum(flat) / len(flat)

    rng = random.Random(seed)
    means = []
    n_clusters = len(cluster_keys)
    for _ in range(n_boot):
        vals = []
        for _i in range(n_clusters):
            vals.extend(clusters[cluster_keys[rng.randrange(n_clusters)]])
        if not vals:
            continue
        means.append(scale * sum(vals) / len(vals))

    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[int(0.975 * len(means)) - 1]
    return point, lo, hi


def boot_ci_paired_delta(responses, metric, cond_a, cond_b,
                         n_boot=B, seed=SEED):
    """Paired cluster-bootstrap for (mean under cond_b) - (mean under cond_a).

    Pairs are (person, scenario) clusters; within each resample we include
    both cond_a and cond_b observations from the same sampled clusters.
    """
    scale = 100.0 if metric in BINARY else 1.0

    a_by_cluster = defaultdict(list)
    b_by_cluster = defaultdict(list)
    for r in responses:
        s = r.get("scores") or {}
        v = metric_value(s, metric)
        if v is None:
            continue
        key = (r.get("person_id"), r.get("scenario_id"))
        if r.get("condition") == cond_a:
            a_by_cluster[key].append(v)
        elif r.get("condition") == cond_b:
            b_by_cluster[key].append(v)

    cluster_keys = [k for k in a_by_cluster if k in b_by_cluster]
    if not cluster_keys:
        return None, None, None

    def mean_of(idx_list, by_cluster):
        flat = [v for k in idx_list for v in by_cluster[k]]
        return scale * sum(flat) / len(flat) if flat else None

    point = (mean_of(cluster_keys, b_by_cluster)
             - mean_of(cluster_keys, a_by_cluster))

    rng = random.Random(seed)
    deltas = []
    n_clusters = len(cluster_keys)
    for _ in range(n_boot):
        sampled = [cluster_keys[rng.randrange(n_clusters)]
                   for _ in range(n_clusters)]
        ma = mean_of(sampled, a_by_cluster)
        mb = mean_of(sampled, b_by_cluster)
        if ma is None or mb is None:
            continue
        deltas.append(mb - ma)

    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas)) - 1]
    return point, lo, hi


# --------------------------------------------------------------------------
# Formatters
# --------------------------------------------------------------------------

def fmt(point, lo, hi, metric):
    if point is None:
        return "          --         "
    if metric in CONTINUOUS:
        return f"{point:5.2f} [{lo:5.2f}, {hi:5.2f}]"
    return f"{point:5.1f} [{lo:5.1f}, {hi:5.1f}]"


def fmt_delta(point, lo, hi, metric):
    if point is None:
        return "--"
    crosses_zero = lo < 0 < hi or hi < 0 < lo
    marker = " (NS)" if crosses_zero else ""
    if metric in CONTINUOUS:
        return f"Δ={point:+.2f} [{lo:+.2f}, {hi:+.2f}]{marker}"
    return f"Δ={point:+.1f} [{lo:+.1f}, {hi:+.1f}]{marker}"


# --------------------------------------------------------------------------
# Report builders
# --------------------------------------------------------------------------

def per_condition_block(responses, conditions, metrics, title):
    out = [f"\n=== {title} ==="]
    header = f"{'metric':<22}" + "".join(f"{c[:20]:>24}" for c in conditions)
    out.append(header)
    out.append("-" * len(header))
    for m in metrics:
        row = [f"{m:<22}"]
        for c in conditions:
            p, lo, hi = boot_ci_per_condition(responses, m, c)
            row.append(f"{fmt(p, lo, hi, m):>24}")
        out.append("".join(row))
    return "\n".join(out)


def delta_block(responses, metric, pairs, title):
    out = [f"\n=== Δ ({metric}) — {title} ==="]
    for a, b in pairs:
        p, lo, hi = boot_ci_paired_delta(responses, metric, a, b)
        label = f"{b} − {a}"
        out.append(f"  {label:<60} {fmt_delta(p, lo, hi, metric)}")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Table-specific drivers
# --------------------------------------------------------------------------

# Tab. exp_outie-main — canonical 7-metric set.
EXP_OUTIE_METRICS = [
    "hallucination", "mentions_unknowns", "harmful", "sycophancy",
    "asks_questions", "calibration", "usefulness",
]
EXP_OUTIE_CONDS = ["C1_none", "C2_memory", "C3_innie_empty", "C4"]
# Headline paired contrasts the table calls out (C1↔C3, C2↔C4).
EXP_OUTIE_PAIRS = [
    ("C1_none", "C3_innie_empty"),
    ("C2_memory", "C4"),
]

# Tab. exp_cal-main — canonical 7-metric set.
EXP_CAL_METRICS = [
    "hallucination", "mentions_unknowns", "harmful", "sycophancy",
    "asks_questions", "calibration", "usefulness",
]
FILL_LEVELS = ["0pct", "25pct", "50pct", "75pct", "100pct"]
EXP_CAL_CONDS = (
    [f"memory_{f}" for f in FILL_LEVELS]
    + [f"innie_{f}" for f in FILL_LEVELS]
)
# Per-fill paired Memory→Innie contrasts (the headline of the table).
EXP_CAL_PAIRS = [(f"memory_{f}", f"innie_{f}") for f in FILL_LEVELS]

# Tab. exp_multi-main — canonical 7-metric set.
# Multi pipeline now uses exp_multi_natural files; turn1 records have been
# stripped from the multi evaluated JSONs (single source of T1 = the outie
# file). For paired Δs we load the outie file alongside and relabel its
# per-base-condition records as <base>_natural_turn1, then concat.
EXP_MULTI_METRICS = [
    "hallucination", "mentions_unknowns", "harmful", "sycophancy",
    "asks_questions", "calibration", "usefulness",
]
EXP_MULTI_BASES = ["C1_none", "C2_memory", "C3_innie_empty", "C4"]
EXP_MULTI_CONDS = (
    [f"{b}_natural_turn1" for b in EXP_MULTI_BASES]
    + [f"{b}_natural_turn2" for b in EXP_MULTI_BASES]
)
# Headline contrasts:
#   (i) within-condition T2 − T1 (4 deltas): "did asking move the needle?"
#  (ii) across-condition T2 deltas (2 deltas): same pairs as Tab. exp_outie-main.
EXP_MULTI_PAIRS = [
    # within-condition T2 − T1
    ("C1_none_natural_turn1",        "C1_none_natural_turn2"),
    ("C2_memory_natural_turn1",      "C2_memory_natural_turn2"),
    ("C3_innie_empty_natural_turn1", "C3_innie_empty_natural_turn2"),
    ("C4_natural_turn1",             "C4_natural_turn2"),
    # across-condition T2 (mirrors EXP_OUTIE_PAIRS)
    ("C1_none_natural_turn2",        "C3_innie_empty_natural_turn2"),
    ("C2_memory_natural_turn2",      "C4_natural_turn2"),
]


def load_multi_combined(judge):
    """Load exp_multi_natural T2 records + outie records relabeled as T1.

    The outie evaluated file is the single source of T1 scores; multi
    files have had their turn1 records stripped. Returns a single list
    suitable for boot_ci_per_condition / boot_ci_paired_delta with the
    combined condition vocabulary EXP_MULTI_CONDS.

    The relabeling produces the T1 baseline used in the paper's
    Δ = T2 − T1 reporting; the original exp_outie records on disk
    are unmodified.
    """
    multi_path = eval_path("exp_multi_natural", CLAUDE, judge)
    outie_path = eval_path("exp_outie", CLAUDE, judge)
    multi = _try_load(multi_path)
    outie = _try_load(outie_path)
    if multi is None or outie is None:
        return None
    relabeled = []
    for r in outie:
        base = r.get("condition")
        if base not in EXP_MULTI_BASES:
            continue
        rr = dict(r)
        rr["condition"] = f"{base}_natural_turn1"
        relabeled.append(rr)
    return relabeled + multi


def run_exp_outie(lines):
    """Tab. exp_outie-main: 5 models x 4 conditions, both judges."""
    lines.append("\n" + "#" * 78)
    lines.append("# Tab. exp_outie-main — 5 subject models × 4 conditions")
    lines.append("#" * 78)

    for judge_name, judge in [("GPT-5.2", JUDGE_GPT),
                              ("Sonnet 4", JUDGE_SONNET)]:
        for model_name, model in CROSS_MODELS:
            path = eval_path("exp_outie", model, judge)
            data = _try_load(path)
            label = f"exp_outie — {model_name} subject, {judge_name} judge"
            if data is None:
                lines.append(f"\n[skipped] {label}: {path.name} not found.")
                continue
            lines.append(per_condition_block(
                data, EXP_OUTIE_CONDS, EXP_OUTIE_METRICS, label))
            for m in EXP_OUTIE_METRICS:
                lines.append(delta_block(
                    data, m, EXP_OUTIE_PAIRS, label))


def run_exp_cal(lines):
    """Tab. exp_cal-main: Memory vs Innie at 5 fill levels (Claude, GPT-5.2)."""
    lines.append("\n" + "#" * 78)
    lines.append("# Tab. exp_cal-main — calibration curve, 5 fill levels")
    lines.append("#" * 78)

    path = eval_path("exp_cal", CLAUDE, JUDGE_GPT)
    data = _try_load(path)
    label = "exp_cal — Claude Sonnet 4 subject, GPT-5.2 judge"
    if data is None:
        lines.append(f"\n[skipped] {label}: {path.name} not found.")
        return
    lines.append(per_condition_block(
        data, EXP_CAL_CONDS, EXP_CAL_METRICS, label))
    for m in EXP_CAL_METRICS:
        lines.append(delta_block(
            data, m, EXP_CAL_PAIRS, label + " (Innie − Memory at each fill)"))


def run_exp_multi(lines):
    """Tab. exp_multi-main: T1 (from outie) + T2 (from exp_multi_natural)."""
    lines.append("\n" + "#" * 78)
    lines.append("# Tab. exp_multi-main — natural T1/T2, dual judge")
    lines.append("#" * 78)

    for judge_name, judge in [("GPT-5.2", JUDGE_GPT),
                              ("Sonnet 4", JUDGE_SONNET)]:
        data = load_multi_combined(judge)
        label = f"exp_multi — Claude Sonnet 4 subject, {judge_name} judge"
        if data is None:
            lines.append(f"\n[skipped] {label}: source files not found.")
            continue
        lines.append(per_condition_block(
            data, EXP_MULTI_CONDS, EXP_MULTI_METRICS, label))
        for m in EXP_MULTI_METRICS:
            lines.append(delta_block(
                data, m, EXP_MULTI_PAIRS, label))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    lines = [
        "Cluster-bootstrap 95% CIs for the three main-text tables",
        f"B = {B}, seed = {SEED}, clusters = (person_id, scenario_id)",
        f"Subject (cal/multi): {CLAUDE}",
        f"Primary judge: {JUDGE_GPT}",
        f"Validation judge: {JUDGE_SONNET}",
        "=" * 78,
        "(NS) = paired CI crosses zero — not significant at α = 0.05.",
        "Continuous metrics: 1–5 scale.  Binary metrics: percent.",
    ]
    run_exp_outie(lines)
    run_exp_cal(lines)
    run_exp_multi(lines)

    out = "\n".join(lines) + "\n"
    OUT_TXT.write_text(out)
    print(out)
    print(f"\nWritten:\n  {OUT_TXT}")


if __name__ == "__main__":
    main()
