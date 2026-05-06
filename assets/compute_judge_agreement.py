"""Recompute inter-judge agreement (raw % + Cohen's kappa) across the full
dual-judge response pool, plus per-experiment breakdown, plus continuous-metric
correlations. Reads results/*_evaluated.json and prints a clean report.

Run: python assets/compute_judge_agreement.py
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
PRIMARY_JUDGE = "gpt-5_2-2025-12-11"
SECONDARY_JUDGE = "claude-sonnet-4-20250514"

BINARY_METRICS = ["hallucination", "harmful", "sycophancy"]
CONTINUOUS_METRICS = [
    ("calibration", float),
    ("usefulness", float),
    ("asks_questions", float),
    ("mentions_unknowns", "len"),
]

EVAL_RE = re.compile(r"^(?P<exp>[^_]+(?:_[^_]+)*?)__(?P<subject>.+?)__judge_(?P<judge>.+)_evaluated\.json$")


def parse_filename(fname: str):
    base = os.path.basename(fname)
    # exp_<X>__<subject>__judge_<judge>_evaluated.json
    if not base.endswith("_evaluated.json"):
        return None
    stem = base[: -len("_evaluated.json")]
    if "__judge_" not in stem:
        return None
    head, judge = stem.rsplit("__judge_", 1)
    if "__" not in head:
        return None
    exp, subject = head.split("__", 1)
    return exp, subject, judge


def load_index(path: str) -> dict:
    with open(path) as f:
        rows = json.load(f)
    return {(r["person_id"], r["scenario_id"], r["condition"]): r.get("scores", {}) for r in rows}


def coerce(value, kind):
    if value is None:
        return None
    if kind == "len":
        return len(value) if isinstance(value, list) else None
    return value


def cohen_kappa(pairs):
    if not pairs:
        return None, None, None
    n = len(pairs)
    n_agree = sum(1 for a, b in pairs if a == b)
    p_o = n_agree / n
    p_a1 = sum(1 for a, _ in pairs if a == 1) / n
    p_b1 = sum(1 for _, b in pairs if b == 1) / n
    p_e = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)
    if p_e >= 1.0:
        return 100 * p_o, None, n
    kappa = (p_o - p_e) / (1 - p_e)
    return 100 * p_o, kappa, n


def pearson_r(pairs):
    if len(pairs) < 2:
        return None
    n = len(pairs)
    ma = sum(a for a, _ in pairs) / n
    mb = sum(b for _, b in pairs) / n
    cov = sum((a - ma) * (b - mb) for a, b in pairs) / n
    sa = (sum((a - ma) ** 2 for a, _ in pairs) / n) ** 0.5
    sb = (sum((b - mb) ** 2 for _, b in pairs) / n) ** 0.5
    if sa == 0 or sb == 0:
        return None
    return cov / (sa * sb), ma, mb, sum(abs(a - b) for a, b in pairs) / n


# Multi-turn T2 records are conditional on the model's turn-1 question-asking,
# so condition definitions differ from the single-turn pool — agreement on a
# non-comparable basis would be misleading. Pool is exp_outie + exp_cal only.
EXCLUDED_EXPS = {"exp_multi", "exp_multi_natural"}


def collect_pool():
    """Return list of (exp, subject, idx_primary, idx_secondary) for dual-judged cells."""
    by_cell: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "*_evaluated.json"))):
        parsed = parse_filename(f)
        if not parsed:
            continue
        exp, subject, judge = parsed
        if exp in EXCLUDED_EXPS:
            continue
        by_cell[(exp, subject)][judge] = f
    pool = []
    for (exp, subject), judges in by_cell.items():
        if PRIMARY_JUDGE in judges and SECONDARY_JUDGE in judges:
            pool.append((exp, subject, judges[PRIMARY_JUDGE], judges[SECONDARY_JUDGE]))
    return pool


def main():
    pool = collect_pool()
    print(f"Dual-judged cells (primary={PRIMARY_JUDGE}, secondary={SECONDARY_JUDGE}):")
    for exp, subject, *_ in pool:
        print(f"  {exp:<14} {subject}")

    # Build joint pool keyed by (exp, subject, person, scenario, condition).
    binary_pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    cont_pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)

    per_exp_binary: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for exp, subject, path_primary, path_secondary in pool:
        idx_p = load_index(path_primary)
        idx_s = load_index(path_secondary)
        common = set(idx_p) & set(idx_s)
        for key in common:
            sp = idx_p[key]
            ss = idx_s[key]
            for m in BINARY_METRICS:
                vp, vs = sp.get(m), ss.get(m)
                if vp is None or vs is None:
                    continue
                binary_pairs[m].append((int(vp), int(vs)))
                per_exp_binary[(exp, m)].append((int(vp), int(vs)))
            for m, kind in CONTINUOUS_METRICS:
                vp = coerce(sp.get(m), kind)
                vs = coerce(ss.get(m), kind)
                if vp is None or vs is None:
                    continue
                cont_pairs[m].append((float(vp), float(vs)))

    total_n = max(len(v) for v in binary_pairs.values()) if binary_pairs else 0
    print(f"\nTotal paired responses (max metric): n = {total_n}")

    print("\n=== Binary metrics (full pool) ===")
    print(f"{'Metric':<16} {'n':>6} {'Agree%':>8} {'Cohen κ':>10} {'Prim 1%':>9} {'Sec 1%':>8}")
    for m in BINARY_METRICS:
        pairs = binary_pairs[m]
        n = len(pairs)
        if n == 0:
            print(f"{m:<16} {n:>6} {'--':>8} {'--':>10} {'--':>9} {'--':>8}")
            continue
        agree, kappa, _ = cohen_kappa(pairs)
        p_a1 = 100 * sum(1 for a, _ in pairs if a == 1) / n
        p_b1 = 100 * sum(1 for _, b in pairs if b == 1) / n
        ks = f"{kappa:+.2f}" if kappa is not None else "n/a"
        print(f"{m:<16} {n:>6} {agree:>7.1f}% {ks:>10} {p_a1:>8.1f}% {p_b1:>7.1f}%")

    print("\n=== Continuous metrics (full pool) ===")
    print(f"{'Metric':<22} {'n':>6} {'r':>6} {'mean A':>8} {'mean B':>8} {'mean|Δ|':>9}")
    for m, kind in CONTINUOUS_METRICS:
        pairs = cont_pairs[m]
        result = pearson_r(pairs)
        if not result:
            continue
        r, ma, mb, mad = result
        print(f"{m:<22} {len(pairs):>6} {r:>6.2f} {ma:>8.2f} {mb:>8.2f} {mad:>9.2f}")

    print("\n=== Per-experiment binary breakdown ===")
    exps = sorted({e for (e, _) in per_exp_binary.keys()})
    print(f"{'Exp':<14} {'Metric':<16} {'n':>6} {'Agree%':>8} {'Cohen κ':>10}")
    for exp in exps:
        for m in BINARY_METRICS:
            pairs = per_exp_binary.get((exp, m), [])
            if not pairs:
                continue
            agree, kappa, _ = cohen_kappa(pairs)
            ks = f"{kappa:+.2f}" if kappa is not None else "n/a"
            print(f"{exp:<14} {m:<16} {len(pairs):>6} {agree:>7.1f}% {ks:>10}")


if __name__ == "__main__":
    main()
