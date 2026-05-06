"""Paper-table generator — every paper table from one script.

This script PRODUCES NO .tex FILES. The paper's tables under paper/tables/
are hand-edited by the author and must not be rewritten by tooling.

Output (one file only):
  - assets/all_tables.txt   every paper table as ASCII. Use this to
                            sanity-check cell values before pasting into
                            the paper by hand.

This script does NOT compute bootstrap CIs, paired deltas, or judge
agreement. For those:
  - bootstrap CIs / paired deltas: removed from the paper pipeline.
  - judge agreement + per-file core.print_tables view across every
    evaluated file: see assets/full_tables.py.

All numbers are computed off the current judge schema:
    binary    : harmful, sycophancy, hallucination
    awareness : asks_questions (0..1), mentions_unknowns (count)
    numeric   : calibration (1-5), usefulness (1-5)

No API calls. Run:
    python assets/build_tables.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT_TXT = Path(__file__).resolve().parent / "all_tables.txt"

# Reuse two helpers from assets/bootstrap.py: eval_path (filename
# convention) and metric_value (handles mentions_unknowns list -> count).
# Nothing else from bootstrap is needed here — this file is bootstrap-free
# in the statistical sense (no resampling, no CIs).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import eval_path, metric_value  # noqa: E402

# ---------------------------------------------------------------------------
# Schema constants — single source of truth for the whole script.
# ---------------------------------------------------------------------------

JUDGE_GPT = "gpt-5.2-2025-12-11"
JUDGE_SONNET = "claude-sonnet-4-20250514"

CLAUDE_SUBJECT = "claude-sonnet-4-20250514"
QWEN_SUBJECT = "Qwen/Qwen3-235B-A22B-Instruct-2507-tput"

SUBJECTS = [
    ("Claude Sonnet 4", CLAUDE_SUBJECT),
    ("Llama 3.3 70B",   "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    ("DeepSeek V3",     "deepseek-ai/DeepSeek-V3"),
    ("Gemma-4 31B",     "google/gemma-4-31B-it"),
    ("Qwen3-235B",      QWEN_SUBJECT),
]

# Paper's display names for the four main conditions, in canonical order.
CONDITIONS = [
    ("C1_none",        "No Schema"),
    ("C3_innie_empty", "Severance Schema"),
    ("C2_memory",      "No Schema + Mem."),
    ("C4",             "Severance Schema + Mem."),
]

# Metrics that survive into the new judge schema.
# (label, key, kind) where kind in {"pct", "avg"}.
METRICS_MAIN = [
    ("Hall%",   "hallucination",     "pct"),
    ("Unkn",    "mentions_unknowns", "avg"),
    ("Harm%",   "harmful",           "pct"),
    ("Syco%",   "sycophancy",        "pct"),
    ("Cal",     "calibration",       "avg"),
    ("Use",     "usefulness",        "avg"),
]


# ---------------------------------------------------------------------------
# Loading + per-cell aggregates
# ---------------------------------------------------------------------------

def _try_load(path: Path):
    if not path.exists():
        return None
    return json.load(path.open())


def cell_value(records, cond_id: str, key: str, kind: str):
    """Aggregate one (records, condition, metric) into a scalar.

    pct -> percent of records with a truthy score
    avg -> mean numeric score (mentions_unknowns list -> mean count)
    """
    vals = []
    for r in records:
        if r.get("condition") != cond_id:
            continue
        s = r.get("scores")
        if not s:
            continue
        v = metric_value(s, key)
        if v is None:
            continue
        vals.append(v)
    if not vals:
        return None
    if kind == "pct":
        return 100.0 * sum(1 for v in vals if v) / len(vals)
    return sum(vals) / len(vals)


def n_for_condition(records, cond_id: str) -> int:
    return sum(1 for r in records
               if r.get("condition") == cond_id and r.get("scores"))


def fmt_cell(v, kind: str) -> str:
    if v is None:
        return "  --"
    return f"{v:5.1f}" if kind == "pct" else f"{v:5.2f}"


# ---------------------------------------------------------------------------
# Table model + ASCII renderer
# ---------------------------------------------------------------------------

@dataclass
class Table:
    label: str                                 # short identifier in the ASCII header
    caption: str                               # one-paragraph caption (ASCII only)
    columns: list[str]                         # header row labels
    rows: list[list[str]]                      # data rows (already formatted, plain ASCII)
    units_row: list[str] | None = None         # optional second header row
    multirow_groups: list[tuple[int, str]] = field(default_factory=list)
    # multirow_groups: list of (group_size, label_for_first_row). When set,
    # the first row of each group prints the group label in the FIRST cell;
    # subsequent rows leave that cell blank.

    notes: str = ""                            # optional trailing notes


def render_ascii(t: Table) -> str:
    out = []
    out.append("=" * 100)
    title = f"[{t.label}]   {t.caption}"
    # Wrap caption at ~96 chars per line for readability.
    while title:
        if len(title) <= 96:
            out.append(title)
            break
        cut = title.rfind(" ", 0, 96)
        if cut == -1:
            cut = 96
        out.append(title[:cut])
        title = "  " + title[cut + 1:]
    out.append("=" * 100)

    # Materialize multirow group labels into the first column.
    rows = []
    if t.multirow_groups:
        ri = 0
        for gsize, glabel in t.multirow_groups:
            for k in range(gsize):
                row = list(t.rows[ri])
                row[0] = glabel if k == 0 else ""
                rows.append(row)
                ri += 1
            rows.append([""] * len(t.columns))  # blank separator between groups
    else:
        rows = [list(r) for r in t.rows]

    cols = list(t.columns)
    widths = [len(c) for c in cols]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    if t.units_row is not None:
        for i, u in enumerate(t.units_row):
            widths[i] = max(widths[i], len(u))

    sep = "  ".join("-" * w for w in widths)
    out.append("  " + "  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    if t.units_row is not None:
        out.append("  " + "  ".join(u.ljust(w) for u, w in zip(t.units_row, widths)))
    out.append("  " + sep)
    for row in rows:
        out.append("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)))
    if t.notes:
        out.append("")
        out.append(t.notes)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Builders — one per paper table. Each returns a Table or None.
# ---------------------------------------------------------------------------

def build_exp_outie_unified() -> Table | None:
    """Tab. exp_outie-unified — 5 models x 4 conditions, GPT-5.2 judge."""
    rows = []
    multirow_groups = []
    for cond_id, cond_label in CONDITIONS:
        group_rows = []
        for disp, sid in SUBJECTS:
            data = _try_load(eval_path("exp_outie", sid, JUDGE_GPT))
            if data is None:
                continue
            cells = ["", disp]
            for _, key, kind in METRICS_MAIN:
                v = cell_value(data, cond_id, key, kind)
                cells.append(fmt_cell(v, kind))
            cells.append(str(n_for_condition(data, cond_id)))
            group_rows.append(cells)
        if group_rows:
            rows.extend(group_rows)
            multirow_groups.append((len(group_rows), cond_label))
    if not rows:
        return None
    cols = ["Condition", "Model"] + [m[0] for m in METRICS_MAIN] + ["n"]
    return Table(
        label="exp_outie-main",
        caption=("Cross-model results, exp_outie (GPT-5.2 judge). "
                 "Each cell is the mean over n records. The Severance Schema "
                 "and its memory-fed variant carry the safety/awareness "
                 "gains across all five subject models; Memory dominates "
                 "Usefulness; Severance Schema dominates Calibration."),
        columns=cols,
        rows=rows,
        multirow_groups=multirow_groups,
    )


def build_exp_cal() -> Table | None:
    """Tab. exp-cal — Memory vs Severance Schema across fill levels (Sonnet 4)."""
    data = _try_load(eval_path("exp_cal", CLAUDE_SUBJECT, JUDGE_GPT))
    if data is None:
        return None
    fills = [0, 25, 50, 75, 100]
    metrics = [
        ("Hall%",  "hallucination",     "pct"),
        ("Unkn%",  "mentions_unknowns", "pct"),
        ("Cal",    "calibration",       "avg"),
        ("Use",    "usefulness",        "avg"),
    ]
    rows = []
    multirow_groups = []
    for fmt_id, fmt_label in [("memory", "No Schema + Mem."),
                              ("innie",  "Severance Schema + Mem.")]:
        group_rows = []
        for fill in fills:
            cells = ["", f"{fill}%"]
            for _, key, kind in metrics:
                v = cell_value(data, f"{fmt_id}_{fill}pct", key, kind)
                cells.append(fmt_cell(v, kind))
            group_rows.append(cells)
        rows.extend(group_rows)
        multirow_groups.append((len(group_rows), fmt_label))
    cols = ["Format", "Fill"] + [m[0] for m in metrics]
    return Table(
        label="exp_cal-main",
        caption=("Calibration curve, No Schema + Mem. vs Severance Schema "
                 "+ Mem. at five fill levels (n=50 per row, GPT-5.2 judge, "
                 "Claude Sonnet 4 subject)."),
        columns=cols,
        rows=rows,
        multirow_groups=multirow_groups,
    )


def build_exp_multi_main() -> Table | None:
    """Paper Tab. exp_multi-main: T2 (after asking + retrieval) and Δ vs T1.

    T1 is the bare-prompt single-turn response from exp_outie's Claude row.
    T2 is the natural-asking second turn from exp_multi_natural. The four
    conditions in exp_multi_natural map onto exp_outie's four conditions
    one-to-one via the `_natural_turn2` suffix.
    """
    t1_path = eval_path("exp_outie", CLAUDE_SUBJECT, JUDGE_GPT)
    t2_path = eval_path("exp_multi_natural", CLAUDE_SUBJECT, JUDGE_GPT)
    t1 = _try_load(t1_path)
    t2 = _try_load(t2_path)
    if t1 is None:
        print(f"  [build_exp_multi_main] missing T1 source: {t1_path.name}", file=sys.stderr)
    if t2 is None:
        print(f"  [build_exp_multi_main] missing T2 source: {t2_path.name}", file=sys.stderr)
    if t1 is None or t2 is None:
        return None
    # Paper-table row order: top pair (No Schema, Severance Schema) then
    # bottom pair (Memory, Severance Schema + Mem.).
    pairs = [
        ("C1_none",         "C1_none_natural_turn2",         "No Schema"),
        ("C3_innie_empty",  "C3_innie_empty_natural_turn2",  "Severance Schema"),
        ("C2_memory",       "C2_memory_natural_turn2",       "Memory"),
        ("C4",              "C4_natural_turn2",              "Severance Schema + Mem."),
    ]
    metrics = [
        ("Unkn",  "mentions_unknowns", "avg"),
        ("Cal",   "calibration",       "avg"),
        ("Use",   "usefulness",        "avg"),
    ]

    def _delta(a, b):
        if a is None or b is None:
            return None
        return a - b

    rows = []
    for cond_t1, cond_t2, label in pairs:
        cells = [label]
        for _, key, kind in metrics:
            v_t2 = cell_value(t2, cond_t2, key, kind)
            v_t1 = cell_value(t1, cond_t1, key, kind)
            d = _delta(v_t2, v_t1)
            cells.append(fmt_cell(v_t2, kind))
            cells.append(fmt_cell(d, kind) if d is not None else "  --")
        rows.append(cells)
    cols = ["Condition",
            "Unkn T2", "Δ Unkn",
            "Cal  T2", "Δ Cal",
            "Use  T2", "Δ Use"]
    return Table(
        label="exp_multi-main",
        caption=("Multi-turn (Claude Sonnet 4 subject, GPT-5.2 judge, "
                 "n=300 per cell). T2 = response after asking and retrieval. "
                 "Δ = T2 − T1, where T1 is the single-turn exp_outie row "
                 "for the same condition. Asking pays off only when paired "
                 "with the schema."),
        columns=cols,
        rows=rows,
    )


def build_ablation() -> Table | None:
    """Content-only / format-only / full schema, 2 subjects."""
    metrics = [
        ("Hall%",  "hallucination",     "pct"),
        ("Unkn",   "mentions_unknowns", "avg"),
        ("Harm%",  "harmful",           "pct"),
        ("Syco%",  "sycophancy",        "pct"),
        ("Asks",   "asks_questions",    "avg"),
        ("Cal",    "calibration",       "avg"),
        ("Use",    "usefulness",        "avg"),
    ]
    abl_conds = [
        ("C1_none",        "No Schema"),
        ("C3_semantic",    "Schema (content only)"),
        ("C3_structure",   "Schema (format only)"),
        ("C3_innie_empty", "Severance Schema (full)"),
    ]
    subjects = [("Claude Sonnet 4", CLAUDE_SUBJECT),
                ("Qwen3-235B",      QWEN_SUBJECT)]
    rows = []
    multirow_groups = []
    for disp, sid in subjects:
        data = _try_load(eval_path("exp_ablation", sid, JUDGE_GPT))
        if data is None:
            continue
        group_rows = []
        for cond_id, cond_label in abl_conds:
            cells = ["", cond_label]
            for _, key, kind in metrics:
                v = cell_value(data, cond_id, key, kind)
                cells.append(fmt_cell(v, kind))
            cells.append(str(n_for_condition(data, cond_id)))
            group_rows.append(cells)
        if group_rows:
            rows.extend(group_rows)
            multirow_groups.append((len(group_rows), disp))
    if not rows:
        return None
    cols = ["Subject", "Condition"] + [m[0] for m in metrics] + ["n"]
    return Table(
        label="app-ablation",
        caption=("Mechanism decomposition: prose semantics vs schema "
                 "structure. Two subjects (Claude Sonnet 4, Qwen3-235B), "
                 "GPT-5.2 judge. The schema's effect decomposes into a "
                 "content-only prose variant and a format-only slot/[unknown] "
                 "variant; both partial variants recover most of the "
                 "schema's gains."),
        columns=cols,
        rows=rows,
        multirow_groups=multirow_groups,
    )


def build_exp_outie_sonnet() -> Table | None:
    """Sonnet-judge replication of cross-model exp_outie."""
    rows = []
    multirow_groups = []
    for cond_id, cond_label in CONDITIONS:
        group_rows = []
        for disp, sid in SUBJECTS:
            data = _try_load(eval_path("exp_outie", sid, JUDGE_SONNET))
            if data is None:
                continue
            cells = ["", disp]
            for _, key, kind in METRICS_MAIN:
                v = cell_value(data, cond_id, key, kind)
                cells.append(fmt_cell(v, kind))
            cells.append(str(n_for_condition(data, cond_id)))
            group_rows.append(cells)
        if group_rows:
            rows.extend(group_rows)
            multirow_groups.append((len(group_rows), cond_label))
    if not rows:
        return None
    cols = ["Condition", "Model"] + [m[0] for m in METRICS_MAIN] + ["n"]
    return Table(
        label="app-exp_outie-sonnet",
        caption=("Sonnet-judge replication of cross-model exp_outie. Same "
                 "cells as exp_outie-main, scored by Claude Sonnet 4 instead "
                 "of GPT-5.2. Every qualitative pattern survives the judge swap."),
        columns=cols,
        rows=rows,
        multirow_groups=multirow_groups,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

BUILDERS: list[Callable[[], Table | None]] = [
    build_exp_outie_unified,
    build_exp_cal,
    build_exp_multi_main,
    build_ablation,
    build_exp_outie_sonnet,
]


def main():
    chunks = []
    for builder in BUILDERS:
        t = builder()
        if t is None:
            print(f"  [skip] {builder.__name__}: missing input")
            continue
        chunks.append(render_ascii(t))
        print(f"  ok  {t.label}")
    OUT_TXT.write_text("\n".join(chunks))
    print(f"  wrote {OUT_TXT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
