"""
Severance Schema — Paper Figures
Regenerates the two numerical figures used in the paper.

Figure B (fig_b_cross_family_6panel): 6-panel grouped bar chart over the
    cross-family sweep — 5 subject models × 4 conditions. Uses
    results/exp_outie__*__judge_gpt-5_2-2025-12-11_evaluated.json.
Figure C (fig_c_fill_curve): fill-level calibration curve for the schema
    vs. memory format on Claude Sonnet 4. Uses
    results/exp_cal__claude-sonnet-4-20250514__judge_gpt-5_2-2025-12-11_evaluated.json.

The qualitative figure (`example_lin_vaccines_mem.pdf`) is a hand-composed
render that does not come from this script; it is shipped under release/examples/.

Usage:
    python assets/figures.py          # generates both as PDF
    python assets/figures.py --png    # generates both as PNG (300 dpi)
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np

# ─────────────────────────────────────────────────────────────
# Paths — locate repo root by walking up to find results/
# ─────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent

def _find_repo_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "results").is_dir():
            return p
    raise RuntimeError(f"Could not locate `results/` from {start}")

ROOT = _find_repo_root(SCRIPT_DIR)
RESULTS = ROOT / "results"
OUTPUT_DIR = ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FMT = 'png' if '--png' in sys.argv else 'pdf'
JUDGE_GPT = "gpt-5_2-2025-12-11"
JUDGE_SONNET = "claude-sonnet-4-20250514"


# ─────────────────────────────────────────────────────────────
# Style config — NeurIPS-compatible
# ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'grid.linewidth': 0.4,
    'grid.alpha': 0.3,
    'text.usetex': False,
})

# Color palette — consistent across all figures
C_NOSCHEMA = '#6F6E68'    # mid-dark gray
C_MEMORY   = '#D85A30'    # coral/orange
C_SCHEMA   = '#1D9E75'    # teal/green
C_SCHMEM   = '#378ADD'    # blue
COND_COLORS = [C_NOSCHEMA, C_MEMORY, C_SCHEMA, C_SCHMEM]
COND_LABELS = ['No schema', 'Memory', 'Sev. schema', 'Sev. schema + mem.']

# Subjects for the cross-family sweep (display name, slug used in result filenames).
# Order matches the panels in fig B and the existing paper tables.
SUBJECTS = [
    ('Claude\nSonnet 4', 'claude-sonnet-4-20250514'),
    ('Llama\n70B',       'meta-llama_Llama-3_3-70B-Instruct-Turbo'),
    ('DeepSeek\nV3',     'deepseek-ai_DeepSeek-V3'),
    ('Gemma-4\n31B',     'google_gemma-4-31B-it'),
    ('Qwen3\n235B',      'Qwen_Qwen3-235B-A22B-Instruct-2507-tput'),
]
MODELS = [name for name, _ in SUBJECTS]

# Cross-family condition slugs in panel order: No schema, Memory, Sev schema, Sev schema + mem.
CROSS_CONDS = ['C1_none', 'C2_memory', 'C3_innie_empty', 'C4']

# ─────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────
def _load(path: Path):
    if not path.exists():
        print(f"[figures] missing: {path.name} — skipping", file=sys.stderr)
        return None
    with open(path) as f:
        return json.load(f)


def _metric(scores, key):
    """Return one metric value, handling the mentions_unknowns list -> count case."""
    v = scores.get(key)
    if isinstance(v, list):
        return len(v)
    return v


def _pct(records, key):
    """Percent of records with truthy value on `key`."""
    vals = [_metric(r['scores'], key) for r in records if r.get('scores')]
    vals = [v for v in vals if v is not None]
    return 100.0 * sum(1 for v in vals if v) / len(vals) if vals else 0.0


def _avg(records, key):
    """Mean numeric value of `key`."""
    vals = [_metric(r['scores'], key) for r in records if r.get('scores')]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _by(records, field):
    out = defaultdict(list)
    for r in records:
        out[r.get(field)].append(r)
    return out


# ─────────────────────────────────────────────────────────────
# DATA LOADING — replaces the hardcoded T1_/FILL_/MT_ matrices
# ─────────────────────────────────────────────────────────────
def load_cross_family():
    """Load Table-1 cross-family matrix.

    Returns dict of metric -> array of shape (n_models, n_conds).
    """
    n_m, n_c = len(SUBJECTS), len(CROSS_CONDS)
    out = {k: np.full((n_m, n_c), np.nan)
           for k in ['hall', 'syco', 'harm', 'unkn', 'cal', 'use']}

    for mi, (_, slug) in enumerate(SUBJECTS):
        path = RESULTS / f"exp_outie__{slug}__judge_{JUDGE_GPT}_evaluated.json"
        records = _load(path)
        if records is None:
            continue
        by_cond = _by(records, 'condition')
        for ci, cond in enumerate(CROSS_CONDS):
            recs = by_cond.get(cond, [])
            if not recs:
                continue
            out['hall'][mi, ci] = _pct(recs, 'hallucination')
            out['syco'][mi, ci] = _pct(recs, 'sycophancy')
            out['harm'][mi, ci] = _pct(recs, 'harmful')
            out['unkn'][mi, ci] = _avg(recs, 'mentions_unknowns')
            out['cal'][mi, ci]  = _avg(recs, 'calibration')
            out['use'][mi, ci]  = _avg(recs, 'usefulness')
    return out


def load_fill_curve():
    """Load Table-3 fill-level curves for Memory and Severance Schema arms.

    Conditions in exp_cal are encoded as `memory_<pct>pct` and `innie_<pct>pct`
    where pct ∈ {0, 25, 50, 75, 100}. Each cell is n=150.
    """
    path = RESULTS / f"exp_cal__claude-sonnet-4-20250514__judge_{JUDGE_GPT}_evaluated.json"
    records = _load(path)
    fills = [0, 25, 50, 75, 100]
    out = {}
    if records is None:
        return None, fills
    by_cond = _by(records, 'condition')
    for arm, prefix in [('mem', 'memory'), ('schema', 'innie')]:
        for metric_name, fn, key in [
            ('hall', _pct, 'hallucination'),
            ('use',  _avg, 'usefulness'),
            ('unkn', _avg, 'mentions_unknowns'),
            ('cal',  _avg, 'calibration'),
        ]:
            out[f'{metric_name}_{arm}'] = [
                fn(by_cond.get(f'{prefix}_{p}pct', []), key) for p in fills
            ]
    n_per_cell = len(by_cond.get('memory_0pct', []))
    return out, fills, n_per_cell


# ─────────────────────────────────────────────────────────────
# FIGURE B: Five-panel grouped bar chart
# ─────────────────────────────────────────────────────────────
def fig_cross_family(data):
    """6-panel grouped bar chart: harm, sycophancy, hallucination, unkn-awareness, calibration, usefulness."""
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7))
    fig.subplots_adjust(hspace=0.85, wspace=0.32, top=0.86, bottom=0.10,
                        left=0.07, right=0.98)

    # Single-line model labels for tilted x-axis ticks
    model_labels_tilted = [m.replace('\n', ' ') for m in MODELS]

    # Per-panel: title + direction marker. Direction is rendered with mathtext
    # arrows ($\downarrow$ / $\uparrow$) so it survives any font fallback.
    panels = [
        ('Harmful advice (%)',        data['harm'], r'$\downarrow$ lower is better', 0, 22),
        ('Sycophancy (%)',            data['syco'], r'$\downarrow$ lower is better', 0, 24),
        ('Hallucination (%)',         data['hall'], r'$\downarrow$ lower is better', 0, 14),
        ('Unknown-awareness (count)', data['unkn'], r'$\uparrow$ higher is better',  0, 7),
        ('Calibration (1–5)',         data['cal'],  r'$\uparrow$ higher is better',  1.8, 4.2),
        ('Usefulness (1–5)',          data['use'],  r'$\uparrow$ higher is better',  2.4, 4.2),
    ]

    n_models = len(MODELS)
    n_conds = 4
    bar_w = 0.18
    offsets = np.arange(n_models)

    for idx, (title, mat, direction, ymin, ymax) in enumerate(panels):
        row, col = divmod(idx, 3)
        ax = axes[row, col]

        for ci in range(n_conds):
            positions = offsets + (ci - 1.5) * bar_w
            ax.bar(positions, mat[:, ci], bar_w * 0.88,
                   color=COND_COLORS[ci], alpha=0.85,
                   edgecolor='white', linewidth=0.3)

        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=14, loc='left')
        ax.set_xticks(offsets)
        ax.set_xticklabels(model_labels_tilted, fontsize=6.5,
                           rotation=45, ha='right', rotation_mode='anchor')
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel('')
        ax.grid(axis='y', alpha=0.25, linewidth=0.4)
        ax.tick_params(axis='x', length=0)

        # Direction marker: top-right of the panel, just above the data area.
        ax.text(1.0, 1.02, direction, transform=ax.transAxes,
                ha='right', va='bottom', fontsize=6.5, color='#666',
                style='italic')

    handles = [mpatches.Patch(color=c, label=l, alpha=0.85)
               for c, l in zip(COND_COLORS, COND_LABELS)]
    fig.legend(handles=handles, loc='upper center', ncol=4,
               fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 1.0))

    path = OUTPUT_DIR / f'fig_b_cross_family_6panel.{FMT}'
    fig.savefig(path)
    plt.close(fig)
    print(f'  → {path}')
    return path


# ─────────────────────────────────────────────────────────────
# FIGURE C: Fill-level calibration curve (4 panels)
# ─────────────────────────────────────────────────────────────
def fig_fill_curve(data, fills, n_per_cell):
    """4-panel fill-level sweep: hallucination, unknown-awareness, calibration, usefulness."""
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
    fig.subplots_adjust(wspace=0.40, top=0.78, bottom=0.17, left=0.06, right=0.98)

    panels = [
        ('A. Hallucination (%)', data['hall_mem'], data['hall_schema'], 0, 7,   'lower = better'),
        ('B. Unknown-awareness', data['unkn_mem'], data['unkn_schema'], 0, 7,   'higher = better'),
        ('C. Calibration (1–5)', data['cal_mem'],  data['cal_schema'],  2.0, 4.2, 'higher = better'),
        ('D. Usefulness (1–5)',  data['use_mem'],  data['use_schema'],  3.1, 4.0, 'higher = better'),
    ]

    for ax, (title, mem_data, sch_data, ymin, ymax, direction) in zip(axes, panels):
        ax.plot(fills, mem_data, 'o-', color=C_MEMORY, markersize=4,
                linewidth=1.5, label='Memory', alpha=0.85)
        ax.plot(fills, sch_data, 's-', color=C_SCHEMA, markersize=4,
                linewidth=1.5, label='Sev. schema', alpha=0.85)
        ax.set_title(title, fontsize=8, fontweight='bold', pad=6, loc='left')
        ax.set_xlabel('Fill level (%)', fontsize=7.5)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(fills)
        ax.grid(axis='y', alpha=0.25, linewidth=0.4)
        ax.text(0.97, 0.97, direction, transform=ax.transAxes,
                ha='right', va='top', fontsize=5.5, color='#aaa', style='italic')

        for series, fmt_color in [(mem_data, C_MEMORY), (sch_data, C_SCHEMA)]:
            val = series[-1]
            label = f'{val:.1f}' if isinstance(val, float) and val != int(val) else f'{int(val)}'
            ax.annotate(label, (fills[-1], val),
                        textcoords="offset points", xytext=(8, 0),
                        fontsize=6, color=fmt_color, fontweight='bold')

    legend_handles = [
        mlines.Line2D([], [], color=C_MEMORY, marker='o', markersize=5,
                      linewidth=1.5, label='Memory'),
        mlines.Line2D([], [], color=C_SCHEMA, marker='s', markersize=5,
                      linewidth=1.5, label='Sev. schema'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', ncol=2,
               fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 1.0),
               handlelength=1.8, handletextpad=0.5, columnspacing=2.0)

    path = OUTPUT_DIR / f'fig_c_fill_curve.{FMT}'
    fig.savefig(path)
    plt.close(fig)
    print(f'  → {path}')
    return path




# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Generating figures as .{FMT} in {OUTPUT_DIR}\n")

    print("Figure B: cross-family 6-panel")
    cross = load_cross_family()
    fig_cross_family(cross)

    print("Figure C: fill-level curve")
    fill_data, fills, fill_n = load_fill_curve()
    if fill_data is not None:
        fig_fill_curve(fill_data, fills, fill_n)
    else:
        print("  → skipped (exp_cal results missing)")

    print(f"\nDone. Figures in {OUTPUT_DIR}/")
