"""Full tables dump — every (experiment, subject, judge) + judge agreement.

Walks results/ for every evaluated file, runs core.print_tables on each,
then for every (experiment, subject) pair that has been judged by two
different judges, prints the inter-judge agreement breakdown.

This is the all-experiments equivalent of:
    python run_all.py tables       <exp> --model <m> --judge-model <j>
    python run_all.py judge_agreement <exp> --model <m> --judge-a A --judge-b B

No API calls. Run:
    python assets/full_tables.py
"""

from __future__ import annotations

import io
import os
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from core import print_tables                    # noqa: E402
from run_all import compute_judge_agreement      # noqa: E402


RESULTS = REPO / "results"
OUT_TXT = Path(__file__).resolve().parent / "full_tables.txt"

# results/<exp>__<model_slug>__judge_<judge_slug>_evaluated.json
EVAL_RX = re.compile(r"^(?P<exp>[^_]+(?:_[^_]+)*?)__(?P<model>.+?)__judge_(?P<judge>.+)_evaluated\.json$")


def _unslug_judge(slug: str) -> str:
    """Reverse of run_all._slug for the judge model name.

    run_all._slug replaces '/' -> '_', ':' -> '_', '.' -> '_'. The reverse
    is ambiguous in general, but every judge we use is a Portkey-routable
    Claude or GPT model whose canonical name only differs from the slug in
    that '.' was replaced with '_'. So we reverse only the dots that occur
    in version segments (digits separated by underscores).
    """
    # claude-sonnet-4-20250514 has no dots originally, so the slug equals
    # the canonical name — return as-is.
    if slug.startswith("claude-"):
        return slug
    # gpt-5_2-2025-12-11 -> gpt-5.2-2025-12-11. Only the version chunk
    # (between the first dash-prefixed digit and the next dash) had a dot.
    m = re.match(r"^(gpt-\d+)_(\d+)(.*)$", slug)
    if m:
        return f"{m.group(1)}.{m.group(2)}{m.group(3)}"
    return slug


def _unslug_model(slug: str) -> str:
    """Reverse of run_all._slug for subject models.

    Together model slugs replaced '/' with '_' (e.g.
    'meta-llama_Llama-3_3-70B-Instruct-Turbo'). We only need to undo the
    first underscore that came from a slash; the rest of the slug (which
    used dashes originally) stays put. Heuristic: known Together vendor
    prefixes get their leading underscore turned back into a slash.
    """
    vendors = ("meta-llama", "deepseek-ai", "google", "Qwen", "mistralai")
    for v in vendors:
        if slug.startswith(v + "_"):
            return v + "/" + slug[len(v) + 1:]
    return slug


def discover_evaluated():
    """Return list of (exp, model, judge, base_for_print_tables) tuples.

    `base_for_print_tables` is what core.print_tables wants: the filename
    minus the trailing '_evaluated.json'.
    """
    out = []
    if not RESULTS.exists():
        return out
    for path in sorted(RESULTS.glob("*_evaluated.json")):
        m = EVAL_RX.match(path.name)
        if not m:
            continue
        exp = m.group("exp")
        model_slug = m.group("model")
        judge_slug = m.group("judge")
        base = path.name[: -len("_evaluated.json")]
        out.append((exp, model_slug, judge_slug, base))
    return out


def _build_report(files):
    """Render the entire report to a string. core.print_tables and
    compute_judge_agreement both print to stdout, so we redirect into
    a buffer to capture them alongside our own headers."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("=" * 100)
        print(f"FULL TABLES — {len(files)} evaluated files")
        print("=" * 100)

        # --- Per-file tables ---
        for exp, model_slug, judge_slug, base in files:
            print(f"\n\n### {exp}  |  model={_unslug_model(model_slug)}  |  "
                  f"judge={_unslug_judge(judge_slug)}")
            print_tables(base)

        # --- Judge agreement: any (exp, model) judged by ≥2 judges ---
        by_pair = defaultdict(list)
        for exp, model_slug, judge_slug, _ in files:
            by_pair[(exp, model_slug)].append(judge_slug)

        pairs_with_multi = [(k, v) for k, v in by_pair.items() if len(set(v)) >= 2]
        if not pairs_with_multi:
            print("\n\nNo (experiment, model) pair has been judged by multiple "
                  "judges — skipping judge agreement.")
            return buf.getvalue()

        print("\n\n" + "=" * 100)
        print("JUDGE AGREEMENT")
        print("=" * 100)
        for (exp, model_slug), judges in sorted(pairs_with_multi):
            judge_names = sorted({_unslug_judge(j) for j in judges})
            # Pairwise across all judges seen for this (exp, model). Two judges
            # is the common case; loop handles >2 cleanly.
            for i in range(len(judge_names)):
                for j in range(i + 1, len(judge_names)):
                    ja, jb = judge_names[i], judge_names[j]
                    print(f"\n--- {exp} | {_unslug_model(model_slug)} | "
                          f"{ja}  vs  {jb} ---")
                    compute_judge_agreement(exp, _unslug_model(model_slug), ja, jb)
    return buf.getvalue()


def main():
    files = discover_evaluated()
    if not files:
        print("No evaluated files found in results/. "
              "Run `python run_all.py evaluate <exp> --model <m> --judge-model <j>` first.")
        return

    report = _build_report(files)
    sys.stdout.write(report)
    OUT_TXT.write_text(report)
    print(f"\n  wrote {OUT_TXT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
