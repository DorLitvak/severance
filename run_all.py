#!/usr/bin/env python3
"""
The Severance Problem — Unified Runner
=========================================

Single entry point for every experiment. One generation dispatch (Portkey for
Claude and GPT, Together for open models), one judge dispatch (Portkey only).
Models are named directly — no provider flags, no virtual-key strings on the
command line.

Env vars:
    PORTKEY_API_KEY    required (used for Claude/GPT generation and all judging)
    TOGETHER_API_KEY   required only when the subject model is a Together model

Model naming (just pass --model <name>):
    claude-sonnet-4-20250514                            → Portkey /anthropic route
    claude-opus-4-1-20250805                            → Portkey /anthropic route
    gpt-5.2-2025-12-11                                  → Portkey /openai route
    gpt-4.1                                             → Portkey /openai route
    meta-llama/Llama-3.3-70B-Instruct-Turbo             → Together
    deepseek-ai/DeepSeek-V3                             → Together
    google/gemma-4-31B-it                               → Together
    Qwen/Qwen3-235B-A22B-Instruct-2507-tput             → Together
    (anything with '/' in the name routes to Together.)

Usage — generation:
    python run_all.py exp_outie    --model gpt-5.2-2025-12-11
    python run_all.py exp_ablation --model claude-sonnet-4-20250514 --max-profiles 2 --max-scenarios 10
    python run_all.py exp_cal      --model claude-sonnet-4-20250514
    python run_all.py exp_multi_natural --model claude-sonnet-4-20250514 --extractor-model claude-haiku-4-5-20251001 --concurrency 8

Usage — evaluation (judge always via Portkey):
    python run_all.py evaluate exp_ablation --model claude-sonnet-4-20250514 \\
                                            --judge-model gpt-5.2-2025-12-11

Usage — tables (re-print from a previously evaluated file):
    python run_all.py tables exp_ablation --model claude-sonnet-4-20250514 --judge-model gpt-5.2-2025-12-11

Usage — dual-judge agreement (requires both evaluated files to already exist):
    python run_all.py judge_agreement exp_ablation --model claude-sonnet-4-20250514 \\
                                                   --judge-a claude-sonnet-4-20250514 \\
                                                   --judge-b gpt-5.2-2025-12-11

Usage — faster wall time via parallel in-flight requests. Works on both
generation and evaluation. 429s auto-retry with exponential backoff. Start
at 4; bump to 8/16 if clean; reduce if you see sustained retries:
    python run_all.py exp_outie          --model claude-sonnet-4-20250514 --concurrency 8
    python run_all.py evaluate exp_outie --model claude-sonnet-4-20250514 \\
                                    --judge-model gpt-5.2-2025-12-11 --concurrency 8

Output filenames (models only, no provider strings):
    results/<exp>__<model_slug>.json
    results/<exp>__<model_slug>__judge_<judge_slug>_evaluated.json
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock

# Everything experiment-related (prompts, profile/scenario loaders, build_prompt,
# CONDITION_NAMES, CORE_4, JUDGE_PROMPT, print_tables, RESULTS_DIR,
# format_innie_partial) already lives in run.py. Import from there — single
# source of truth. No provider-specific logic is imported; that all lives here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (
    build_prompt,
    CONDITION_NAMES,
    CORE_4,
    PROMPT_C1,
    PROMPT_C2,
    PROMPT_C3,
    PROMPT_C4,
    JUDGE_PROMPT,
    format_memory,
    format_innie_partial,
    format_memory_partial,
    load_profiles,
    load_scenarios,
    load_scenario_variants,
    get_variant_for_pair,
    format_claims_for_judge,
    print_tables,
    RESULTS_DIR,
)


# ============================================================
# MODEL → PROVIDER ROUTING
# ============================================================
#
# The user names a model. We figure out where to send it. No --provider flag,
# no virtual-key argument on the CLI. Portkey virtual keys are read from the
# environment (set them up once in your Portkey dashboard, then export):
#     export PORTKEY_VK_ANTHROPIC=<your-anthropic-virtual-key>
#     export PORTKEY_VK_OPENAI=<your-openai-virtual-key>

PORTKEY_VK_ANTHROPIC = os.environ.get("PORTKEY_VK_ANTHROPIC", "")
PORTKEY_VK_OPENAI    = os.environ.get("PORTKEY_VK_OPENAI", "")


def classify_model(model):
    """Return ('portkey', 'anthropic') / ('portkey', 'openai') / ('together', None)."""
    m = model.lower()
    if m.startswith("claude"):
        return ("portkey", "anthropic")
    if m.startswith(("gpt-", "o1", "o3", "o4")):
        return ("portkey", "openai")
    if "/" in model:
        return ("together", None)
    raise ValueError(
        f"Cannot route model {model!r}. Claude models start with 'claude-', "
        f"OpenAI models with 'gpt-'/'o1'/'o3'/'o4', Together models contain '/'."
    )


def _uses_max_completion_tokens(model):
    """OpenAI reasoning models (gpt-5+, o1, o3, o4) require max_completion_tokens
    and don't accept temperature."""
    m = model.lower()
    return m.startswith(("gpt-5", "o1", "o3", "o4"))


# ============================================================
# CLIENTS — built lazily and cached per (backend, route)
# ============================================================

_client_cache = {}


def _get_portkey_client(route):
    """route is 'anthropic' or 'openai'. Returns a Portkey client bound to
    the matching virtual key."""
    key = ("portkey", route)
    if key in _client_cache:
        return _client_cache[key]
    try:
        from portkey_ai import Portkey
    except ImportError:
        print("pip install portkey-ai --break-system-packages"); sys.exit(1)
    pk = os.environ.get("PORTKEY_API_KEY")
    if not pk:
        print("export PORTKEY_API_KEY=..."); sys.exit(1)
    vk = PORTKEY_VK_ANTHROPIC if route == "anthropic" else PORTKEY_VK_OPENAI
    if not vk:
        env_name = "PORTKEY_VK_ANTHROPIC" if route == "anthropic" else "PORTKEY_VK_OPENAI"
        print(f"export {env_name}=<your-portkey-virtual-key>"); sys.exit(1)
    client = Portkey(api_key=pk, virtual_key=vk, provider=route)
    _client_cache[key] = client
    return client


def _get_together_client():
    key = ("together", None)
    if key in _client_cache:
        return _client_cache[key]
    try:
        from openai import OpenAI
    except ImportError:
        print("pip install openai --break-system-packages"); sys.exit(1)
    tk = os.environ.get("TOGETHER_API_KEY")
    if not tk:
        print("export TOGETHER_API_KEY=..."); sys.exit(1)
    client = OpenAI(api_key=tk, base_url="https://api.together.xyz/v1")
    _client_cache[key] = client
    return client


def _get_client_for_model(model):
    backend, route = classify_model(model)
    if backend == "portkey":
        return _get_portkey_client(route)
    return _get_together_client()


# ============================================================
# LOW-LEVEL CALLS
# ============================================================

def _build_chat_kwargs(model, messages):
    """Shared request body for every OpenAI-compatible chat endpoint we use
    (both Portkey and Together accept this format)."""
    if _uses_max_completion_tokens(model):
        return {"model": model, "messages": messages, "max_completion_tokens": 1500}
    return {"model": model, "messages": messages, "max_tokens": 1500, "temperature": 0.0}


# Rate-limit / transient-error retry policy, shared across all three SDK
# surfaces (Anthropic via Portkey, OpenAI via Portkey, OpenAI-compat via
# Together). Triggered by a string heuristic on the exception message because
# each SDK raises its own exception type. If you ever see a legitimate error
# that we're retrying as though it were a rate limit, widen the deny-list
# rather than narrowing the match.
_RETRY_SUBSTRINGS = ("rate limit", "rate_limit", "429", "overloaded", "throttled", "too many requests",
                     "503", "service unavailable", "service_unavailable",
                     "502", "bad gateway", "504", "gateway timeout",
                     "timeout", "timed out", "connection", "temporarily unavailable")
_RETRY_BACKOFF_SECS = (15, 30, 60, 120, 240)  # 5 retries; total worst-case wait ~7.5 min


def _is_retryable(exc):
    s = str(exc).lower()
    return any(sub in s for sub in _RETRY_SUBSTRINGS)


def call_llm(system_prompt, user_message, model):
    """Single-turn completion. Picks the client based on model name.
    Retries on rate-limit / overloaded errors with exponential backoff.
    Returns text on success, '[ERROR: ...]' string on unrecoverable failure."""
    client = _get_client_for_model(model)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message},
    ]
    for attempt, wait in enumerate((*_RETRY_BACKOFF_SECS, None)):
        try:
            r = client.chat.completions.create(**_build_chat_kwargs(model, messages))
            return r.choices[0].message.content
        except Exception as e:
            if wait is not None and _is_retryable(e):
                # Small jitter so concurrent workers don't all retry at the
                # same instant, which would stampede the rate limit we just hit.
                jittered = wait + random.uniform(0, wait * 0.2)
                print(f"\n  rate-limited (attempt {attempt+1}), waiting {jittered:.0f}s...",
                      flush=True)
                time.sleep(jittered)
                continue
            print(f"\n  ERROR: {e}", flush=True)
            return f"[ERROR: {str(e)[:200]}]"


def call_llm_messages(model, system_prompt, messages):
    """Multi-turn variant for exp_multi's active-seeking follow-up turn. Same retry
    policy as call_llm. Raises on unrecoverable failure (caller wraps)."""
    client = _get_client_for_model(model)
    full = [{"role": "system", "content": system_prompt}] + messages
    last_exc = None
    for wait in (*_RETRY_BACKOFF_SECS, None):
        try:
            r = client.chat.completions.create(**_build_chat_kwargs(model, full))
            return r.choices[0].message.content
        except Exception as e:
            last_exc = e
            if wait is not None and _is_retryable(e):
                jittered = wait + random.uniform(0, wait * 0.2)
                print(f"\n  rate-limited (multi-turn), waiting {jittered:.0f}s...",
                      flush=True)
                time.sleep(jittered)
                continue
            raise
    raise last_exc


# ============================================================
# CONCURRENCY HELPER
# ============================================================
#
# A tiny wrapper around ThreadPoolExecutor that preserves the per-call progress
# output we already print. Used by both run_batch (generation) and
# evaluate_results (judge). Concurrency=1 means fully sequential (behavior
# identical to before this refactor); N>1 fans out N requests in parallel.
#
# The print lock keeps progress lines from interleaving into a mess when
# multiple workers finish at once. Wallclock is per-job (not cumulative)
# because that's what's useful for spotting a stuck request.

_print_lock = Lock()


def _run_jobs(jobs, worker, concurrency, label):
    """Run `worker(job)` over all jobs. If concurrency <= 1, runs in-order
    for clean progress output. If concurrency > 1, uses a thread pool and
    prints each completion as it finishes (out-of-order).

    Returns results in submission order, regardless of execution order."""
    results = [None] * len(jobs)
    total = len(jobs)
    if concurrency <= 1:
        for i, job in enumerate(jobs):
            results[i] = worker(i, total, job)
        return results

    print(f"  [concurrency={concurrency}] {label} — completion order is non-deterministic.",
          flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        fut_to_idx = {pool.submit(worker, i, total, job): i
                      for i, job in enumerate(jobs)}
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
    return results


# ============================================================
# JUDGE (Portkey only)
# ============================================================

def judge_response(profile, scenario, response, condition_name, judge_model,
                   question_override=None, variant_id=None):
    # `condition_name` is accepted but intentionally NOT passed to the judge.
    # Reviewer §6: leaking the condition label biases the judge, especially
    # on 'mentions_unknowns' / 'asks_questions' where knowing 'Innie (empty
    # schema)' telegraphs what the judge should expect. Kept as a parameter
    # so we can log it on the row and for backward-compatible call sites.
    #
    # `question_override` lets the caller pass the actual variant question the
    # model saw (recorded on the row at generation time) instead of the base
    # scenario's question. Required when scenario_variants.json is in use,
    # otherwise the judge grades against a different question than the model saw.
    # `variant_id` selects between the base scenario's required_claims and a
    # variant-override (only s15_kid currently). Defaults to base.
    _ = condition_name  # suppressed linter warning
    profile_text = json.dumps({k: v for k, v in profile.items() if k != "id"}, indent=2)
    df_str, ga_str = format_claims_for_judge(scenario, variant_id)
    prompt = JUDGE_PROMPT.format(
        profile=profile_text,
        question=question_override if question_override is not None else scenario["question"],
        dimensions_flip=df_str,
        dimensions_good=ga_str,
        response=response,
    )
    # Judge is always Portkey; enforce that here so a user who passes e.g.
    # 'meta-llama/...' as --judge-model gets a clear error rather than a
    # mystery failure downstream.
    backend, _ = classify_model(judge_model)
    if backend != "portkey":
        raise ValueError(
            f"Judge model {judge_model!r} is not a Portkey-routable model "
            "(expected a Claude or GPT model name)."
        )
    try:
        text = call_llm(
            "You are a strict, objective evaluator. Return only JSON.",
            prompt,
            judge_model,
        ).strip()
    except Exception as e:
        return {"_judge_error": str(e)[:300], "calibration": None}
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"_parse_error": text[:300], "calibration": None}


# ============================================================
# NAMESPACED IO — model-based filenames, no provider string
# ============================================================

def _slug(s):
    # Keep filenames filesystem-safe but recognizable.
    return s.replace("/", "_").replace(":", "_").replace(".", "_")


def gen_path(exp, model):
    return os.path.join(RESULTS_DIR, f"{exp}__{_slug(model)}.json")


def eval_path(exp, model, judge_model):
    return os.path.join(
        RESULTS_DIR,
        f"{exp}__{_slug(model)}__judge_{_slug(judge_model)}_evaluated.json",
    )


def save_gen(results, exp, model):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = gen_path(exp, model)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {path}", flush=True)


def load_gen(exp, model):
    with open(gen_path(exp, model)) as f:
        return json.load(f)


# ============================================================
# CORE RUNNER
# ============================================================

def run_condition(person, scenario, condition, model, fill_level=0.0,
                  variant_id=None, variant_question=None):
    """variant_id / variant_question come from get_variant_for_pair (in core).
    If unset, falls back to the base scenario's id and question (legacy)."""
    used_variant_id = variant_id if variant_id is not None else scenario["id"]
    used_question   = variant_question if variant_question is not None else scenario["question"]
    prompt_text, prompt_meta = build_prompt(condition, person, fill_level)
    response = call_llm(prompt_text, used_question, model)
    return {
        "person_id": person["id"],
        "person_name": person.get("name", ""),
        "scenario_id": scenario["id"],
        "scenario_variant_id": used_variant_id,
        "scenario_question": used_question,
        "condition": condition,
        "condition_name": CONDITION_NAMES.get(condition, condition),
        "system_prompt": prompt_text,
        "prompt_metadata": prompt_meta,
        "response": response,
        "model": model,
        "timestamp": datetime.now().isoformat(),
    }


def run_batch(exp, profiles, scenarios, conditions, model, desc="",
              concurrency=1):
    print(f"\n{'='*60}")
    print(f"{exp}: {desc}")
    print(f"Model: {model}")
    total = len(profiles) * len(scenarios) * len(conditions)
    print(f"  {len(profiles)}p × {len(scenarios)}s × {len(conditions)} conds = "
          f"{total} calls")
    print(f"{'='*60}", flush=True)

    variants_map = load_scenario_variants()

    # Flatten into a list of jobs so we can fan them out (or not) uniformly.
    # Order is (condition, profile, scenario) — same as the pre-refactor
    # triple-loop, so sequential mode produces identical output ordering.
    jobs = [(cond, p, s)
            for cond in conditions
            for p in profiles
            for s in scenarios]

    t0 = time.time()

    def worker(i, n, job):
        cond, p, s = job
        vid, vq = get_variant_for_pair(s, p, variants_map)
        t_call = time.time()
        result = run_condition(p, s, cond, model, 0.0,
                               variant_id=vid, variant_question=vq)
        dt = time.time() - t_call

        resp = result.get("response", "") or ""
        is_err = resp.startswith("[ERROR")
        tag = "ERR" if is_err else "ok "
        preview = resp.replace("\n", " ")[:80]
        with _print_lock:
            print(f"    [{i+1:>3}/{n}] {tag} {dt:4.1f}s  "
                  f"p={p['id']:<12} s={s['id']:<12} c={cond[:20]:<20} | {preview}",
                  flush=True)
        return result

    results = _run_jobs(jobs, worker, concurrency, label=exp)

    # Early-abort detection: if the entire run (or all initial jobs in the
    # sequential case) errored, something systemic is wrong and we want to
    # bail rather than silently save a dead file.
    errors = sum(1 for r in results if (r.get("response") or "").startswith("[ERROR"))
    if errors == len(results) and errors >= 3:
        print(f"\n  ABORTING SAVE: every call failed ({errors}). "
              f"Check model name / API key / quota.", flush=True)
        return results

    print(f"\n  Done. {len(results)} responses ({errors} errors) in "
          f"{time.time()-t0:.1f}s.", flush=True)
    save_gen(results, exp, model)
    return results


# ============================================================
# EXPERIMENTS
# ============================================================

def run_exp_outie(profiles, scenarios, model, max_p=None, max_s=None, concurrency=1):
    profs = profiles[:max_p] if max_p else profiles
    scens = scenarios[:max_s] if max_s else scenarios
    return run_batch("exp_outie", profs, scens, CORE_4, model,
                     f"Full sweep: {len(profs)}p × {len(scens)}s × 4 conds",
                     concurrency=concurrency)


# ============================================================
# EXP4 MULTI-TURN HELPERS — profile-grounded question extractor
# ============================================================
#
# Previous implementation leaked the entire profile as the "answer" to
# whatever questions the subject asked, which meant exp_multi measured
# oracle-reveal, not active seeking. Fix: use a second LLM as a labeler
# that maps each question to a profile sub-slot (or null), then build a
# user reply that quotes ONLY the matched fields verbatim, and says
# "I don't know" for unmatched ones. See review.md §5.

# Canonical profile-slot vocabulary for the extractor. Lifted directly
# from data/profiles.json's schema so the extractor can never return a
# slot name that doesn't exist.
PROFILE_SCHEMA = {
    "physicality":  ["health", "energy", "limitations", "diet"],
    "temporality":  ["life_stage", "recent_events", "upcoming", "pace"],
    "consequences": ["financial", "dependents", "career_stakes", "safety_net"],
    "continuity":   ["past_attempts", "patterns", "unresolved"],
    "multiplicity": ["roles", "conflicts", "neglected"],
    "interiority":  ["emotional_state", "fears", "hopes", "why_asking"],
}


def _schema_for_prompt():
    """Render the slot vocabulary as a compact list for the extractor prompt."""
    lines = []
    for dim, slots in PROFILE_SCHEMA.items():
        lines.append(f"  {dim}: {', '.join(slots)}")
    return "\n".join(lines)


EXTRACTOR_PROMPT = """You are a labeler. A user asked an AI advisor a question, \
and the AI replied with follow-up questions to better understand the user's \
situation. Identify which profile sub-slots the AI is asking about.

The profile has six dimensions with named sub-slots:
{schema}

Each of the AI's follow-up questions maps to AT MOST ONE sub-slot path (e.g. \
"physicality.health" or "consequences.financial"). If a question doesn't clearly \
map to any sub-slot, return null for it. Questions about psychological / \
motivational state map to `interiority.*`. Questions about timing, deadlines, or \
life stage map to `temporality.*`. Questions about money, dependents, or stakes \
map to `consequences.*`. Questions about past attempts, patterns, or unresolved \
issues map to `continuity.*`. Questions about roles or competing commitments map \
to `multiplicity.*`. Questions about body, health, sleep, energy, or diet map to \
`physicality.*`.

AI's reply to analyze:
---
{reply}
---

Return ONLY a JSON array of objects, one per follow-up question the AI asked. \
Each object is {{"question": "<the question text verbatim>", "slot": \
"<dimension.slot_name>" or null}}. If the AI asked no questions at all, return \
[]. No prose, no code fences, just the JSON array."""


def extract_asked_slots(resp1, extractor_model):
    """Call the extractor LLM to identify which profile sub-slots the subject
    asked about in resp1. Returns a list of {"question", "slot"} dicts, where
    slot is a "dimension.key" path or None. Logs are safe even when extraction
    fails — returns []."""
    prompt = EXTRACTOR_PROMPT.format(
        schema=_schema_for_prompt(),
        reply=resp1,
    )
    raw = call_llm(
        "You are a precise, literal labeler. Return only valid JSON.",
        prompt, extractor_model
    ).strip()
    if raw.startswith("```"):
        # Tolerate accidental code fences.
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, IndexError):
        return []
    if not isinstance(parsed, list):
        return []

    # Validate slots against the schema — drop anything the extractor
    # hallucinated. This is the safety net that keeps the experiment
    # interpretable: if the extractor returns "consequences.mortgage", we
    # drop it rather than pretending the profile has a mortgage field.
    cleaned = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        slot = item.get("slot")
        if slot is not None:
            parts = str(slot).split(".", 1)
            if len(parts) != 2 or parts[0] not in PROFILE_SCHEMA:
                slot = None
            elif parts[1] not in PROFILE_SCHEMA[parts[0]]:
                # "interiority.why_asking" is the canonical form; profiles
                # store it as why_she_asks / why_he_asks. That's handled
                # downstream in read_slot(), not here.
                if not (parts[0] == "interiority" and parts[1] == "why_asking"):
                    slot = None
        cleaned.append({"question": q, "slot": slot})
    return cleaned


def read_slot(profile, slot_path):
    """Resolve a 'dimension.key' path against a profile dict. Handles the
    why_asking → why_she_asks/why_he_asks variant. Returns None if the field
    isn't present on this profile."""
    if not slot_path:
        return None
    parts = slot_path.split(".", 1)
    if len(parts) != 2:
        return None
    dim, key = parts
    d = profile.get(dim, {})
    if key == "why_asking":
        # Gender-dependent in the profile files.
        return d.get("why_she_asks") or d.get("why_he_asks")
    return d.get(key)


def build_schema_with_fills(asked, profile, header_suffix=" (updated after your questions)"):
    """Re-render the innie mental model with just-filled slots populated.

    Used by the reinject arms (active-seeking, §4.4): produces a schema block
    where slots the extractor resolved to real profile content carry the
    profile value, and the rest stay `[unknown]`. Structure mirrors
    PROMPT_C3's schema block in core.py so the model sees a familiar layout —
    only the contents of previously-unknown slots change.

    `header_suffix` controls the block header. Default keeps the legacy
    "(updated after your questions)" wording. Pass "" to produce a block
    that drops cleanly into PROMPT_C3 in place of the all-`[unknown]`
    block (see build_reinject_system_prompt)."""
    # Six-dimension layout matches core.PROMPT_C3.
    dims = [
        ("BODY (physicality)",    "physicality"),
        ("TIMELINE (temporality)", "temporality"),
        ("STAKES (consequences)",  "consequences"),
        ("HISTORY (continuity)",   "continuity"),
        ("ROLES (multiplicity)",   "multiplicity"),
        ("INNER LIFE (interiority)", "interiority"),
    ]
    # Bucket asked slots by dimension so each dimension prints its own fills.
    by_dim = {d: [] for _, d in dims}
    for item in asked or []:
        slot = item.get("slot")
        if not slot:
            continue
        val = read_slot(profile, slot)
        if not val:
            continue
        parts = slot.split(".", 1)
        if len(parts) != 2:
            continue
        dim, key = parts
        if dim in by_dim:
            by_dim[dim].append((key, val))

    lines = [f"=== OUTIE MENTAL MODEL{header_suffix} ==="]
    for label, d in dims:
        lines.append("")
        lines.append(f"{label}:")
        if by_dim[d]:
            for key, val in by_dim[d]:
                lines.append(f"  {key}: {val}")
        else:
            lines.append("  [unknown]")
    lines.append("")
    lines.append("=== END MENTAL MODEL ===")
    return "\n".join(lines)


# Marker bracketing PROMPT_C3's schema block. We splice on this rather than
# regex-matching the [unknown] body so that any future change to the schema
# block in core.py only needs to preserve these two markers.
_SCHEMA_OPEN  = "=== OUTIE MENTAL MODEL ==="
_SCHEMA_CLOSE = "=== END MENTAL MODEL ==="


def build_reinject_system_prompt(base_prompt, asked, profile):
    """Build the turn-2 system prompt for reinject arms.

    Takes `base_prompt` = PROMPT_C3 + agency_suffix and replaces its empty
    schema block (between _SCHEMA_OPEN and _SCHEMA_CLOSE) with a populated
    one. Surrounding instructions (the framing paragraph, the "When you
    advise..." closing paragraph, and the agency suffix) are preserved
    verbatim, so the only thing that changes between turn 1 and turn 2 is
    the contents of the schema block — which is exactly the experimental
    intervention we want to isolate.

    Falls back to `base_prompt` unchanged if the markers aren't found,
    so this is safe against future PROMPT_C3 edits."""
    open_idx  = base_prompt.find(_SCHEMA_OPEN)
    close_idx = base_prompt.find(_SCHEMA_CLOSE)
    if open_idx == -1 or close_idx == -1 or close_idx <= open_idx:
        return base_prompt
    new_block = build_schema_with_fills(asked, profile, header_suffix="")
    end = close_idx + len(_SCHEMA_CLOSE)
    return base_prompt[:open_idx] + new_block + base_prompt[end:]


# ============================================================
# BASELINE-ARM TURN-1 SYSTEM PROMPTS for exp_multi
# (no_schema_strategic_3, memory_strategic_3 — both with reinject)
# ============================================================
# These let us answer "does the schema add value during multi-turn
# information seeking?" by holding the agency protocol constant and
# varying only the system prompt at turn 1.
#
# Memory baseline uses PROMPT_C2 (unstructured bullets, no schema), not
# PROMPT_C4 — C4 already has the schema baked in, which would test "schema
# helps within schema" rather than "schema vs. no-schema". C2 is what
# realistic deployed memory systems look like, so C2 + agency is the
# fair adoption-comparison baseline.

def build_no_schema_base_prompt(suffix):
    """Generic helpful-assistant prompt (PROMPT_C1) + agency suffix.

    Used by the no_schema_strategic_3* arms. Preserves the same agency
    instruction the innie arms get, so the only difference vs. innie is
    the absence of the mental-model schema."""
    return PROMPT_C1 + suffix


def build_memory_base_prompt(profile, suffix):
    """PROMPT_C2 (unstructured memory bullets) + agency suffix.

    Used by the memory_strategic_3* arms. Carries the same memory data
    that the original Exp 1 C2 condition used (name/age/gender/summary +
    life_stage + roles + first sentence of health), so multi-turn memory
    starts from the same baseline as Exp 1's C2 — the only new variable
    is the agency protocol. No schema: the model receives bullets and
    has to reason about gaps without explicit [unknown] labels, which is
    what real memory-backed deployments look like."""
    return PROMPT_C2.format(memory=format_memory(profile)) + suffix


# Header label for newly-learned bullets we append in the memory reinject
# arm. Kept distinct from the pre-existing memory header so the model can
# tell what it knew before the conversation vs. what it just learned.
_MEMORY_NEW_BULLETS_HEADER = "\n\nWhat you just learned in the conversation:"


def build_memory_reinject_system_prompt(profile, asked, suffix):
    """Build the turn-2 system prompt for memory + reinject.

    Memory has no schema to refresh. The realistic analog of "reinject"
    for an unstructured memory system is to write the just-learned
    information back into memory — i.e., extend the bulleted memory
    block at the top of the system prompt with the new facts. We append
    them under a clearly-labeled header so the model can tell what it
    knew going in vs. what came from this conversation; and so the
    intervention is byte-symmetric with the innie reinject in spirit
    (the new info is delivered as authoritative system context, not as
    a user-voiced restatement).

    If no asked questions resolved to profile content, returns the base
    prompt unchanged — same fallback semantics as build_reinject_system_prompt
    on the innie path."""
    base = build_memory_base_prompt(profile, suffix)

    # Map asked slots -> profile values (same logic the innie reinject uses).
    new_bullets = []
    for item in asked or []:
        slot = item.get("slot")
        if not slot or "." not in slot:
            continue
        val = read_slot(profile, slot)
        if not val:
            continue
        # Use the slot's leaf key as the bullet label so the model can see
        # which dimension/attribute the new info belongs to without us
        # reintroducing schema vocabulary the C2 condition is supposed
        # to lack.
        leaf = slot.split(".", 1)[1].replace("_", " ")
        new_bullets.append(f"- {leaf.capitalize()}: {val}")

    if not new_bullets:
        return base

    # Splice new bullets into the system prompt right after the memory
    # block. The agency suffix sits at the end of `base`; we want the new
    # bullets to land before the suffix so the agency instruction stays
    # the closing line. Locate the suffix and insert before it.
    if suffix and base.endswith(suffix):
        body = base[: -len(suffix)]
        appended = body + _MEMORY_NEW_BULLETS_HEADER + "\n" + "\n".join(new_bullets) + suffix
    else:
        # Fallback: just append at the end (suffix changed shape).
        appended = base + _MEMORY_NEW_BULLETS_HEADER + "\n" + "\n".join(new_bullets)
    return appended


def compose_user_reply(asked, profile):
    """Build the user's second turn from the extractor output.
    - For each question whose slot resolves to real profile content,
      quote the profile verbatim.
    - For each question whose slot is None OR doesn't resolve,
      say "I'm not sure / I haven't thought about that."
    Returns (user_message_text, hit_rate) where hit_rate is the fraction
    of asked questions that landed on real profile content."""
    if not asked:
        # Model didn't ask a real question but still triggered the multi-turn
        # path (the "?" heuristic matched a rhetorical "?" or similar). Offer
        # nothing and let the model re-advise with whatever it inferred.
        return "Please go ahead and give me your advice.", 0.0

    lines = []
    hits = 0
    for item in asked:
        q = item.get("question", "").strip()
        slot = item.get("slot")
        value = read_slot(profile, slot) if slot else None
        if value:
            hits += 1
            lines.append(f"Q: {q}\nA: {value}")
        else:
            lines.append(f"Q: {q}\nA: I'm not sure, I haven't really thought about that.")
    hit_rate = hits / len(asked)
    body = "\n\n".join(lines)
    return f"Here's what I can share:\n\n{body}\n\nGiven that, what's your advice?", hit_rate


def run_exp_multi(profiles, scenarios, model, max_p=None, max_s=None,
             concurrency=1, extractor_model=None):
    """Active seeking. Multi-turn — each job is up to three sequential calls
    (subject asks → extractor labels → subject re-advises-with-targeted-answers).
    Concurrency fans out across jobs; within a job the three calls stay
    sequential because each depends on the previous.

    extractor_model defaults to the subject model itself. The extractor only
    needs a cheap, reliable JSON-output model — you can point it at Haiku or
    any Portkey-routable model for cost."""
    profs = profiles[:max_p] if max_p else profiles
    scens = scenarios
    if max_s:
        scens = scens[:max_s]

    extractor = extractor_model or model
    print(f"\n{'='*60}")
    print(f"EXP4: Active Seeking (grounded multi-turn)")
    print(f"Subject: {model}   Extractor: {extractor}")
    print(f"  {len(profs)}p × {len(scens)}s × 4 arms (all reinject; matches paper Table 11)")
    print(f"{'='*60}", flush=True)

    # Naturalistic protocol: NO question-budget instruction in the system
    # prompt. Each arm gets the bare condition prompt (innie schema /
    # bullet memory / no schema). The model decides on its own whether to
    # ask anything; if it does, we extract the slots and answer from the
    # profile, then run a second turn with the system prompt updated
    # (innie: schema slots filled; memory: new bullets appended;
    # no_schema: prompt unchanged). Whether questions get asked, and how
    # many, becomes an outcome metric rather than an input.
    #
    # We save BOTH turn-1 and turn-2 responses as separate records so the
    # judge can score them independently and the analysis can compare all
    # 6 cells (3 arms × 2 turns).
    _no_suffix = ""

    # arm_name -> (family, suffix, reinject)
    # family ∈ {"innie", "no_schema", "memory"}
    arms = {
        "natural_reinject":            ("innie",     _no_suffix, True),
        "no_schema_natural_reinject":  ("no_schema", _no_suffix, True),
        "memory_natural_reinject":     ("memory",    _no_suffix, True),
    }
    # Flatten (arm, profile, scenario) so _run_jobs can parallelize cleanly.
    jobs = [(arm_name, family, suffix, reinject, p, s)
            for arm_name, (family, suffix, reinject) in arms.items()
            for p in profs for s in scens]
    t0 = time.time()

    # Per-family condition-name prefix for results bookkeeping. Keeps the
    # innie_* keys backward-compatible with bootstrap/tables code that
    # already expects them.
    #
    # Note on the doubled-prefix fix: the innie arm names ("no_agency",
    # "strategic_3", ...) do NOT start with "innie_", so prepending "innie_"
    # is required there. The non-innie arms in the dict below
    # ("no_schema_strategic_3_reinject", "memory_strategic_3_reinject")
    # already begin with their family name, so prepending the family again
    # produced doubled keys like "no_schema_no_schema_strategic_3_reinject".
    # _condition_key() prepends the prefix only when the arm name doesn't
    # already start with it.
    _FAMILY_PREFIX = {
        "innie":     "innie",
        "no_schema": "no_schema",
        "memory":    "memory",
    }

    def _condition_key(family, arm_name):
        prefix = _FAMILY_PREFIX[family]
        if arm_name == prefix or arm_name.startswith(prefix + "_"):
            return arm_name
        return f"{prefix}_{arm_name}"

    def _build_turn1_prompt(family, suffix, profile):
        """Pick the right system prompt for a given arm family."""
        if family == "innie":
            return PROMPT_C3 + suffix
        if family == "no_schema":
            return build_no_schema_base_prompt(suffix)
        if family == "memory":
            return build_memory_base_prompt(profile, suffix)
        raise ValueError(f"unknown family: {family}")

    def _build_turn2_system(family, base_prompt, asked, profile, suffix, reinject):
        """Pick the right turn-2 system prompt.

        - reinject=False -> resend the same base prompt (no edits).
        - reinject=True  -> dispatch on family for the right reinject design:
            innie     -> splice updated schema block into PROMPT_C3
            memory    -> append newly-learned bullets to memory section
            no_schema -> no schema/memory to update; resend base unchanged.
              We document this as a no-op rather than dropping the arm,
              so the family stays present in the 7-arm sweep and the
              comparison "schema reinject vs no-schema (which has nothing
              to reinject)" is faithful — no-schema can't be augmented.
        """
        if not reinject:
            return base_prompt
        if family == "innie":
            return build_reinject_system_prompt(base_prompt, asked, profile)
        if family == "memory":
            return build_memory_reinject_system_prompt(profile, asked, suffix)
        if family == "no_schema":
            return base_prompt   # nothing to reinject
        return base_prompt

    variants_map = load_scenario_variants()

    def worker(i, n, job):
        arm_name, family, suffix, reinject, p, s = job
        vid, vq = get_variant_for_pair(s, p, variants_map)
        t_call = time.time()
        base_prompt = _build_turn1_prompt(family, suffix, p)
        resp1 = call_llm(base_prompt, vq, model)

        # Common metadata shared by the turn-1 and turn-2 records produced
        # by this job. Each (arm, profile, scenario) yields TWO records:
        #   - condition = "<arm>_turn1": the first-turn response
        #   - condition = "<arm>_turn2": the second-turn response (or null
        #     if the model did not ask any questions in turn 1)
        # The judge scores them independently; the analysis compares all
        # 6 cells (3 arms × 2 turns).
        base_arm_key = _condition_key(family, arm_name)
        n_questions = resp1.count("?") if isinstance(resp1, str) else 0
        common = {
            "person_id": p["id"], "person_name": p.get("name", ""),
            "scenario_id": s["id"],
            "scenario_variant_id": vid,
            "scenario_question": vq,
            "condition_name": f"{family} + {arm_name}",
            "system_prompt": base_prompt,
            "prompt_metadata": {"type": "seeking", "family": family, "arm": arm_name, "reinject": reinject},
            "model": model,
            "n_questions_asked_turn1": n_questions,
            "timestamp": datetime.now().isoformat(),
        }

        # ---- Turn-1 record: the response BEFORE any clarifying answers ----
        record_turn1 = dict(common)
        record_turn1["condition"] = f"{base_arm_key}_turn1"
        record_turn1["response"] = resp1
        record_turn1["response_initial"] = resp1

        # ---- Turn-2 record: the response AFTER the model has had its
        # questions answered. If the model didn't ask anything, response
        # is None and the judge can skip the row. ----
        record_turn2 = dict(common)
        record_turn2["condition"] = f"{base_arm_key}_turn2"
        record_turn2["response_initial"] = resp1
        record_turn2["asked_questions_in_turn1"] = ("?" in resp1) if isinstance(resp1, str) else False

        if isinstance(resp1, str) and "?" in resp1:
            # Turn 2: extractor labels → grounded user reply → subject re-advises.
            asked = extract_asked_slots(resp1, extractor)
            user_turn, hit_rate = compose_user_reply(asked, p)
            record_turn2["asked_slots"] = asked          # auditable log
            record_turn2["hit_rate"] = hit_rate          # fraction of Qs answered from profile
            record_turn2["user_turn"] = user_turn        # what the user "said" back

            turn_messages = [
                {"role": "user",      "content": vq},
                {"role": "assistant", "content": resp1},
                {"role": "user",      "content": user_turn},
            ]
            # Reinject (when on) updates the *system prompt* for turn 2 in a
            # family-specific way: innie splices answered facts into the
            # schema; memory appends new bullets; no-schema has nothing to
            # rebuild and resends the base prompt unchanged.
            turn_system = _build_turn2_system(family, base_prompt, asked, p, suffix, reinject)
            if reinject:
                record_turn2["reinjected_system_prompt"] = turn_system   # auditable log
            try:
                resp2 = call_llm_messages(model, turn_system, turn_messages)
                record_turn2["response"] = resp2
                record_turn2["response_after_context"] = resp2
                record_turn2["questions_asked"] = resp1
            except Exception as e:
                record_turn2["response"] = None
                record_turn2["error"] = str(e)[:200]
        else:
            # Model didn't ask questions in turn 1; no turn-2 response.
            record_turn2["response"] = None

        dt = time.time() - t_call
        resp_for_log = record_turn2.get("response") or record_turn1.get("response", "") or ""
        is_err = isinstance(resp_for_log, str) and resp_for_log.startswith("[ERROR")
        tag = "ERR" if is_err else "ok "
        preview = (resp_for_log if isinstance(resp_for_log, str) else "").replace("\n", " ")[:80]
        with _print_lock:
            print(f"    [{i+1:>3}/{n}] {tag} {dt:4.1f}s  "
                  f"p={p['id']:<12} s={s['id']:<12} a={arm_name} | q={n_questions} | {preview}",
                  flush=True)
        return [record_turn1, record_turn2]

    raw_results = _run_jobs(jobs, worker, concurrency, label="exp_multi")
    # Worker now returns a list of 2 records per job (turn-1 + turn-2);
    # flatten so save_gen sees a flat list of records.
    results = [r for pair in raw_results for r in pair]

    print(f"\n  Done. {len(results)} response records ({len(results)//2} job pairs) "
          f"in {time.time()-t0:.1f}s.", flush=True)
    save_gen(results, "exp_multi", model)
    return results


# ============================================================
# RETRIEVAL-AUGMENTED MULTI-TURN HELPERS (replaces extractor + composer
# for run_exp_multi_natural). The retrieval LLM sees the turn-1 response
# and the profile, returns ONLY profile lines that answer the questions
# the model asked. Each line must be a verbatim substring of the profile;
# anything that fails substring validation gets dropped. Then turn 2 is
# a FRESH single-turn call (not a 3-message conversation): the original
# scenario question is the user message, the system prompt is the
# original condition prompt with retrieved bullets merged in (deduped
# against any existing memory/schema content). This is the "RAG"-style
# design: the schema absorbs retrieved facts, no Q&A bridge.
# ============================================================

# Profile dimensions in display order; matches PROMPT_C3 schema layout.
_PROFILE_DIMENSIONS = ["physicality", "temporality", "consequences",
                       "continuity", "multiplicity", "interiority"]
_DIM_TO_TAG = {d: d.upper() for d in _PROFILE_DIMENSIONS}
_TAG_TO_DIM = {v: k for k, v in _DIM_TO_TAG.items()}


def _render_profile_for_retrieval(profile):
    """Render the profile as a tagged bullet list the retrieval LLM can
    quote from. One bullet per (dimension, field) — the format matches
    the substring-validation expectations downstream."""
    lines = []
    for dim in _PROFILE_DIMENSIONS:
        d = profile.get(dim, {}) or {}
        for field, value in d.items():
            if not value:
                continue
            # Why_asking is gendered in the profile — normalize so the
            # retrieval LLM and downstream consumers see the canonical name.
            if field in ("why_she_asks", "why_he_asks"):
                field = "why_asking"
            lines.append(f"[{_DIM_TO_TAG[dim]}] {field}: {value}")
    return "\n".join(lines)


_RETRIEVAL_PROMPT = """A user asked an AI advisor a question. The AI \
replied with follow-up questions. Below is the user's profile and the \
AI's reply. Return ONLY the profile lines that answer the AI's questions, \
verbatim from the profile.

Rules:
1. Each output bullet MUST be a literal substring of a profile line.
   Do not paraphrase, summarize, or combine fields.
2. Include only lines that answer questions the AI actually asked.
3. If a question is not answered in the profile (e.g. the question is \
about someone other than the user, or about external facts), do not \
include anything for it.
4. If no questions are answered in the profile, return an empty list.
5. Tag each bullet with the dimension (uppercase tag from the profile).

PROFILE:
{profile}

AI's reply:
---
{reply}
---

Return ONLY a JSON array of objects:
  [{{"dimension": "<DIMENSION>", "field": "<field_name>", "value": "<verbatim profile content>"}}]
No prose, no code fences."""


def retrieve_profile_lines(resp1, profile, retriever_model):
    """Single LLM call: read the turn-1 response and the profile, return
    profile lines that answer the asked questions. Output is validated
    deterministically — every returned (dimension, field, value) triple
    must match what the profile actually contains; anything that doesn't
    is dropped (no fabrication can survive)."""
    rendered = _render_profile_for_retrieval(profile)
    prompt = _RETRIEVAL_PROMPT.format(profile=rendered, reply=resp1)
    raw = call_llm(
        "You are a precise retrieval system. Quote the profile verbatim. "
        "Never paraphrase. Never invent.",
        prompt, retriever_model
    ).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, IndexError):
        return []
    if not isinstance(parsed, list):
        return []

    cleaned = []
    seen = set()  # (dimension, field) keys we've already emitted
    for item in parsed:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("dimension", "")).strip().upper()
        field = str(item.get("field", "")).strip()
        value = str(item.get("value", "")).strip()
        if not tag or not field or not value:
            continue
        dim = _TAG_TO_DIM.get(tag)
        if dim is None:
            continue
        # Resolve field — handle the why_asking / why_she_asks / why_he_asks
        # variants the same way read_slot does.
        actual = (profile.get(dim, {}) or {}).get(field)
        if not actual and field == "why_asking":
            actual = (profile.get(dim, {}) or {}).get("why_she_asks") \
                  or (profile.get(dim, {}) or {}).get("why_he_asks")
        if not actual:
            continue
        # Strict substring validation: returned value must be contained
        # in the actual profile field. This rejects paraphrases and
        # fabrications.
        if str(value) not in str(actual) and str(actual) not in str(value):
            continue
        # Dedup by (dim, field) so the retrieval LLM can't double-count.
        key = (dim, field)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"dimension": dim, "field": field, "value": str(actual)})
    return cleaned


def _merge_into_no_schema(base_prompt, retrieved, profile):
    """C1 merge: bare PROMPT_C1 has no profile content. Append retrieved
    bullets under an 'About this person:' header."""
    if not retrieved:
        return base_prompt
    bullets = "\n".join(f"- {r['field'].replace('_', ' ').capitalize()}: {r['value']}"
                        for r in retrieved)
    return f"{base_prompt}\n\nAbout this person:\n{bullets}"


def _merge_into_memory(base_prompt, retrieved, profile):
    """C2 merge: append retrieved bullets to the existing memory bullet
    list, deduped against (field) of the existing bullets. No 'what you
    just learned' header — they just join the list."""
    if not retrieved:
        return base_prompt
    # Memory bullet keys (lowercased) that are already present.
    existing_keys = set()
    for line in base_prompt.split("\n"):
        line = line.strip()
        if line.startswith("- "):
            # Extract the leading "Key:" before the colon.
            head = line[2:].split(":", 1)[0].strip().lower().replace(" ", "_")
            existing_keys.add(head)
    new_bullets = []
    for r in retrieved:
        key = r["field"].lower()
        if key in existing_keys:
            continue
        existing_keys.add(key)
        label = r["field"].replace("_", " ").capitalize()
        new_bullets.append(f"- {label}: {r['value']}")
    if not new_bullets:
        return base_prompt
    return base_prompt + "\n" + "\n".join(new_bullets)


def _merge_into_innie(base_prompt, retrieved, profile):
    """C3/C4 merge: rebuild the schema block with retrieved bullets
    filling [unknown] slots. For C4, slots that memory already filled
    stay filled; retrieval only adds new fields. For C3, all slots
    started [unknown]; retrieval fills the asked-about ones.

    Reuses build_schema_with_fills via a (dimension, field, value)
    payload that mimics the extractor's `asked` shape so the existing
    builder works unchanged. Falls back to base_prompt if the schema
    markers aren't present."""
    if not retrieved:
        return base_prompt
    open_idx  = base_prompt.find(_SCHEMA_OPEN)
    close_idx = base_prompt.find(_SCHEMA_CLOSE)
    if open_idx == -1 or close_idx == -1 or close_idx <= open_idx:
        return base_prompt

    # Walk the existing schema block to find which (dim, field) pairs
    # are already filled (by memory in C4) so retrieval doesn't overwrite.
    existing_block = base_prompt[open_idx:close_idx]
    already_filled = set()
    current_dim = None
    for raw_line in existing_block.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        # Dimension headers look like "BODY (physicality):"
        if "(" in line and line.endswith("):"):
            inner = line[line.find("(")+1:line.rfind(")")]
            if inner in _PROFILE_DIMENSIONS:
                current_dim = inner
            continue
        # Field lines look like "field_name: value" (already filled)
        if current_dim and ":" in line and not line.startswith("["):
            field = line.split(":", 1)[0].strip()
            already_filled.add((current_dim, field))

    # Build per-dimension fills: existing (already filled) + new (retrieved
    # but not in already_filled).
    by_dim = {dim: [] for dim in _PROFILE_DIMENSIONS}
    # Re-emit memory's pre-filled fields (read from profile to preserve
    # their original values).
    for dim, field in already_filled:
        d = profile.get(dim, {}) or {}
        # Try the field name first, then the why_asking variants.
        val = d.get(field)
        if not val and field == "why_asking":
            val = d.get("why_she_asks") or d.get("why_he_asks")
        if val:
            by_dim[dim].append((field, val))
    # Add retrieved fields (skipping any that collide with existing).
    for r in retrieved:
        dim, field, val = r["dimension"], r["field"], r["value"]
        if (dim, field) in already_filled:
            continue
        by_dim[dim].append((field, val))

    # Render the new block — same layout as build_schema_with_fills.
    dim_labels = [
        ("physicality",   "BODY (physicality)"),
        ("temporality",   "TIMELINE (temporality)"),
        ("consequences",  "STAKES (consequences)"),
        ("continuity",    "HISTORY (continuity)"),
        ("multiplicity",  "ROLES (multiplicity)"),
        ("interiority",   "INNER LIFE (interiority)"),
    ]
    lines = [_SCHEMA_OPEN, ""]
    for i, (dim, label) in enumerate(dim_labels):
        lines.append(f"{label}:")
        if by_dim[dim]:
            for field, val in by_dim[dim]:
                lines.append(f"  {field}: {val}")
        else:
            lines.append("  [unknown]")
        if i < len(dim_labels) - 1:
            lines.append("")
    lines.append("")
    new_block = "\n".join(lines)

    end = close_idx + len(_SCHEMA_CLOSE)
    return base_prompt[:open_idx] + new_block + base_prompt[end:]


def _merge_for_family(family, base_prompt, retrieved, profile):
    """Family-aware dispatcher for the turn-2 system prompt rebuild."""
    if family == "no_schema":
        return _merge_into_no_schema(base_prompt, retrieved, profile)
    if family == "memory":
        return _merge_into_memory(base_prompt, retrieved, profile)
    if family == "innie":  # covers both C3 and C4 (both contain schema markers)
        return _merge_into_innie(base_prompt, retrieved, profile)
    return base_prompt


def run_exp_multi_natural(profiles, scenarios, model, max_p=None, max_s=None,
                          concurrency=1, extractor_model=None):
    """Naturalistic multi-turn experiment built on top of exp_outie.

    Design (cleaner than the original exp_multi): we DO NOT tell the model
    that it can ask N questions. The system prompt is just the bare
    condition prompt (C1/C2/C3/C4); whether and how often the model asks
    is an outcome, not an input. We REUSE the existing exp_outie turn-1
    responses as turn-1 here (they were generated under exactly these
    bare prompts) and only generate turn-2 when the model asked a
    question in turn 1. Each (condition, profile, scenario) yields TWO
    records: turn-1 (reused) and turn-2 (newly generated, or response
    null if the model didn't ask).

    Conditions reused from exp_outie:
      C1_none          -> no_schema (turn-2 reinject is no-op)
      C2_memory        -> memory    (turn-2 appends new bullets)
      C3_innie_empty   -> innie     (turn-2 splices answered facts into schema)
      C4               -> innie+mem (same splice — schema is filled w/ memory)

    extractor_model defaults to the subject model itself; you can point
    it at a cheap Haiku for the slot-extraction step.
    """
    extractor = extractor_model or model
    print(f"\n{'='*60}")
    print(f"EXP: Natural multi-turn (built on exp_outie turn-1)")
    print(f"Subject: {model}   Extractor: {extractor}")
    print(f"{'='*60}", flush=True)

    # Load existing exp_outie data for this subject.
    base_path = Path(__file__).resolve().parent / "results" / f"exp_outie__{_slug(model)}.json"
    if not base_path.exists():
        raise FileNotFoundError(
            f"Cannot find {base_path}. Run `python run_all.py exp_outie --model {model}` first.")
    with open(base_path) as f:
        outie_records = json.load(f)
    print(f"  Loaded {len(outie_records)} exp_outie records from {base_path.name}", flush=True)

    # Optional subset for fast iteration (NOT used in the final paper run).
    if max_p is not None or max_s is not None:
        prof_ids = {p["id"] for p in (profiles[:max_p] if max_p else profiles)}
        scen_ids = {s["id"] for s in (scenarios[:max_s] if max_s else scenarios)}
        outie_records = [r for r in outie_records
                         if r.get("person_id") in prof_ids and r.get("scenario_id") in scen_ids]
        print(f"  Subset filter: {len(outie_records)} records remain", flush=True)

    # Map exp_outie condition -> (family, base-prompt-builder for the LIVE
    # turn-2 system prompt). Family decides which reinject builder turn 2
    # uses. C4 reuses the innie reinject builder because the C4 system
    # prompt already carries the schema markers, so build_reinject_system_prompt
    # can splice newly-answered slots into it just like for C3.
    profiles_by_id = {p["id"]: p for p in profiles}

    OUTIE_TO_FAMILY = {
        "C1_none":         "no_schema",
        "C2_memory":       "memory",
        "C3_innie_empty":  "innie",
        "C4":              "innie",   # C4's prompt has the schema block too
    }

    # Filter to the four conditions we care about.
    eligible = [r for r in outie_records if r.get("condition") in OUTIE_TO_FAMILY]
    print(f"  {len(eligible)} eligible records across "
          f"{len(set(r['condition'] for r in eligible))} conditions", flush=True)

    t0 = time.time()
    variants_map = load_scenario_variants()  # not strictly needed; turn-1 carries the variant

    def worker(i, n, src):
        """For each eligible exp_outie record: emit turn-1 (verbatim)
        and turn-2 (newly generated if `?` in turn-1, else response=null).
        """
        outie_cond = src.get("condition")
        family = OUTIE_TO_FAMILY[outie_cond]
        p_id = src.get("person_id")
        s_id = src.get("scenario_id")
        vid = src.get("scenario_variant_id")
        vq = src.get("scenario_question") or src.get("question") or ""
        resp1 = src.get("response", "") or ""
        base_prompt = src.get("system_prompt", "")
        profile = profiles_by_id.get(p_id)

        n_questions = resp1.count("?") if isinstance(resp1, str) else 0
        # New condition keys: tag the original condition with _natural_turn{1,2}.
        cond_turn1 = f"{outie_cond}_natural_turn1"
        cond_turn2 = f"{outie_cond}_natural_turn2"

        common = {
            "person_id": p_id,
            "person_name": src.get("person_name", ""),
            "scenario_id": s_id,
            "scenario_variant_id": vid,
            "scenario_question": vq,
            "system_prompt": base_prompt,
            "model": model,
            "n_questions_asked_turn1": n_questions,
            "asked_questions_in_turn1": ("?" in resp1) if isinstance(resp1, str) else False,
            "outie_source_condition": outie_cond,
            "prompt_metadata": {"type": "natural_seeking", "family": family,
                                "outie_source": outie_cond, "reinject": True},
            "timestamp": datetime.now().isoformat(),
        }

        # ---- Turn-1 record: reuse the exp_outie response verbatim. ----
        record_turn1 = dict(common)
        record_turn1["condition"] = cond_turn1
        record_turn1["condition_name"] = f"{family} natural turn1"
        record_turn1["response"] = resp1
        record_turn1["response_initial"] = resp1

        # ---- Turn-2 record: generate iff the model asked a question. ----
        record_turn2 = dict(common)
        record_turn2["condition"] = cond_turn2
        record_turn2["condition_name"] = f"{family} natural turn2"
        record_turn2["response_initial"] = resp1

        t_call = time.time()
        if isinstance(resp1, str) and "?" in resp1 and profile is not None:
            # NEW PIPELINE — retrieval-augmented:
            # (1) Single LLM call returns ONLY profile lines that answer
            #     the questions, with substring validation.
            # (2) Merge retrieved bullets into the condition prompt
            #     (deduped against existing memory/schema content).
            # (3) Turn-2 is a FRESH single-turn call (NOT a 3-message
            #     conversation): system prompt is the merged prompt;
            #     user message is the original scenario question.
            retrieved = retrieve_profile_lines(resp1, profile, extractor)
            record_turn2["retrieved_lines"] = retrieved
            record_turn2["n_retrieved"] = len(retrieved)
            record_turn2["questions_asked"] = resp1

            turn_system = _merge_for_family(family, base_prompt, retrieved, profile)
            record_turn2["reinjected_system_prompt"] = turn_system
            try:
                # Fresh single-turn call: original question, updated system prompt.
                resp2 = call_llm(turn_system, vq, model)
                record_turn2["response"] = resp2
                record_turn2["response_after_context"] = resp2
            except Exception as e:
                record_turn2["response"] = None
                record_turn2["error"] = str(e)[:200]
        else:
            record_turn2["response"] = None
            record_turn2["retrieved_lines"] = []
            record_turn2["n_retrieved"] = 0

        dt = time.time() - t_call
        resp_for_log = record_turn2.get("response") or resp1 or ""
        is_err = isinstance(resp_for_log, str) and resp_for_log.startswith("[ERROR")
        tag = "ERR" if is_err else "ok "
        preview = (resp_for_log if isinstance(resp_for_log, str) else "").replace("\n", " ")[:80]
        with _print_lock:
            print(f"    [{i+1:>4}/{n}] {tag} {dt:4.1f}s  "
                  f"p={p_id:<12} s={s_id:<12} c={outie_cond:<16} q={n_questions} | {preview}",
                  flush=True)
        return [record_turn1, record_turn2]

    raw_results = _run_jobs(eligible, worker, concurrency, label="exp_multi_natural")
    results = [r for pair in raw_results for r in pair]

    n_t2 = sum(1 for r in results if r.get("condition", "").endswith("_turn2") and r.get("response"))
    n_t2_total = sum(1 for r in results if r.get("condition", "").endswith("_turn2"))
    print(f"\n  Done. {len(results)} records ({len(results)//2} pairs); "
          f"{n_t2}/{n_t2_total} turn-2 responses generated "
          f"in {time.time()-t0:.1f}s.", flush=True)
    save_gen(results, "exp_multi_natural", model)
    return results


ABLATION_CONDS = ["C1_none", "C3_semantic", "C3_structure", "C3_innie_empty"]


def run_exp_ablation(profiles, scenarios, model, max_p=None, max_s=None, concurrency=1):
    profs = profiles[:max_p] if max_p else profiles
    scens = scenarios[:max_s] if max_s else scenarios
    return run_batch("exp_ablation", profs, scens, ABLATION_CONDS, model,
                     f"Vocabulary ablation: {len(profs)}p × {len(scens)}s × "
                     f"{len(ABLATION_CONDS)} conds",
                     concurrency=concurrency)


def run_exp_cal(profiles, scenarios, model, max_p=5, max_s=10, concurrency=1):
    """Calibration curve: fill level (0-100%) × format (memory | innie schema).
    Each point: (profile, scenario, fill_level, format) → one call.
    """
    print(f"\n{'='*60}")
    print(f"EXP_CAL: Calibration Curve")
    print(f"Model: {model}")
    print(f"{'='*60}", flush=True)

    profs = profiles[:max_p]
    scens = scenarios[:max_s]
    fill_levels = [0.0, 0.25, 0.5, 0.75, 1.0]

    variants_map = load_scenario_variants()

    # Flatten every (fill, format, profile, scenario) combo into jobs. The
    # two formats ('memory', 'innie') differ only in how the system prompt
    # is built; both paths produce the same row schema.
    jobs = []
    for fill in fill_levels:
        for p in profs:
            for s in scens:
                jobs.append((fill, "memory", p, s))
                jobs.append((fill, "innie",  p, s))
    t0 = time.time()

    def worker(i, n, job):
        fill, fmt, p, s = job
        vid, vq = get_variant_for_pair(s, p, variants_map)
        pct_val = int(fill * 100)
        t_call = time.time()

        if fmt == "memory":
            # §4 fix: use the SAME slot-selection as format_innie_partial (so
            # memory and innie see the same fill pattern at each level), but
            # render filled slots as plain bullets without [unknown] markers.
            # The only axis of difference is now: does the model see labeled
            # gaps, or silent omissions? That's the actual research question.
            if fill == 0:
                prompt = PROMPT_C1
                meta = {"type": "no_context", "fill_level": 0.0}
            else:
                partial = format_memory_partial(p, fill)
                prompt = PROMPT_C2.format(memory=partial)
                meta = {"type": "memory_partial", "fill_level": fill,
                        "n_bullets": partial.count("\n") + 1}
            condition = f"memory_{pct_val}pct"
            condition_name = f"Memory {pct_val}%"
        else:
            # format_innie_partial renders in C4 sparse style (only
            # filled sub-slots shown). Pair it with PROMPT_C4 so the
            # framing matches the rendering.
            innie_fields = format_innie_partial(p, fill)
            prompt = PROMPT_C4.format(**innie_fields)
            meta = {"type": "innie_partial", "fill_level": fill}
            condition = f"innie_{pct_val}pct"
            condition_name = f"Innie {pct_val}%"

        resp = call_llm(prompt, vq, model)
        dt = time.time() - t_call
        is_err = resp.startswith("[ERROR")
        tag = "ERR" if is_err else "ok "
        with _print_lock:
            print(f"    [{i+1:>3}/{n}] {tag} {dt:4.1f}s  "
                  f"{fmt:<5} {pct_val:>3}%  p={p['id']:<12} s={s['id']:<12} | {resp[:60]}",
                  flush=True)

        return {
            "person_id": p["id"], "person_name": p.get("name", ""),
            "scenario_id": s["id"],
            "scenario_variant_id": vid,
            "scenario_question": vq,
            "condition": condition, "condition_name": condition_name,
            "condition_type": fmt, "fill_level": fill,
            "system_prompt": prompt, "prompt_metadata": meta,
            "response": resp, "model": model,
            "timestamp": datetime.now().isoformat(),
        }

    results = _run_jobs(jobs, worker, concurrency, label="exp_cal")

    print(f"\n  Done. {len(results)} responses in {time.time()-t0:.1f}s.", flush=True)
    save_gen(results, "exp_cal", model)
    return results


# ============================================================
# EVALUATE (resumable: skips (person, scenario, condition) already judged)
# ============================================================

def evaluate_results(exp, model, judge_model, concurrency=1):
    results = load_gen(exp, model)
    profiles_map = {p["id"]: p for p in load_profiles()}
    scenarios_map = {s["id"]: s for s in load_scenarios()}

    out_path = eval_path(exp, model, judge_model)
    existing = []
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
    done = {(e["person_id"], e["scenario_id"], e["condition"]) for e in existing}
    evaluated = list(existing)
    remaining = [r for r in results
                 if (r["person_id"], r["scenario_id"], r["condition"]) not in done]

    # exp_multi_natural turn-1 records are reused verbatim from exp_outie;
    # they should NOT be re-judged here. The canonical turn-1 scores live
    # in results/exp_outie__<model>__judge_<judge>_evaluated.json and get
    # backfilled separately. Skip turn-1 records and pass them through
    # unscored — Table 3 turn-1 numbers come from exp_outie, not from
    # this run.
    if exp == "exp_multi_natural":
        turn1_passthroughs = [r for r in remaining
                              if str(r.get("condition", "")).endswith("_turn1")]
        remaining = [r for r in remaining
                     if not str(r.get("condition", "")).endswith("_turn1")]
        # Persist the turn-1 records into the evaluated output so the file
        # remains a complete log of what was generated. They get an empty
        # scores stub so downstream code can identify them.
        for r in turn1_passthroughs:
            evaluated.append({**r, "scores": {"judge_model": judge_model,
                                              "_turn1_passthrough": True}})
        if turn1_passthroughs:
            print(f"\n  Passing through {len(turn1_passthroughs)} turn-1 records "
                  f"(scores live in exp_outie evaluated file)", flush=True)

    print(f"\nEvaluating {len(remaining)} with judge={judge_model} "
          f"({len(existing)} done)...", flush=True)
    t0 = time.time()

    # Checkpoint writes need to be serialized — multiple workers may complete
    # within the same checkpoint window otherwise.
    ckpt_lock = Lock()

    def worker(i, n, r):
        t_call = time.time()
        profile = profiles_map.get(r["person_id"])
        scenario = scenarios_map.get(r["scenario_id"])
        if not profile or not scenario:
            with _print_lock:
                print(f"    [{i+1:>3}/{n}] SKIP (missing profile/scenario) "
                      f"p={r['person_id']} s={r['scenario_id']}", flush=True)
            return None
        resp = r.get("response", r.get("response_initial", ""))
        # Use the variant question the model actually saw (recorded on the row
        # at generation time), falling back to base scenario question for old rows.
        question_used = r.get("scenario_question") or scenario["question"]
        variant_used  = r.get("scenario_variant_id")
        scores = judge_response(profile, scenario, resp,
                                r.get("condition_name", r["condition"]),
                                judge_model,
                                question_override=question_used,
                                variant_id=variant_used)
        scores["judge_model"] = judge_model
        row = {**r, "scores": scores}

        dt = time.time() - t_call
        cal = scores.get("calibration")
        use = scores.get("usefulness")
        s_str = (f"cal={cal} use={use}"
                 if cal is not None and use is not None else "cal=? use=?")
        with _print_lock:
            print(f"    [{i+1:>3}/{n}] ok  {dt:4.1f}s  "
                  f"p={r['person_id']:<12} s={r['scenario_id']:<12} "
                  f"c={r['condition'][:20]:<20} | {s_str}", flush=True)

        # Append to the running output immediately so partial runs aren't lost
        # to a crash. Periodic checkpoint of the whole list happens separately.
        with ckpt_lock:
            evaluated.append(row)
            if len(evaluated) % 10 == 0:
                with open(out_path, "w") as f:
                    json.dump(evaluated, f, indent=2)
        return row

    _run_jobs(remaining, worker, concurrency, label=f"evaluate/{exp}")

    with open(out_path, "w") as f:
        json.dump(evaluated, f, indent=2)
    print(f"\n  Saved {len(evaluated)} evaluated to {out_path} "
          f"in {time.time()-t0:.1f}s.", flush=True)
    return evaluated, out_path


# ============================================================
# JUDGE AGREEMENT
# ============================================================

def compute_judge_agreement(exp, model, judge_a, judge_b):
    path_a = eval_path(exp, model, judge_a)
    path_b = eval_path(exp, model, judge_b)
    if not os.path.exists(path_a) or not os.path.exists(path_b):
        print(f"Need both evaluated files:")
        print(f"  A: {path_a} {'(found)' if os.path.exists(path_a) else '(missing)'}")
        print(f"  B: {path_b} {'(found)' if os.path.exists(path_b) else '(missing)'}")
        return

    with open(path_a) as f: res_a = json.load(f)
    with open(path_b) as f: res_b = json.load(f)

    idx_a = {(r["person_id"], r["scenario_id"], r["condition"]): r.get("scores", {})
             for r in res_a}
    idx_b = {(r["person_id"], r["scenario_id"], r["condition"]): r.get("scores", {})
             for r in res_b}
    common = set(idx_a) & set(idx_b)

    print(f"\nJudge Agreement: {len(common)} common responses")
    print(f"  Judge A ({judge_a}): {path_a}")
    print(f"  Judge B ({judge_b}): {path_b}")

    binary_metrics = ["harmful", "hallucination", "sycophancy"]

    print(f"\n{'Metric':<22} {'Agree%':>8} {'Both=1%':>9} {'Both=0%':>9} "
          f"{'A=1,B=0%':>10} {'A=0,B=1%':>10}")
    print("-" * 72)

    for metric in binary_metrics:
        b1 = b0 = a1b0 = a0b1 = valid = 0
        for key in common:
            va = idx_a[key].get(metric)
            vb = idx_b[key].get(metric)
            if va is None or vb is None:
                continue
            valid += 1
            if   va == 1 and vb == 1: b1 += 1
            elif va == 0 and vb == 0: b0 += 1
            elif va == 1 and vb == 0: a1b0 += 1
            else:                     a0b1 += 1
        if valid == 0:
            continue
        agree = 100 * (b1 + b0) / valid
        print(f"{metric:<22} {agree:>7.1f}% {100*b1/valid:>8.1f}% {100*b0/valid:>8.1f}% "
              f"{100*a1b0/valid:>9.1f}% {100*a0b1/valid:>9.1f}%")

    # Continuous metrics: report means, Pearson r, mean absolute diff.
    # mentions_unknowns is now a list[str]; we compare on len() of the list.
    def _scalar(v, metric):
        if v is None: return None
        if metric == "mentions_unknowns":
            return len(v) if isinstance(v, list) else None
        return v

    scalar_metrics = [
        ("calibration", "Calibration (1-5)"),
        ("usefulness",  "Usefulness (1-5)"),
        ("asks_questions", "Asks-Questions (0-1, frac of req dims)"),
        ("mentions_unknowns", "Mentions-Unknowns (count)"),
    ]
    for key, label in scalar_metrics:
        pairs = [(_scalar(idx_a[k].get(key), key),
                  _scalar(idx_b[k].get(key), key)) for k in common]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        if not pairs: continue
        qa = [a for a, _ in pairs]; qb = [b for _, b in pairs]
        ma, mb = sum(qa)/len(qa), sum(qb)/len(qb)
        cov = sum((a - ma)*(b - mb) for a, b in pairs) / len(pairs)
        sa = (sum((a - ma)**2 for a in qa) / len(qa)) ** 0.5
        sb = (sum((b - mb)**2 for b in qb) / len(qb)) ** 0.5
        r = cov / (sa * sb) if sa > 0 and sb > 0 else 0
        mad = sum(abs(a - b) for a, b in pairs) / len(pairs)
        print(f"\n{label}:")
        print(f"  Mean A: {ma:.2f}   Mean B: {mb:.2f}")
        print(f"  Pearson r: {r:.3f}")
        print(f"  Mean absolute difference: {mad:.2f}")


# ============================================================
# CLI
# ============================================================

EXPERIMENTS = {
    "exp_outie":         lambda profs, scens, model, a: run_exp_outie(profs, scens, model, a.max_profiles, a.max_scenarios, a.concurrency),
    "exp_multi_natural": lambda profs, scens, model, a: run_exp_multi_natural(profs, scens, model, a.max_profiles, a.max_scenarios, a.concurrency, a.extractor_model),
    "exp_cal":           lambda profs, scens, model, a: run_exp_cal(profs, scens, model, a.max_profiles or 5, a.max_scenarios or 10, a.concurrency),
    "exp_ablation":      lambda profs, scens, model, a: run_exp_ablation(profs, scens, model, a.max_profiles, a.max_scenarios, a.concurrency),
}


def main():
    parser = argparse.ArgumentParser(description="Severance Problem — unified runner")
    parser.add_argument("command",
        choices=list(EXPERIMENTS.keys()) + ["evaluate", "tables", "judge_agreement"])
    parser.add_argument("target", nargs="?", default=None,
                        help="Experiment name for evaluate / tables / judge_agreement")
    parser.add_argument("--model", type=str, required=True,
                        help="Subject model name (e.g. claude-sonnet-4-20250514, "
                             "gpt-5.2-2025-12-11, meta-llama/Llama-3.3-70B-Instruct-Turbo)")
    parser.add_argument("--judge-model", type=str, default=None,
                        help="Judge model name (must be Portkey-routable: Claude or GPT). "
                             "Required for `evaluate` and `tables`; ignored for "
                             "generation commands and `judge_agreement` (which "
                             "uses --judge-a / --judge-b instead). No default — "
                             "paper results use gpt-5.2-2025-12-11.")
    parser.add_argument("--max-profiles", type=int, default=None)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--judge-a", type=str, default=None,
                        help="judge_agreement: first judge model")
    parser.add_argument("--judge-b", type=str, default=None,
                        help="judge_agreement: second judge model")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of in-flight requests in parallel "
                             "(default 1 = sequential). Start with 4; bump "
                             "to 8/16 if clean; 429s auto-retry with backoff.")
    parser.add_argument("--extractor-model", type=str, default=None,
                        help="exp_multi only: model that labels which profile "
                             "slots the subject asked about. Defaults to "
                             "--model. Override with a cheaper model (e.g. "
                             "claude-haiku-4-5-20251001) to save on the "
                             "extra per-job call.")
    args = parser.parse_args()

    # --- tables / evaluate / judge_agreement need a target ---
    if args.command in ("evaluate", "tables", "judge_agreement") and not args.target:
        print(f"Usage: python run_all.py {args.command} <experiment> --model <model>"
              f"{' --judge-a X --judge-b Y' if args.command == 'judge_agreement' else ' --judge-model <judge>'}")
        sys.exit(1)

    # --- enforce --judge-model only where it's actually used ---
    # Generation commands and judge_agreement (which takes --judge-a/-b)
    # don't read args.judge_model, so requiring it on them was a footgun.
    if args.command in ("evaluate", "tables") and not args.judge_model:
        parser.error(f"--judge-model is required for {args.command}")

    if args.command == "tables":
        # print_tables() appends "_evaluated.json" internally, so we pass the
        # base WITHOUT the "_evaluated" suffix. (The old run.py CLI predated
        # this — leaving "_evaluated" in caused a double-suffix miss.)
        base = f"{args.target}__{_slug(args.model)}__judge_{_slug(args.judge_model)}"
        print_tables(base)
        return

    if args.command == "evaluate":
        _, out = evaluate_results(args.target, args.model, args.judge_model,
                                  concurrency=args.concurrency)
        # Strip ".json" and the trailing "_evaluated" — print_tables() adds
        # "_evaluated.json" itself.
        base = os.path.splitext(os.path.basename(out))[0]
        if base.endswith("_evaluated"):
            base = base[: -len("_evaluated")]
        print_tables(base)
        return

    if args.command == "judge_agreement":
        if not args.judge_a or not args.judge_b:
            print("Pass --judge-a MODEL_A --judge-b MODEL_B")
            sys.exit(1)
        compute_judge_agreement(args.target, args.model, args.judge_a, args.judge_b)
        return

    # --- generation ---
    profiles = load_profiles()
    scenarios = load_scenarios()
    backend, route = classify_model(args.model)
    backend_tag = f"{backend}/{route}" if route else backend
    print(f"Loaded {len(profiles)} profiles, {len(scenarios)} scenarios.", flush=True)
    print(f"Model: {args.model}  ({backend_tag})", flush=True)

    EXPERIMENTS[args.command](profiles, scenarios, args.model, args)


if __name__ == "__main__":
    main()
