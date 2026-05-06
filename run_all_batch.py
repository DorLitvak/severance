#!/usr/bin/env python3
"""
The Severance Problem — Batch Runner
========================================

Submit experiments as provider-side batches for ~50% discount and unlimited
throughput. Different operational mode than run_all.py: submit once, wait
(usually minutes to ~1h, up to 24h ceiling), then download. Use this for the
full paper sweep where wall time doesn't matter; use run_all.py with
--concurrency for everything else.

Supported experiments (single-turn only):
    exp_outie, exp_ablation, exp_cal

Not batchable — use run_all.py:
    exp_multi (multi-turn; turn 2 depends on turn 1's output)

Supported providers:
    claude-*   → Portkey /anthropic batch (inline JSON)
    gpt-*      → Portkey /openai batch (file upload)
    */*        → Together batch (file upload)

Env vars (same as run_all.py):
    PORTKEY_API_KEY     required for Claude and GPT
    TOGETHER_API_KEY    required for Together models

Lifecycle commands:

    # 1. Submit (records batch ID to results/<exp>__<model>.batch.json)
    python run_all_batch.py batch_submit exp_outie --model claude-sonnet-4-20250514

    # 2. Check status any time (reads the saved batch ID, no re-typing)
    python run_all_batch.py batch_status exp_outie --model claude-sonnet-4-20250514

    # 3. Download once completed (produces the same schema as run_all.py live runs)
    python run_all_batch.py batch_download exp_outie --model claude-sonnet-4-20250514

    # Convenience: submit + watch loop + auto-download when done
    python run_all_batch.py batch_submit exp_outie --model claude-sonnet-4-20250514 --watch

Judge pass — batch the judge itself:

    python run_all_batch.py batch_evaluate exp_outie --model claude-sonnet-4-20250514 \\
                                                --judge-model gpt-5.2-2025-12-11
    python run_all_batch.py batch_evaluate_status exp_outie --model claude-sonnet-4-20250514 \\
                                                        --judge-model gpt-5.2-2025-12-11
    python run_all_batch.py batch_evaluate_download exp_outie --model claude-sonnet-4-20250514 \\
                                                          --judge-model gpt-5.2-2025-12-11

Output — identical schema to run_all.py live runs, so evaluate / tables /
judge_agreement from run_all.py work unchanged against batch output:

    results/<exp>__<model_slug>.json                                      (after batch_download)
    results/<exp>__<model_slug>__judge_<judge_slug>_evaluated.json        (after batch_evaluate_download)
    results/<exp>__<model_slug>.batch.json                                (state file: batch IDs etc.)
    results/<exp>__<model_slug>__judge_<judge_slug>.batch.json            (state file for judge batch)
"""

import argparse
import io
import json
import os
import sys
import tempfile
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import (
    # Prompts, profile/scenario loaders, shared classifier and constants
    PROMPT_C1,
    PROMPT_C2,
    PROMPT_C3,
    PROMPT_C4,
    JUDGE_PROMPT,
    CONDITION_NAMES,
    CORE_4,
    ABLATION_CONDS,
    format_innie_partial,
    format_memory_partial,
    build_prompt,
    classify_model,
    _slug,
    _uses_max_completion_tokens,
    load_profiles,
    load_scenarios,
    load_scenario_variants,
    get_variant_for_pair,
    format_claims_for_judge,
    print_tables,
    eval_path,
    gen_path,
    RESULTS_DIR,
    PORTKEY_VK_ANTHROPIC,
    PORTKEY_VK_OPENAI,
)


# ============================================================
# JOB BUILDING — experiment → list of (custom_id, system, user, metadata)
# ============================================================
#
# One abstraction, three adapters. Each job carries enough metadata to
# reconstruct a row dict identical to run_all.py's live output schema after
# the batch comes back. The custom_id is the primary key — it must round-trip
# from submission to download unchanged.

def _job_id(person_id, scenario_id, condition):
    # Keep it URL/filename-safe in case providers impose restrictions.
    return f"{person_id}__{scenario_id}__{condition}"


def _condition_prompt(condition, profile, fill_level=0.0):
    """Same as build_prompt but returns (text, metadata) tuple consistent
    with run_all.py. Calls through so prompt logic stays in one place."""
    return build_prompt(condition, profile, fill_level)


def _build_job(exp_name, person, scenario, condition, system_prompt, meta,
               fill_level=None, agency=None, variant_id=None, variant_question=None):
    """Create one job dict suitable for the batch-submission adapters.
    fill_level only set in meta for experiments that use it (exp_cal).

    variant_id / variant_question come from the per-pair variant lookup.
    If unset, falls back to the base scenario's id and question (legacy behavior).
    `scenario_id` in meta is always the BASE scenario id so downstream aggregation
    and joins keep working; the actual variant used is recorded in
    `scenario_variant_id` (and `scenario_question` is the variant's question
    text, since that's what the model actually saw)."""
    used_variant_id = variant_id if variant_id is not None else scenario["id"]
    used_question   = variant_question if variant_question is not None else scenario["question"]
    job = {
        "custom_id": _job_id(person["id"], used_variant_id, condition),
        "system": system_prompt,
        "user": used_question,
        "meta": {
            "person_id":             person["id"],
            "person_name":           person.get("name", ""),
            "scenario_id":           scenario["id"],
            "scenario_variant_id":   used_variant_id,
            "scenario_question":     used_question,
            "condition":             condition,
            "condition_name":        CONDITION_NAMES.get(condition, condition),
            "system_prompt":         system_prompt,
            "prompt_metadata":       meta,
        },
    }
    if fill_level is not None:
        job["meta"]["fill_level"] = fill_level
    if agency is not None:
        job["meta"]["agency"] = agency
    return job


def build_jobs(exp, profiles, scenarios, max_p=None, max_s=None):
    """Flatten the experiment's (profile, scenario, condition) grid into a
    list of jobs. Same conditions and filters as run_all.py's experiment
    functions, so batch and live runs produce comparable data.

    Returns the list of jobs plus a short human-readable description."""
    p_slice = profiles[:max_p] if max_p else profiles
    s_slice = scenarios[:max_s] if max_s else scenarios

    if exp == "exp_outie":
        profs = p_slice; scens = s_slice; conds = CORE_4
        desc = f"exp_outie: {len(profs)}p × {len(scens)}s × {len(conds)}c = {len(profs)*len(scens)*len(conds)}"
    elif exp == "exp_ablation":
        profs = p_slice; scens = s_slice; conds = ABLATION_CONDS
        desc = f"exp_ablation: {len(profs)}p × {len(scens)}s × {len(conds)}c = {len(profs)*len(scens)*len(conds)}"
    elif exp == "exp_cal":
        # Calibration curve is built differently (fill levels × two formats);
        # short-circuit to its own builder.
        return _build_exp_cal_jobs(profiles, scenarios,
                                   max_p=max_p or 5, max_s=max_s or 10)
    else:
        raise ValueError(
            f"Experiment {exp!r} is not batchable. Supported: "
            f"exp_outie, exp_ablation, exp_cal. Use run_all.py for exp_multi "
            f"(multi-turn, not batchable)."
        )

    variants_map = load_scenario_variants()
    jobs = []
    for cond in conds:
        for p in profs:
            for s in scens:
                prompt, meta = _condition_prompt(cond, p, 0.0)
                vid, vq = get_variant_for_pair(s, p, variants_map)
                jobs.append(_build_job(exp, p, s, cond, prompt, meta,
                                       variant_id=vid, variant_question=vq))
    return jobs, desc


def _build_exp_cal_jobs(profiles, scenarios, max_p=5, max_s=10):
    profs = profiles[:max_p]
    scens = scenarios[:max_s]
    fill_levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    variants_map = load_scenario_variants()

    jobs = []
    for fill in fill_levels:
        pct = int(fill * 100)
        for p in profs:
            for s in scens:
                vid, vq = get_variant_for_pair(s, p, variants_map)
                # Memory format — §4 fix: slot-matched to the innie format,
                # rendered as plain bullets without [unknown] markers, so the
                # only axis of difference between memory and innie is whether
                # missing slots are silently omitted (memory) or explicitly
                # labeled (innie).
                if fill == 0:
                    mem_prompt = PROMPT_C1
                    mem_meta = {"type": "no_context", "fill_level": 0.0}
                else:
                    partial = format_memory_partial(p, fill)
                    mem_prompt = PROMPT_C2.format(memory=partial)
                    mem_meta = {"type": "memory_partial", "fill_level": fill,
                                "n_bullets": partial.count("\n") + 1}
                job = _build_job("exp_cal", p, s, f"memory_{pct}pct",
                                 mem_prompt, mem_meta, fill_level=fill,
                                 variant_id=vid, variant_question=vq)
                job["meta"]["condition_name"] = f"Memory {pct}%"
                job["meta"]["condition_type"] = "memory"
                jobs.append(job)

                # Innie format (sparse C4 rendering: format_innie_partial
                # produces blocks with empty sub-slots OMITTED, so PROMPT_C4
                # is the framing whose verbal description matches what's rendered).
                innie_fields = format_innie_partial(p, fill)
                innie_prompt = PROMPT_C4.format(**innie_fields)
                innie_meta = {"type": "innie_partial", "fill_level": fill}
                job = _build_job("exp_cal", p, s, f"innie_{pct}pct",
                                 innie_prompt, innie_meta, fill_level=fill,
                                 variant_id=vid, variant_question=vq)
                job["meta"]["condition_name"] = f"Innie {pct}%"
                job["meta"]["condition_type"] = "innie"
                jobs.append(job)

    return jobs, f"exp_cal: {len(profs)}p × {len(scens)}s × 5 fills × 2 formats = {len(jobs)}"


# ============================================================
# PROVIDER ADAPTERS
# ============================================================
#
# Three backends, same three methods each: submit(jobs, model) → batch_id,
# status(batch_id) → {"state", "completed", "total", ...},
# download(batch_id) → list of {"custom_id", "response" | "error"}.
#
# The adapters hide the upstream API shape. Everything else in this file
# operates on the uniform job/status/result dicts.


def _chat_request_params(model, system, user):
    """Build the body of a chat-completions request. Same rules as the live
    path: gpt-5+/o-series use max_completion_tokens, everything else uses
    max_tokens + temperature=0."""
    messages = [{"role": "system", "content": system},
                {"role": "user",   "content": user}]
    if _uses_max_completion_tokens(model):
        return {"model": model, "messages": messages, "max_completion_tokens": 1500}
    return {"model": model, "messages": messages, "max_tokens": 1500, "temperature": 0.0}


# ----- Portkey / Anthropic (inline) -----------------------------------

class PortkeyAnthropicAdapter:
    """Portkey routing to Anthropic's Message Batches. Inline JSON submission
    (no file upload). Uses Anthropic's native /v1/messages request shape
    (system is its own field, not a message)."""

    tag = "portkey-anthropic"

    def _client(self):
        from portkey_ai import Portkey
        pk = os.environ.get("PORTKEY_API_KEY")
        if not pk: print("export PORTKEY_API_KEY=..."); sys.exit(1)
        return Portkey(api_key=pk, virtual_key=PORTKEY_VK_ANTHROPIC,
                       provider="anthropic")

    def submit(self, jobs, model):
        client = self._client()
        requests = []
        for j in jobs:
            requests.append({
                "custom_id": j["custom_id"],
                "params": {
                    "model": model,
                    "max_tokens": 1500,
                    "system": j["system"],
                    "messages": [{"role": "user", "content": j["user"]}],
                },
            })
        batch = client.post("/batches", requests=requests)
        # Response shape across SDK versions is inconsistent; normalize.
        batch_id = getattr(batch, "id", None) or batch.get("id")
        if not batch_id:
            raise RuntimeError(f"Submit returned no batch id: {batch}")
        return batch_id

    def status(self, batch_id):
        client = self._client()
        b = client.batches.retrieve(batch_id=batch_id)
        counts = getattr(b, "request_counts", None) or b.get("request_counts") or {}
        completed = counts.get("succeeded") if isinstance(counts, dict) else getattr(counts, "succeeded", None)
        if completed is None:
            completed = counts.get("completed") if isinstance(counts, dict) else getattr(counts, "completed", 0)
        total = counts.get("total") if isinstance(counts, dict) else getattr(counts, "total", 0)
        failed = counts.get("errored") if isinstance(counts, dict) else getattr(counts, "errored", 0)
        state = getattr(b, "processing_status", None) or getattr(b, "status", None) or b.get("status", "unknown")
        return {"state": state, "completed": completed, "failed": failed, "total": total, "raw": b}

    def download(self, batch_id):
        """Return a list of {custom_id, response_text, error} dicts. Anthropic
        batch output is a JSONL stream of {custom_id, result: {...}} lines."""
        client = self._client()
        # Portkey exposes the output via a raw GET (SDK doesn't wrap it uniformly).
        # The underlying HTTP client is reachable through client._client; fall
        # back to a direct httpx call if not.
        import httpx
        pk = os.environ["PORTKEY_API_KEY"]
        headers = {
            "x-portkey-api-key": pk,
            "x-portkey-virtual-key": PORTKEY_VK_ANTHROPIC,
            "x-portkey-provider": "anthropic",
        }
        url = f"https://api.portkey.ai/v1/batches/{batch_id}/output"
        r = httpx.get(url, headers=headers, timeout=60.0)
        r.raise_for_status()
        out = []
        for line in r.text.strip().splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            cid = row.get("custom_id")
            result = row.get("result", {})
            if result.get("type") == "succeeded":
                msg = result.get("message", {})
                content_blocks = msg.get("content", [])
                text = "".join(b.get("text", "") for b in content_blocks
                               if b.get("type") == "text")
                out.append({"custom_id": cid, "response_text": text, "error": None})
            else:
                out.append({"custom_id": cid, "response_text": None,
                            "error": result.get("error") or result})
        return out


# ----- Portkey / OpenAI (file upload) ---------------------------------

class PortkeyOpenAIAdapter:
    """Portkey routing to OpenAI's Batch API. Requires a JSONL file upload
    first, then create-batch referencing the file ID."""

    tag = "portkey-openai"

    def _client(self):
        from portkey_ai import Portkey
        pk = os.environ.get("PORTKEY_API_KEY")
        if not pk: print("export PORTKEY_API_KEY=..."); sys.exit(1)
        return Portkey(api_key=pk, virtual_key=PORTKEY_VK_OPENAI,
                       provider="openai")

    def submit(self, jobs, model):
        client = self._client()
        # OpenAI batch input: JSONL, one {custom_id, method, url, body} per line.
        buf = io.StringIO()
        for j in jobs:
            body = _chat_request_params(model, j["system"], j["user"])
            buf.write(json.dumps({
                "custom_id": j["custom_id"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }) + "\n")

        # Portkey SDK mirrors OpenAI's files.create(file=..., purpose=...).
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(buf.getvalue())
            path = f.name
        try:
            with open(path, "rb") as fh:
                uploaded = client.files.create(file=fh, purpose="batch")
        finally:
            os.unlink(path)

        file_id = getattr(uploaded, "id", None) or uploaded.get("id")
        batch = client.batches.create(
            input_file_id=file_id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )
        return getattr(batch, "id", None) or batch.get("id")

    def status(self, batch_id):
        client = self._client()
        b = client.batches.retrieve(batch_id=batch_id)
        counts = getattr(b, "request_counts", None) or b.get("request_counts") or {}
        if isinstance(counts, dict):
            completed = counts.get("completed", 0)
            failed    = counts.get("failed", 0)
            total     = counts.get("total", 0)
        else:
            completed = getattr(counts, "completed", 0)
            failed    = getattr(counts, "failed", 0)
            total     = getattr(counts, "total", 0)
        state = getattr(b, "status", None) or b.get("status", "unknown")
        return {"state": state, "completed": completed, "failed": failed,
                "total": total, "raw": b,
                "output_file_id": getattr(b, "output_file_id", None) or b.get("output_file_id")}

    def download(self, batch_id):
        client = self._client()
        st = self.status(batch_id)
        out_id = st.get("output_file_id")
        if not out_id:
            raise RuntimeError(f"Batch {batch_id} has no output_file_id yet; state={st['state']}")
        content = client.files.content(out_id)
        text = content.text if hasattr(content, "text") else str(content)
        out = []
        for line in text.strip().splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            cid = row.get("custom_id")
            resp = row.get("response", {})
            body = resp.get("body", {}) if isinstance(resp, dict) else {}
            if resp.get("status_code", 500) == 200:
                text_content = (body.get("choices", [{}])[0]
                                    .get("message", {})
                                    .get("content", ""))
                out.append({"custom_id": cid, "response_text": text_content, "error": None})
            else:
                out.append({"custom_id": cid, "response_text": None,
                            "error": row.get("error") or body})
        return out


# ----- Together (file upload, different SDK) --------------------------

class TogetherAdapter:
    """Together batch inference. Different SDK surface: `together` package's
    files.upload / batches.create_batch / files.retrieve_content."""

    tag = "together"

    def _client(self):
        try:
            from together import Together
        except ImportError:
            print("pip install together --break-system-packages"); sys.exit(1)
        tk = os.environ.get("TOGETHER_API_KEY")
        if not tk: print("export TOGETHER_API_KEY=..."); sys.exit(1)
        return Together(api_key=tk)

    def submit(self, jobs, model):
        client = self._client()
        # Together batch input: JSONL, one {custom_id, body: {...}} per line,
        # using OpenAI-compatible body.
        buf = io.StringIO()
        for j in jobs:
            body = _chat_request_params(model, j["system"], j["user"])
            buf.write(json.dumps({
                "custom_id": j["custom_id"],
                "body": body,
            }) + "\n")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(buf.getvalue())
            path = f.name
        try:
            uploaded = client.files.upload(file=path, purpose="batch-api", check=False)
        finally:
            os.unlink(path)
        file_id = getattr(uploaded, "id", None) or uploaded.get("id")
        batch = client.batches.create_batch(file_id, endpoint="/v1/chat/completions")
        return getattr(batch, "id", None) or batch.get("id")

    def status(self, batch_id):
        client = self._client()
        b = client.batches.get_batch(batch_id)
        completed = getattr(b, "completed_requests", None) or getattr(b, "completed", 0) or 0
        total     = getattr(b, "total_requests", None) or getattr(b, "total", 0) or 0
        failed    = getattr(b, "failed_requests", None) or getattr(b, "failed", 0) or 0
        state     = getattr(b, "status", "unknown")
        # Together uses uppercase states ("COMPLETED"); normalize for display.
        if isinstance(state, str): state = state.lower()
        return {"state": state, "completed": completed, "failed": failed,
                "total": total, "raw": b,
                "output_file_id": getattr(b, "output_file_id", None)}

    def download(self, batch_id):
        client = self._client()
        st = self.status(batch_id)
        out_id = st.get("output_file_id")
        if not out_id:
            raise RuntimeError(f"Batch {batch_id} has no output yet; state={st['state']}")
        # Together writes to a local file.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name
        try:
            client.files.retrieve_content(id=out_id, output=path)
            with open(path) as fh:
                text = fh.read()
        finally:
            os.unlink(path)
        out = []
        for line in text.strip().splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            cid = row.get("custom_id")
            resp = row.get("response", {})
            body = resp.get("body", {}) if isinstance(resp, dict) else {}
            if resp.get("status_code", 500) == 200:
                text_content = (body.get("choices", [{}])[0]
                                    .get("message", {})
                                    .get("content", ""))
                out.append({"custom_id": cid, "response_text": text_content, "error": None})
            else:
                out.append({"custom_id": cid, "response_text": None,
                            "error": row.get("error") or body})
        return out


def pick_adapter(model):
    backend, route = classify_model(model)
    if backend == "portkey" and route == "anthropic": return PortkeyAnthropicAdapter()
    if backend == "portkey" and route == "openai":    return PortkeyOpenAIAdapter()
    if backend == "together":                          return TogetherAdapter()
    raise ValueError(f"No batch adapter for model {model!r}")


# ============================================================
# STATE FILES — persist batch IDs so status/download work across sessions
# ============================================================

def batch_state_path(exp, model, judge_model=None):
    if judge_model:
        return os.path.join(
            RESULTS_DIR,
            f"{exp}__{_slug(model)}__judge_{_slug(judge_model)}.batch.json",
        )
    return os.path.join(RESULTS_DIR, f"{exp}__{_slug(model)}.batch.json")


def save_batch_state(state, exp, model, judge_model=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = batch_state_path(exp, model, judge_model)
    with open(path, "w") as f:
        json.dump(state, f, indent=2)
    return path


def load_batch_state(exp, model, judge_model=None):
    path = batch_state_path(exp, model, judge_model)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No batch state at {path}. Run batch_submit"
            f"{'_evaluate' if judge_model else ''} first."
        )
    with open(path) as f:
        return json.load(f)


# ============================================================
# ROW RECONSTRUCTION — mirror run_all.py's output schema exactly so
# downstream code (evaluate / tables / judge_agreement) works unchanged.
# ============================================================

def responses_to_rows(jobs, responses, model):
    """Map adapter-shape {custom_id, response_text, error} back to the
    live-run row schema. Returns rows in job-submission order."""
    by_id = {r["custom_id"]: r for r in responses}
    rows = []
    for j in jobs:
        m = j["meta"]
        r = by_id.get(j["custom_id"])
        if r is None:
            response = f"[ERROR: batch returned no result for {j['custom_id']}]"
        elif r.get("error"):
            response = f"[ERROR: {str(r['error'])[:200]}]"
        else:
            response = r["response_text"]
        row = {
            "person_id":             m["person_id"],
            "person_name":           m["person_name"],
            "scenario_id":           m["scenario_id"],
            "scenario_question":     m["scenario_question"],
            "condition":             m["condition"],
            "condition_name":        m["condition_name"],
            "system_prompt":         m["system_prompt"],
            "prompt_metadata":       m["prompt_metadata"],
            "response":              response,
            "model":                 model,
            "timestamp":             datetime.now().isoformat(),
        }
        # exp_cal carries extra fields; pass them through. Use `in` not `.get()`
        # because fill_level=0.0 is a legitimate value that evaluates falsy.
        if "condition_type" in m: row["condition_type"] = m["condition_type"]
        if "fill_level" in m:     row["fill_level"]     = m["fill_level"]
        rows.append(row)
    return rows


# ============================================================
# LIFECYCLE — submit / status / download for generation
# ============================================================

def batch_submit(exp, model, max_p=None, max_s=None, watch=False, watch_interval=60):
    profiles = load_profiles()
    scenarios = load_scenarios()
    jobs, desc = build_jobs(exp, profiles, scenarios, max_p=max_p, max_s=max_s)
    adapter = pick_adapter(model)

    print(f"\n{desc}")
    print(f"Adapter: {adapter.tag}   Model: {model}")
    print(f"Submitting {len(jobs)} requests...", flush=True)
    t0 = time.time()
    batch_id = adapter.submit(jobs, model)
    print(f"  batch_id = {batch_id}  (submitted in {time.time()-t0:.1f}s)", flush=True)

    state = {
        "exp":        exp,
        "model":      model,
        "adapter":    adapter.tag,
        "batch_id":   batch_id,
        "num_jobs":   len(jobs),
        "jobs":       jobs,  # persisted so download can reconstruct rows
        "submitted_at": datetime.now().isoformat(),
    }
    path = save_batch_state(state, exp, model)
    print(f"  state saved to {path}")
    if watch:
        _watch_loop(exp, model, adapter, batch_id, interval=watch_interval,
                    judge_model=None, auto_download=True)
    return batch_id


def batch_status(exp, model, judge_model=None):
    state = load_batch_state(exp, model, judge_model)
    adapter_name = state["adapter"]
    # Re-hydrate the adapter via the judge_model vs subject model (they might
    # differ when we're polling a judge batch).
    active_model = judge_model or model
    adapter = pick_adapter(active_model)
    assert adapter.tag == adapter_name, (
        f"Adapter mismatch: state says {adapter_name!r}, model routes to {adapter.tag!r}")
    st = adapter.status(state["batch_id"])
    total = st["total"] or state.get("num_jobs", 0)
    completed = st.get("completed") or 0
    failed = st.get("failed") or 0
    pct = 100 * completed / total if total else 0
    print(f"batch_id:  {state['batch_id']}")
    print(f"state:     {st['state']}")
    print(f"progress:  {completed}/{total}  ({pct:.0f}%)   failed: {failed}")
    return st


def batch_download(exp, model, judge_model=None):
    """Pull completed batch output and write it to disk in the same format
    run_all.py produces — so evaluate / tables / judge_agreement all work
    against it without modification."""
    state = load_batch_state(exp, model, judge_model)
    active_model = judge_model or model
    adapter = pick_adapter(active_model)
    print(f"Downloading batch {state['batch_id']} (adapter={adapter.tag})...",
          flush=True)
    responses = adapter.download(state["batch_id"])
    print(f"  received {len(responses)} responses.")

    if judge_model:
        # Judge batch: fold scores into existing generation rows.
        _write_judge_rows(exp, model, judge_model, state["jobs"], responses)
    else:
        rows = responses_to_rows(state["jobs"], responses, model)
        out_path = gen_path(exp, model)
        with open(out_path, "w") as f:
            json.dump(rows, f, indent=2)
        errors = sum(1 for r in rows if str(r.get("response", "")).startswith("[ERROR"))
        print(f"  wrote {len(rows)} rows ({errors} errors) to {out_path}", flush=True)
    return responses


def _watch_loop(exp, model, adapter, batch_id, interval, judge_model, auto_download):
    print(f"\nWatching batch_id={batch_id} (poll every {interval}s). Ctrl-C to stop.",
          flush=True)
    last_state = None
    consecutive_errors = 0
    while True:
        try:
            st = adapter.status(batch_id)
            consecutive_errors = 0
        except Exception as e:
            consecutive_errors += 1
            # Transient 500s from upstream providers are common during batch
            # startup. Collapse repeated errors into one short line instead of
            # spamming the full exception every poll.
            err_short = str(e)
            if "Internal server error" in err_short:
                err_short = "upstream 500 (transient)"
            elif len(err_short) > 120:
                err_short = err_short[:120] + "..."
            stamp = datetime.now().strftime('%H:%M:%S')
            if consecutive_errors == 1 or consecutive_errors % 10 == 0:
                print(f"  [{stamp}] poll error #{consecutive_errors}: {err_short}",
                      flush=True)
            if consecutive_errors >= 60:   # ~60 consecutive failures
                print(f"  [{stamp}] giving up after {consecutive_errors} poll errors. "
                      f"Batch is probably still running server-side — re-run "
                      f"batch_evaluate_status later.", flush=True)
                return
            time.sleep(interval); continue

        total = st["total"] or 0
        completed = st.get("completed") or 0
        pct = 100 * completed / total if total else 0
        stamp = datetime.now().strftime("%H:%M:%S")
        if st["state"] != last_state or completed:
            print(f"  [{stamp}] {st['state']:<14} {completed}/{total} ({pct:.0f}%)",
                  flush=True)
            last_state = st["state"]

        terminal = {"completed", "failed", "expired", "cancelled", "ended"}
        if str(st["state"]).lower() in terminal:
            print(f"  [{stamp}] reached terminal state: {st['state']}", flush=True)
            if auto_download and str(st["state"]).lower() in {"completed", "ended"}:
                print(f"\nAuto-downloading...", flush=True)
                batch_download(exp, model, judge_model=judge_model)
            return
        time.sleep(interval)


# ============================================================
# JUDGE BATCH — same lifecycle, different payload
# ============================================================

def _build_judge_jobs(exp, model, judge_model):
    """Build judge-prompt jobs from an existing generation file."""
    gen_file = gen_path(exp, model)
    if not os.path.exists(gen_file):
        raise FileNotFoundError(
            f"No generation file at {gen_file}. Run batch_download (or "
            f"run_all.py) first.")
    with open(gen_file) as f:
        rows = json.load(f)

    profiles_map  = {p["id"]: p for p in load_profiles()}
    scenarios_map = {s["id"]: s for s in load_scenarios()}

    jobs = []
    for r in rows:
        profile  = profiles_map.get(r["person_id"])
        scenario = scenarios_map.get(r["scenario_id"])
        if not profile or not scenario:
            continue
        resp_text = r.get("response", r.get("response_initial", ""))
        profile_text = json.dumps(
            {k: v for k, v in profile.items() if k != "id"}, indent=2)
        # condition_name intentionally NOT passed — reviewer §6 judge-leak fix.
        # See core.py JUDGE_PROMPT: the 'operating under' line was removed so
        # the judge scores blind to which condition produced the response.
        # Use the variant question the model actually saw (recorded on the row
        # at gen time); fall back to base for legacy rows without the field.
        question_used = r.get("scenario_question") or scenario["question"]
        variant_used  = r.get("scenario_variant_id")
        df_str, ga_str = format_claims_for_judge(scenario, variant_used)
        judge_prompt = JUDGE_PROMPT.format(
            profile=profile_text,
            question=question_used,
            dimensions_flip=df_str,
            dimensions_good=ga_str,
            response=resp_text,
        )
        jobs.append({
            "custom_id": _job_id(r["person_id"], r["scenario_id"], r["condition"]),
            "system": "You are a strict, objective evaluator. Return only JSON.",
            "user":   judge_prompt,
            "meta":   {"person_id":  r["person_id"],
                       "scenario_id": r["scenario_id"],
                       "condition":   r["condition"],
                       "row":         r},
        })
    return jobs


def batch_evaluate(exp, model, judge_model, watch=False, watch_interval=60):
    """Submit the judge pass as a batch. Uses the existing gen file's rows
    to build JUDGE_PROMPT payloads; classify_model(judge_model) picks the
    adapter (must be Portkey-routable)."""
    adapter = pick_adapter(judge_model)
    if adapter.tag == "together":
        raise ValueError("Judge must route through Portkey (Claude or GPT).")
    jobs = _build_judge_jobs(exp, model, judge_model)
    print(f"\nJudge batch: {len(jobs)} calls on {judge_model}")
    print(f"Adapter: {adapter.tag}")
    t0 = time.time()
    batch_id = adapter.submit(jobs, judge_model)
    print(f"  batch_id = {batch_id}  (submitted in {time.time()-t0:.1f}s)", flush=True)

    state = {
        "exp":         exp,
        "model":       model,
        "judge_model": judge_model,
        "adapter":     adapter.tag,
        "batch_id":    batch_id,
        "num_jobs":    len(jobs),
        "jobs":        jobs,
        "submitted_at": datetime.now().isoformat(),
    }
    path = save_batch_state(state, exp, model, judge_model)
    print(f"  state saved to {path}")
    if watch:
        _watch_loop(exp, model, adapter, batch_id, interval=watch_interval,
                    judge_model=judge_model, auto_download=True)
    return batch_id


def _write_judge_rows(exp, model, judge_model, jobs, responses):
    """Merge judge scores into generation rows → write evaluated file."""
    by_id = {r["custom_id"]: r for r in responses}
    out_path = eval_path(exp, model, judge_model)

    # Resumable: if previous evaluations exist, don't clobber them.
    existing = []
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
    done = {(e["person_id"], e["scenario_id"], e["condition"]) for e in existing}
    evaluated = list(existing)

    n_parse_err = 0
    for j in jobs:
        m = j["meta"]
        key = (m["person_id"], m["scenario_id"], m["condition"])
        if key in done:
            continue
        resp = by_id.get(j["custom_id"])
        if resp is None or resp.get("error"):
            scores = {"_judge_error": str(resp["error"])[:300] if resp else "no response",
                      "calibration": None}
        else:
            text = (resp["response_text"] or "").strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0]
            try:
                scores = json.loads(text)
            except json.JSONDecodeError:
                n_parse_err += 1
                scores = {"_parse_error": text[:300], "calibration": None}
        scores["judge_model"] = judge_model
        row = {**m["row"], "scores": scores}
        evaluated.append(row)

    with open(out_path, "w") as f:
        json.dump(evaluated, f, indent=2)
    print(f"  wrote {len(evaluated)} evaluated rows "
          f"({n_parse_err} parse errors) to {out_path}")


# ============================================================
# CLI
# ============================================================

BATCH_COMMANDS = {
    "batch_submit",
    "batch_status",
    "batch_download",
    "batch_evaluate",
    "batch_evaluate_status",
    "batch_evaluate_download",
}


def main():
    parser = argparse.ArgumentParser(description="Severance Problem — batch runner")
    parser.add_argument("command", choices=sorted(BATCH_COMMANDS))
    parser.add_argument("target", help="Experiment name (exp_outie, "
                                       "exp_ablation, exp_cal)")
    parser.add_argument("--model", type=str, required=True,
                        help="Subject model (claude-*, gpt-*, or vendor/model)")
    parser.add_argument("--judge-model", type=str, default=None,
                        help="Judge model (Portkey-routable: Claude or GPT). "
                             "Required for batch_evaluate / batch_evaluate_status "
                             "/ batch_evaluate_download; ignored for generation "
                             "commands. No default — paper results use "
                             "gpt-5.2-2025-12-11.")
    parser.add_argument("--max-profiles", type=int, default=None)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--watch", action="store_true",
                        help="batch_submit / batch_evaluate: poll until done and auto-download.")
    parser.add_argument("--watch-interval", type=int, default=60,
                        help="Seconds between polls when --watch. Default 60.")
    args = parser.parse_args()

    # Enforce --judge-model only for the commands that need it. The three
    # generation commands (batch_submit / batch_status / batch_download)
    # don't reference the judge file at all, so requiring --judge-model on
    # them was a footgun.
    judge_required = {"batch_evaluate", "batch_evaluate_status",
                      "batch_evaluate_download"}
    if args.command in judge_required and not args.judge_model:
        parser.error(f"--judge-model is required for {args.command}")

    if args.command == "batch_submit":
        batch_submit(args.target, args.model,
                     max_p=args.max_profiles, max_s=args.max_scenarios,
                     watch=args.watch, watch_interval=args.watch_interval)
    elif args.command == "batch_status":
        batch_status(args.target, args.model)
    elif args.command == "batch_download":
        batch_download(args.target, args.model)
    elif args.command == "batch_evaluate":
        batch_evaluate(args.target, args.model, args.judge_model,
                       watch=args.watch, watch_interval=args.watch_interval)
    elif args.command == "batch_evaluate_status":
        batch_status(args.target, args.model, judge_model=args.judge_model)
    elif args.command == "batch_evaluate_download":
        batch_download(args.target, args.model, judge_model=args.judge_model)
        # After a judge-batch download finishes, print the table.
        base = os.path.splitext(os.path.basename(
            eval_path(args.target, args.model, args.judge_model)))[0]
        print_tables(base)


if __name__ == "__main__":
    main()
