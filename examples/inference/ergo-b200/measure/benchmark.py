"""Open-loop task arrivals with sequential calls within each agent task."""
import asyncio
import hashlib
import json
from pathlib import Path
import random
import time
import uuid
import httpx
from scoring import client_check, summarize
from traffic import initial_prompt, continuation, tokenizer


# The two request formats the harness speaks. "sglang" is SGLang's native /generate (token ids in,
# meta_info.completion_tokens per chunk); "openai" is the OpenAI-compatible /v1/completions with token-id
# prompts and per-chunk usage, which vLLM serves. Both record the same fields, so the JSONL and the
# scoring do not depend on the engine.
APIS = ("sglang", "openai")
# ramp.py --rates default; e2e_check.py expects one measured file per rate.
DEFAULT_RATES = (0.25, 0.5, 1, 2, 4, 8)


def request_body(api, input_ids, output_tokens, rid=None, model=None):
    """(path, JSON body, headers) of one streamed call with greedy sampling and a fixed output length."""
    headers = {}
    if api == "sglang":
        path = "/generate"
        body = {"input_ids": input_ids, "sampling_params": {"temperature": 0.0, "max_new_tokens": output_tokens, "ignore_eos": True}, "stream": True}
        if rid is not None:
            # SGLang logs the body's rid on every lifecycle line (--log-requests) and the routers
            # pass it through unchanged; routers and proxies log X-Request-Id on their access lines.
            body["rid"] = rid
    elif api == "openai":
        if not model:
            raise ValueError("The openai API needs the served model name")
        path = "/v1/completions"
        # continuous_usage_stats puts the running completion_tokens on every chunk, the same count
        # SGLang's meta_info carries, so chunk gaps and TPOT are measured the same way.
        body = {"model": model, "prompt": input_ids, "max_tokens": output_tokens, "temperature": 0.0, "ignore_eos": True,
                "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        if rid is not None:
            # vLLM names the request cmpl-<X-Request-Id> (the header wins over the body's request_id)
            # and prints that name on its --enable-log-requests lines and in every chunk's id.
            body["request_id"] = rid
    else:
        raise ValueError(f"Unknown API {api!r}; expected one of {APIS}")
    if rid is not None:
        headers["X-Request-Id"] = rid
    return path, body, headers


def parse_event(api, event):
    """One streamed event as (completion tokens so far, text delta, cached prompt tokens, finish reason,
    engine-side request id, cumulative text); any of them None when the event does not carry it.
    SGLang streams the cumulative text, OpenAI-style servers stream deltas."""
    if api == "sglang":
        meta = event.get("meta_info", {})
        finish = meta.get("finish_reason") or {}
        return (meta.get("completion_tokens"), None, meta.get("cached_tokens"),
                finish.get("type") if isinstance(finish, dict) else finish, meta.get("id"), event.get("text"))
    usage = event.get("usage") or {}
    choices = event.get("choices") or []
    text = "".join(c.get("text") or "" for c in choices)
    finish = next((c.get("finish_reason") for c in choices if c.get("finish_reason")), None)
    details = usage.get("prompt_tokens_details") or {}
    engine_id = event.get("id")
    if isinstance(engine_id, str) and engine_id.startswith("cmpl-"):
        engine_id = engine_id[len("cmpl-"):]
    return usage.get("completion_tokens"), text, details.get("cached_tokens"), finish, engine_id, None


async def stream_request(client, url, input_ids, output_tokens, timeout_s, rid=None, api="sglang", model=None):
    started = time.perf_counter()
    # Wall-clock twins of the perf_counter marks, for joining with server logs.
    wall = {"actual_send_unix_s": time.time(), "first_token_unix_s": None}
    first = last_token = None
    first_count = 0
    text = ""
    cached = finish = engine_id = None
    done = False
    chunks = []
    result = {"ok": False, "input_tokens": len(input_ids), "output_tokens": 0}
    try:
        async with asyncio.timeout(timeout_s):
            path, body, headers = request_body(api, input_ids, output_tokens, rid, model)
            async with client.stream("POST", url.rstrip("/") + path, json=body, headers=headers) as response:
                result["http_status"] = response.status_code
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        done = True
                        break
                    event = json.loads(payload)
                    if "error" in event:
                        raise RuntimeError(str(event["error"]))
                    count, delta, event_cached, event_finish, event_id, full_text = parse_event(api, event)
                    cached = event_cached if event_cached is not None else cached
                    finish = event_finish or finish
                    engine_id = event_id or engine_id
                    if count is not None:
                        if count > result["output_tokens"]:
                            last_token = time.perf_counter()
                            chunks.append({"t_ms": (last_token - started) * 1000, "n": count - result["output_tokens"]})
                            if first is None:
                                first = last_token
                                first_count = count
                                wall["first_token_unix_s"] = time.time()
                        # The last count the server reported is the call's output, even if it is lower.
                        result["output_tokens"] = count
                    if full_text is not None:
                        text = full_text
                    elif delta:
                        text += delta
            if not done or first is None or result["output_tokens"] != output_tokens:
                raise RuntimeError("Incomplete stream or output length mismatch")
            if finish in ("abort", "error"):
                raise RuntimeError(f"finish_reason {finish}")
            result["ok"] = True
    except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    wall["end_unix_s"] = time.time()
    # Stream chunks can contain multiple tokens. Record that limitation explicitly.
    token_intervals = result["output_tokens"] - first_count
    result.update(ttft_ms=None if first is None else (first - started) * 1000,
                  tpot_ms=None if token_intervals <= 0 else (last_token - first) * 1000 / token_intervals,
                  latency_ms=(ended - started) * 1000, first_chunk_tokens=first_count,
                  cached_tokens=cached, text=text, engine_request_id=engine_id,
                  chunks=chunks if result["ok"] else [], rid=rid, **wall)
    return result


def api_kwargs(a):
    """stream_request keyword arguments for the API chosen on the command line (none for SGLang's default)."""
    api = getattr(a, "api", "sglang")
    return {} if api == "sglang" else {"api": api, "model": a.served_model_name}


async def run_rate(data, a, rate, phase, tok):
    # No concurrency semaphore: slower responses must not reduce the offered task arrival rate.
    rng = random.Random(a.seed)
    arrivals = []
    when = 0.0
    while when < a.duration_s:
        arrivals.append(when)
        when += rng.expovariate(rate)
    if len(arrivals) > a.max_tasks:
        raise ValueError("Raise --max-tasks deliberately or reduce rate/duration; no arrivals were sent")
    run_id = uuid.uuid4().hex
    nonce = f"{a.seed}:{phase}:{rate}:{run_id}"
    start = time.perf_counter()
    start_unix_s = time.time()
    records = []
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=None, max_keepalive_connections=512), trust_env=False) as client:
        async def task(index, arrival):
            await asyncio.sleep(max(0, start + arrival - time.perf_counter()))
            launch_lag = max(0, time.perf_counter() - start - arrival) * 1000
            item = data["tasks"][index % len(data["tasks"])]
            identity = f"{item['task_id']}-{index}"
            prompt = initial_prompt(tok, data["shape"], identity, nonce)
            overlap = None
            failed = False
            for turn in range(item["calls"]):
                # rid is unique per run, task and turn, so one grep of an engine or router log finds the call.
                row = {"task_id": identity, "turn_index": turn, "phase": phase, "sent": False, "ok": False, "client_launch_lag_ms": launch_lag, "prefix_overlap_fraction": overlap, "chunks": [],
                       "rid": f"{run_id[:12]}-{identity}-t{turn}", "scheduled_send_unix_s": None}
                if failed:
                    row["error"] = "Skipped after failed predecessor"
                elif len(prompt) + data["shape"]["output_tokens"] > a.context_length_tokens:
                    row["error"] = "Context budget exceeded"
                    failed = True
                else:
                    row["sent"] = True
                    # Turn 0 is due at its Poisson arrival; a later turn is due as soon as its
                    # predecessor (and the think time) is done.
                    row["scheduled_send_unix_s"] = start_unix_s + arrival if turn == 0 else time.time()
                    response = await stream_request(client, a.url, prompt, data["shape"]["output_tokens"], a.timeout_s, row["rid"], **api_kwargs(a))
                    answer = response.pop("text")
                    row.update(response)
                    if turn == 0 and row.get("ttft_ms") is not None:
                        row["ttft_ms"] += launch_lag
                    failed = not row["ok"]
                    if not failed and turn + 1 < item["calls"]:
                        try:
                            prompt, overlap = continuation(tok, data["shape"], prompt, answer, identity, turn + 1)
                        except ValueError as exc:
                            failed = True
                            row["continuation_error"] = str(exc)
                        await asyncio.sleep(data["shape"].get("tool_think_time_s", 0))
                records.append(row)
        await asyncio.gather(*(task(i, t) for i, t in enumerate(arrivals)))
    elapsed = max(a.duration_s, time.perf_counter() - start)
    summary = summarize(records, elapsed, a.gpus, a.ttft_slo_ms, a.tpot_slo_ms, a.attainment_fraction, rate, sum(r["sent"] for r in records) / elapsed)
    summary["offered_window_s"] = a.duration_s
    summary["offered_task_count"] = len(arrivals)
    client_check(summary, a.max_client_lag_ms)
    return {"metadata": {"architecture": a.architecture, "instance_type": a.instance_type, "region": a.region, "evidence_scope": a.evidence_scope, "model": data["model"], "model_revision": data["revision"], "shape": data["shape"], "traffic_sha256": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(), "phase": phase, "seed": a.seed, "run_nonce": nonce, "start_unix_s": start_unix_s, "arguments": vars(a)}, "summary": summary, "requests": records}


# One line per planned call in <rate>-measured.jsonl: the fields needed to join a call with the
# engine and router logs (rid, wall-clock times) without loading the full JSON. engine_request_id is the
# name the serving engine itself reported for the call (SGLang meta_info.id, vLLM's chunk id without
# "cmpl-"): it equals rid unless a proxy on the way replaced the X-Request-Id header. The JSON file
# stays the scoring input.
JSONL_FIELDS = ("rid", "engine_request_id", "task_id", "turn_index", "phase", "sent", "ok", "error", "http_status", "input_tokens",
                "output_tokens", "cached_tokens", "ttft_ms", "tpot_ms", "latency_ms", "client_launch_lag_ms",
                "scheduled_send_unix_s", "actual_send_unix_s", "first_token_unix_s", "end_unix_s")


def write_jsonl(path, result, rate):
    meta = result["metadata"]
    with path.open("w") as f:
        for r in result["requests"]:
            f.write(json.dumps({"offered_task_rate": rate, "architecture": meta["architecture"], "url": meta["arguments"].get("url"),
                                **{k: r.get(k) for k in JSONL_FIELDS}}) + "\n")


async def ramp(a):
    data = json.loads(Path(a.traffic).read_text())
    tok = tokenizer(data["model"], data["revision"])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    for rate in a.rates:
        if not a.skip_warmup:
            warm = await run_rate(data, a, rate, "warmup", tok)
            (out / f"{rate:g}-warmup.json").write_text(json.dumps(warm, indent=2))
        measured = await run_rate(data, a, rate, "measured", tok)
        (out / f"{rate:g}-measured.json").write_text(json.dumps(measured, indent=2))
        write_jsonl(out / f"{rate:g}-measured.jsonl", measured, rate)
        print(json.dumps({"metadata": measured["metadata"], "summary": measured["summary"]}), flush=True)
        if measured["summary"]["failed_or_skipped_calls"] / max(1, measured["summary"]["planned_calls"]) > a.stop_failure_fraction:
            print("Ramp stopped at configured failure fraction; failures remain in attainment denominator.", flush=True)
            break
