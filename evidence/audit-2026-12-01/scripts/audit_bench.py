#!/usr/bin/env python3
"""Independent C=1 decode benchmark for the pennyroyal audit (stdlib + transformers tokenizer only).

Two modes:
  greedy  : native /generate SSE on chat-templated text, temperature 0, thinking off for code/prose,
            thinking on for reasoning. Reports post-first tok/s AND ms/round from meta_info.spec_verify_ct.
  default : /v1/chat/completions streaming with NO sampling params and NO chat_template_kwargs, i.e. what
            a hobbyist client sees (server default sampling, thinking in its default state).
tok/s = (completion_tokens - 1) / (t_last_token - t_first_token). Cache is flushed before every request.
"""
import argparse, json, statistics, sys, time, urllib.request

PROMPTS = {
    "code": [
        "Write a complete Python 3 module implementing a thread-safe LRU cache with per-entry TTL expiry, a background "
        "janitor thread, hit/miss statistics, and a decorator interface. Include full docstrings and a pytest test suite "
        "with at least ten tests. Output only the code.",
        "Implement in TypeScript a small in-memory relational query engine: tables with typed columns, a parser for "
        "SELECT ... FROM ... WHERE ... ORDER BY ... LIMIT, hash joins, and an executor. Include unit tests using a "
        "minimal hand-written test runner. Output only the code.",
        "Write a Go package implementing a token-bucket and a sliding-window-log rate limiter behind a common interface, "
        "an HTTP middleware that uses them keyed by client IP, Prometheus-style counters, and table-driven tests. "
        "Output only the code.",
    ],
    "reasoning": [
        "A warehouse has 7 robots that each need to visit a subset of 12 shelves; travel cost between shelves is the "
        "Manhattan distance on a 6x6 grid where shelf k sits at (k mod 6, k div 6). Explain step by step how you would "
        "find a minimum total-cost assignment, derive a lower bound, then work a concrete small example by hand.",
        "Prove or disprove: for every integer n >= 2 there exist primes p <= q with p + q = 2n for all 2n <= 100. "
        "Work through the cases systematically, then discuss why a general proof is hard and what partial results exist.",
        "Three friends split a restaurant bill using a rule where each pays proportional to the square root of what they "
        "ordered. Derive the general formula, show it is fair under two different fairness definitions or explain why "
        "not, and compute the split for orders of $18, $32, and $50.",
    ],
    "prose": [
        "Write an original 1,200-word short story about a lighthouse keeper on a sub-Antarctic island who begins "
        "receiving radio transmissions from a ship that sank forty years earlier. Rich sensory detail, no clichés, "
        "no headings or lists.",
        "Write a 1,200-word reflective essay on how the invention of refrigeration changed family life, city planning, "
        "and global agriculture in the twentieth century. Flowing paragraphs, concrete historical examples, no lists.",
        "Write a 1,200-word letter from a retired cartographer to her grandson explaining why maps always lie, using "
        "anecdotes from her career surveying river deltas. Warm, specific, literary; no headings or lists.",
    ],
}


def flush(base):
    try:
        urllib.request.urlopen(urllib.request.Request(base + "/flush_cache", data=b"{}", headers={"Content-Type": "application/json"}), timeout=60).read()
    except Exception as e:
        print("flush failed", e, file=sys.stderr)


def stream(base, path, payload, timeout=600):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    last = None
    events = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            has_tok = False
            if path == "/generate":
                has_tok = bool(obj.get("text") is not None and obj.get("meta_info", {}).get("completion_tokens", 0) > 0)
            else:
                ch = obj.get("choices") or []
                if ch:
                    d = ch[0].get("delta") or {}
                    has_tok = bool(d.get("content") or d.get("reasoning_content"))
            now = time.perf_counter()
            if has_tok:
                if t_first is None:
                    t_first = now
                t_last = now
                events += 1
            last = obj
    t_end = time.perf_counter()
    return t0, t_first, t_last, t_end, last, events


def run_one(base, tok, kind, prompt, mode, max_tokens, model):
    flush(base)
    if mode in ("greedy", "sampled"):
        think = kind == "reasoning"
        sp = {"temperature": 0.0, "max_new_tokens": max_tokens} if mode == "greedy" else {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_new_tokens": max_tokens}
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=think)
        payload = {"text": text, "stream": True, "sampling_params": sp}
        t0, tf, tl, te, last, ev = stream(base, "/generate", payload)
        mi = last.get("meta_info", {})
        ctok = mi.get("completion_tokens", 0)
        ptok = mi.get("prompt_tokens", 0)
        vct = mi.get("spec_verify_ct")
        fin = mi.get("finish_reason")
    else:
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                   "stream": True, "stream_options": {"include_usage": True}}
        t0, tf, tl, te, last, ev = stream(base, "/v1/chat/completions", payload)
        u = last.get("usage") or {}
        ctok = u.get("completion_tokens", 0)
        ptok = u.get("prompt_tokens", 0)
        vct = None
        fin = None
    gen = (tl - tf) if (tf and tl and tl > tf) else None
    r = {"kind": kind, "mode": mode, "prompt_tokens": ptok, "completion_tokens": ctok, "ttft_s": round(tf - t0, 4) if tf else None,
         "gen_s": round(gen, 4) if gen else None, "events": ev,
         "post_first_tps": round((ctok - 1) / gen, 2) if gen and ctok > 1 else None,
         "wall_tps": round(ctok / (te - t0), 2), "finish": fin}
    if vct:
        r["spec_verify_ct"] = vct
        r["accept_len"] = round(ctok / vct, 3)
        # first token comes from prefill; the vct verify rounds span t_first..t_last
        r["ms_per_round"] = round(1000 * gen / vct, 3) if gen else None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8002")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model", default="Qwen3.8-Flash-Next-PennyRoyal")
    ap.add_argument("--mode", choices=["greedy", "sampled", "default"], required=True)
    ap.add_argument("--kinds", default="code,reasoning,prose")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    # warmup (not recorded)
    run_one(a.base_url, tok, "code", "Write a Python function that reverses a linked list, with tests.", a.mode, 256, a.model)
    res = {"label": a.label, "mode": a.mode, "runs": []}
    for kind in a.kinds.split(","):
        for pi, p in enumerate(PROMPTS[kind]):
            for i in range(a.runs):
                r = run_one(a.base_url, tok, kind, p, a.mode, a.max_tokens, a.model)
                r["prompt_idx"] = pi
                r["rep"] = i
                res["runs"].append(r)
                print(json.dumps(r), flush=True)
    summ = {}
    for kind in a.kinds.split(","):
        rs = [r for r in res["runs"] if r["kind"] == kind and r["post_first_tps"]]
        tps = [r["post_first_tps"] for r in rs]
        s = {"n": len(tps), "median_tps": round(statistics.median(tps), 1), "min_tps": min(tps), "max_tps": max(tps),
             "median_completion_tokens": statistics.median(r["completion_tokens"] for r in rs)}
        mr = [r["ms_per_round"] for r in rs if r.get("ms_per_round")]
        if mr:
            s.update(median_ms_round=round(statistics.median(mr), 3), min_ms_round=min(mr), max_ms_round=max(mr),
                     median_accept=round(statistics.median(r["accept_len"] for r in rs), 3))
        summ[kind] = s
    res["summary"] = summ
    print(json.dumps(summ, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
