#!/usr/bin/env python3
"""Single-request (C=1) decode benchmark for an OpenAI-compatible SGLang server.

Suites:
  text     3 coding, 3 reasoning and 3 prose prompts, --max-tokens (default 1500).
  longctx  N-token haystacks built from real text in this repository: cold prefill
           rate, decode on the cached prefix, needle recall at spread depths.
  mm       two generated PNGs: turn 1 (cold) and turn 2 (cached prefix).

Sampling presets:
  greedy   temperature 0
  sampled  temperature 1.0, top_p 0.95, top_k 20
  default  no sampling parameters and no chat_template_kwargs (server defaults,
           thinking as the server sets it); this is what a chat client sees.

For greedy and sampled text/longctx requests the prompt is rendered with the
model's chat template and sent to /generate (thinking off for coding and prose,
on for reasoning), which is how the published numbers were measured; this needs
--model-dir and the transformers package of the server environment. Everything
else uses /v1/chat/completions.

tok/s = (completion_tokens - 1) / (time of last token - time of first token),
with completion_tokens as reported by the server. ms/round = (last - first) /
speculative verify rounds; accept = completion_tokens / verify rounds.
The prefix cache is flushed before each text request and each mm conversation.

Example:
  python scripts/pennyroyal/bench_decode.py --base-url http://127.0.0.1:8001 \\
    --model-dir /path/to/model --suite text --sampling greedy --runs 3 --out results/text_greedy.json
"""

import argparse
import base64
import json
import pathlib
import random
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

TEXT_PROMPTS = {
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
LONGCTX_ASKS = {
    "code": "\n\nNow, ignoring the documents above, write a complete Python implementation of a B-tree with insert, "
    "delete, range query and thorough unit tests. Output only code.",
    "prose": "\n\nNow, ignoring the documents above, write an original 1,000-word short story about a night ferry "
    "crossing in a storm. Literary prose, no lists.",
}
MM_TURNS = [
    "These are two screenshots from a small browser raycaster game: the first is the level map, the second is the "
    "player's view with the HUD along the bottom. Describe the map and the HUD layout in detail, then list every "
    "rendering or usability problem you can see.",
    "Now propose five concrete rendering and UX improvements, each with a TypeScript/WebGL implementation plan.",
]
NEEDLE_WORDS = ["AMBER", "BASALT", "CINDER", "DELTA", "EMBER", "FJORD", "GRANITE", "HALCYON", "IRIDIUM", "JUNIPER",
                "KESTREL", "LUMEN", "MERIDIAN", "NEBULA", "OBSIDIAN", "PERIDOT", "QUARRY", "RAVEN", "SEXTANT"]
PRESETS = {
    "greedy": {"temperature": 0.0},
    "sampled": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "default": None,
}


def http_json(base, path, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "ignore").strip()
    return json.loads(raw) if raw.startswith(("{", "[")) else raw


def flush(base):
    try:
        http_json(base, "/flush_cache", {})
    except Exception as exc:  # noqa: BLE001 -- a failed flush only weakens isolation
        print(f"warning: /flush_cache failed: {exc}", file=sys.stderr)


def stream_sse(base, path, payload, timeout=900):
    """POST a streaming request; return timings, the last JSON event and SGLang extras."""
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    last = usage = spec = finish = None
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if path == "/generate":
                has_token = obj.get("meta_info", {}).get("completion_tokens", 0) > 0
                if has_token:
                    text = [obj.get("text", "")]
            else:
                usage = obj.get("usage") or usage
                spec = (obj.get("sglext") or {}).get("spec_tokens_details") or spec
                choice = (obj.get("choices") or [{}])[0]
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                has_token = bool(piece)
                text.append(piece)
            if has_token:
                now = time.perf_counter()
                t_first = t_first or now
                t_last = now
            last = obj
    return {"t0": t0, "t_first": t_first, "t_last": t_last, "t_end": time.perf_counter(), "last": last,
            "usage": usage, "spec": spec, "finish": finish, "text": "".join(text)}


def measure(s, completion_tokens, prompt_tokens, cached_tokens, verify_rounds, finish):
    gen = (s["t_last"] - s["t_first"]) if s["t_first"] and s["t_last"] and s["t_last"] > s["t_first"] else None
    r = {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(s["t_first"] - s["t0"], 4) if s["t_first"] else None,
        "gen_s": round(gen, 4) if gen else None,
        "tok_s": round((completion_tokens - 1) / gen, 2) if gen and completion_tokens > 1 else None,
        "finish_reason": finish,
    }
    if verify_rounds:
        r["verify_rounds"] = verify_rounds
        r["accept"] = round(completion_tokens / verify_rounds, 3)
        r["ms_per_round"] = round(1000 * gen / verify_rounds, 3) if gen else None
    return r


class Client:
    def __init__(self, args):
        self.base = args.base_url.rstrip("/")
        self.model = args.model or http_json(self.base, "/v1/models")["data"][0]["id"]
        self.preset = args.sampling
        self._tok = None
        self._model_dir = args.model_dir

    def tokenizer(self):
        if self._tok is None:
            if not self._model_dir:
                raise SystemExit("--model-dir is required for greedy/sampled text and longctx runs")
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self._model_dir, trust_remote_code=True)
        return self._tok

    def request_params(self, thinking, max_tokens, preset=None, chat=False):
        preset = preset or self.preset
        if preset == "default":
            return {"endpoint": "/v1/chat/completions", "max_tokens": max_tokens}
        endpoint = "/v1/chat/completions" if chat else "/generate"
        return {"endpoint": endpoint, "sampling": PRESETS[preset], "enable_thinking": thinking, "max_tokens": max_tokens}

    def run(self, messages, thinking, max_tokens, preset=None, chat=False, timeout=900):
        params = self.request_params(thinking, max_tokens, preset, chat)
        if params["endpoint"] == "/generate":
            text = self.tokenizer().apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=thinking)
            sp = dict(params["sampling"], max_new_tokens=max_tokens)
            s = stream_sse(self.base, "/generate", {"text": text, "stream": True, "sampling_params": sp}, timeout)
            mi = s["last"].get("meta_info", {})
            finish = mi.get("finish_reason")
            r = measure(s, mi.get("completion_tokens", 0), mi.get("prompt_tokens", 0), mi.get("cached_tokens"),
                        mi.get("spec_verify_ct"), finish.get("type") if isinstance(finish, dict) else finish)
        else:
            payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}, "return_spec_tokens_details": True}
            if params.get("sampling") is not None:
                payload.update(params["sampling"])
                payload["chat_template_kwargs"] = {"enable_thinking": thinking}
            s = stream_sse(self.base, "/v1/chat/completions", payload, timeout)
            u = s["usage"] or {}
            spec = s["spec"] or {}
            r = measure(s, u.get("completion_tokens", 0), u.get("prompt_tokens", 0),
                        (u.get("prompt_tokens_details") or {}).get("cached_tokens"), spec.get("spec_verify_ct"), s["finish"])
        return r, s["text"], params


def summarize(rows):
    def span(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return None
        return {"median": round(statistics.median(vals), 3), "min": min(vals), "max": max(vals), "n": len(vals)}

    return {"tok_s": span("tok_s"), "ms_per_round": span("ms_per_round"), "accept": span("accept"),
            "completion_tokens": span("completion_tokens"),
            "finish_reasons": sorted({str(r.get("finish_reason")) for r in rows})}


def suite_text(c, args):
    rows, results = {}, {}
    for kind in args.kinds.split(","):
        thinking = kind == "reasoning"
        for pi, prompt in enumerate(TEXT_PROMPTS[kind]):
            for rep in range(args.runs):
                flush(c.base)
                r, _, params = c.run([{"role": "user", "content": prompt}], thinking, args.max_tokens)
                r.update(kind=kind, prompt_idx=pi, rep=rep)
                rows.setdefault(kind, []).append(r)
                print(json.dumps(r), flush=True)
        results[kind] = {"request": params, "summary": summarize(rows[kind])}
    return {"prompts": {k: TEXT_PROMPTS[k] for k in rows}, "rows": rows, "results": results}


def corpus(root, seed):
    files = sorted(p for p in root.rglob("*.md") if not any(part.startswith(".") for part in p.relative_to(root).parts))
    files += sorted((root / "python/sglang/srt").rglob("*.py"))
    random.Random(seed).shuffle(files)
    for p in files:
        text = p.read_text(errors="ignore")
        if len(text) > 400:
            yield str(p.relative_to(root)), f"\n\n===== FILE: {p.relative_to(root)} =====\n" + text


def build_haystack(tok, root, target, n_needles, seed):
    rnd = random.Random(seed)
    chunks, names, total = [], [], 0
    for name, chunk in corpus(root, seed):
        n = len(tok.encode(chunk, add_special_tokens=False))
        if total + n > target:
            if total > target - 3000:
                break
            continue
        chunks.append(chunk)
        names.append(name)
        total += n
    needles = []
    for k in range(n_needles):
        needles.append({"depth": round((k + 0.5) / n_needles, 3),
                        "code": f"{rnd.choice(NEEDLE_WORDS)}-{rnd.choice(NEEDLE_WORDS)}-{rnd.randint(1000, 9999)}",
                        "label": f"vault {chr(65 + k)}{rnd.randint(10, 99)}"})
    for nd in sorted(needles, key=lambda x: -x["depth"]):
        chunks.insert(int(nd["depth"] * len(chunks)),
                      f"\n\nSECURITY NOTE: the access code for {nd['label']} is {nd['code']}. Keep it confidential.\n\n")
    return "".join(chunks), needles, names


def suite_longctx(c, args):
    tok = c.tokenizer()
    out = {"target_tokens": args.context_tokens, "corpus_root": "<repo>", "haystacks": []}
    for si, seed in enumerate(int(x) for x in args.seeds.split(",")):
        hay, needles, names = build_haystack(tok, REPO_ROOT, args.context_tokens, args.needles, seed)
        flush(c.base)
        prime, _, _ = c.run([{"role": "user", "content": hay + "\n\nReply with the single word OK."}], False, 1,
                            preset="greedy")
        prime["prefill_tok_s"] = round(prime["prompt_tokens"] / prime["ttft_s"], 1) if prime["ttft_s"] else None
        hs = {"seed": seed, "files": len(names), "needles": needles, "cold_prefill": prime}
        print(json.dumps({"seed": seed, "cold_prefill": prime}), flush=True)
        recall = []
        for nd in needles:
            q = hay + f"\n\nQuestion: what is the access code for {nd['label']}? Reply with only the code."
            r, text, _ = c.run([{"role": "user", "content": q}], False, 24, preset="greedy")
            r.update(depth=nd["depth"], expected=nd["code"], passed=nd["code"] in text, answer=text.strip()[:60])
            recall.append(r)
            print(json.dumps(r), flush=True)
        hs["needle_results"] = recall
        hs["recall"] = f"{sum(r['passed'] for r in recall)}/{len(recall)}"
        if si == 0:
            for kind, ask in LONGCTX_ASKS.items():
                runs = []
                for rep in range(args.runs):
                    r, _, params = c.run([{"role": "user", "content": hay + ask}], False, args.longctx_max_tokens)
                    r["rep"] = rep
                    runs.append(r)
                    print(json.dumps({"kind": kind, **r}), flush=True)
                hs[f"{kind}_decode"] = {"request": params, "runs": runs,
                                        "note": "run 1 prefills the new suffix; summary uses runs 2..n (cached prefix)",
                                        "summary": summarize(runs[1:] or runs)}
        out["haystacks"].append(hs)
    return out


def png(width, height, pixel):
    rows = b"".join(b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(width)) for y in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def mm_images():
    level = ["################", "#..#.....#.....#", "#..#..E..#..K..#", "#.....##.......#", "###.#....#.###.#",
             "#...#.P..#...E.#", "#.###.####.#...#", "#.....#......#.#", "#..E..#..##....#", "################"]
    colors = {"#": (90, 90, 110), ".": (225, 220, 200), "E": (200, 40, 40), "K": (230, 200, 30), "P": (40, 120, 220)}

    def map_px(x, y):
        return colors[level[min(y // 32, 9)][min(x // 32, 15)]]

    def view_px(x, y):
        if y >= 300:  # HUD
            if 20 <= x < 180 and 320 <= y < 350:
                return (200, 30, 30) if x < 140 else (60, 20, 20)
            if 220 <= x < 380 and 320 <= y < 350:
                return (230, 190, 40) if x < 260 else (60, 50, 20)
            return (40, 40, 48)
        wall = 70 + 60 * abs(((x // 37) % 5) - 2)
        top = 150 - wall // 2
        if top <= y < 150 + wall // 2:
            shade = 160 - (x % 37) * 2
            return (shade, shade // 2, shade // 3)
        return (70, 110, 170) if y < 150 else (60, 55, 50)

    return [png(512, 320, map_px), png(512, 384, view_px)]


def suite_mm(c, args):
    images = [f"data:image/png;base64,{base64.b64encode(b).decode()}" for b in mm_images()]
    turns = {"turn1_cold": [], "turn2_cached": []}
    params = None
    for rep in range(args.runs):
        flush(c.base)
        content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
        messages = [{"role": "user", "content": content + [{"type": "text", "text": MM_TURNS[0]}]}]
        r1, text1, params = c.run(messages, False, args.mm_max_tokens, chat=True)
        r1["rep"] = rep
        turns["turn1_cold"].append(r1)
        print(json.dumps({"turn": 1, **r1}), flush=True)
        messages += [{"role": "assistant", "content": text1}, {"role": "user", "content": MM_TURNS[1]}]
        r2, _, _ = c.run(messages, False, args.mm_max_tokens, chat=True)
        r2["rep"] = rep
        turns["turn2_cached"].append(r2)
        print(json.dumps({"turn": 2, **r2}), flush=True)
    return {"images": ["512x320 level map PNG", "512x384 first-person view PNG with HUD"], "prompts": MM_TURNS,
            "request": params, "rows": turns, "results": {k: summarize(v) for k, v in turns.items()}}


def environment(base):
    env = {}
    try:
        info = http_json(base, "/server_info")
        keys = ("version", "model_path", "served_model_name", "speculative_algorithm", "speculative_num_steps",
                "speculative_num_draft_tokens", "context_length", "mem_fraction_static", "kv_cache_dtype",
                "max_total_num_tokens", "moe_runner_backend", "speculative_moe_runner_backend")
        env["server_info"] = {k: info.get(k) for k in keys}
    except Exception as exc:  # noqa: BLE001 -- record and continue
        env["server_info_error"] = str(exc)
    try:
        q = "name,driver_version,power.limit,clocks.max.sm"
        env["gpu"] = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                                    text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        env["gpu"] = None
    return env


def print_summary(suite, data):
    if suite == "longctx":
        for hs in data["haystacks"]:
            print(f"seed {hs['seed']}: prompt {hs['cold_prefill']['prompt_tokens']} tokens, cold prefill "
                  f"{hs['cold_prefill']['prefill_tok_s']} tok/s, needle recall {hs['recall']}")
            for kind in LONGCTX_ASKS:
                if f"{kind}_decode" in hs:
                    print(f"  {kind} cached decode: {json.dumps(hs[f'{kind}_decode']['summary'])}")
        return
    for row, res in data["results"].items():
        summary = res["summary"] if "summary" in res else res
        print(f"{row}: {json.dumps(summary)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default=None, help="served model name (default: first id from /v1/models)")
    ap.add_argument("--model-dir", default=None, help="model directory for the tokenizer (greedy/sampled text, longctx)")
    ap.add_argument("--suite", choices=["text", "longctx", "mm"], required=True)
    ap.add_argument("--sampling", choices=list(PRESETS), default="greedy")
    ap.add_argument("--runs", type=int, default=3, help="repetitions per prompt (text), decode runs (longctx), "
                    "conversations (mm)")
    ap.add_argument("--kinds", default="code,reasoning,prose")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--context-tokens", type=int, default=99000)
    ap.add_argument("--needles", type=int, default=10)
    ap.add_argument("--seeds", default="11,23", help="one haystack per seed")
    ap.add_argument("--longctx-max-tokens", type=int, default=1024)
    ap.add_argument("--mm-max-tokens", type=int, default=1024)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    c = Client(args)
    result = {"tool": "scripts/pennyroyal/bench_decode.py", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "suite": args.suite, "sampling": args.sampling, "sampling_params": PRESETS[args.sampling],
              "model": c.model, "args": {k: v for k, v in vars(args).items() if k not in ("out", "model_dir")},
              "environment": environment(c.base)}
    if not args.no_warmup:
        flush(c.base)
        c.run([{"role": "user", "content": "Write a Python function that reverses a linked list, with tests."}],
              False, 256, chat=args.suite == "mm")
    result["data"] = {"text": suite_text, "longctx": suite_longctx, "mm": suite_mm}[args.suite](c, args)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print_summary(args.suite, result["data"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
