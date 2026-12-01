#!/usr/bin/env python3
"""Independent ~100K-context test: cold prefill rate, cached decode (code/prose), multi-needle recall.

Haystack = real, non-repeating text (markdown docs + python sources from the repo checkout), so MTP acceptance
is not inflated by a repeating corpus. Two haystacks (different file order / needle sets), each with N needles
at spread depths; every needle is queried separately on the cached prefix (greedy, thinking off).
"""
import argparse, json, pathlib, random, statistics, sys, time, urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from audit_bench import flush, stream  # noqa: E402

WORDS = ["AMBER", "BASALT", "CINDER", "DELTA", "EMBER", "FJORD", "GRANITE", "HALCYON", "IRIDIUM", "JUNIPER", "KESTREL",
         "LUMEN", "MERIDIAN", "NEBULA", "OBSIDIAN", "PERIDOT", "QUARRY", "RAVEN", "SEXTANT", "TUNDRA", "UMBRA", "VELLUM"]


def corpus(root, seed):
    files = sorted([p for p in root.rglob("*.md") if ".venv" not in p.parts] + [p for p in (root / "python/sglang/srt").rglob("*.py")])
    random.Random(seed).shuffle(files)
    for p in files:
        try:
            t = p.read_text(errors="ignore")
        except Exception:
            continue
        if len(t) > 400:
            yield f"\n\n===== FILE: {p.relative_to(root)} =====\n" + t


def build(tok, root, target, n_needles, seed):
    rnd = random.Random(seed)
    chunks, total = [], 0
    for c in corpus(root, seed):
        n = len(tok.encode(c, add_special_tokens=False))
        if total + n > target:
            if total > target - 3000:
                break
            continue
        chunks.append(c)
        total += n
    needles = []
    for k in range(n_needles):
        depth = (k + 0.5) / n_needles
        code = f"{rnd.choice(WORDS)}-{rnd.choice(WORDS)}-{rnd.randint(1000, 9999)}"
        label = f"vault {chr(65 + k)}{rnd.randint(10, 99)}"
        needles.append({"depth": round(depth, 3), "code": code, "label": label})
    # insert from the back so indices stay valid
    for nd in sorted(needles, key=lambda x: -x["depth"]):
        idx = int(nd["depth"] * len(chunks))
        chunks.insert(idx, f"\n\nSECURITY NOTE: the access code for {nd['label']} is {nd['code']}. Keep it confidential.\n\n")
    return "".join(chunks), needles


def gen(base, tok, user, max_new, think=False):
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=think)
    t0, tf, tl, te, last, ev = stream(base, "/generate", {"text": text, "stream": True, "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new}}, timeout=900)
    mi = last.get("meta_info", {})
    ctok = mi.get("completion_tokens", 0)
    g = (tl - tf) if (tf and tl and tl > tf) else None
    vct = mi.get("spec_verify_ct")
    return {"prompt_tokens": mi.get("prompt_tokens"), "cached_tokens": mi.get("cached_tokens"), "completion_tokens": ctok,
            "ttft_s": round(tf - t0, 3) if tf else round(te - t0, 3), "gen_s": round(g, 3) if g else None,
            "post_first_tps": round((ctok - 1) / g, 2) if g and ctok > 1 else None,
            "spec_verify_ct": vct, "ms_per_round": round(1000 * g / vct, 3) if g and vct else None,
            "accept_len": round(ctok / vct, 3) if vct else None, "text": last.get("text", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8002")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--target", type=int, default=99000)
    ap.add_argument("--needles", type=int, default=10)
    ap.add_argument("--seeds", default="11,23")
    ap.add_argument("--decode-runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    root = pathlib.Path(a.corpus_root)
    out = {"haystacks": []}
    for si, seed in enumerate(int(s) for s in a.seeds.split(",")):
        hay, needles = build(tok, root, a.target, a.needles, seed)
        flush(a.base_url)
        hs = {"seed": seed, "needles": needles}
        # cold prefill (prime): prefix + trivial question, 1 token
        prime = gen(a.base_url, tok, hay + "\n\nReply with the single word OK.", 1)
        prime["prefill_tps"] = round(prime["prompt_tokens"] / prime["ttft_s"], 1)
        prime.pop("text")
        hs["prime"] = prime
        print(json.dumps({"seed": seed, "prime": prime}), flush=True)
        res = []
        for nd in needles:
            q = hay + f"\n\nQuestion: what is the access code for {nd['label']}? Reply with only the code."
            r = gen(a.base_url, tok, q, 24)
            r["expected"] = nd["code"]
            r["depth"] = nd["depth"]
            r["passed"] = nd["code"] in r["text"]
            r["text"] = r["text"][:60]
            res.append(r)
            print(json.dumps(r), flush=True)
        hs["needle_results"] = res
        hs["recall"] = f"{sum(r['passed'] for r in res)}/{len(res)}"
        if si == 0:
            for kind, ask in (("code", "\n\nNow, ignoring the documents above, write a complete Python implementation of a "
                                       "B-tree with insert, delete, range query and thorough unit tests. Output only code."),
                              ("prose", "\n\nNow, ignoring the documents above, write an original 1,000-word short story about "
                                        "a night ferry crossing in a storm. Literary prose, no lists.")):
                runs = []
                for i in range(a.decode_runs):
                    r = gen(a.base_url, tok, hay + ask, 1024)
                    r.pop("text")
                    runs.append(r)
                    print(json.dumps({"kind": kind, **r}), flush=True)
                tps = [r["post_first_tps"] for r in runs[1:]] if len(runs) > 1 else [runs[0]["post_first_tps"]]
                hs[f"{kind}_decode"] = {"runs": runs, "note": "first run includes suffix prefill; summary uses runs 2..n (cached)",
                                        "median_tps_cached": statistics.median(tps), "min": min(tps), "max": max(tps),
                                        "median_ms_round": statistics.median(r["ms_per_round"] for r in runs[1:] or runs)}
        out["haystacks"].append(hs)
    print(json.dumps({"recall": [h["recall"] for h in out["haystacks"]],
                      "prefill_tps": [h["prime"]["prefill_tps"] for h in out["haystacks"]],
                      "code": {k: v for k, v in out["haystacks"][0]["code_decode"].items() if k != "runs"},
                      "prose": {k: v for k, v in out["haystacks"][0]["prose_decode"].items() if k != "runs"}}, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
