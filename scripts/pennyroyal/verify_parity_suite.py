#!/usr/bin/env python3
"""
SM120 Cross-Build Logprob Parity, Deep-Context, and Codegen Verification Suite for Qwen3.8-Flash-Next.

Lean (~3 min) regression harness for quality, multi-turn cache branching and
prefill/decode drift. It runs against one server and writes a result JSON. With
--golden it also diffs that result against a golden JSON, which is simply this
script's output from a reference server. The golden shipped in
evidence/parity/stock_penny317_golden.json was produced on stock Penny Royal
v3.1.7 (ed41c9dd0f) with the same flags as the optimized build. The numeric
thresholds were calibrated on stock-vs-stock run-to-run noise of an earlier
stock build (Pennyroyal v2.5.1, 286ca5c97d).

  Gate 1: Logprob parity at three prompt lengths labelled 1K, 8K and 48K
          (measured: 1,315, 10,910 and 68,390 tokens) - cold prefill teacher-forced on fixed
          reference tokens (the cross-build verdict), plus greedy MTP decode
          and a temp=1.0 MTP sample at 48K checked against their own prefill.
  Gate 2: 4-residue QSA >4.5K boundary parity (mod4=0,1,2,3) + needle.
  Gate 3: 6 chat turns with <think> stripped from history (~63K growing to
          ~70K tokens of JS context), covering tiny (M<=16) and chunked (>4096)
          extends on the cached Radix+Mamba tree, then a turn-7 warm-vs-cold
          logprob probe (~70K) + repetition detector.
  Gate 4: Smoke test, not a parity gate: one sampled (temp=0.7) single-file
          HTML/JS game, then node --check + repetition check. Its result varies
          run to run and is reported separately from the parity verdicts.
  Gate 5: Static grep of the SM120 CUDA sources for __ldg on dynamic buffers,
          plus a CPU/GPU unit check of _grouped_foreach_copy_.

Needs: a running server (default port 8001), transformers (tokenizer), node on
PATH (gate 4), torch (gate 5). Example:

  python scripts/pennyroyal/verify_parity_suite.py --base-url http://127.0.0.1:8001 \
    --source-dir . --model-dir /path/to/model --label optimized \
    --golden evidence/parity/stock_penny317_golden.json --out results/verify.json

The greedy "exact token match" count is informational only: two builds whose
logits differ by floating-point noise produce the same greedy text until the
first near-tie flips, after which positional matches fall to chance.
"""
import argparse
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

MODEL_DIR = os.environ.get("MODEL_DIR", "")
SERVED_MODEL = "Qwen3.8-Flash-Next-PennyRoyal"

# Fixed realistic raycaster / Doom-style JS reference continuation (~250 tokens)
REF_CODE_CONT = """function hasLineOfSight(map, x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  if (dist < 1e-6) return true;
  const rdx = dx / dist;
  const rdy = dy / dist;
  let mx = Math.floor(x0);
  let my = Math.floor(y0);
  const stepX = rdx < 0 ? -1 : 1;
  const stepY = rdy < 0 ? -1 : 1;
  const tDeltaX = rdx === 0 ? 1e30 : Math.abs(1.0 / rdx);
  const tDeltaY = rdy === 0 ? 1e30 : Math.abs(1.0 / rdy);
  let tMaxX = rdx < 0 ? (x0 - mx) * tDeltaX : (mx + 1.0 - x0) * tDeltaX;
  let tMaxY = rdy < 0 ? (y0 - my) * tDeltaY : (my + 1.0 - y0) * tDeltaY;
  for (let i = 0; i < 128; i++) {
    if (tMaxX < tMaxY) {
      if (tMaxX >= dist) return true;
      mx += stepX;
      tMaxX += tDeltaX;
    } else {
      if (tMaxY >= dist) return true;
      my += stepY;
      tMaxY += tDeltaY;
    }
    if (my < 0 || my >= map.length || mx < 0 || mx >= map[0].length) return false;
    if (map[my][mx] > 0) return false;
  }
  return false;
}
"""

JS_MODULE_TEMPLATE = """// Module {idx}: Sector renderer & entity state machine
export const SECTOR_{idx} = {{
  id: {idx},
  light: {light},
  ceiling: {ceil},
  floor: 0,
  walls: [{w0}, {w1}, {w2}, {w3}],
}};
export function stepEntity_{idx}(ent, dt, map) {{
  const nx = ent.x + ent.vx * dt;
  const ny = ent.y + ent.vy * dt;
  const gx = Math.floor(nx);
  const gy = Math.floor(ny);
  if (gy >= 0 && gy < map.length && gx >= 0 && gx < map[0].length && map[gy][gx] === 0) {{
    ent.x = nx;
    ent.y = ny;
  }} else {{
    ent.vx *= -0.5;
    ent.vy *= -0.5;
  }}
  ent.cooldown = Math.max(0, ent.cooldown - dt);
  return ent.x * 0.25 + ent.y * 0.75 + {idx};
}}
"""


def build_js_context(num_modules: int, start_idx: int = 0) -> str:
    parts = []
    for i in range(start_idx, start_idx + num_modules):
        parts.append(
            JS_MODULE_TEMPLATE.format(
                idx=i,
                light=round(0.3 + (i % 7) * 0.1, 2),
                ceil=2.5 + (i % 4) * 0.5,
                w0=(i % 3) + 1,
                w1=((i + 1) % 3) + 1,
                w2=((i + 2) % 3) + 1,
                w3=(i % 2),
            )
        )
    return "\n".join(parts)


def post(base: str, path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8").strip()
        return json.loads(raw) if raw else {}


def flush(base: str):
    req = urllib.request.Request(
        base + "/flush_cache",
        data=b"{}",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "ignore").strip()


def load_tokenizer():
    from transformers import AutoTokenizer
    if not MODEL_DIR:
        raise SystemExit("Pass --model-dir /path/to/model or set MODEL_DIR.")
    return AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)


def detect_degeneration(text: str) -> dict:
    """
    Detect real code/prose repetition loops (e.g. 'sy+=sy*0+sy;sy+=sy*0+sy')
    while ignoring harmless ASCII box-drawing / separator banners.
    """
    issues = []
    # Strip pure decorative divider lines (---, ===, ───, ═══, ***)
    clean_lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch(r"[\s/\*#\-\_=~─═•·+|:]+", s):
            continue
        clean_lines.append(s)

    uniq_ratio = (len(set(clean_lines)) / len(clean_lines)) if clean_lines else 1.0
    if len(clean_lines) >= 25 and uniq_ratio < 0.65:
        issues.append(f"low_unique_line_ratio={uniq_ratio:.3f} ({len(set(clean_lines))}/{len(clean_lines)})")

    # 1) Immediate cyclic phrase repeats >= 4 times (len 6..80, must contain alphanumeric)
    for m in re.finditer(r"(.{6,80}?)\1{3,}", text):
        pat = m.group(1)
        if not re.search(r"[A-Za-z0-9]", pat):
            continue
        if pat.strip() in {"0,", "1,", "0, ", "1, ", "null,", "true,", "false,"}:
            continue
        if re.fullmatch(r"[\d,\s\[\]]+", pat):
            continue
        issues.append(f"cyclic_repeat_4x:{pat[:48]!r}")
        if len(issues) >= 5:
            break

    # 2) Self-contradictory / stuck reasoning or code-garbage markers
    if re.search(r"(\w+\s*[+\-*/]?=\s*\w+\s*\*\s*0\s*[+\-]){2,}", text):
        issues.append("degenerate_arith_loop")

    # 3) Word/token 8-gram repeated >= 5 times
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
    if len(words) >= 80:
        counts = {}
        for i in range(len(words) - 7):
            ng = tuple(words[i : i + 8])
            counts[ng] = counts.get(ng, 0) + 1
        top_ng, top_c = max(counts.items(), key=lambda kv: kv[1])
        # Allow normal boilerplate up to 8x in long JS, flag extreme loops >= 12x
        if top_c >= 12:
            issues.append(f"word_8gram_loop:{top_c}x:{' '.join(top_ng)[:60]!r}")

    return {
        "ok": len(issues) == 0,
        "uniq_line_ratio": round(uniq_ratio, 4),
        "n_lines": len(clean_lines),
        "issues": issues,
    }


def logprob_stats(lps_a, lps_b):
    diffs = [abs(a - b) for a, b in zip(lps_a, lps_b) if a is not None and b is not None]
    if not diffs:
        return {"n": 0, "nll_a": 0.0, "nll_b": 0.0, "nll_delta": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    sd = sorted(diffs)
    n = len(sd)
    nll_a = -sum(a for a, b in zip(lps_a, lps_b) if a is not None and b is not None) / n
    nll_b = -sum(b for a, b in zip(lps_a, lps_b) if a is not None and b is not None) / n
    return {
        "n": n,
        "nll_a": round(nll_a, 5),
        "nll_b": round(nll_b, 5),
        "nll_delta": round(abs(nll_a - nll_b), 5),
        "mean": round(sum(sd) / n, 5),
        "p50": round(sd[n // 2], 5),
        "p95": round(sd[min(n - 1, int(0.95 * n))], 5),
        "p99": round(sd[min(n - 1, int(0.99 * n))], 5),
        "max": round(sd[-1], 5),
    }


def teacher_force_ids(base: str, prompt_ids: list, cont_ids: list):
    flush(base)
    full_ids = prompt_ids + cont_ids
    resp = post(base, "/generate", {
        "input_ids": full_ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
        "return_logprob": True,
        "logprob_start_len": max(0, len(prompt_ids) - 2),
    })
    tail = resp["meta_info"]["input_token_logprobs"][-len(cont_ids):]
    pf_ids = [x[1] for x in tail]
    pf_lps = [x[0] for x in tail]
    id_matches = sum(1 for a, b in zip(cont_ids, pf_ids) if a == b)
    return pf_ids, pf_lps, id_matches


def run_gate1_parity(base: str, tok) -> dict:
    print("\n=== GATE 1: Cross-Build Logprob Parity (1K / 8K / 48K) ===", flush=True)
    cont_ids = tok.encode(REF_CODE_CONT, add_special_tokens=False)
    # Use ~5, ~42, ~260 modules for ~1K, ~8K, ~48K tokens
    cases = [
        ("short_1k", 5),
        ("mid_8k", 42),
        ("long_48k", 260),
    ]
    out = {}
    for name, nmod in cases:
        prompt = (
            "// Mobile Doom-style raycaster codebase\n"
            + build_js_context(nmod, start_idx=0)
            + "\n// Write a clean DDA line-of-sight function hasLineOfSight(map, x0, y0, x1, y1):\n"
        )
        prompt_ids = tok.encode(prompt, add_special_tokens=False)

        # 1A: Cold-prefill teacher-forcing on FIXED reference continuation
        pf_ids, pf_ref_lps, pf_id_m = teacher_force_ids(base, prompt_ids, cont_ids)
        assert pf_id_m == len(cont_ids), f"{name} ref teacher-force id mismatch {pf_id_m}/{len(cont_ids)}"
        ref_nll = round(-sum(pf_ref_lps) / len(pf_ref_lps), 5)

        # 1B: Greedy MTP decode (256 tokens) + self cold-prefill check
        flush(base)
        gen = post(base, "/generate", {
            "input_ids": prompt_ids,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 256},
            "return_logprob": True,
        })
        meta = gen["meta_info"]
        mtp_out_lp = meta["output_token_logprobs"]
        gen_ids = [x[1] for x in mtp_out_lp]
        gen_lps = [x[0] for x in mtp_out_lp]
        acc = meta.get("spec_accept_length") or 0.0

        _, self_pf_lps, self_m = teacher_force_ids(base, prompt_ids, gen_ids)
        self_stats = logprob_stats(gen_lps, self_pf_lps)
        rep = detect_degeneration(gen["text"])

        rec = {
            "prompt_tokens": len(prompt_ids),
            "ref_tokens": len(cont_ids),
            "ref_nll": ref_nll,
            "ref_ids": cont_ids,
            "ref_pf_lps": [round(x, 6) for x in pf_ref_lps],
            "mtp_greedy_ids": gen_ids,
            "mtp_greedy_lps": [round(x, 6) for x in gen_lps],
            "mtp_accept_len": round(acc, 3),
            "mtp_vs_self_pf": self_stats,
            "mtp_rep": rep,
        }
        print(
            f"  [{name:8s}] prompt={len(prompt_ids):5d} ref_NLL={ref_nll:.5f} | "
            f"MTP acc={acc:.2f} vs_self_pf |ΔNLL|={self_stats['nll_delta']:.5f} "
            f"mean={self_stats['mean']:.5f} p99={self_stats['p99']:.5f} max={self_stats['max']:.5f} rep_ok={rep['ok']}",
            flush=True,
        )

        # 1C: At 48K, also test low-acceptance production sampling (temp=1.0, top_p=0.95, top_k=20)
        if name == "long_48k":
            flush(base)
            gen_s = post(base, "/generate", {
                "input_ids": prompt_ids,
                "sampling_params": {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "max_new_tokens": 512,
                    "sampling_seed": 777,
                    "ignore_eos": True,
                },
                "return_logprob": True,
            })
            meta_s = gen_s["meta_info"]
            s_out = meta_s["output_token_logprobs"]
            s_ids = [x[1] for x in s_out]
            s_lps = [x[0] for x in s_out]
            s_acc = meta_s.get("spec_accept_length") or 0.0
            _, s_pf_lps, s_m = teacher_force_ids(base, prompt_ids, s_ids)
            s_stats = logprob_stats(s_lps, s_pf_lps)
            s_rep = detect_degeneration(gen_s["text"])
            # Quarterly drift check
            q = max(1, len(s_lps) // 4)
            q_means = [
                round(sum(abs(a - b) for a, b in zip(s_lps[i*q:(i+1)*q], s_pf_lps[i*q:(i+1)*q])) / q, 5)
                for i in range(4)
            ]
            rec["low_acc_sample"] = {
                "gen_tokens": len(s_ids),
                "id_matches": s_m,
                "accept_len": round(s_acc, 3),
                "vs_self_pf": s_stats,
                "q_means": q_means,
                "rep": s_rep,
            }
            print(
                f"  [48k_t1.0] tok={len(s_ids)} acc={s_acc:.2f} vs_self_pf |ΔNLL|={s_stats['nll_delta']:.5f} "
                f"mean={s_stats['mean']:.5f} p99={s_stats['p99']:.5f} max={s_stats['max']:.5f} "
                f"q={q_means} rep_ok={s_rep['ok']}",
                flush=True,
            )
        out[name] = rec
    return out


def run_gate2_qsa4k(base: str, tok) -> dict:
    print("\n=== GATE 2: 4-Residue QSA >4.5K Parity + Needle ===", flush=True)
    filler = (
        "In distributed systems engineering, careful instrumentation of tail latency, "
        "memory bandwidth saturation, cache line alignment, and asynchronous I/O queues "
        "prevents subtle throughput regressions under concurrent load. "
    )
    haystack = (
        (filler * 25)
        + "\nCRITICAL ARCHIVE RECORD: The secret verification passphrase is ORBITAL-QUARTZ-4918. Remember this exact code.\n"
        + (filler * 140)
    )
    flush(base)
    resp = post(base, "/v1/chat/completions", {
        "model": SERVED_MODEL,
        "messages": [
            {"role": "user", "content": haystack + "\nQuestion: What is the exact secret verification passphrase stated in the CRITICAL ARCHIVE RECORD? Reply with ONLY the passphrase."}
        ],
        "temperature": 0.0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    needle_out = resp["choices"][0]["message"]["content"].strip()
    needle_ok = "ORBITAL-QUARTZ-4918" in needle_out
    print(f"  [NEEDLE] ok={needle_ok} prompt={resp['usage']['prompt_tokens']} out={needle_out!r}", flush=True)

    residues = []
    for pad_words in [0, 1, 2, 3]:
        pad = " alpha" * pad_words
        prompt_4k = (
            "Technical Monograph on Blackwell SM120 Architecture and Sparse Attention Indexing:" + pad + "\n"
            + (filler * 135)
            + "\nNow write a detailed step-by-step explanation of why ring-buffer sizing matters for straddling 4-token compression groups:\n"
        )
        p_ids = tok.encode(prompt_4k, add_special_tokens=False)
        flush(base)
        gen = post(base, "/generate", {
            "input_ids": p_ids,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 192},
            "return_logprob": True,
        })
        meta = gen["meta_info"]
        out_lp = meta["output_token_logprobs"]
        out_ids = [x[1] for x in out_lp]
        mtp_lps = [x[0] for x in out_lp]
        acc = meta.get("spec_accept_length") or 0.0

        _, pf_lps, id_m = teacher_force_ids(base, p_ids, out_ids)
        st = logprob_stats(mtp_lps, pf_lps)
        rec = {
            "pad": pad_words,
            "prompt_tokens": len(p_ids),
            "mod4": len(p_ids) % 4,
            "id_matches": id_m,
            "gen_tokens": len(out_ids),
            "accept_len": round(acc, 3),
            "stats": st,
            "out_ids": out_ids,
            "mtp_lps": [round(x, 6) for x in mtp_lps],
        }
        residues.append(rec)
        print(
            f"  [mod4={rec['mod4']}] prompt={len(p_ids)} acc={acc:.2f} |ΔNLL|={st['nll_delta']:.5f} "
            f"mean={st['mean']:.5f} p95={st['p95']:.5f} p99={st['p99']:.5f} max={st['max']:.5f}",
            flush=True,
        )
    return {"needle_ok": needle_ok, "needle_out": needle_out, "residues": residues}


def run_gate3_multiturn_branching(base: str, tok) -> dict:
    print("\n=== GATE 3: 6-Turn <think>-Stripping Radix+Mamba Branching + Turn-7 Probe (~63K-70K) ===", flush=True)
    flush(base)
    base_code = build_js_context(240, start_idx=0)  # ~44K tokens
    extra_chunk = build_js_context(26, start_idx=240)  # ~4.8K tokens (>4096 chunked prefill!)

    turn_prompts = [
        f"Here is our mobile raycaster codebase:\n```js\n{base_code}\n```\nBriefly summarize the entity stepping architecture and identify one potential bug.",
        "Good. Keep going.",  # Tiny M<=16 extend!
        "Now design a clean DDA line-of-sight function `los(x0, y0, x1, y1)` using `stepX`, `stepY`, `tMaxX`, `tMaxY`. Show the exact JS code.",
        f"Here are 26 more sector modules to integrate:\n```js\n{extra_chunk}\n```\nConfirm how `los()` interacts with these sectors.",  # >4096 chunked prefill on cached Mamba state!
        "Check your `los()` loop for any `sy += sy` or off-by-one wall clipping bugs and tighten it.",
        "Output ONLY the final corrected JavaScript function `function los(map, x0, y0, x1, y1) { ... }` with no extra commentary.",
    ]

    messages = []
    turn_logs = []
    final_prompt_text = None
    final_gen_text = None

    for idx, user_msg in enumerate(turn_prompts, start=1):
        messages.append({"role": "user", "content": user_msg})
        # Use /v1/chat/completions with production sampling
        resp = post(base, "/v1/chat/completions", {
            "model": SERVED_MODEL,
            "messages": messages,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 512,
            "seed": 300 + idx,
            "chat_template_kwargs": {"enable_thinking": True},
        })
        choice = resp["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        usage = resp.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        full_out = (reasoning + "\n" + content).strip()
        rep = detect_degeneration(full_out)

        # Strip <think> from history, as agent clients do when resending a conversation.
        visible = content.strip() if content.strip() else "Acknowledged; continuing implementation."
        messages.append({"role": "assistant", "content": visible})

        tlog = {
            "turn": idx,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "cached_tokens": cached,
            "completion_tokens": usage.get("completion_tokens", 0),
            "finish_reason": choice.get("finish_reason"),
            "has_reasoning": bool(reasoning),
            "rep": rep,
        }
        turn_logs.append(tlog)
        print(
            f"  [Turn {idx}] prompt={tlog['prompt_tokens']:5d} cached={cached:5d} "
            f"out={tlog['completion_tokens']:3d} fin={tlog['finish_reason']} rep_ok={rep['ok']} issues={rep['issues']}",
            flush=True,
        )

    # Final Turn-7 teacher-forcing parity check on top of the 6-turn branched cache!
    # Build raw prompt with chat template so we can call /generate with return_logprob=True
    messages.append({"role": "user", "content": "Rewrite `los(map, x0, y0, x1, y1)` once more with inline comments on every branch."})
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    p_ids = tok.encode(rendered, add_special_tokens=False)
    # DO NOT FLUSH before this generate so it runs warm on the branched Radix+Mamba tree!
    gen_warm = post(base, "/generate", {
        "input_ids": p_ids,
        "sampling_params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_new_tokens": 256, "sampling_seed": 399},
        "return_logprob": True,
    })
    meta_w = gen_warm["meta_info"]
    w_out = meta_w["output_token_logprobs"]
    w_ids = [x[1] for x in w_out]
    w_lps = [x[0] for x in w_out]
    w_cached = meta_w.get("cached_tokens", 0)
    w_acc = meta_w.get("spec_accept_length") or 0.0
    w_rep = detect_degeneration(gen_warm["text"])

    # Now FLUSH and teacher-force cold!
    _, pf_lps, id_m = teacher_force_ids(base, p_ids, w_ids)
    w_stats = logprob_stats(w_lps, pf_lps)
    print(
        f"  [Turn 7 WARM->COLD PARITY] prompt={len(p_ids)} cached={w_cached} acc={w_acc:.2f} "
        f"|ΔNLL|={w_stats['nll_delta']:.5f} mean={w_stats['mean']:.5f} p99={w_stats['p99']:.5f} "
        f"max={w_stats['max']:.5f} rep_ok={w_rep['ok']}",
        flush=True,
    )
    return {
        "turns": turn_logs,
        "turn7_warm_vs_cold": {
            "prompt_tokens": len(p_ids),
            "cached_tokens": w_cached,
            "gen_tokens": len(w_ids),
            "id_matches": id_m,
            "accept_len": round(w_acc, 3),
            "stats": w_stats,
            "rep": w_rep,
        },
    }


def run_gate4_doom_codegen(base: str) -> dict:
    print("\n=== GATE 4 (smoke test, sampled, not a parity gate): HTML/JS Codegen + node --check ===", flush=True)
    flush(base)
    prompt = (
        "Build a compact, playable mobile Doom-style raycaster game for a phone browser "
        "in a single self-contained HTML file with zero external dependencies. "
        "Use minimal CSS (under 15 lines) and concise JS (under 160 lines total) including a 2D map, "
        "a DDA line-of-sight `los()` function, raycast walls on `<canvas>`, touch controls, enemies, "
        "and a `requestAnimationFrame` loop. Output ONLY the complete HTML file ending with `</html>`."
    )
    t0 = time.perf_counter()
    resp = post(base, "/v1/chat/completions", {
        "model": SERVED_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 6144,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=300)
    dt = time.perf_counter() - t0
    choice = resp["choices"][0]
    text = choice["message"].get("content") or ""
    usage = resp.get("usage") or {}
    ctok = usage.get("completion_tokens", 0)
    fin = choice.get("finish_reason")
    rep = detect_degeneration(text)

    # Extract script block(s) and verify syntax with node --check
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", text, flags=re.DOTALL | re.IGNORECASE)
    js_code = "\n".join(scripts).strip()
    node_ok = False
    node_err = ""
    if js_code:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(js_code)
            tf_path = tf.name
        try:
            proc = subprocess.run(["node", "--check", tf_path], capture_output=True, text=True, timeout=15)
            node_ok = proc.returncode == 0
            node_err = (proc.stderr or proc.stdout).strip()[:300]
        finally:
            os.unlink(tf_path)
    else:
        node_err = "no <script>...</script> block found"

    has_canvas = "<canvas" in text.lower()
    has_loop = ("requestanimationframe" in text.lower()) or ("setinterval" in text.lower())
    print(
        f"  [DOOM HTML] tok={ctok} ({ctok/max(dt,1e-3):.1f} tok/s) fin={fin} "
        f"canvas={has_canvas} loop={has_loop} node_ok={node_ok} rep_ok={rep['ok']} "
        f"issues={rep['issues']} err={node_err!r}",
        flush=True,
    )
    return {
        "completion_tokens": ctok,
        "wall_s": round(dt, 2),
        "finish_reason": fin,
        "has_canvas": has_canvas,
        "has_loop": has_loop,
        "js_chars": len(js_code),
        "node_ok": node_ok,
        "node_err": node_err,
        "rep": rep,
    }


def run_gate5_static_cuda_audit(source_dir: str) -> dict:
    print("\n=== GATE 5: Static SM120 CUDA __ldg Coherence Audit ===", flush=True)
    csrc = pathlib.Path(source_dir) / "python/sglang/kernels/jit/csrc"
    if not csrc.exists():
        return {"ok": True, "findings": [], "note": "csrc not found"}

    # Dynamic activation pointer names that MUST NOT be loaded via __ldg (non-coherent RO cache)
    # inside CUDA-graph-reused buffers or PDL overlap windows.
    dynamic_pat = re.compile(
        r"__ldg\s*\(\s*(?:&|\()?\s*(?:reinterpret_cast<[^>]+>\s*\(\s*)?"
        r"(?:params\.)?"
        r"(alpha|residual|r_ptr|y_ptr|xm|x_kt|x_ptr|x_row|x_in|inp|hidden|state|conv|out|score|logits|"
        r"h_ptr|s_ptr|rk|a_ptr|b_ptr|k_src|v_src|src|index_ptr|req_row|idx_row|k_buf|v_buf|"
        r"topk_ids|topk_weights|ids_m|wts_m|inter_s)\b"
    )
    findings = []
    for f in sorted(csrc.rglob("*.cuh")):
        rel = str(f.relative_to(source_dir))
        try:
            lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for lineno, ln in enumerate(lines, start=1):
            code = ln.split("//", 1)[0]
            if "__ldg(" not in code:
                continue
            m = dynamic_pat.search(code)
            if m:
                findings.append({"file": rel, "line": lineno, "var": m.group(1), "code": code.strip()[:120]})

    print(f"  [STATIC AUDIT] dynamic __ldg findings={len(findings)}", flush=True)
    for item in findings[:12]:
        print(f"    ! {item['file']}:{item['line']} ({item['var']}): {item['code']}", flush=True)
    # Unit-test _grouped_foreach_copy_ in both cuda_graph_buffer_registry.py and buffers.py
    # for contiguous + non-contiguous dst + non-contiguous src views!
    copy_ok = True
    copy_err = ""
    try:
        import importlib.util, torch
        for rel_mod in (
            "python/sglang/srt/model_executor/cuda_graph_buffer_registry.py",
            "python/sglang/srt/model_executor/runner_utils/buffers.py",
        ):
            fp = pathlib.Path(source_dir) / rel_mod
            if not fp.exists():
                continue
            code = fp.read_text()
            if "def _grouped_foreach_copy_" not in code:
                continue
            # Extract and run _grouped_foreach_copy_ directly with torch
            ns = {"torch": torch, "List": list, "Dict": dict, "Tuple": tuple}
            m = re.search(r"(_has_foreach_copy\s*=.*?\n\ndef _grouped_foreach_copy_.*?)(?=\n(?:@|class |def ))", code, re.S)
            if not m:
                continue
            exec(m.group(1), ns)
            fn = ns["_grouped_foreach_copy_"]
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            # Case 1: non-contiguous dst (mrope_positions[:, :4])
            dst_full = torch.zeros((3, 128), dtype=torch.int64, device=dev)
            src_c = torch.arange(12, dtype=torch.int64, device=dev).reshape(3, 4)
            # Case 2: non-contiguous src (stride=(3,))
            dst_c = torch.zeros((4,), dtype=torch.int64, device=dev)
            src_nc = torch.arange(12, dtype=torch.int64, device=dev)[::3]
            # Case 3: contiguous pair alongside non-contig pairs
            dst_ok = torch.zeros((4,), dtype=torch.int64, device=dev)
            src_ok = torch.tensor([10, 20, 30, 40], dtype=torch.int64, device=dev)
            fn([dst_full[:, :4], dst_c, dst_ok], [src_c, src_nc, src_ok])
            if not (torch.equal(dst_full[:, :4], src_c) and torch.equal(dst_c, src_nc) and torch.equal(dst_ok, src_ok)):
                copy_ok = False
                copy_err = f"{rel_mod}: _grouped_foreach_copy_ dropped non-contiguous copy!"
                break
    except Exception as exc:
        copy_ok = False
        copy_err = f"foreach_copy unit test error: {exc}"
    print(f"  [FOREACH_COPY TEST] ok={copy_ok} err={copy_err!r}", flush=True)
    return {
        "ok": len(findings) == 0 and copy_ok,
        "count": len(findings),
        "findings": findings,
        "foreach_copy_ok": copy_ok,
        "foreach_copy_err": copy_err,
    }


def evaluate_self_gates(res: dict) -> list:
    failures = []
    g1 = res["gate1"]
    # Stock 286ca5c97d baseline self-parity: short_1k |ΔNLL|<=0.068, mid/long <=0.021, 48k_t1.0 mean<=0.090
    for name in ("short_1k", "mid_8k", "long_48k"):
        st = g1[name]["mtp_vs_self_pf"]
        lim_nll = 0.075 if name == "short_1k" else 0.035
        lim_mean = 0.14 if name == "short_1k" else 0.07
        if st["nll_delta"] > lim_nll:
            failures.append(f"G1:{name} mtp_vs_self |ΔNLL|={st['nll_delta']} > {lim_nll}")
        if st["mean"] > lim_mean:
            failures.append(f"G1:{name} mtp_vs_self mean|Δlp|={st['mean']} > {lim_mean}")
        if not g1[name]["mtp_rep"]["ok"]:
            failures.append(f"G1:{name} rep={g1[name]['mtp_rep']['issues']}")
    s48 = g1["long_48k"]["low_acc_sample"]
    if s48["vs_self_pf"]["nll_delta"] > 0.030:
        failures.append(f"G1:48k_t1.0 |ΔNLL|={s48['vs_self_pf']['nll_delta']} > 0.030")
    if s48["vs_self_pf"]["mean"] > 0.10:
        failures.append(f"G1:48k_t1.0 mean|Δlp|={s48['vs_self_pf']['mean']} > 0.10")
    if not s48["rep"]["ok"]:
        failures.append(f"G1:48k_t1.0 rep={s48['rep']['issues']}")

    g2 = res["gate2"]
    if not g2["needle_ok"]:
        failures.append(f"G2:needle failed: {g2['needle_out']!r}")
    for r in g2["residues"]:
        if r["stats"]["nll_delta"] > 0.080:
            failures.append(f"G2:mod4={r['mod4']} |ΔNLL|={r['stats']['nll_delta']} > 0.080")
        if r["stats"]["mean"] > 0.13:
            failures.append(f"G2:mod4={r['mod4']} mean|Δlp|={r['stats']['mean']} > 0.13")

    g3 = res["gate3"]
    for t in g3["turns"]:
        if not t["rep"]["ok"]:
            failures.append(f"G3:turn{t['turn']} rep={t['rep']['issues']}")
    t7 = g3["turn7_warm_vs_cold"]
    if t7["stats"]["nll_delta"] > 0.035:
        failures.append(f"G3:turn7 |ΔNLL|={t7['stats']['nll_delta']} > 0.035")
    if t7["stats"]["mean"] > 0.12:
        failures.append(f"G3:turn7 mean|Δlp|={t7['stats']['mean']} > 0.12")
    if not t7["rep"]["ok"]:
        failures.append(f"G3:turn7 rep={t7['rep']['issues']}")

    if not res["gate5"]["ok"]:
        failures.append(f"G5:static_audit dynamic_ldg={res['gate5']['count']} foreach_copy_ok={res['gate5'].get('foreach_copy_ok')}")
    return failures


def evaluate_smoke_test(g4: dict) -> list:
    """Gate 4 is one sampled generation; its outcome is reported, not gated."""
    failures = []
    if not g4["rep"]["ok"]:
        failures.append(f"G4:doom rep={g4['rep']['issues']}")
    if not g4["has_canvas"] or not g4["has_loop"]:
        failures.append(f"G4:doom missing canvas={g4['has_canvas']} loop={g4['has_loop']}")
    if not g4["node_ok"]:
        failures.append(f"G4:doom node --check failed (fin={g4['finish_reason']}): {g4['node_err']}")
    return failures


def compare_against_golden(cand: dict, gold: dict) -> dict:
    print("\n================ CROSS-BUILD DIFF VS STOCK GOLDEN ================", flush=True)
    failures = []
    summary = {"prefill_vs_gold": {}, "mtp_vs_gold": {}, "qsa4k_max_dlp": {}}

    for name in ("short_1k", "mid_8k", "long_48k"):
        c = cand["gate1"][name]
        g = gold["gate1"][name]
        assert c["ref_ids"] == g["ref_ids"], f"{name}: ref_ids mismatch!"
        pf_diff = logprob_stats(c["ref_pf_lps"], g["ref_pf_lps"])
        summary["prefill_vs_gold"][name] = pf_diff

        # Compare greedy MTP sequences
        c_ids, g_ids = c["mtp_greedy_ids"], g["mtp_greedy_ids"]
        first_diff = next((i for i, (a, b) in enumerate(zip(c_ids, g_ids)) if a != b), min(len(c_ids), len(g_ids)))
        exact_m = sum(1 for a, b in zip(c_ids, g_ids) if a == b)
        # Logprob diff on matching prefix (at least first token)
        pref_len = max(1, first_diff)
        mtp_pref_diff = logprob_stats(c["mtp_greedy_lps"][:pref_len], g["mtp_greedy_lps"][:pref_len])
        summary["mtp_vs_gold"][name] = {
            "first_diff_idx": first_diff,
            "exact_id_match": exact_m,
            "total": min(len(c_ids), len(g_ids)),
            "prefix_lp_diff": mtp_pref_diff,
            "cand_acc": c["mtp_accept_len"],
            "gold_acc": g["mtp_accept_len"],
        }

        print(
            f"  [{name:8s} PREFILL vs GOLD] |ΔNLL|={pf_diff['nll_delta']:.5f} "
            f"(cand={pf_diff['nll_a']:.5f} gold={pf_diff['nll_b']:.5f}) "
            f"mean={pf_diff['mean']:.5f} p95={pf_diff['p95']:.5f} p99={pf_diff['p99']:.5f} max={pf_diff['max']:.5f}",
            flush=True,
        )
        print(
            f"  [{name:8s} MTP     vs GOLD] (informational, not gated) first_diff={first_diff:3d}/256 exact={exact_m:3d}/256 "
            f"prefix_mean|Δlp|={mtp_pref_diff['mean']:.5f} acc={c['mtp_accept_len']:.2f} vs {g['mtp_accept_len']:.2f}",
            flush=True,
        )
        # Stock-vs-stock baseline: mean=0.020-0.033, p99=0.45-0.68, |ΔNLL|<=0.015
        if pf_diff["nll_delta"] > 0.020:
            failures.append(f"DIFF:{name} prefill vs gold |ΔNLL|={pf_diff['nll_delta']} > 0.020")
        if pf_diff["mean"] > 0.042:
            failures.append(f"DIFF:{name} prefill vs gold mean|Δlp|={pf_diff['mean']} > 0.042")
        if pf_diff["p99"] > 0.80:
            failures.append(f"DIFF:{name} prefill vs gold p99|Δlp|={pf_diff['p99']} > 0.80")

    print("  --- QSA-4K 4-residue max |Δlp| (cand vs gold) ---", flush=True)
    for cr, gr in zip(cand["gate2"]["residues"], gold["gate2"]["residues"]):
        m4 = cr["mod4"]
        summary["qsa4k_max_dlp"][f"mod4_{m4}"] = {
            "cand_mean": cr["stats"]["mean"], "gold_mean": gr["stats"]["mean"],
            "cand_max": cr["stats"]["max"], "gold_max": gr["stats"]["max"],
        }
        print(
            f"  [mod4={m4}] mean: cand={cr['stats']['mean']:.5f} gold={gr['stats']['mean']:.5f} | "
            f"max: cand={cr['stats']['max']:.5f} gold={gr['stats']['max']:.5f}",
            flush=True,
        )

    # Cross-context Pearson correlation of (cand - gold): catches systematic drift vs random Marlin split-K noise!
    def _corr(x, y):
        mx, my = sum(x) / len(x), sum(y) / len(y)
        num = sum((a - mx) * (b - my) for a, b in zip(x, y))
        den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
        return num / max(den, 1e-12)
    d1 = [a - b for a, b in zip(cand["gate1"]["short_1k"]["ref_pf_lps"], gold["gate1"]["short_1k"]["ref_pf_lps"])]
    d2 = [a - b for a, b in zip(cand["gate1"]["mid_8k"]["ref_pf_lps"], gold["gate1"]["mid_8k"]["ref_pf_lps"])]
    d3 = [a - b for a, b in zip(cand["gate1"]["long_48k"]["ref_pf_lps"], gold["gate1"]["long_48k"]["ref_pf_lps"])]
    c12 = round(_corr(d1, d2), 4)
    c23 = round(_corr(d2, d3), 4)
    summary["cross_context_corr"] = {"corr_1k_8k": c12, "corr_8k_48k": c23}
    print(f"  [CROSS-CONTEXT CORR vs GOLD] corr(1k,8k)={c12:+.4f}  corr(8k,48k)={c23:+.4f}  (systematic bug > +0.35)", flush=True)
    if c12 > 0.35 and c23 > 0.35:
        failures.append(f"DIFF:systematic cross-context prefill drift corr(1k,8k)={c12:+.4f} corr(8k,48k)={c23:+.4f}")

    summary["diff_failures"] = failures
    summary["pass"] = len(failures) == 0
    print(f"  CROSS-BUILD VERDICT: {'PASS' if summary['pass'] else 'FAIL'} ({len(failures)} failures)", flush=True)
    for f in failures:
        print(f"    FAIL: {f}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--label", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--model-dir", default=None, help="Path to local model/tokenizer directory (or set MODEL_DIR env var)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--golden", default=None, help="Path to stock golden JSON to diff against")
    ap.add_argument("--diff-only", nargs=2, metavar=("CAND_JSON", "GOLD_JSON"), default=None)
    args = ap.parse_args()
    global MODEL_DIR
    if args.model_dir:
        MODEL_DIR = args.model_dir

    if args.diff_only:
        cand = json.loads(pathlib.Path(args.diff_only[0]).read_text())
        gold = json.loads(pathlib.Path(args.diff_only[1]).read_text())
        diff = compare_against_golden(cand, gold)
        sys.exit(0 if diff["pass"] else 1)

    t_start = time.perf_counter()
    tok = load_tokenizer()
    res = {
        "label": args.label,
        "source_dir": args.source_dir,
        "base_url": args.base_url,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    res["gate1"] = run_gate1_parity(args.base_url, tok)
    res["gate2"] = run_gate2_qsa4k(args.base_url, tok)
    res["gate3"] = run_gate3_multiturn_branching(args.base_url, tok)
    res["gate4"] = run_gate4_doom_codegen(args.base_url)
    res["gate5"] = run_gate5_static_cuda_audit(args.source_dir)
    res["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    res["self_failures"] = evaluate_self_gates(res)
    res["smoke_failures"] = evaluate_smoke_test(res["gate4"])

    if args.golden:
        gold = json.loads(pathlib.Path(args.golden).read_text())
        res["golden_diff"] = compare_against_golden(res, gold)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\n=== PARITY VERIFICATION SUITE COMPLETE ({res['elapsed_s']}s) -> {out_path} ===", flush=True)
    print(f"Self-gate failures ({len(res['self_failures'])}):", flush=True)
    for f in res["self_failures"]:
        print(f"  - {f}", flush=True)
    print(f"Gate 4 smoke test (sampled, informational) issues ({len(res['smoke_failures'])}):", flush=True)
    for f in res["smoke_failures"]:
        print(f"  - {f}", flush=True)


if __name__ == "__main__":
    main()
