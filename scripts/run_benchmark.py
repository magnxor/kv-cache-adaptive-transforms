#!/usr/bin/env python3
"""CPU benchmark of data-adaptive Hadamard second-moment transforms for low-bit KV-cache quantization.

Extracts real post-RoPE queries, post-RoPE keys and values from Qwen/Qwen3-0.6B (float32, CPU),
calibrates per-layer, per-KV-head transforms on a calibration split, and evaluates on disjoint
held-out passages:
  * K/V reconstruction error (MSE, relative L2, cosine, SQNR)
  * attention-output fidelity (MSE, cosine) of causal GQA attention
  * end-to-end next-token KL divergence, top-1 agreement and perplexity
Ablations: cross-domain (out-of-distribution) calibration, calibration-sample size,
quantizer family (min-max affine vs RMS-scaled symmetric), and CPU transform overhead.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

sys.modules["torchvision"] = None

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_transforms import (  # noqa: E402
    apply_inverse_transform,
    apply_transform,
    condition_number,
    mse_optimal_clip_quant,
    randomized_hadamard,
    rms_symmetric_quant,
    second_moment_adaptive_transform,
    uniform_affine_quant,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "passages.json"
RESULTS_DIR = ROOT / "results"
MODEL_ID = "Qwen/Qwen3-0.6B"
SEED = 42
GAMMA = 1e-2
PREFILL_LEN = 256
EVAL_LEN = 64
BITS = (2, 3, 4)
SINK = 4  # first tokens of the prefill kept in float32 (attention-sink protection)
CALIB_TOKENS_PER_PASSAGE = None  # use every token of each calibration passage
SIZE_SWEEP = (32, 128, 512, None)  # None = all calibration tokens
# RMS-scaled symmetric clipping constants (Gaussian MSE-optimal), indexed by bit width.
RMS_ALPHA = {2: 1.25, 3: 1.75, 4: 2.2}

METHODS = [
    "identity_minmax",
    "identity_mse_clip",
    "rht_minmax",
    "adaptive_minmax",
]
METHOD_LABELS = {
    "identity_minmax": "Identity (min-max affine)",
    "identity_mse_clip": "Identity + MSE-optimal clipping",
    "rht_minmax": "Randomized Hadamard (data-free)",
    "adaptive_minmax": "Adaptive Hadamard + second-moment",
    "identity_rms": "Identity (RMS symmetric)",
    "rht_rms": "Randomized Hadamard (RMS symmetric)",
    "adaptive_rms": "Adaptive Hadamard + second-moment (RMS symmetric)",
}


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))


# --------------------------------------------------------------------------------------
# Capture of post-RoPE Q/K and V
# --------------------------------------------------------------------------------------
class QKVCapture:
    """Forward pre-hooks on every attention module recomputing post-RoPE Q/K and V."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.data: Dict[int, Dict[str, torch.Tensor]] = {}
        self.handles = []
        self.enabled = False

    def _make_hook(self, layer_idx: int):
        def hook(module, args, kwargs):
            if not self.enabled:
                return None
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            b, s, _ = hs.shape
            hd = module.head_dim
            q = module.q_norm(module.q_proj(hs).view(b, s, -1, hd)).transpose(1, 2)
            k = module.k_norm(module.k_proj(hs).view(b, s, -1, hd)).transpose(1, 2)
            v = module.v_proj(hs).view(b, s, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.data[layer_idx] = {
                "q": q.detach().to(torch.float64),
                "k": k.detach().to(torch.float64),
                "v": v.detach().to(torch.float64),
            }
            return None
        return hook

    def __enter__(self):
        for i, layer in enumerate(self.model.model.layers):
            self.handles.append(
                layer.self_attn.register_forward_pre_hook(self._make_hook(i), with_kwargs=True)
            )
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


def value_hessians(model: torch.nn.Module, n_kv: int, group: int, hd: int) -> List[torch.Tensor]:
    """H_V[h] = 2 * sum_g W_O[h,g] W_O[h,g]^T for every layer; returns list over layers of (n_kv, hd, hd)."""
    out = []
    for layer in model.model.layers:
        w_o = layer.self_attn.o_proj.weight.detach().to(torch.float64)  # (d_model, n_q * hd)
        per_head = []
        for h in range(n_kv):
            acc = torch.zeros(hd, hd, dtype=torch.float64)
            for g in range(group):
                j = h * group + g
                blk = w_o[:, j * hd:(j + 1) * hd]  # (d_model, hd) = W_O[h,g]^T
                acc += blk.T @ blk
            per_head.append(2.0 * acc)
        out.append(torch.stack(per_head))
    return out


# --------------------------------------------------------------------------------------
# Calibration statistics
# --------------------------------------------------------------------------------------
class SecondMomentStats:
    """Accumulates K/V Gram matrices and key Hessians (query second moments) per layer/KV head."""

    def __init__(self, n_layers: int, n_kv: int, hd: int) -> None:
        z = lambda: torch.zeros(n_layers, n_kv, hd, hd, dtype=torch.float64)
        self.m_k, self.m_v, self.h_k = z(), z(), z()
        self.n_tokens = 0
        self.passage_ids: List[str] = []

    def add(self, cap: Dict[int, Dict[str, torch.Tensor]], group: int, passage_id: str, max_tokens: Optional[int] = None) -> None:
        n_layers = len(cap)
        s_total = cap[0]["k"].shape[2]
        s = s_total if max_tokens is None else min(max_tokens, s_total)
        for li in range(n_layers):
            k = cap[li]["k"][0, :, :s, :]  # (n_kv, s, hd)
            v = cap[li]["v"][0, :, :s, :]
            q = cap[li]["q"][0, :, :s, :]  # (n_q, s, hd)
            n_kv = k.shape[0]
            qg = q.reshape(n_kv, group, s, -1)
            self.m_k[li] += torch.einsum("hsd,hse->hde", k, k)
            self.m_v[li] += torch.einsum("hsd,hse->hde", v, v)
            self.h_k[li] += 2.0 * torch.einsum("hgsd,hgse->hde", qg, qg)
        self.n_tokens += s
        self.passage_ids.append(passage_id)


def build_adaptive_transforms(
    stats: SecondMomentStats, h_v: List[torch.Tensor], gamma: float = GAMMA, token_limit: Optional[int] = None,
    stats_limited: Optional[SecondMomentStats] = None,
) -> Dict[str, torch.Tensor]:
    st = stats if stats_limited is None else stats_limited
    n_layers, n_kv, hd, _ = st.m_k.shape
    t_k = torch.zeros(n_layers, n_kv, hd, hd, dtype=torch.float64)
    t_v = torch.zeros_like(t_k)
    for li in range(n_layers):
        for h in range(n_kv):
            t_k[li, h] = second_moment_adaptive_transform(st.m_k[li, h], st.h_k[li, h], gamma)
            t_v[li, h] = second_moment_adaptive_transform(st.m_v[li, h], h_v[li][h], gamma)
    return {"k": t_k, "v": t_v}


# --------------------------------------------------------------------------------------
# Quantization pipelines
# --------------------------------------------------------------------------------------
Quantizer = Callable[[torch.Tensor, int], torch.Tensor]


def get_quantizer(kind: str) -> Quantizer:
    if kind == "minmax":
        return uniform_affine_quant
    if kind == "mse_clip":
        return mse_optimal_clip_quant
    if kind == "rms":
        return lambda x, b: rms_symmetric_quant(x, b, RMS_ALPHA[b])
    raise ValueError(kind)


def roundtrip(x: torch.Tensor, t: Optional[torch.Tensor], bits: int, quant: Quantizer) -> torch.Tensor:
    """x_hat = T^-1 Q(T x) for row vectors x of shape (..., d); ``t`` is (d, d) or None."""
    y = apply_transform(x, t)
    yq = quant(y, bits)
    return apply_inverse_transform(yq, t)


def quantize_cache_tensor(
    x: torch.Tensor, transforms: Optional[torch.Tensor], bits: int, quant: Quantizer, sink: int = SINK,
) -> torch.Tensor:
    """Quantize a cache tensor (1, n_kv, S, hd) per KV head; the first ``sink`` positions stay float32."""
    out = x.to(torch.float64).clone()
    for h in range(x.shape[1]):
        t = None if transforms is None else transforms[h]
        out[0, h, sink:, :] = roundtrip(x[0, h, sink:, :], t, bits, quant)
    return out


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
class ReconAcc:
    def __init__(self) -> None:
        self.sse = 0.0
        self.sig = 0.0
        self.rel_sum = 0.0
        self.cos_sum = 0.0
        self.mse_sum = 0.0
        self.n = 0

    def add(self, ref: torch.Tensor, rec: torch.Tensor) -> None:
        ref = ref.reshape(-1, ref.shape[-1]).to(torch.float64)
        rec = rec.reshape(-1, rec.shape[-1]).to(torch.float64)
        diff = ref - rec
        self.sse += float((diff * diff).sum())
        self.sig += float((ref * ref).sum())
        self.mse_sum += float((diff * diff).mean(dim=-1).sum())
        self.rel_sum += float((diff.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30)).sum())
        self.cos_sum += float(F.cosine_similarity(ref, rec, dim=-1).sum())
        self.n += ref.shape[0]

    def result(self, prefix: str) -> Dict[str, float]:
        return {
            f"{prefix}_mse": self.mse_sum / self.n,
            f"{prefix}_rel_l2": self.rel_sum / self.n,
            f"{prefix}_cos": self.cos_sum / self.n,
            f"{prefix}_sqnr_db": 10.0 * math.log10(self.sig / max(self.sse, 1e-300)),
        }


def gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: int) -> torch.Tensor:
    """Causal GQA attention. q (n_q, S, d); k, v (n_kv, S, d). Returns (n_q, S, d)."""
    n_q, s, d = q.shape
    kk = k.repeat_interleave(group, dim=0)
    vv = v.repeat_interleave(group, dim=0)
    scores = q @ kk.transpose(-1, -2) / math.sqrt(d)
    mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ vv


def write_csv(path: Path, rows: List[Dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def rnd(x: float, n: int = 6) -> float:
    return round(float(x), n)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
@torch.no_grad()
def main() -> None:
    set_deterministic(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    passages = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    calib_ps = [p for p in passages if p["split_role"] == "calibration"]
    heldout_ps = [p for p in passages if p["split_role"] == "heldout_eval"]
    ood_ps = [p for p in passages if p["split_role"] == "ood_eval"]
    calib_ids = {p["id"] for p in calib_ps}
    eval_ids = {p["id"] for p in heldout_ps + ood_ps}
    assert calib_ids.isdisjoint(eval_ids), "calibration and evaluation passages overlap"

    print(f"Loading {MODEL_ID} (float32, CPU)...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    cfg = model.config
    n_layers, n_q, n_kv = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    group = n_q // n_kv
    print(f"layers={n_layers} q_heads={n_q} kv_heads={n_kv} head_dim={hd} group={group}")
    h_v = value_hessians(model, n_kv, group, hd)

    def encode(p, n):
        ids = tok(p["text"], return_tensors="pt")["input_ids"]
        if ids.shape[1] < n:
            raise ValueError(f"passage {p['id']} too short: {ids.shape[1]} < {n}")
        return ids[:, :n]

    # ---------------- Calibration ----------------
    stats_tech = SecondMomentStats(n_layers, n_kv, hd)
    stats_narr = SecondMomentStats(n_layers, n_kv, hd)
    size_stats = {n: SecondMomentStats(n_layers, n_kv, hd) for n in SIZE_SWEEP if n is not None}
    with QKVCapture(model) as cap:
        cap.enabled = True
        for p in calib_ps:
            ids = tok(p["text"], return_tensors="pt")["input_ids"]
            model(input_ids=ids, use_cache=False)
            stats_tech.add(cap.data, group, p["id"])
            for n, st in size_stats.items():
                # spread the budget evenly across calibration passages
                st.add(cap.data, group, p["id"], max_tokens=max(1, n // len(calib_ps)))
        # Narrative-domain calibration uses only the prefix of the narrative passages that is
        # never used for evaluation? Evaluation uses the first PREFILL+EVAL+1 tokens, so to keep
        # calibration strictly disjoint we calibrate the narrative transforms on the LAST tokens.
        narr_calib_slices = {}
        for p in ood_ps:
            ids_full = tok(p["text"], return_tensors="pt")["input_ids"]
            total = ids_full.shape[1]
            start = PREFILL_LEN + EVAL_LEN + 1
            assert total - start >= 64, f"narrative passage {p['id']} lacks a disjoint calibration tail"
            model(input_ids=ids_full[:, start:], use_cache=False)
            stats_narr.add(cap.data, group, p["id"])
            narr_calib_slices[p["id"]] = [start, total]
        cap.enabled = False
    print(f"Calibration tokens: technical={stats_tech.n_tokens}, narrative-tail={stats_narr.n_tokens}")

    t0 = time.time()
    adaptive_tech = build_adaptive_transforms(stats_tech, h_v)
    t_build = time.time() - t0
    adaptive_narr = build_adaptive_transforms(stats_narr, h_v)
    adaptive_sizes = {n: build_adaptive_transforms(st, h_v) for n, st in size_stats.items()}
    adaptive_sizes[stats_tech.n_tokens] = adaptive_tech

    rht_k = torch.stack([torch.stack([randomized_hadamard(hd, SEED + 1000 * li + h) for h in range(n_kv)]) for li in range(n_layers)])
    rht_v = torch.stack([torch.stack([randomized_hadamard(hd, SEED + 7919 + 1000 * li + h) for h in range(n_kv)]) for li in range(n_layers)])

    cond_rows = []
    for name, tr in (("adaptive_technical", adaptive_tech), ("adaptive_narrative", adaptive_narr)):
        for side in ("k", "v"):
            cs = [condition_number(tr[side][li, h]) for li in range(n_layers) for h in range(n_kv)]
            cond_rows.append({"transforms": name, "side": side.upper(), "n": len(cs),
                              "cond_min": rnd(min(cs), 3), "cond_median": rnd(sorted(cs)[len(cs) // 2], 3),
                              "cond_max": rnd(max(cs), 3)})
    print("Condition numbers:", cond_rows)

    # ---------------- Prepare evaluation passages ----------------
    def prepare(p) -> Dict:
        ids = encode(p, PREFILL_LEN + EVAL_LEN + 1)
        prefill_ids = ids[:, :PREFILL_LEN]
        eval_ids = ids[:, PREFILL_LEN:PREFILL_LEN + EVAL_LEN]
        target_ids = ids[:, PREFILL_LEN + 1:PREFILL_LEN + EVAL_LEN + 1]
        with QKVCapture(model) as cap:
            cap.enabled = True
            pre = model(input_ids=prefill_ids, use_cache=True)
            qkv = {li: {kk: vv.clone() for kk, vv in d.items()} for li, d in cap.data.items()}
            cap.enabled = False
        ref_cache = pre.past_key_values
        ref_layers = [(l.keys.detach().clone(), l.values.detach().clone()) for l in ref_cache.layers]
        # sanity: captured post-RoPE K/V equal the cache contents
        for li in range(n_layers):
            assert torch.allclose(qkv[li]["k"].float(), ref_layers[li][0], atol=1e-5)
            assert torch.allclose(qkv[li]["v"].float(), ref_layers[li][1], atol=1e-5)
        ev = model(input_ids=eval_ids, past_key_values=ref_cache,
                   cache_position=torch.arange(PREFILL_LEN, PREFILL_LEN + EVAL_LEN), use_cache=True)
        logits = ev.logits[0].to(torch.float64)
        logp = F.log_softmax(logits, dim=-1)
        return {
            "id": p["id"], "domain": p["domain"], "qkv": qkv, "ref_layers": ref_layers,
            "eval_ids": eval_ids, "target_ids": target_ids,
            "ref_logp": logp, "ref_p": logp.exp(), "ref_top1": logits.argmax(-1),
            "ref_nll": float(F.nll_loss(logp, target_ids[0], reduction="sum")),
        }

    heldout = [prepare(p) for p in heldout_ps]
    ood = [prepare(p) for p in ood_ps]

    def ref_ppl(items):
        return math.exp(sum(i["ref_nll"] for i in items) / (len(items) * EVAL_LEN))

    print(f"Prepared held-out ({len(heldout)}) ref PPL={ref_ppl(heldout):.4f}; OOD ({len(ood)}) ref PPL={ref_ppl(ood):.4f}")

    def transforms_for(method: str, li: int, adaptive: Optional[Dict[str, torch.Tensor]]):
        base = method.split("_")[0]
        if base == "identity":
            return None, None
        if base == "rht":
            return rht_k[li], rht_v[li]
        if base == "adaptive":
            return adaptive["k"][li], adaptive["v"][li]
        raise ValueError(method)

    def evaluate(method: str, bits: int, items: List[Dict], adaptive: Optional[Dict[str, torch.Tensor]]) -> Dict:
        quant = get_quantizer(method.split("_", 1)[1])
        kacc, vacc, aacc = ReconAcc(), ReconAcc(), ReconAcc()
        kl_sum = top1 = nll = 0.0
        for it in items:
            cache = DynamicCache()
            for li in range(n_layers):
                tk, tv = transforms_for(method, li, adaptive)
                k_ref, v_ref = it["ref_layers"][li]
                k_q = quantize_cache_tensor(k_ref, tk, bits, quant)
                v_q = quantize_cache_tensor(v_ref, tv, bits, quant)
                cache.update(k_q.float(), v_q.float(), li)
                kacc.add(k_ref[0, :, SINK:, :], k_q[0, :, SINK:, :])
                vacc.add(v_ref[0, :, SINK:, :], v_q[0, :, SINK:, :])
                q = it["qkv"][li]["q"][0]
                o_ref = gqa_attention(q, k_ref[0].double(), v_ref[0].double(), group)
                o_q = gqa_attention(q, k_q[0], v_q[0], group)
                aacc.add(o_ref[:, SINK:, :], o_q[:, SINK:, :])
            out = model(input_ids=it["eval_ids"], past_key_values=cache,
                        cache_position=torch.arange(PREFILL_LEN, PREFILL_LEN + EVAL_LEN), use_cache=True)
            logp = F.log_softmax(out.logits[0].to(torch.float64), dim=-1)
            kl_sum += float((it["ref_p"] * (it["ref_logp"] - logp)).sum())
            top1 += float((out.logits[0].argmax(-1) == it["ref_top1"]).sum())
            nll += float(F.nll_loss(logp, it["target_ids"][0], reduction="sum"))
        ntok = len(items) * EVAL_LEN
        rp = ref_ppl(items)
        qp = math.exp(nll / ntok)
        row = {"method": method, "bits": bits}
        row.update({k: rnd(v) for k, v in kacc.result("k").items()})
        row.update({k: rnd(v) for k, v in vacc.result("v").items()})
        a = aacc.result("attn")
        row["attn_mse"] = rnd(a["attn_mse"], 8)
        row["attn_rel_l2"] = rnd(a["attn_rel_l2"])
        row["attn_cos"] = rnd(a["attn_cos"])
        row["kl_nats"] = rnd(kl_sum / ntok)
        row["top1_match_pct"] = rnd(100.0 * top1 / ntok, 2)
        row["ref_ppl"] = rnd(rp, 4)
        row["ppl"] = rnd(qp, 4)
        row["delta_ppl_pct"] = rnd(100.0 * (qp - rp) / rp, 3)
        row["quantized_vectors_per_tensor"] = kacc.n
        return row

    # ---------------- Axis 1: main held-out comparison ----------------
    print("\n=== Axis 1: held-out technical evaluation ===")
    main_rows = []
    for m in METHODS:
        for b in BITS:
            t1 = time.time()
            r = evaluate(m, b, heldout, adaptive_tech)
            main_rows.append(r)
            print(f"  {m:20s} {b}b | K_relL2={r['k_rel_l2']:.4f} V_relL2={r['v_rel_l2']:.4f} "
                  f"K_SQNR={r['k_sqnr_db']:.2f} V_SQNR={r['v_sqnr_db']:.2f} | attn_relL2={r['attn_rel_l2']:.4f} "
                  f"attn_cos={r['attn_cos']:.4f} | KL={r['kl_nats']:.4f} top1={r['top1_match_pct']:.1f}% "
                  f"PPL={r['ppl']:.3f} ({r['delta_ppl_pct']:+.2f}%) | {time.time()-t1:.1f}s")

    # ---------------- Axis 2: quantizer family (RMS symmetric) ----------------
    print("\n=== Axis 2: RMS-scaled symmetric quantizer ===")
    rms_rows = []
    for m in ("identity_rms", "rht_rms", "adaptive_rms"):
        for b in BITS:
            r = evaluate(m, b, heldout, adaptive_tech)
            rms_rows.append(r)
            print(f"  {m:20s} {b}b | K_relL2={r['k_rel_l2']:.4f} V_relL2={r['v_rel_l2']:.4f} | attn_relL2={r['attn_rel_l2']:.4f} "
                  f"| KL={r['kl_nats']:.4f} top1={r['top1_match_pct']:.1f}% PPL={r['ppl']:.3f} ({r['delta_ppl_pct']:+.2f}%)")

    # ---------------- Axis 3a: cross-domain calibration ----------------
    print("\n=== Axis 3a: cross-domain calibration ===")
    dom_rows = []
    combos = [
        ("technical_heldout", heldout, "technical", adaptive_tech),
        ("technical_heldout", heldout, "narrative", adaptive_narr),
        ("narrative_ood", ood, "technical", adaptive_tech),
        ("narrative_ood", ood, "narrative", adaptive_narr),
    ]
    ref_cache_rows = {}
    for eval_name, items, calib_name, tr in combos:
        for b in BITS:
            r = evaluate("adaptive_minmax", b, items, tr)
            r = {"eval_set": eval_name, "calibration": calib_name, **r}
            dom_rows.append(r)
            print(f"  eval={eval_name:18s} calib={calib_name:9s} {b}b | K_relL2={r['k_rel_l2']:.4f} V_relL2={r['v_rel_l2']:.4f} "
                  f"| attn_relL2={r['attn_rel_l2']:.4f} | KL={r['kl_nats']:.4f} PPL={r['ppl']:.3f}")
    for eval_name, items in (("technical_heldout", heldout), ("narrative_ood", ood)):
        for m in ("identity_minmax", "identity_mse_clip", "rht_minmax"):
            for b in BITS:
                r = evaluate(m, b, items, None)
                dom_rows.append({"eval_set": eval_name, "calibration": "none", **r})

    # ---------------- Axis 3b: calibration size ----------------
    print("\n=== Axis 3b: calibration sample size (2-bit and 3-bit, held-out technical) ===")
    size_rows = []
    actual_tokens = {n: st.n_tokens for n, st in size_stats.items()}
    actual_tokens[stats_tech.n_tokens] = stats_tech.n_tokens
    for n in sorted(adaptive_sizes):
        st_tokens = actual_tokens[n]
        for b in (2, 3):
            r = evaluate("adaptive_minmax", b, heldout, adaptive_sizes[n])
            size_rows.append({"calibration_tokens": st_tokens, **r})
            print(f"  calib_tokens={st_tokens:5d} {b}b | K_relL2={r['k_rel_l2']:.4f} V_relL2={r['v_rel_l2']:.4f} "
                  f"| attn_relL2={r['attn_rel_l2']:.4f} | KL={r['kl_nats']:.4f} PPL={r['ppl']:.3f}")

    # ---------------- CPU overhead ----------------
    print("\n=== CPU overhead of transforms ===")
    overhead_rows = []
    n_vec = 4096
    x = torch.randn(n_vec, hd, dtype=torch.float64)
    t_ad = adaptive_tech["k"][0, 0]
    t_inv = torch.linalg.inv(t_ad)
    t_r = rht_k[0, 0]

    def bench(fn, reps=20):
        fn()
        t1 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t1) / reps

    tq = bench(lambda: uniform_affine_quant(x, 2))
    tf = bench(lambda: x @ t_ad.T)
    ti = bench(lambda: x @ t_inv.T)
    tr_ = bench(lambda: x @ t_r.T)
    for name, tt in (("quant_only_2bit_affine", tq), ("dense_adaptive_transform", tf),
                     ("dense_adaptive_inverse", ti), ("dense_rht", tr_)):
        overhead_rows.append({"operation": name, "vectors": n_vec, "head_dim": hd,
                              "time_ms": rnd(tt * 1e3, 4), "ns_per_vector": rnd(tt / n_vec * 1e9, 1),
                              "ratio_vs_quant": rnd(tt / tq, 3)})
        print(f"  {name:26s} {tt*1e3:.3f} ms / {n_vec} vectors ({tt / tq:.2f}x quant)")
    overhead_rows.append({"operation": "offline_build_all_transforms", "vectors": 2 * n_layers * n_kv,
                          "head_dim": hd, "time_ms": rnd(t_build * 1e3, 2), "ns_per_vector": "",
                          "ratio_vs_quant": ""})

    # ---------------- Save ----------------
    write_csv(RESULTS_DIR / "main_heldout.csv", main_rows)
    write_csv(RESULTS_DIR / "quantizer_rms_symmetric.csv", rms_rows)
    write_csv(RESULTS_DIR / "cross_domain_calibration.csv", dom_rows)
    write_csv(RESULTS_DIR / "calibration_size.csv", size_rows)
    write_csv(RESULTS_DIR / "transform_conditioning.csv", cond_rows)
    write_csv(RESULTS_DIR / "cpu_overhead.csv", overhead_rows)
    summary = {
        "metadata": {
            "model_id": MODEL_ID, "dtype": "float32", "device": "cpu", "seed": SEED,
            "damping_gamma": GAMMA, "num_layers": n_layers, "num_q_heads": n_q, "num_kv_heads": n_kv,
            "head_dim": hd, "gqa_group": group, "prefill_len": PREFILL_LEN, "eval_len": EVAL_LEN,
            "sink_fp32_tokens": SINK, "quantization_group": "per-token, per-KV-head vector (d=128)",
            "calibration_passages": sorted(calib_ids),
            "heldout_passages": [p["id"] for p in heldout_ps],
            "ood_passages": [p["id"] for p in ood_ps],
            "calibration_tokens_technical": stats_tech.n_tokens,
            "calibration_tokens_narrative_tail": stats_narr.n_tokens,
            "narrative_calibration_token_slices": narr_calib_slices,
            "size_sweep_actual_tokens": {str(n): st.n_tokens for n, st in size_stats.items()},
            "heldout_ref_ppl_fp32": rnd(ref_ppl(heldout), 4),
            "ood_ref_ppl_fp32": rnd(ref_ppl(ood), 4),
            "rms_alpha": {str(k): v for k, v in RMS_ALPHA.items()},
            "total_runtime_s": rnd(time.time() - t_start, 1),
        },
        "main_heldout": main_rows,
        "quantizer_rms_symmetric": rms_rows,
        "cross_domain_calibration": dom_rows,
        "calibration_size": size_rows,
        "transform_conditioning": cond_rows,
        "cpu_overhead": overhead_rows,
    }
    (RESULTS_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {RESULTS_DIR} (total {time.time()-t_start:.1f}s)")


if __name__ == "__main__":
    main()
