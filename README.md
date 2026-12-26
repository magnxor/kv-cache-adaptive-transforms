# Data-Adaptive Hadamard Second-Moment Transforms for Low-Bit KV-Cache Quantization

Reproducible pure-PyTorch **CPU** study of **data-adaptive Hadamard second-moment transforms** (second-moment adaptive orthogonal-backbone transforms) for 2-, 3- and 4-bit KV-cache quantization on real key/value tensors from `Qwen/Qwen3-0.6B`. The adaptive transform is compared, on the same per-token uniform quantization grid, against identity (no transform), MSE-optimal percentile clipping without a transform, and a data-free randomized Hadamard transform (RHT).

> **Scope & limitations (read first):** This is a **CPU-only numerical fidelity study** in `float32` (transforms built and applied in `float64`) on a 0.6B model with short contexts (256-token prefill + 64 teacher-forced evaluation tokens). Quantization is simulated (fake quantization); there are **no GPU kernels and no throughput claims**. The dense transforms are evaluated by explicitly transforming and un-transforming the cached tensors, which is mathematically equivalent to folding the value transform into the projection weights and compensating queries on the key side.

## Method

A cached key is read only through query-key products `q^T k`, and a cached value only through the output projection `W_O^T v`. Inserting an invertible matrix `T` between the two factors leaves the product unchanged:

```text
q^T k = (T_K^-T q)^T (T_K k)        W_O^T v = (T_V^-T W_O)^T (T_V v)
```

so the cache can store `Q(T k)` / `Q(T v)` and the transform can be undone on the partner factor. A good `T` is therefore not the one that minimizes the raw reconstruction error of `k` or `v`, but the one that minimizes the error **after it propagates through the partner**.

Given the Gram matrix `M` of the tensor being quantized and a Hessian `H` of the propagated loss with respect to a perturbation of that tensor, the transform is built in closed form:

```text
L L^T      = H + gamma * tr(H)/d * I
U Lam U^T  = L^T (M + gamma * tr(M)/d * I) L
c          = (1 + gamma)^(1/2) * tr(M)^(1/2) * tr(Lam^(1/2))^(-1/2)
T          = c * Hadamard * Lam^(-1/4) * U^T * L^T
```

* `Hadamard` is the normalized orthogonal Hadamard matrix: a fixed, data-free backbone that spreads outliers.
* `Lam^(-1/4) U^T L^T` is the **data-dependent second-moment component**. Without damping, `T^-T H T^-1` has equal diagonal entries (sensitivity balancing), and `c` preserves `||T X||_F = ||X||_F`.
* Damping `gamma = 1e-2` makes both matrices positive definite, so `T` is always invertible. Measured condition numbers over all 224 layer/KV-head transforms: keys `6.717`–`92.677` (median `23.038`), values `2.045`–`6.462` (median `3.991`).
* The construction is invariant to positive rescaling of `M` or `H`.

For grouped-query attention, one key transform and one value transform are built per layer and per KV head, using the local surrogate Hessians

```text
H_K[h] = 2 * sum_g Q[h,g] Q[h,g]^T      (queries of the group that read KV head h, after RoPE)
H_V[h] = 2 * sum_g W_O[h,g] W_O[h,g]^T  (output-projection blocks that read KV head h)
M_K[h] = K[h] K[h]^T ,   M_V[h] = V[h] V[h]^T
```

Keys are transformed **after** head-wise RMS normalization and RoPE. All statistics are accumulated only on the calibration split.

## Experimental Setup

- **Model:** `Qwen/Qwen3-0.6B` (`float32`, `eval()`, CPU, `seed = 42`): 28 layers, 16 query heads, 8 KV heads, `head_dim = 128`.
- **Data (`data/passages.json`):**
  - Calibration (technical prose): `ml_systems`, `numerical_linear_algebra`, `distributed_computing` — `1192` tokens.
  - Held-out evaluation (technical prose, disjoint passages): `signal_processing`, `algorithms_code`, `electrical_engineering`.
  - Out-of-distribution evaluation (narrative prose): `narrative_coast`, `narrative_train`, `narrative_kitchen`. A second, narrative-domain calibration set uses only tokens **after** position 321 of these passages (`725` tokens), so it never overlaps the evaluated prefix.
- **Evaluation protocol:** 256-token prefill; the first `4` prefill tokens (attention sink) stay in `float32`, the remaining `252` are quantized (`169,344` key vectors and `169,344` value vectors per configuration). Then 64 continuation tokens are fed teacher-forced on top of the quantized cache. Float32-cache reference perplexity: `51.0928` (held-out technical), `19.7314` (narrative).
- **Quantization grid:** uniform quantization per token and KV head (one group = the 128 coordinates of a token vector), at 2, 3 and 4 bits for both K and V.
- **Compared methods:**
  1. `identity_minmax`: asymmetric min-max affine quantization, no transform.
  2. `identity_mse_clip`: no transform; per-token MSE-optimal choice among percentile-clipped affine quantizers (magnitude clipped at the kappa-quantile of `|x|`, `kappa` in `{0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0}`). The choice is an oracle on the evaluation vector itself, which favours this baseline.
  3. `rht_minmax`: data-free randomized Hadamard transform `H diag(s)` + min-max affine quantization.
  4. `adaptive_minmax`: data-adaptive Hadamard second-moment transform, calibrated on the calibration split, + min-max affine quantization.
  - Quantizer-family check: the same transforms with an RMS-scaled symmetric integer quantizer with bin-center reconstruction (clipping constants `alpha = 1.25 / 1.75 / 2.2` at 2 / 3 / 4 bits).
- **Metrics:**
  - K and V reconstruction on quantized prefill tokens: MSE, mean relative L2 error, mean cosine similarity, SQNR (dB).
  - Attention-output fidelity: causal grouped-query attention `softmax(Q K^T / sqrt(d)) V` recomputed from captured post-RoPE queries with quantized vs. float32 K/V; MSE, relative L2 and cosine similarity over query positions >= 4.
  - End-to-end: mean next-token `KL(p_fp32 || p_quant)` (nats), greedy top-1 agreement, perplexity and `ΔPPL %`.

## Main Results (held-out technical passages)

| Method | Bits | K Rel-L2 ↓ | V Rel-L2 ↓ | K SQNR (dB) ↑ | V SQNR (dB) ↑ | Attn Rel-L2 ↓ | Attn Cos ↑ | KL (nats) ↓ | Top-1 ↑ | PPL (Δ%) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity (min-max) | 2 | 0.9559 | 0.5772 | -1.44 | 5.36 | 4.1271 | 0.4121 | 8.8033 | 1.6% | 158367.11 (+309859.44%) |
| Identity (min-max) | 3 | 0.4152 | 0.2469 | 5.31 | 12.75 | 1.8856 | 0.6697 | 7.8486 | 2.6% | 85582.10 (+167403.09%) |
| Identity (min-max) | 4 | 0.1935 | 0.1152 | 12.31 | 19.37 | 1.0049 | 0.8167 | 6.4848 | 4.7% | 23628.42 (+46146.04%) |
| Identity + MSE-opt. clipping | 2 | 0.6312 | 0.3816 | 2.13 | 8.86 | 1.3831 | 0.6375 | 8.2434 | 2.6% | 143319.03 (+280407.02%) |
| Identity + MSE-opt. clipping | 3 | 0.3932 | 0.2196 | 5.64 | 13.82 | 1.5033 | 0.6995 | 7.4071 | 2.6% | 54457.37 (+106485.11%) |
| Identity + MSE-opt. clipping | 4 | 0.1925 | 0.1128 | 12.32 | 19.58 | 0.9905 | 0.8177 | 6.0283 | 6.8% | 12911.11 (+25169.90%) |
| Randomized Hadamard | 2 | 0.4370 | 0.4955 | 9.59 | 6.03 | 1.9168 | 0.6637 | 7.5016 | 0.5% | 56926.26 (+111317.28%) |
| Randomized Hadamard | 3 | 0.1856 | 0.2117 | 16.87 | 13.41 | 0.6246 | 0.8837 | 3.9962 | 18.2% | 2133.02 (+4074.79%) |
| Randomized Hadamard | 4 | 0.0865 | 0.0987 | 23.60 | 20.04 | 0.2361 | 0.9666 | 0.1017 | 88.5% | 57.07 (+11.70%) |
| **Adaptive Hadamard + 2nd moment** | **2** | **0.2919** | 0.4632 | **15.12** | 6.24 | **0.4937** | **0.9162** | **0.0893** | **81.2%** | **56.95 (+11.47%)** |
| **Adaptive Hadamard + 2nd moment** | **3** | **0.1243** | **0.1979** | **22.58** | **13.61** | **0.1773** | **0.9848** | **0.0098** | **93.2%** | **51.56 (+0.91%)** |
| **Adaptive Hadamard + 2nd moment** | **4** | **0.0580** | **0.0923** | **29.21** | **20.25** | **0.0801** | **0.9967** | **0.0017** | **96.4%** | **51.31 (+0.42%)** |

![Reconstruction and attention fidelity](results/fig1_reconstruction_attention_fidelity.png)

![End-to-end KL and perplexity](results/fig2_end_to_end_kl_ppl.png)

### Key Findings

1. **The adaptive transform makes 2-bit KV quantization usable on this model.** At 2 bits, next-token KL drops from `7.5016` (RHT) and `8.2434` (MSE-optimal clipping) to `0.0893`, and top-1 agreement rises from `0.5%` / `2.6%` to `81.2%`. At 3 bits, KL is `0.0098` (`ΔPPL = +0.91%`) versus `3.9962` for RHT; at 4 bits, KL is `0.0017` (`ΔPPL = +0.42%`) versus `0.1017` for RHT.
2. **Key reconstruction improves strongly; value reconstruction in plain L2 does not.** Key SQNR at 2 bits rises from `9.59 dB` (RHT) to `15.12 dB`, and key relative L2 falls from `0.4370` to `0.2919`. Value relative L2 at 2 bits is `0.4632` for the adaptive transform versus `0.3816` for MSE-optimal clipping and `0.4955` for RHT. This is expected: the value transform is optimized for the error after the output projection (`H_V`), not for plain L2 error in value space.
3. **Attention-output error separates the methods.** At 2 bits the attention-output relative L2 error is `0.4937` (adaptive), `1.3831` (clipping), `1.9168` (RHT) and `4.1271` (identity). The gain carries through to the end-to-end metrics.
4. **Clipping alone does not fix untransformed outliers.** Per-token MSE-optimal clipping improves identity at 2 bits (K relative L2 `0.9559 → 0.6312`) but leaves KL above `6` at every bit width.

### Quantizer Family: RMS-Scaled Symmetric Quantizer

| Method | Bits | K Rel-L2 ↓ | V Rel-L2 ↓ | Attn Rel-L2 ↓ | KL (nats) ↓ | Top-1 ↑ | PPL (Δ%) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity (RMS symmetric) | 2 | 0.6970 | 0.4037 | 1.2670 | 7.0535 | 4.2% | 36958.82 (+72236.59%) |
| Identity (RMS symmetric) | 3 | 0.5814 | 0.2554 | 0.9719 | 6.5037 | 7.3% | 20831.19 (+40671.24%) |
| Identity (RMS symmetric) | 4 | 0.5032 | 0.1631 | 0.6251 | 4.4751 | 10.9% | 3341.23 (+6439.52%) |
| RHT (RMS symmetric) | 2 | 0.3174 | 0.3572 | 0.9555 | 5.3259 | 8.3% | 7666.31 (+14904.67%) |
| RHT (RMS symmetric) | 3 | 0.1747 | 0.2009 | 0.5786 | 4.3545 | 13.5% | 2357.60 (+4514.34%) |
| RHT (RMS symmetric) | 4 | 0.0955 | 0.1094 | 0.2995 | 1.2769 | 58.3% | 154.76 (+202.90%) |
| Adaptive (RMS symmetric) | 2 | 0.2477 | 0.3400 | 0.5505 | 0.1628 | 78.7% | 63.08 (+23.47%) |
| Adaptive (RMS symmetric) | 3 | 0.1239 | 0.1893 | 0.2631 | 0.0266 | 89.6% | 53.78 (+5.25%) |
| Adaptive (RMS symmetric) | 4 | 0.0633 | 0.1027 | 0.1138 | 0.0047 | 97.9% | 51.76 (+1.31%) |

The ranking is unchanged with the symmetric RMS quantizer: the adaptive transform is best at every bit width. With min-max affine quantization it is better still at 2 bits (`KL = 0.0893` vs `0.1628`) and 3 bits (`0.0098` vs `0.0266`).

## Ablations

![Cross-domain calibration and calibration size](results/fig3_cross_domain_and_calibration_size.png)

### Cross-Domain Calibration (adaptive transform, min-max affine)

| Eval set | Calibration | Bits | K Rel-L2 ↓ | V Rel-L2 ↓ | Attn Rel-L2 ↓ | KL (nats) ↓ | Top-1 ↑ | PPL (Δ%) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Technical held-out | technical | 2 | 0.2919 | 0.4632 | 0.4937 | 0.0893 | 81.2% | 56.95 (+11.47%) |
| Technical held-out | narrative | 2 | 0.3075 | 0.5045 | 0.5303 | 0.1699 | 78.1% | 55.70 (+9.01%) |
| Technical held-out | technical | 3 | 0.1243 | 0.1979 | 0.1773 | 0.0098 | 93.2% | 51.56 (+0.91%) |
| Technical held-out | narrative | 3 | 0.1312 | 0.2155 | 0.1888 | 0.0090 | 94.3% | 50.42 (-1.32%) |
| Technical held-out | technical | 4 | 0.0580 | 0.0923 | 0.0801 | 0.0017 | 96.4% | 51.31 (+0.42%) |
| Technical held-out | narrative | 4 | 0.0612 | 0.1005 | 0.0854 | 0.0021 | 96.4% | 51.48 (+0.76%) |
| Narrative (OOD) | narrative | 2 | 0.2881 | 0.4499 | 0.4726 | 0.3175 | 82.8% | 29.27 (+48.34%) |
| Narrative (OOD) | technical | 2 | 0.3016 | 0.4956 | 0.5288 | 0.0985 | 84.9% | 21.78 (+10.38%) |
| Narrative (OOD) | narrative | 3 | 0.1227 | 0.1921 | 0.1713 | 0.0109 | 95.3% | 19.89 (+0.79%) |
| Narrative (OOD) | technical | 3 | 0.1284 | 0.2117 | 0.1880 | 0.0140 | 94.8% | 19.98 (+1.24%) |
| Narrative (OOD) | narrative | 4 | 0.0572 | 0.0896 | 0.0777 | 0.0022 | 98.4% | 19.61 (-0.62%) |
| Narrative (OOD) | technical | 4 | 0.0598 | 0.0987 | 0.0848 | 0.0027 | 99.5% | 19.91 (+0.93%) |

- **Cross-domain calibration keeps most of the benefit.** Every cross-domain adaptive run stays far below the data-free RHT on the same evaluation set (for example, RHT on narrative passages: KL `5.7071` at 2 bits, `2.5505` at 3 bits, `0.0481` at 4 bits).
- **Matched-domain calibration is not uniformly better at 2 bits.** On narrative evaluation at 2 bits, the narrative-calibrated transforms give lower reconstruction and attention error (attention relative L2 `0.4726` vs `0.5288`) but higher end-to-end KL (`0.3175` vs `0.0985`). The narrative calibration set is smaller (`725` vs `1192` tokens) and comes from later positions only. Local reconstruction error therefore does not always predict autoregressive KL on this small evaluation set (192 tokens per set).

### Calibration-Sample Size (held-out technical)

| Calibration tokens | Bits | K Rel-L2 ↓ | V Rel-L2 ↓ | Attn Rel-L2 ↓ | KL (nats) ↓ | Top-1 ↑ | PPL (Δ%) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 2 | 0.4263 | 0.8452 | 1.2766 | 1.6569 | 35.9% | 208.37 (+307.82%) |
| 126 | 2 | 0.3488 | 0.5909 | 0.7172 | 0.3360 | 71.4% | 67.33 (+31.78%) |
| 510 | 2 | 0.2996 | 0.4766 | 0.5103 | 0.1208 | 80.2% | 57.86 (+13.24%) |
| 1192 | 2 | 0.2919 | 0.4632 | 0.4937 | 0.0893 | 81.2% | 56.95 (+11.47%) |
| 30 | 3 | 0.1821 | 0.3613 | 0.3620 | 0.0333 | 86.5% | 50.80 (-0.58%) |
| 126 | 3 | 0.1488 | 0.2527 | 0.2396 | 0.0215 | 92.7% | 52.40 (+2.57%) |
| 510 | 3 | 0.1276 | 0.2035 | 0.1832 | 0.0101 | 94.8% | 51.23 (+0.27%) |
| 1192 | 3 | 0.1243 | 0.1979 | 0.1773 | 0.0098 | 93.2% | 51.56 (+0.91%) |

At 2 bits the adaptive transform needs a few hundred calibration tokens: KL falls from `1.6569` (30 tokens) to `0.1208` (510 tokens) and `0.0893` (1192 tokens). At 3 bits even 30 tokens give `KL = 0.0333`. With only 30 tokens, `d = 128` Gram matrices are estimated from far fewer samples than dimensions, so the value side degrades most (V relative L2 `0.8452` at 2 bits).

### CPU Overhead

| Operation | Time for 4096 vectors (ms) | ns / vector | Ratio vs 2-bit affine quantization |
| --- | ---: | ---: | ---: |
| 2-bit min-max affine quantization | 0.2235 | 54.6 | 1.000 |
| Dense adaptive transform (`x T^T`) | 0.1947 | 47.5 | 0.871 |
| Dense adaptive inverse | 0.1993 | 48.7 | 0.892 |
| Dense randomized Hadamard | 0.2479 | 60.5 | 1.109 |

Building all `448` transforms (28 layers × 8 KV heads × {K, V}) from the accumulated statistics takes `641.34 ms` offline on this CPU. A dense `128 × 128` transform costs about as much as the scalar quantization itself in this unfused PyTorch CPU timing. The key-side transform must run online for every new key and query, whereas the value-side transform can be folded into the projection weights.

## Repository Structure

```text
kv-cache-adaptive-transforms/
├── data/
│   └── passages.json                     # Calibration, held-out and narrative passages with split roles
├── scripts/
│   ├── adaptive_transforms.py            # Transform construction, inverses, uniform quantizers
│   ├── run_benchmark.py                  # Capture, calibration, evaluation, ablations
│   └── plot_results.py                   # Figure generator
├── tests/
│   └── test_adaptive_transforms.py       # Invertibility, round-trip, sanity, split-separation tests
├── results/
│   ├── benchmark_summary.json
│   ├── main_heldout.csv
│   ├── quantizer_rms_symmetric.csv
│   ├── cross_domain_calibration.csv
│   ├── calibration_size.csv
│   ├── transform_conditioning.csv
│   ├── cpu_overhead.csv
│   ├── fig1_reconstruction_attention_fidelity.png
│   ├── fig2_end_to_end_kl_ppl.png
│   └── fig3_cross_domain_and_calibration_size.png
├── requirements.txt
└── README.md
```

## Reproducing the Results

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_benchmark.py
python scripts/plot_results.py
```

On an 8-vCPU CPU-only machine the full benchmark takes about 4 minutes and rewrites the CSV, JSON and PNG files in `results/`.

## Caveats

- **Small model and short context:** `Qwen3-0.6B`, 256-token prefill and 192 evaluation tokens per evaluation set. Long-context retrieval behaviour can differ from short-context perplexity.
- **Simulated quantization:** fake quantization in floating point; scale/zero-point storage overhead is not modelled, and there is no packed low-bit kernel.
- **Surrogate Hessians:** the key Hessian uses the query second moment and the value Hessian uses the output-projection Gram matrix. Attention-probability weighting of the sensitivity is not included.
- **Fixed sink of 4 tokens:** chosen to protect the attention sink; no sweep over sink or recent-window size is reported.

---

Mattheus Magno (Electrical Engineering, UFMA)
