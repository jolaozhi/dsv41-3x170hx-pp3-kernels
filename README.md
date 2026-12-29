# dsv41-3x170hx-pp3-kernels

**Bit-exact SM80 CUDA & Triton kernel patches for running DeepSeek-V4.1-Flash-1214 (A4NX 2.34 bpw) on 3× 64 GiB NVIDIA CMP 170HX (`PP=3`, PCIe Gen2 ×4, 170 W cap) — zero weight re-quantization, zero accuracy loss, 100% SHA-256 output parity.**

Built and measured directly on top of [`AlexBrandes/cmp170hx-deepseek-v41-flash`](https://github.com/AlexBrandes/cmp170hx-deepseek-v41-flash) pinned image:
`ghcr.io/alexbrandes/cmp170hx-dsv41-flash-a4nx@sha256:9baebc44b7711c988187b3b6fc85a58a163cfc2b4e547983629dab7342c38a3e`

[简体中文说明 (README_CN.md)](README_CN.md)

---

## Headline Results (3× 64 GiB CMP 170HX, 74 SM, 1728 MHz HBM, 170 W/card, `PP=3`, `2.34 bpw`)

### 1. Standardized 6-Scenario + Quality + 10-Min Soak Suite

| Metric | Initial 70-SM Deploy<br>(1458 MHz) | Pre-Kernel Baseline<br>(74 SM, 1728 MHz) | Round 1<br>(Patches 01+02) | **All 5 Patches Combined**<br>(01+02+03+04+05) | Delta vs Pre-Kernel |
| --- | ---: | ---: | ---: | ---: | ---: |
| **GPU KV Pool (`@262K`)** | `3.98×` | `19.60×` (`5.14M`) | `19.60×` | **`19.92×` (`5.22M`)** | **`+83.5K` tokens** |
| **1-way EN Code (`ms/step`)** | `136.94 tok/s` | `172.77` (`27.82 ms`) | `174.23` (`27.59 ms`) | **`202.76` (`23.71 ms`)** | **`+17.4%` (`-4.11 ms`)** |
| **1-way CN Prose** | `72.74 tok/s` | `74.03 tok/s` | `75.08 tok/s` | **`88.20 tok/s`** | **`+19.1%`** |
| **1-way CN Code** | `128.52 tok/s` | `155.67 tok/s` | `157.41 tok/s` | **`183.02 tok/s`** | **`+17.6%`** |
| **4-way Short (`agg tok/s`)** | `191.57` | `221.15` | `225.88` | **`262.33`** | **`+18.6%`** |
| **8-way Short (`agg tok/s`)** | `265.71` | `299.49` | `310.30` | **`342.92`** | **`+14.5%`** |
| **10-way Short (`agg tok/s`)** | — | `348.27` | `347.21` | **`396.30`** (`43.0/req`) | **`+13.8%`** |
| **12-way Short (`agg tok/s`)** | — | `382.73` | `385.21` | **`432.04`** (`39.1/req`) | **`+12.9%`** |
| **28K Prefill TTFT (`tok/s`)** | `7.63 s` | `6.723 s` (`4,092`) | `6.315 s` | **`6.140 s` (`4,480`)** | **`-8.7%` faster** |
| **64K Prefill TTFT (`tok/s`)** | — | `16.904 s` (`3,658`) | `14.369 s` | **`13.512 s` (`4,576`)** | **`-20.1%` faster** |
| **128K Prefill TTFT (`tok/s`)** | — | — | `32.167 s` (`3,871`) | **`28.716 s` (`4,337`)** | **`-10.7%` vs R1** |
| **28K / 128K Post-Prompt Decode** | `88.59` / — | `113.48` / — | `104.7` / `109.7` | **`119.01` / `132.0 tok/s`** | **`+4.9%` / `+20.3%`** |
| **Mixed Stall P99 Gap** | — | `260.0 ms` | `244.0 ms` | **`229.8 ms`** | **`-11.6%` smoother** |
| **Quality & Determinism** | — | Baseline SHA-256 | 3/3 SHA match | **3/3 SHA-256 exact match; DSpark `acc=4.807` exact; 28K/64K/128K dual-needle 100%; optimal desert problem (`1100/3`) PASS** | **Bit-exact** |
| **10-min 10-way Mixed Soak** | — | — | `226/226` (`69°C`) | **`240/240` (`0` err, `0` preempt, `70.0°C` HBM peak, `0` Xid/ECC)** | **`+6.2%` reqs, `-13.9%` P50 ITL** |

### 2. Same-Prompt `sparkDash`-Style Protocol (Greedy, Thinking Off, 400 Tokens, Median of 3)

| Concurrency | Category | Pre-Kernel (`74 SM`) | **All 5 Patches** | Gain |
| ---: | --- | ---: | ---: | ---: |
| 1 | `code` | `144.49 tok/s` (`27.96 ms`) | **`171.26 tok/s` (`23.59 ms`)** | **`+18.5%`** |
| 1 | `json` | `187.10 tok/s` (`28.13 ms`) | **`221.56 tok/s` (`23.75 ms`)** | **`+18.4%`** |
| 1 | `prose` | `87.14 tok/s` (`27.99 ms`) | **`103.29 tok/s` (`23.61 ms`)** | **`+18.5%`** |
| 1 | `structured` | `103.87 tok/s` (`27.91 ms`) | **`123.01 tok/s` (`23.56 ms`)** | **`+18.4%`** |
| 4 | `code` | `368.16 tok/s` | **`397.85 tok/s`** | **`+8.1%`** |
| 4 | `json` | `496.57 tok/s` | **`581.86 tok/s`** | **`+17.2%`** |
| 4 | `prose` | `248.45 tok/s` | **`286.08 tok/s`** | **`+15.1%`** |
| 4 | `structured` | `286.23 tok/s` | **`333.24 tok/s`** | **`+16.4%`** |

*(Note: prompts in our local `sparkDash`-style script differ from upstream's private prompt text, so compare before vs after strictly within the table above.)*

---

## What Each Patch Does

All 5 patches are orthogonal, strictly lossless, and applied cleanly against the pristine pinned upstream image:

1. **`patches/01-exl3-moe-nospill.patch`** (`csrc/exl3/{moe_prefill,moe_v2,gemm}.cu`)
   - Cuts local-memory spills in EXL3 MoE SM80 kernels from **`75 → 34` kernels** and total `STACK:` bytes from **`7,408 B → 2,216 B` (`-70.1%`)** (`moe_v2` `2→0`, `moe_prefill` `65→26`, all active `I8Shape` `0B/0B`).
   - Bit-exact (`max_abs_diff == 0`) across all 36 active `i8_t2c4` shapes (`1.001×–1.095×` kernel speedup).
2. **`patches/02-sm80-index-scores-alu.patch`** (`vllm_cmp170hx/models/deepseek_v41/ops/sm80_index_scores.py`)
   - Rewrites packed MXFP4 `e2m1` index scoring with branchless IEEE-754 ALU decode (zero `.ftz`) and exact `tl.split` left-to-right ordered head reduction (`shfl 384 → 0`, PTX instructions `-65.9%` at `w4s1`).
   - **2.38×–2.65× faster** kernel at 28K–131K with `0` bit diffs; cuts 64K TTFT by `-14.5%` alone.
3. **`patches/03-w8-grouped-multi-suh.patch`** *(Biggest Single Win!)* (`csrc/exl3/lab_once/exl3_i8_lab.cu`, `dense_w8.py`, `quant.py`)
   - **Root-cause fix**: On checkpoints like A4NX 2.34 bpw, each layer's 8 `wo_a` slices carry **8 distinct `suh` vectors**. Upstream `quant.py` required `all(torch.equal(w.suh, weights[0].suh))`, silently disabling `w8_grouped` across all 40 target + 3 MTP layers at **every** concurrency (`M=1..72`), forcing 8× Python loop + 8× quant + 8× GEMM + 8× copy per layer.
   - Adds `act_reg_grouped_multi_kernel` (per-group `suhp` device pointer table, cached before CUDA graph capture) and extends `w8_decode_grouped_mm` to `M=1..72` (chunked 3D grid sharing weight rows in L2; all active `act_reg` and `chunk` kernels `STACK:0`). Also fixes a pre-existing `STACK:8/16` spill in `act_reg_kernel<1024, 4>`.
   - Bit-exact (`int16` equality) and **`2.16×–3.84×` faster** on `wo_a 8×[1024,4096]`, unlocking **`+12%–+19%` end-to-end throughput** and saving **`~3.6 ms/step`**.
   - Single dense linears (`_w8_linear`) deliberately stay at `DECODE_MAX_M=16` because GPU microbenchmarks showed CUTLASS beats the custom skinny kernel on most shapes for `M>16`.
4. **`patches/04-upper-cand-direct-topk.patch`** (`sm80_attn_core.py`, `sm80_attn_pipeline.py`)
   - Adapts CaseyMountains' direct sparse candidate scoring + single-CTA in-register 4-byte radix top-512 remap for upper sparse layers (`L24/28/32/36`, `cand_width=16384`) onto `KV_PACK=1` packed MXFP4 index keys and Patch 02's exact ALU scorer. (Also fixes a latent `PACKED=False` bug in stock `sm80_attn_pipeline._index_score_stats_kernel`.)
   - **1.58×–5.11× faster** upper indexer (`131K M=256: 7852 → 1538 µs`) and cuts temporary graph pool from `~115 MB` to `3.0 MB` at `M=48`, boosting GPU KV capacity from **`19.60× → 19.82×`** (`19.92×` combined).
5. **`patches/05-sparse-mla-hybrid.patch`** (`csrc/dsv41_mla/sparse_mla_sm80.cu`)
   - Adds branchless `e2m1` ALU decode, `__ldg`, vectorized `uint4` packing, and `L2` prefetch hints to split `sparse_mla_inv` kernels while preserving the exact original fused `inv64<true>` kernel body (which regressed `-6.6%` when modified).
   - **14/14 configurations faster (`1.06×–1.26×`)** with `0` bit diffs.

---

## Step-Time Profile (`VLLM_SM80_LIGHT_TIMING`, Pre-Patch-03)

Measured zero-sync `%globaltimer` sum across all 3 GPUs (target + DSpark draft) on Round 1 (`B+C`):

| Scope | `c=1` (`25.66 ms`) | `c=8` (`46.84 ms`) |
| --- | ---: | ---: |
| `attn` (MLA + indexer + `wo_a`) | `12.79 ms` (`49.9%`) | `20.90 ms` (`44.6%`) |
| `ffn` (MoE routed/shared) | `10.27 ms` (`40.0%`) | `22.13 ms` (`47.3%`) |
| `mHC / norm / glue / head` | `2.11 ms` (`8.2%`) | `3.21 ms` (`6.8%`) |
| `engram` (warm lookup + proj) | `0.49 ms` (`1.9%`) | `0.60 ms` (`1.3%`) |

This profile guided Round 2 directly onto `attn + ffn` (`90%–92%` of GPU time) and explains why Engram I/O work had negligible warm decode impact.

---

## What Did NOT Work (Eliminated Tracks)

Sharing negative results so others don't repeat them:
- **`mhc_glu_decode` (SIMT `fmaf`)**: Shifted FP rounding (DSpark `mean_acc` drifted `4.807 → 5.013`) and regressed 4-way (`-16.2%`) and 28K decode (`-16.9%`).
- **`sm80_mhc_side` TP=1 sublayer stream overlap**: Built for TP=4 communication hiding; under PP=3 (`TP=1`) it added event/SM contention and was **`+166–211 µs` slower**.
- **CUDA graph expansion up to `M=72` + `METADATA_SHARE_PADDED=1`**: Cost `-0.53×` KV (`19.60× → 19.07×`), triggered a GPU0 allocation warning, regressed 28K decode `-13.8%`, and showed no warm gain at `c10/c12`.
- **Engram buffered NVMe coalescing (`row_read.h`)**: Cut raw disk read p50 by `28%–64%` offline (0 byte diffs), but warm page-cache Engram is only `1.3%–1.9%` of step time, so end-to-end gain fell below noise.
- **`w1/w3` full FP16 `suh` deduplication**: `0 / 15,360` identical pairs in the 2.34 bpw checkpoint.
- **Single dense linear `_w8_linear` beyond `M=16`**: CUTLASS beat our skinny/ws kernels on most shapes for `M=18..72` (kept at `DECODE_MAX_M=16`).
- **`VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED=1`**: Explicitly disabled by upstream when `VLLM_DEEPSEEK_V41_KV_PACK=1`.

---

## Quick Start (Build CPU-Only, Mount Into Upstream `start.sh`)

```bash
git clone https://github.com/jolaozhi/dsv41-3x170hx-pp3-kernels.git
cd dsv41-3x170hx-pp3-kernels

# 1. Clean-room CPU-only build against the pinned upstream image (~2 min, no GPU needed)
bash ./scripts/build_all.sh

# 2. Artifacts land in ./dist/:
#    _exl3_C.abi3.so, exl3_i8_lab.so, sparse_mla.so,
#    dense_w8.py, quant.py, sm80_index_scores.py,
#    sm80_attn_core.py, sm80_attn_pipeline.py
```

3. Add the environment variables from [`examples/serve_env.sh`](examples/serve_env.sh) to your `docker/serve.sh`.
4. Add the read-only `-v` bind mounts from [`examples/docker_mounts.txt`](examples/docker_mounts.txt) to `start.sh`.
5. Keep your original binaries/scripts backed up before restarting.

### Compatibility & Scope
- Strictly pinned to `ghcr.io/alexbrandes/cmp170hx-dsv41-flash-a4nx@sha256:9baebc44b7711c988187b3b6fc85a58a163cfc2b4e547983629dab7342c38a3e` (PyTorch `2.14.0+cu130`, `CXX11_ABI=1`, CUDA 13.0, `sm_80`).
- Tested on 3× CMP 170HX (64/64/64 GiB unlocked to **74 SM**, GPU0 HBM tuned to **1728 MHz** matching GPU1/2, **170 W cap**, PCIe Gen2 ×4, `LAYER_PARTITION=12,13,15`, `MAX_MODEL_LEN=262144`, `MAX_NUM_SEQS=24`).
- Upstream's `sm >= 74` guard in `quant.py` is preserved untouched.

---

## License & Credits

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for full upstream and community attribution (`AlexBrandes`, `CaseyMountains`, `mattbelli`). No upstream container images, model weights, or precompiled `.so` binaries are redistributed.
