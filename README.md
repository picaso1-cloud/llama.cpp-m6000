# llama.cpp-m6000 — Maxwell `sm_52` (Quadro M6000 24 GB) Optimized Fork

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![CUDA](https://img.shields.io/badge/CUDA-12.6%20(sm__52)-76B900.svg)](#build-from-source)
[![Release](https://img.shields.io/badge/production%20tag-v8.4--m6000--mtp-brightgreen.svg)](#benchmark-results)

A **100% MIT / commercial-safe** fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) engineered specifically for **NVIDIA Maxwell `sm_52` (`GM200` / Quadro M6000 24 GB)** — bringing modern MoE, hybrid Gated-DeltaNet, FlashAttention, CUDA Graphs, and Multi-Token Prediction (MTP) workloads to peak throughput on pre-Pascal silicon (no native `dp4a`, no Tensor Cores, no fast FP16, `48 KiB` smem/CTA).

> **Universal across architectures & quants:** ~90% of the kernel optimizations (`XMAD`/`VMAD` `dp4a`, `MMQ=4`, `WPR=auto`, `FAST_VHEAD`, `Sparse FA`, `GRAPH_SHAPE_KEY`, `Planar Q6_K`/`Q8_0`, `FUSE_GLU`, `INDEXER_T4`) accelerate **all** dense, MoE, hybrid, and embedding models across `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `IQ*` quants.

---

## Verified Hardware Baseline

- **GPU:** NVIDIA Quadro M6000 24 GB (`GM200`, `sm_52`, 24 SMs / 3,072 cores, `7.07 TFLOPS` FP32, `290.1 GB/s` measured GDDR5, 250 W TDP cap, stock clocks — non-ECC GDDR5)
- **Host:** AMD Ryzen 7 5700G, 62 GiB RAM, Ubuntu 24.04.5 LTS
- **Driver / Toolkit:** NVIDIA R580 LTS (`580.196.07`), CUDA `12.6.85`
- **Correctness Gates:** `test-backend-ops` `MUL_MAT 2883/2883 PASS` (`0 NaN`), `MUL_MAT_ID 1518/1518 PASS`, `GATED_DELTA_NET 94/94 PASS`, `cuobjdump` `STACK:0, LOCAL:0`

---

## Benchmark Results (`v8.4-m6000-mtp`)

### 1. Multi-Model Matrix (`llama-bench`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -r 3`, 3-rep medians)

| Model | Size | Quant | `pp512` | `pp2048` | `pp4096` | `tg128` (raw) | Speculative / Notes |
|---|---:|---|---:|---:|---:|---:|---|
| **Qwen4-TableFree-Q3_K_XL** (35B-A3B MoE) | 15.5 GB | `IQ3_XXS` | **473.0** | **535.0** | **512.3** | **42.09** | **`49.9 tg`** (`MTP n=1`, 70.3% acc) · **`50.3 tg`** (`MTP n=2`, 61.1% acc) |
| **Qwen3.6-35B-A3B** (MoE) | 14.3 GB | `IQ3_S` | **491.4** | **525.2** | — | **47.10** | MTP-capable |
| **MiniCPM5-15B-A2.5B** (MoE) | 9.1 GB | `Q4_K_M` | **368.5** | **525.3** | — | **69.49** | `GGML_CUDA_SM52_MMQ=0` (**+54.1%** `pp2048` vs `MMQ=4`; `529.7` w/ unary-mul fuse) |
| **LFM3-Omni-2B** (Hybrid) | 1.7 GB | `Q8_0` | **1,342.3** | **1,492.2** | — | **102.28** | Always-on orchestrator |
| **nomic-embed-text-v1.5** (Embed) | 139 MB | `Q8_0` | **13,425.2** | — | — | — | **`3.80×`** vs baseline (`3,533`) |
| **Neutrino-2** (Dense) | 17.4 GB | `Q5_0` | **242.9** | — | — | **27.58** | Dense Q5_0 |

### 2. `Qwen4-TableFree-Q3_K_XL` Optimization Progression

| Milestone | `pp512` | `pp2048` | `pp4096` | Raw `tg128` | `MTP` `tg` | Key Change |
|---|---:|---:|---:|---:|---:|---|
| Run #6 (`v3-m6000-xmad`) | `262.8` | — | — | — | `32.6` (`n=3`) | Initial XMAD `dp4a` fork |
| `v7.1` (`gm200` turbo switches) | `450.5` | `442.9` | `428.3` | `40.89` | `45.5` (`n=1`) | `MMQ=4`, `FAST_VHEAD`, `INDEXER_T4`, `GRAPH_SHAPE_KEY` |
| `v8.0-m6000-prefill` | `476.3` | `538.9` | `514.9` | `40.98` | `48.2` (`n=1`) | `-b 2048 -ub 2048`, `GDN_CHUNK=1`, 11 MIT pre-Turing patches |
| `v8.2-m6000-planar-clean` | `473.0` | `535.0` | `512.3` | `42.09` | `48.8` (`n=1`) | 3D MoE Planar `IQ3_XXS` (`MMQ`+`MMVQ`), `iq3xxs_grid_smem`, MIT patch 54 |
| **`v8.4-m6000-mtp` (LIVE)** | **`473.0`** | **`535.0`** | **`512.3`** | **`42.09`** | **`49.9` (`n=1`) / `50.3` (`n=2`)** | `qwen4exp` MTP `kv_only` skip + per-shape MTP `graph_slots` cache |

---

## Build From Source (`sm_52`)

```bash
git clone -b m6000-gm200-v8.4-mtp https://github.com/picaso1-cloud/llama.cpp-m6000.git
cd llama.cpp-m6000

cmake -B build-m6000 \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=52 \
  -DGGML_CUDA_FA_QUANTS=all \
  -DGGML_CUDA_CUB_3DOT2=ON \
  -DGGML_CUDA_NCCL=OFF

cmake --build build-m6000 -j$(nproc) --target llama-server llama-bench test-backend-ops
```

> **Note:** Always compile native `-DCMAKE_CUDA_ARCHITECTURES=52` (no PTX JIT fallback). `-DGGML_CUDA_CUB_3DOT2=ON` is required for stable `--backend-sampling` (`-bs`).

---

## Recommended Production Runtime Commands

### Qwen4-35B-A3B (`IQ3_XXS` / `Q3_K_XL` + Embedded MTP) — **`49.9–50.3 tg`, `535 pp2048`**
```bash
GGML_CUDA_SM52_PLANAR_IQ3_XXS=1 \
./build-m6000/bin/llama-server \
  -m Qwen4-TableFree-Q3_K_XL.gguf \
  -ngl 99 -fa on -c 16384 -np 1 \
  -b 2048 -ub 2048 \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0.0 \
  -bs --reasoning off --jinja
```
*(Use `--spec-draft-n-max 2` for `50.3 tg` on echo-heavy/coding workloads, or `n-max 1` for `49.9 tg` with `70.3%` acceptance on JSON-schema accounting workloads.)*

### MiniCPM5-15B-A2.5B (`Q4_K_M`, 160 experts / top-16) — **`69.5 tg`, `525–530 pp2048`**
```bash
GGML_CUDA_SM52_MMQ=0 \
./build-m6000/bin/llama-server \
  -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -ngl 99 -fa on -c 16384 -np 1 \
  -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 -bs --jinja
```
*(Setting `GGML_CUDA_SM52_MMQ=0` routes MiniCPM5's dense `top-16/160` MoE prefill to Maxwell's `7.07 TFLOPS` FP32 `cuBLAS SGEMM`, boosting `pp512` by **+47.7%** and `pp2048` by **+54.1%** with zero decode loss. Optionally add `GGML_CUDA_FUSE_UNARY_MUL_SLICES=1` for `529.7 pp2048`.)*

### LFM3-Omni-2B (`Q8_0`) — **`102–105 tg`, `1,492 pp2048`**
```bash
./build-m6000/bin/llama-server \
  -m LFM3-Omni-2B-Q8_0.gguf \
  -ngl 99 -fa on -c 8192 -np 1 \
  -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0
```

### nomic-embed-text-v1.5 (`Q8_0`) — **`13,425 pp512`**
```bash
./build-m6000/bin/llama-server \
  -m nomic-embed-text-v1.5.Q8_0.gguf \
  -ngl 99 --embeddings --pooling mean -c 2048 -b 2048 -ub 2048
```

---

## Tuning Knobs & Environment Variables

| Env Var | Default | Purpose |
|---|---|---|
| `GGML_CUDA_SM52_PLANAR_IQ3_XXS` | `0` (set `=1` for `IQ3_XXS`) | In-place 3D MoE planar `[qs][d]` repack for `IQ3_XXS` (`MMQ` + `MMVQ` + `iq3xxs_grid_smem`) |
| `LLAMA_GRAPH_SLOTS` | `1` (baked ON for MTP) | Per-shape `(n_tokens <= 8, has_outputs)` scheduler + CUDA graph cache in MTP context (`=0` to disable) |
| `GGML_CUDA_SM52_GDN_CHUNK` | `1` (baked ON) | Chunked `sm_52` Gated-DeltaNet autoregressive kernel (`+3.6%` `pp2048`) |
| `GGML_CUDA_SM52_MMQ` | `4` (baked ON; use `=0` for high-activation `Q4_K` MoE like MiniCPM5) | Hybrid `sm_52` MMQ/cuBLAS dispatch (`4`: MoE+`ne11<=64` MMQ for 256-expert sparse MoE; `0`: full FP32 cuBLAS prefill for dense/high-activation MoE) |
| `GGML_CUDA_SM52_WPR` | `auto` (baked ON) | Multi-warp-per-row `MMVQ` + hoisted `Q8_0` & 2-phase `batch_hoist<2..6>` |
| `GGML_CUDA_GRAPH_SHAPE_KEY` | `1` (baked ON) | Shape-keyed CUDA graph caching |
| `GGML_CUDA_SM52_SPARSE_FA` | `1` (baked ON) | Pre-Turing compact-mask sparse FlashAttention |
| `GGML_CUDA_SM52_FAST_VHEAD` | `1` (baked ON) | Fast Maxwell `lm_head` path (LoRA-safe) |
| `GGML_CUDA_SM52_INDEXER_T4` | `1` (baked ON) | Tuned QSA lightning indexer |
| `GGML_CUDA_GDN_PROLOGUE_MAX_TOK` | `32` (pre-Turing) | Prevents per-warp RMS norm recomputation during long prompt ubatches (MIT patch 54) |
| `GGML_CUDA_SM52_GDN_WY` | `0` (keep `0`) | Experimental FP32 FFMA WY DeltaNet (`94/94 PASS`, ~6% slower than `GDN_CHUNK=1` without Tensor Cores) |

### Known Pitfalls (Do NOT Enable on `sm_52`)
- **Never use `--fit on` with MTP** (known upstream model-load crash).
- **Never use `-ctk iq4_nl -ctv iq4_nl`** (`~5×` prefill regression / `pp4096` timeout on Maxwell; use `q8_0/q8_0` or `q4_0/q4_0` for VRAM savings).
- **Do not use `ngram-mod` on JSON-schema / tool-call workloads** (acceptance collapses inside escaped JSON).
- **Do not use `DFlash2` on `sm_52` with `IQ3_XXS` targets** (measured `12.2–34.5 tg` vs `MTP n=1`'s `49.9 tg` due to BF16→IQ3 hidden-state shift and no Tensor Cores).
- **Do not overclock non-ECC GDDR5** (risk of silent bit-flips at long context).

---

## Key Optimizations & MIT Attribution

| Source | License | Contribution |
|---|---|---|
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | MIT | Upstream base + `DFlash2` PRs (`#34431`, `#33695`, `#34791`) |
| [`shinbunbun/llama-cpp-p100-patches`](https://github.com/shinbunbun/llama-cpp-p100-patches) | MIT | 12 pre-Turing prefill/decode patches (`14, 15, 21, 28, 29, 34, 37, 38, 42, 47, 54, 68, 72`) |
| [`miminashi/llama.cpp-m10`](https://github.com/miminashi/llama.cpp-m10) | MIT | `qwen4exp` MTP `kv_only` fast-path (`9465403f`) + per-shape MTP `graph_slots` (`e711d07d`, `6a359453`) |
| `gm200-r28` / Maxwell community | MIT | `XMAD`/`VMAD` `dp4a`, `WPR=auto`, `MMQ=4`, `Planar Q6_K`/`Q8_0`/`IQ3_XXS`, `FAST_VHEAD`, `Sparse FA` |

---

# Upstream `llama.cpp` Documentation

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## M6000 / GM200 Fork — Pre-Turing (sm_52) Optimization Guide

> **Fork:** `picaso1-cloud/llama.cpp-m6000` · **Branch:** `m6000-gm200-v8-prefill` · **Tag:** `v8.0-m6000-prefill` (commit `298f083dd`)
> **Target:** NVIDIA Quadro M6000 (24 GB, sm_52, Pascal) · CUDA 12.6 · Driver 580.196.07
> **Goal:** State-of-the-art LLM inference on pre-Turing GPUs (no Tensor Cores, no dp4a, no fast FP16)

This fork optimizes llama.cpp for pre-Turing NVIDIA GPUs (Maxwell/Pascal, sm_52). It is the production engine behind the homelab1 inference stack (LFM3-Omni-2B, Qwen4-TableFree-Q3_K_XL, MiniCPM5).

---

### What's Changed (vs upstream)

#### 1. XMAD / VMAD dp4a Emulation (v3)
- Replaced software dp4a with hardware XMAD/VMAD instructions on sm_52
- `mmvq.cu` routes sm_52 to `XMAD/VMAD` dp4a (closing `sacroferno` patch series)
- MMQ tile sizes tuned for Pascal: `MMQ_PARAMETERS_MAXWELL` (1 warp × 4 rows)

#### 2. Gated DeltaNet FP32 WY Kernel (v8 Stage 2)
- Full FP32 WY kernel: `fmaf()` product replacing 3 MMA calls, FP32 matrix/load/store
- Shared memory: 37.125 KiB (fits 48 KiB budget, `STACK:0`/`LOCAL:0`)
- Env gate: `GGML_CUDA_SM52_GDN_WY=1`
- **Numerical:** PPL=1.0006 (identical with/without), greedy generation "Paris" PASS
- **test-backend-ops:** 94/94 GATED_DELTA_NET PASS

#### 3. Planar IQ3_XXS Repacking (v8 Stage 3)
- `sm52_repack_iq3_xxs_per_row_kernel` + `ggml_cuda_planar_iq3_xxs_maybe_repack()`
- Misaligned 98-byte blocks → 16-byte-aligned planes (qs: 96B, d: grouped)
- IQ3_XXS = 75.5% of Qwen4-TableFree weights (114 tensors, 11.7 GB)
- **Benchmark:** +0.8% pp512 (477.74 → 480.61), modest (qs already aligned per-block)
- **test-backend-ops:** 23664/23664 PASS

#### 4. MIT Prefill Patches from shinbunbun (v8 Stage 1, 9 clean patches)
| Patch | File(s) | Description |
|---|---|---|
| 14 | getrows.cu | Narrow-row GET_ROWS optimization |
| 15 | llama-model.cpp | MTP draft vocab |
| 21 | ggml-backend.cpp | Scheduler reset (lazy) |
| 28 | top-k.cu | TOP_K partial sort |
| 34 | llama-context.cpp | Negative IDs handling |
| 38 | getrows.cu | Q4_0 block gather |
| 42 | qwen4exp.cpp | HC exact computation |
| 68 | fusion.cu, unary.cu | Unary mul fusion |
| 72 | ggml-cpu.c | CPU MoE miss fusion |

**Result:** pp512 +5.7%, pp2048 +21.7%, pp4096 +20.2% vs v7.1 baseline

#### 5. Zero-Code Engine Sweeps (v8 Stage 0)
- **GDN_CHUNK=1** baked as default (+3.6% pp2048, env: `GGML_CUDA_SM52_GDN_CHUNK`)
- **ub=2048** for wide prefill (+19.5% pp2048, `-b 2048 -ub 2048`)
- **fwht INT4 KV** tested (q4_0/q4_0 viable for VRAM-constrained co-host)
- **MTP prefill tax:** ~2.7% (486.8 → 473.5 prompt_ts), **MTP tg gain: +20.9%** (37.4 → 45.2)

#### 6. FAST_VHEAD Safety Guard (v8 Stage 1)
- vhead code guards with `node_idx == cgraph->n_nodes - 1` (last-node check)
- LoRA adapters add nodes after output MUL_MAT → vhead safely doesn't fire
- Existing guards sufficient; documented + verified

#### 7. MTP ctx_dft Prefill (v8 Stage 1)
- `output = (k == n_tokens - 1)` ensures only last token produces logits during prefill
- Draft context only computes LM_HEAD on final prompt token

#### 8. Sparse Flash Attention (lxe corpus, Tier 1)
- `use_sparse` / `compact_mask` for sparse KV skipping
- +50-55% prefill at 53K+ context (at 16K production context, expect materially less)

#### 9. FAST_VHEAD + 4-token lookup + 2-stage bit-plane (Magic Keys, deferred Tier 3)

---

### Performance Numbers (v8.0-m6000-prefill)

#### Qwen4-TableFree-Q3_K_XL (15 GB, Tier-1 production)
| Metric | v7.1 baseline | v8.0 (Stage 0+1) | Delta |
|---|---:|---:|---:|
| pp512 | 450.50 | 476.31 | +5.7% |
| pp2048 | 442.91 | 538.92 | +21.7% |
| pp4096 | 428.25 | 514.89 | +20.2% |
| tg128 | 40.89 | 40.98 | +0.2% |
| tg (MTP) | 45.5 (v7.1) | 45.5 (v8.0) | — |
| VRAM | 15,414 MiB | 15,414 MiB | — |
| Quality | 100% acct, 4/5 coding | 100% acct, 4/5 coding | — |

#### Other Models
| Model | Engine | pp512 / pp1024 | tg | VRAM |
|---|---|---:|---:|---:|
| LFM3-Omni-2B | m6000-opt (v3) | pp1024=1521 | 105.1 | 6,504 MiB |
| nomic-embed-text-v1.5 | build-m6000 | pp512=12847 | — | 608 MiB |
| MiniCPM5-15B | GM200 (v7) | pp512=248.65 | 69.95 (v8) / 67.4 (v7.1) | 9,071 MiB |
| MiniCPM5-2B | GM200 (v7) | pp512=891.0 | 75.4 | 1,769 MiB |

#### Stage-by-Stage A/B Summary (Qwen4-TableFree)
| Stage | pp512 | pp2048 | pp4096 | tg128 |
|---|---:|---:|---:|---:|
| v7.1 baseline | 450.50 | 442.91 | 428.25 | 40.89 |
| Stage 0 (GDN_CHUNK + ub=2048) | 462.25 | 529.45 | 509.10 | 40.97 |
| Stage 1 (9 patches) | 476.31 | 538.92 | 514.89 | 40.98 |
| Stage 2 (WY kernel) | 463.67 | 518.60 | — | 40.2 |
| Stage 3 (planar IQ3_XXS) | 480.61 | — | — | — |

---

### Build Instructions (sm_52)

```bash
# Clone
git clone https://github.com/picaso1-cloud/llama.cpp-m6000.git
cd llama.cpp-m6000
git checkout m6000-gm200-v8-prefill

# Build (CUDA 12.6, sm_52)
mkdir -p build-gm200-v8 && cd build-gm200-v8
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=52 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_GRAPHS=ON
make -j$(nproc) llama-server llama-bench

# Build for CPU-only (m6000-opt, no CUDA)
# mkdir build-m6000 && cd build-m6000
# cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
# make -j$(nproc) llama-server
```

### Production Flags & Environment

#### Qwen4 (GM200 v8, on-demand :8092)
```bash
# Environment
export GGML_CUDA_SM52_WPR=auto
export GGML_CUDA_GRAPH_SHAPE_KEY=1
export GGML_CUDA_SM52_MMQ=4
export GGML_CUDA_SM52_INDEXER_T4=1
export GGML_CUDA_SM52_FAST_VHEAD=1
export GGML_CUDA_SM52_GDN_CHUNK=1
export GGML_CUDA_SM52_PLANAR_IQ3_XXS=1
export LLAMA_MTP_DEV_STAGE=1
export LLAMA_MTP_SKIP_POS0=1

# Flags
llama-server \
  -m models/qwen4-tablefree/Qwen4-TableFree-Q3_K_XL.gguf \
  -ngl 99 -fa on -c 16384 -np 1 \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0.0 \
  -b 2048 -ub 2048 \
  --reasoning off --jinja
```
**Expected:** tg ~45.5 (MTP), prompt_ts ~75-82, accept ~76%, VRAM ~15.4 GiB

#### LFM3 (m6000-opt v3, always-on :8091)
```bash
llama-server \
  -m models/lfm3/LFM3-Omni-2B-Q8_0.gguf \
  -ngl 99 -fa on -c 8192 -np 1 \
  -ctk q8_0 -ctv q8_0 \
  -b 512 -ub 512
```
**Expected:** tg ~105.1, pp1024 ~1521, VRAM ~6.5 GiB

#### Embedding (build-m6000, always-on :8082)
```bash
llama-server \
  -m models/nomic-embed-text-v1.5.Q8_0.gguf \
  -ngl 99 -fa on -c 2048 -np 1 \
  --embedding
```
**Expected:** pp512 ~12847, VRAM ~608 MiB

#### MiniCPM5 (GM200 v8, on-demand :8094)
```bash
llama-server \
  -m models/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -ngl 99 -fa on -c 16384 -np 1 \
  -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 2048
```
**Expected:** tg ~70.0, pp512 ~248.65, VRAM ~9.1 GiB

---

### Test & Quality Gates

```bash
# Backend ops (full suite)
./build-gm200-v8/bin/test-backend-ops

# Gated DeltaNet (subset)
./build-gm200-v8/bin/test-backend-ops --filter GATED_DELTA_NET

# Numerical check
./build-gm200-v8/bin/llama-cli -m model.gguf -p "The capital of France is" -n 5
# Expected: "Paris"

# cuobjdump audit (no spills)
/usr/local/cuda-12.6/bin/cuobjdump --dump-resource-usage build-gm200-v8/bin/libggml-cuda.so | grep -E 'STACK|LOCAL' | sort -u
# Expected: STACK:0, LOCAL:0
```

---

### Co-Host Combinations (24 GB VRAM)

| Combo | Models | VRAM | Free | Status |
|---|---|---:|---:|---|
| A (lean + Qwen4) | LFM3 + nomic + lpcache + Qwen4 v8 | 19,114 MiB | 5,349 MiB | ✅ PASS |
| B (lean + MiniCPM5) | LFM3 + nomic + lpcache + MiniCPM5 | 17,960 MiB | 6,505 MiB | ✅ PASS |

---

### License & Attribution

| External Reference | License | Usage |
|---|---|---|
| shinbunbun/llama-cpp-p100-patches | MIT | 9 prefill patches |
| BitMakerMan/Strata-maxwell-IQ3_s | MIT | Planar IQ3_XXS repack reference |
| alesha-pro/Tundra | MIT | QSA query batching reference |
| bpx03/QEngine | MIT | Parallel embedding gather reference |
| lxe/inference-optimization | MIT | Sparse Flash Attention corpus |

---

### Links

- **GitHub:** https://github.com/picaso1-cloud/llama.cpp-m6000
- **Branch:** `m6000-gm200-v8-prefill` · **Tag:** `v8.0-m6000-prefill`
- **Reports:** `~/m6000-lab/archive/reports/` (25 handoff reports)
- **Research:** `~/m6000-lab/archive/misc/FUTURE_PLANNING_RESEARCH.md` + `IMPLEMENTATION_PLAN_MAGIC_KEYS.md`

---

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
