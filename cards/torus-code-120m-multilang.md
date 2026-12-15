# Model Card: `torus-code-120m-multilang` (Stage 4 2.2-Epoch Multi-Language Flagship)

- **Checkpoint:** `checkpoints/stage4_torus_120m_int4_multilang.npz` (`478.27 MB` FP32 master weights)
- **Sidecar:** `checkpoints/stage4_torus_120m_int4_multilang.meta.json`
- **Tokenizer:** `tokenizers/bpe_4096.json` (lossless UTF-8 Byte-Level BPE, `V = 4096`, `2.82 bytes/token`)

## Architecture
- **Parameters:** `119,558,400` (`119.56M`)
- **Geometry:** `12` layers, `D = 768`, `H = 12` heads (`head_dim = 64`), SwiGLU `hidden_dim = 3072`, Pre-RMSNorm, **QK-RMSNorm**, RoPE (`base = 10000`), trained at `T = 512` (inference cache supports up to `T = 1024`)
- **ATG Quantization:** Native `SplitLatticeLinear` INT4 STE (`bits = 4`, `deadzone = 0.65`) trained with Blackwell BF16 Tensor Core GEMMs and BF16 Tensor Core FlashAttention-2

## Training Details
- **Corpus:** `152.12 MB` content-deduplicated 5-domain corpus (`21,676` train documents / `53.91M` unique tokens): Python (`36.52 MB`), C/C++/CUDA/TORUS (`42.42 MB`), JS/TS/QML/Shell/Lua/Perl (`28.31 MB`), Technical Docs (`12.52 MB`), and Linux/POSIX Manpages (`32.35 MB`), with 4 strictly package-disjoint validation shards (`4.39M` total held-out tokens).
- **Horizon:** `29,000` total steps (`13k` Epoch 1 + `16k` WSD continuation) = **`118.79M` tokens (`2.20` epochs)** on 1× RTX 5080 (`~29,600 tok/s`).
- **Emergent Heavy-Tail Outlier Trajectory:** `max/std` grew naturally from **`7.20 -> 13.80 -> 16.52`** (`16.39` final) while `SplitLatticeLinear` smoothly absorbed heavy-tail outliers into **`2.368%`** sparse $2^q K$ entries (`2,681,663` integer coordinates) with zero loss spikes.

## Verified Metrics (`results/stage4_120m_multiepoch_results.json`, `results/stage4_causal_kv_results.json`)
| Held-Out Domain | Epoch 1 (`53.25M` tok) | Epoch 2.2 (`118.79M` tok) | Improvement |
|---|---:|---:|---:|
| **Python** (`920K` val tok) | `8.012` | **`7.487`** | `-6.6%` |
| **C / C++ / CUDA** (`1.49M` val tok) | `6.552` | **`6.130`** | `-6.4%` |
| **Web / Sys (JS/Shell/QML)** (`579K` val tok) | `6.469` | **`6.072`** | `-6.1%` |
| **Docs / Linux Manpages** (`1.40M` val tok) | `9.593` | **`8.757`** | `-8.7%` |
| **4-Domain Macro Average** | **`7.657`** | **`7.112`** | **`-7.1%`** |

| Systems & Deployment Metric | Verified Result |
|---|---|
| **Held-Out 60-Function Python AST Syntax-Parseable Rate** | Greedy `63.3%` · `rep=1.18` `65.0%` · **Simulated Causal `TwoErrorKVCache (r=48)` `70.0%`** *(syntax via `ast.parse` only, NOT functional `pass@1`)* |
| **Packed-INT4 + CSR $2^q K$ Memory Breakdown** | Block weights (+norms): `64.76 MiB` re-packed (`65.2 MiB` live `last_q_phys`) vs. `432.08 MiB` FP32 · FP32 embed + LM head: `24.00 MiB` · **Total weights: `88.76 MiB` (`5.14×` vs. `456.08 MiB`)** · Dense FP32 KV-cache (`T=1024`): `72.00 MiB` *(excludes `< 0.1 MiB` scratch & CUDA driver context)* |
| **RTX 5080 C/CUDA-Graph Decode Throughput** | **`1,419.1 tok/s`** Stream (`1.55×` vs. `912.6`) / **`1,435.7 tok/s`** Burst (`1.58×` vs. `907.6`) |
| **On-GPU `@verify(crt)` SDC Check (`3072×768`)** | **`1.069 ms`** (`100%` fault detection) |
| **Appendix A Chunked Erasure Recovery (`478.27 MB`, 13 chunks, 2/6 wiped)** | **`max_diff = 0.0`** (`3.58 s` encode / `5.70 s` recover) |

## Limitations
Trained for `118.79M` tokens (~`1.0×` parameter count, ~20× below Chinchilla-optimal `2.4B` tokens for 120M parameters). Strong multi-language syntax and structure, but not instruction-tuned and prone to occasional greedy repetition on open-ended prompts without repetition penalty (`rep=1.18` recommended).
