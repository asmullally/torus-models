# Model Card: `torus-code-43m-python` (Stage 3 `T=1024` Python Flagship)

- **Checkpoint:** `checkpoints/stage3_torus_43m_t1024_int4_python.npz` (`172.06 MB` FP32 master weights)
- **Sidecar:** `checkpoints/stage3_torus_43m_t1024_int4_python.meta.json`
- **Tokenizer:** `tokenizers/bpe_2048.json` (lossless UTF-8 Byte-Level BPE, `V = 2048`, `2.83 bytes/token`)

## Architecture
- **Parameters:** `43,005,952` (`43.01M`)
- **Geometry:** `12` layers, `D = 512`, `H = 8` heads (`head_dim = 64`), SwiGLU `hidden_dim = 1536`, Pre-RMSNorm, **QK-RMSNorm**, RoPE (`base = 10000`), native context **`T = 1024`**
- **ATG Quantization:** Native `SplitLatticeLinear` INT4 STE (`bits = 4`, `deadzone = 0.65`, hysteresis refresh) trained in Blackwell BF16 Tensor Core precision (`mma.sync.m16n8k16` + BF16 FlashAttention-2)

## Training Details
- **Corpus:** `34.75 MB` AST-valid Python (`2,590` train files / `12.26M` tokens; strictly module-disjoint `263` held-out validation files / `874.8K` tokens)
- **Horizon:** `6,000` steps = **`49.15M` tokens** (~4.0 epochs) under WSD learning-rate schedule
- **Throughput:** **`63,742 tok/s`** (`12.85 min` wall-clock on 1× RTX 5080)
- **Outlier Lattice Telemetry:** Final `max/std = 6.837`, mean kurtosis `3.094`, sparse $2^q K$ occupancy **`2.331%`** (`953,062` integer entries)

## Verified Metrics (`results/stage3_results.json`, `results/stage3_causal_kv_results.json`)
| Metric | Result |
|---|---|
| **Held-Out Val PPL (`T = 1024`)** | **`6.978`** (`14.745 -> 9.036 -> 8.212 -> 7.848 -> 7.567 -> 6.978`) |
| **Held-Out 60-Function Python AST Syntax-Parseable Rate** | Greedy `51.7%` · `rep=1.18` `63.3%` · **Simulated Causal `TwoErrorKVCache (r=48)` `71.7%`** (`70.0%` non-trivial; *syntax via `ast.parse` only, NOT functional `pass@1`*) |
| **Packed-INT4 + CSR $2^q K$ Memory Breakdown** | Block weights (+norms): `23.57 MiB` re-packed (`23.7 MiB` live `last_q_phys`) vs. `156.05 MiB` FP32 · FP32 embed + LM head: `8.00 MiB` · **Total weights: `31.58 MiB` (`5.20×` vs. `164.05 MiB`)** · Dense FP32 KV-cache (`T=1024`): `48.00 MiB` *(excludes `< 0.1 MiB` scratch & CUDA driver context)* |
| **RTX 5080 C/CUDA-Graph Decode Throughput** | **`2,828 tok/s`** Stream / **`2,805 tok/s`** Burst (**`1.99×`** vs. FP32) |
| **On-GPU `@verify(crt)` SDC Check** | **`0.703 ms`** (`100%` fault detection incl. `1,000,003` adversarial attack) |
| **Appendix A Erasure Recovery (`k=4, m=6`, 2 wiped)** | **`172.06 MB`**, `max_diff = 0.0`, recovered `PPL = 6.978` (`1.63 s` enc / `2.03 s` rec) |

## Limitations
Python-only vocabulary (`V = 2048`) trained on CPython stdlib and local packages (`49.15M` tokens); syntactic parseability is high (`71.7%` via `ast.parse`), while functional/semantic correctness is **not** measured by AST parsing and reflects the compact 43M parameter budget.
