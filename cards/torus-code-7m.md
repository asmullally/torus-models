# Model Card: `torus-code-7m` (Stage 1 Code + NIAH)

- **Checkpoint:** `checkpoints/torus_code_7m_int4_niah.npz` (`29.38 MB` FP32 master weights)
- **Sidecar:** `checkpoints/torus_code_7m_int4_niah.meta.json`
- **Tokenizer:** `tokenizers/bpe_512.json` (lossless UTF-8 Byte-Level BPE, `V = 512`)

## Architecture
- **Parameters:** `7,342,592` (`7.34M`)
- **Geometry:** `2` layers, `D = 512`, `H = 8` heads (`head_dim = 64`), SwiGLU `hidden_dim = 1536`, Pre-RMSNorm, RoPE (`base = 10000`), `qk_norm = false`, context `T <= 288`
- **ATG Quantization:** Native `SplitLatticeLinear` INT4 (`bits = 4`, `deadzone = 0.55`) on all attention and MLP projections; FP32 embeddings and LM head

## Training & Evaluation Summary
Trained from scratch on an NVIDIA RTX 5080 (`sm_120`) via the TORUS v3 autodiff engine on a zero-leakage workspace code + procedural AST-valid Python Multi-Depth Needle-in-a-Haystack (NIAH) benchmark with a strictly disjoint 80/20 `(key, value)` binding split (20% of key–value pairs never appear during training; random chance = `4.17%`).

- **Disjoint Multi-Depth NIAH Recall (Far / Mid / Near):** `96.9%` exact retrieval across unseen `(key, value)` bindings
- **Packed-INT4 + CSR $2^q K$ Memory Breakdown:** Block weights (+norms): `3.99 MiB` (`6.53×` vs. `26.01 MiB` FP32) · FP32 embed + LM head: `2.00 MiB` · **Total weights: `5.99 MiB` (`4.68×` vs. `28.01 MiB`)** · Dense FP32 KV-cache (`T=288`): `2.25 MiB` *(excludes scratch & CUDA driver context)*
- **Primary Role:** Minimal reproducible checkpoint for verifying induction-head NIAH recall, Split-Lattice INT4 STE parity, and fast unit/CI inference tests.

## Limitations
Tiny 2-layer research model trained strictly on local code + synthetic NIAH; not intended for general-purpose code generation.
