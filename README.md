# TORUS v3 Pretrained Model Zoo (`torus-models`)

Native **Arithmetic Tensor Geometry (ATG)** language models trained completely from scratch on a single NVIDIA RTX 5080 (`sm_120`) using the zero-PyTorch, zero-CUDA-SDK **[`torus`](https://github.com/asmullally/torus)** compiler and runtime.

All models are trained natively with **Split-Lattice INT4 STE** ($Y = Z_{\text{int4}} + 2^q K + L$), **BF16 Tensor Core FlashAttention-2**, and **QK-RMSNorm** (43M & 120M), and deploy directly into the fused C/CUDA-Graph **Hardware-Packed INT4 + CSR $2^q K$** inference engine (`~6.6×` smaller transformer block weights; `~4.7–5.2×` smaller total model weights when including unquantized FP32 embeddings and LM head).

**Companion Repositories:** [`python-atg`](https://github.com/asmullally/python-atg) · [`torus`](https://github.com/asmullally/torus) · [`atg-paper`](https://github.com/asmullally/atg-paper)

---

## Model Zoo Summary

| Model | Params | Arch (`L / D / H / Hid / V`) | Training Corpus & Horizon | Held-Out Val PPL | Packed Block / Total Weights (+FP32 Emb & Head) | FP32 KV-Cache (max T) | RTX 5080 Stream / Burst Decode | Model Card |
|---|---:|---|---|---|---:|---:|---:|---|
| **`torus-code-7m`** | `7.34M` | `2L / 512 / 8 / 1536 / 512` | Code + Multi-Depth NIAH (Stage 1) | — (`96.9%` Far/Mid/Near NIAH) | `3.99` / **`5.99 MiB`** (`4.68×` vs `28.01 MiB`) | `2.25 MiB` (`T=288`) | `>5,000 tok/s` | [torus-code-7m.md](cards/torus-code-7m.md) |
| **`torus-code-43m-python`** | `43.01M` | `12L / 512 / 8 / 1536 / 2048` | `34.8 MB` Python stdlib+libs, `49.15M` tok (`T=1024`) | **`6.978`** (`T=1024`) | `23.57`* / **`31.58 MiB`** (`5.20×` vs `164.05 MiB`) | `48.00 MiB` (`T=1024`) | **`2,828` / `2,805 tok/s`** | [torus-code-43m-python.md](cards/torus-code-43m-python.md) |
| **`torus-code-120m-multilang`** | `119.56M` | `12L / 768 / 12 / 3072 / 4096` | `152.1 MB` 5-domain code+docs, `118.79M` tok (`2.20` ep, `T=512`) | **`7.112`** avg (`Py 7.49, C/C++ 6.13, Web 6.07, Docs 8.76`) | `64.76`* / **`88.76 MiB`** (`5.14×` vs `456.08 MiB`) | `72.00 MiB` (`T=1024`) | **`1,419` / `1,436 tok/s`** | [torus-code-120m-multilang.md](cards/torus-code-120m-multilang.md) |

*Memory figures are binary **MiB** (`bytes / 2²⁰`) re-packed directly from the released `.npz` checkpoints, excluding `< 0.1 MiB` single-token scratch buffers and CUDA driver context overhead. \*In-memory packing during training using cached `last_q_phys` yielded `23.7 MiB` (43M) and `65.2 MiB` (120M) for block weights + norms.*

---

## Downloading Checkpoints (GitHub Releases — Unlimited Bandwidth, Zero Git-LFS)

To keep cloning instant and avoid GitHub Free Git-LFS bandwidth limits, the `.npz` weight checkpoints (`29 MB`, `172 MB`, `478 MB`) are hosted directly on **[Release `v1.0.0`](https://github.com/asmullally/torus-models/releases/tag/v1.0.0)** and verified automatically against `SHA256SUMS.txt`:

```bash
# Download & SHA-256 verify all 3 checkpoints (~680 MB total):
python3 scripts/download_models.py

# Or fetch just one model (7m, 43m, or 120m):
python3 scripts/download_models.py --model 43m

# Or via GitHub CLI:
gh release download v1.0.0 --repo asmullally/torus-models --dir checkpoints --pattern "*.npz"
```

---

## Quick Start with `torus-repl`

Install [`torus`](https://github.com/asmullally/torus), download checkpoints above, and launch the local Packed-INT4 + CUDA-Graph REPL:

```bash
# Interactive multi-language REPL on the 119.6M model (88.76 MiB total packed weights + FP32 KV-cache):
TORUS_CHECKPOINT_DIR=./checkpoints torus-repl --model 120m

# One-shot Python function completion on the 43.0M T=1024 model (31.58 MiB total packed weights + FP32 KV-cache):
TORUS_CHECKPOINT_DIR=./checkpoints torus-repl --model 43m \
  --prompt "def flatten_dict(d, prefix=''):" --check-ast

# Verify checksums + live GPU Packed-INT4 CUDA-Graph inference across all 3 models:
sha256sum -c SHA256SUMS.txt
python3 scripts/verify_models.py
```

---

## Evaluation Traces (`results/`)

Raw machine-readable JSON logs from every training run, quantization ladder, Appendix B spam-rejection experiment, strictly causal block `TwoErrorKVCache` sweep, CRT verification audit, and Appendix A erasure-recovery test are included directly in git under `results/`:
- `stage2_results.json` — Stage 2 quantization ladder (`BF16`, `RTN/SL INT4/3/2`), Appendix B 50%-spam batch curation, and 43M Stage 2 flagship trace.
- `stage3_results.json` — Stage 3 43.0M `T=1024` trajectory, 60-function AST evaluation, CRT & erasure audits.
- `stage4_120m_results.json` — Stage 4 119.6M 1-epoch multi-language trajectory (`53.25M` tok) & outlier telemetry.
- `stage4_120m_multiepoch_results.json` — Stage 4 119.6M 2.20-epoch multi-language trajectory (`118.79M` tok), CUDA-Graph decode benchmarks, CRT & 13-chunk 478 MB erasure recovery.
- `stage3_causal_kv_results.json` & `stage4_causal_kv_results.json` — 100% strictly causal block-wise `TwoErrorKVCache` *simulated* bitrate/perplexity evaluation (zero future-token subspace leakage; reconstructed into FP32 buffers, not yet VRAM-resident compressed storage) vs. FP32 and per-token RTN INT4/3/2.

---

## Intended Use & Honest Limitations

These checkpoints are **research artifacts** validating ATG-native training, hardware-packed Split-Lattice INT4 + CSR $2^q K$ inference, Appendix B curation, and Appendix A fault-tolerant storage on single-GPU consumer hardware:
- **Sub-Chinchilla token horizon:** The 119.6M model was trained for `118.79M` tokens (~`1.0×` params vs. Chinchilla-optimal `~2.4B` tokens). It exhibits strong multi-language syntax, clean indentation, and fluent API structure, while showing small-model semantic limitations (occasional docstring/logic repetition under greedy decoding).
- **Not instruction-tuned or safety-aligned:** Base autoregressive next-token predictors only; do not deploy unsupervised in production code generation.

---

## License

GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
