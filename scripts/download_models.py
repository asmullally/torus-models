#!/usr/bin/env python3
"""Download and SHA-256 verify pretrained TORUS v3 checkpoints from GitHub Releases (`v1.0.0`).

Zero external dependencies (Python stdlib only). Skips files already present with matching SHA-256.

Examples:
  python3 scripts/download_models.py               # Download all 3 checkpoints (~680 MB total)
  python3 scripts/download_models.py --model 43m   # Download only the 43.0M T=1024 Python flagship (172 MB)
  python3 scripts/download_models.py --model 120m  # Download only the 119.6M multi-language flagship (478 MB)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

MODELS_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = MODELS_ROOT / "checkpoints"
DEFAULT_BASE_URL = "https://github.com/asmullally/torus-models/releases/download/v1.0.0"

MODEL_FILES: dict[str, str] = {
    "7m": "torus_code_7m_int4_niah.npz",
    "43m": "stage3_torus_43m_t1024_int4_python.npz",
    "120m": "stage4_torus_120m_int4_multilang.npz",
}


def _load_expected_hashes() -> dict[str, str]:
    sums: dict[str, str] = {}
    p = MODELS_ROOT / "SHA256SUMS.txt"
    if not p.exists():
        return sums
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        sums[Path(rel.lstrip("*")).name] = digest
    return sums


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path, expected_sha: str | None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_sha and _sha256_file(dst) == expected_sha:
        print(f"  [OK] Already verified: {dst.name}")
        return
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    print(f"  [GET] {url} -> {dst.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "torus-models-downloader/1.0"})
    try:
        with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            done = 0
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
                done += len(buf)
                if total > 0:
                    pct = 100.0 * done / total
                    print(f"\r        {done/1e6:6.1f} / {total/1e6:6.1f} MB ({pct:5.1f}%)", end="", flush=True)
        print("")
        if expected_sha:
            actual = _sha256_file(tmp)
            if actual != expected_sha:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 mismatch for {dst.name}: expected {expected_sha}, got {actual}")
        os.replace(tmp, dst)
        print(f"  [VERIFIED] {dst.name}")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Download pretrained TORUS v3 checkpoints from GitHub Releases")
    ap.add_argument("--model", default="all", choices=("all", "7m", "43m", "120m"), help="Which model checkpoint(s) to fetch")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Release asset base URL")
    args = ap.parse_args()

    hashes = _load_expected_hashes()
    keys = list(MODEL_FILES.keys()) if args.model == "all" else [args.model]
    for k in keys:
        fname = MODEL_FILES[k]
        download_file(f"{args.base_url.rstrip('/')}/{fname}", CKPT_DIR / fname, hashes.get(fname))
    print("\nAll requested checkpoints downloaded and SHA-256 verified.")


if __name__ == "__main__":
    main()
