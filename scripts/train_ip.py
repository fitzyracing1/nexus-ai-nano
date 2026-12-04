#!/usr/bin/env python3
# Copyright (c) 2026 Joshua Almeida
"""Train and pack the IP-recovery models into nexus_ai_sub_nano/ip/models/.

Usage:  python scripts/train_ip.py --mode all --seeds 16
All data is synthetic and generated in-repo. Writes <mode>.sbl1 and merges the
mode's entry into manifest.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nexus_ai_sub_nano.ip.common import MODES  # noqa: E402
from nexus_ai_sub_nano.ip.net import MODELS_DIR  # noqa: E402
from nexus_ai_sub_nano.ip.train import build_mode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", *MODES])
    ap.add_argument("--seeds", type=int, default=8, help="codec base seeds to try per block size")
    ap.add_argument("--steps", type=int, default=None, help="fp32 training steps")
    ap.add_argument("--ft-steps", type=int, default=None)
    ap.add_argument("--block", type=int, default=None, help="fix one block size (default: try several)")
    args = ap.parse_args()
    manifest_path = MODELS_DIR / "manifest.json"
    for mode in (MODES if args.mode == "all" else [args.mode]):
        blob, entry = build_mode(mode, args.seeds, args.steps, args.ft_steps, args.block)
        (MODELS_DIR / f"{mode}.sbl1").write_bytes(blob)
        # Re-read just before writing so parallel runs do not clobber each other.
        manifest = (json.loads(manifest_path.read_text())
                    if manifest_path.exists() else {"models": {}})
        manifest["models"][mode] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[{mode}] wrote {len(blob)} bytes; validation exact-IP "
              f"{entry['val_exact_seedcoded']:.4f} (fp32 {entry['val_exact_fp32']:.4f})",
              flush=True)


if __name__ == "__main__":
    main()
