"""Isolated CLI subprocess runner for ByteDance LatentSync v1.5 on macOS MPS/CPU."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PATH", f"/opt/homebrew/bin:{os.environ.get('PATH', '')}")
if "/opt/homebrew/bin" not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LatentSync v1.5 lip-sync inference")
    parser.add_argument("--latentsync_dir", required=True)
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--audio_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--deepcache", action="store_true")
    args = parser.parse_args()

    ls_dir = Path(args.latentsync_dir).resolve()
    video_abs = str(Path(args.video_path).resolve())
    audio_abs = str(Path(args.audio_path).resolve())
    output_abs = str(Path(args.output_path).resolve())
    os.chdir(ls_dir)
    if str(ls_dir) not in sys.path:
        sys.path.insert(0, str(ls_dir))

    from omegaconf import OmegaConf
    from scripts.inference import main as ls_main

    cfg_path = ls_dir / "configs" / "unet" / "stage2_512.yaml"
    ckpt_path = ls_dir / "checkpoints" / "latentsync_unet.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"LatentSync checkpoint missing: {ckpt_path}")

    with tempfile.TemporaryDirectory(prefix="ls_tmp_") as tmp_dir:
        ls_args = argparse.Namespace(
            unet_config_path=str(cfg_path),
            inference_ckpt_path=str(ckpt_path),
            video_path=video_abs,
            audio_path=audio_abs,
            video_out_path=output_abs,
            inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            temp_dir=tmp_dir,
            seed=1247,
            enable_deepcache=args.deepcache,
            device=args.device,
        )
        cfg = OmegaConf.load(cfg_path)
        ls_main(cfg, ls_args)


if __name__ == "__main__":
    main()
