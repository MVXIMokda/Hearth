"""Resumable multi-threaded HTTP Range downloader for Hugging Face model weights."""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def download_file_parallel(
    url: str,
    dest: Path,
    workers: int = 8,
    chunk_size: int = 16 * 1024 * 1024,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    head = session.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    total = int(head.headers.get("Content-Length", "0"))
    accept_ranges = head.headers.get("Accept-Ranges", "").lower() == "bytes"

    if dest.exists() and total > 0 and dest.stat().st_size == total:
        print(f"[skip] {dest.name} already complete ({total / 1e6:.1f} MB)")
        return

    if not accept_ranges or total < 32 * 1024 * 1024:
        print(f"[single] Downloading {dest.name} ({total / 1e6:.1f} MB)...")
        with session.get(final_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as f:
                for blk in r.iter_content(chunk_size=1024 * 1024):
                    if blk:
                        f.write(blk)
            tmp.replace(dest)
        print(f"[done] {dest.name}")
        return

    parts_dir = dest.parent / f".parts_{dest.name}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    ranges: list[tuple[int, int, int, Path]] = []
    idx = 0
    for start in range(0, total, chunk_size):
        end = min(total - 1, start + chunk_size - 1)
        part_path = parts_dir / f"part_{idx:05d}.bin"
        ranges.append((idx, start, end, part_path))
        idx += 1

    print(
        f"[parallel x{workers}] {dest.name}: {total / 1e9:.2f} GB in {len(ranges)} chunks...",
        flush=True,
    )
    t0 = time.perf_counter()

    def fetch_part(item: tuple[int, int, int, Path]) -> int:
        p_idx, s, e, p_path = item
        expected = e - s + 1
        if p_path.exists() and p_path.stat().st_size == expected:
            return expected

        for attempt in range(8):
            try:
                existing = p_path.stat().st_size if p_path.exists() else 0
                if existing > expected:
                    p_path.unlink(missing_ok=True)
                    existing = 0
                req_start = s + existing
                if req_start > e:
                    return expected
                headers = {"Range": f"bytes={req_start}-{e}"}
                mode = "ab" if existing > 0 else "wb"
                with requests.get(final_url, headers=headers, stream=True, timeout=(15, 45)) as r:
                    if r.status_code not in (200, 206):
                        r.raise_for_status()
                    with p_path.open(mode) as f:
                        for blk in r.iter_content(chunk_size=512 * 1024):
                            if blk:
                                f.write(blk)
                if p_path.stat().st_size == expected:
                    return expected
            except Exception:
                time.sleep(min(5, 1 + attempt))
        raise RuntimeError(f"Failed chunk {p_idx} ({s}-{e}) after 8 retries")

    done_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_part, item) for item in ranges]
        for fut in as_completed(futs):
            done_bytes += fut.result()
            elapsed = max(0.1, time.perf_counter() - t0)
            mbps = done_bytes / 1e6 / elapsed
            pct = 100.0 * done_bytes / total
            print(f"  {dest.name}: {pct:5.1f}% ({done_bytes/1e6:7.1f}/{total/1e6:.1f} MB, {mbps:.2f} MB/s)", flush=True)

    tmp_out = dest.with_suffix(dest.suffix + ".assembling")
    with tmp_out.open("wb") as out_f:
        for _, _, _, p_path in ranges:
            with p_path.open("rb") as pf:
                while True:
                    buf = pf.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
    if tmp_out.stat().st_size != total:
        raise RuntimeError(f"Size mismatch assembling {dest.name}: {tmp_out.stat().st_size} != {total}")
    tmp_out.replace(dest)
    for _, _, _, p_path in ranges:
        p_path.unlink(missing_ok=True)
    parts_dir.rmdir()
    print(f"[done] {dest.name} saved ({total / 1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--f5", action="store_true", help="Download Misha24-10/F5-TTS_RUSSIAN weights")
    parser.add_argument("--latentsync", action="store_true", help="Download ByteDance/LatentSync-1.5 weights")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if not args.f5 and not args.latentsync:
        args.f5 = True
        args.latentsync = True

    if args.f5:
        f5_dir = ROOT / "models" / "f5_tts_ru"
        download_file_parallel(
            "https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN/resolve/main/F5TTS_v1_Base/vocab.txt",
            f5_dir / "vocab.txt",
            workers=args.workers,
        )
        download_file_parallel(
            "https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN/resolve/main/F5TTS_v1_Base_v2/model_last_inference.safetensors",
            f5_dir / "model_last_inference.safetensors",
            workers=args.workers,
        )

    if args.latentsync:
        ls_dir = ROOT / "third_party" / "LatentSync" / "checkpoints"
        download_file_parallel(
            "https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/whisper/tiny.pt",
            ls_dir / "whisper" / "tiny.pt",
            workers=args.workers,
        )
        download_file_parallel(
            "https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/latentsync_unet.pt",
            ls_dir / "latentsync_unet.pt",
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
