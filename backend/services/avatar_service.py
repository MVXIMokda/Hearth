"""AI Avatar service: ByteDance LatentSync v1.5 subprocess + pre-generated video segment bank."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend import config
from backend.services.rag_service import RAGService


class AvatarService:
    """Generates lip-synced avatar responses from existing video segments or LatentSync."""

    def __init__(self, rag: Optional[RAGService] = None):
        self.rag = rag
        self.segments_dir = config.AVATAR_SEGMENTS_DIR
        self.latentsync_dir = config.LATENTSYNC_DIR
        self._segment_bank_ready = False

    def latentsync_available(self) -> bool:
        ckpt = self.latentsync_dir / "checkpoints" / "latentsync_unet.pt"
        whisper_ckpt = self.latentsync_dir / "checkpoints" / "whisper" / "tiny.pt"
        return ckpt.exists() and whisper_ckpt.exists()

    def list_segments(self) -> list[str]:
        if not self.segments_dir.exists():
            return []
        return sorted(
            p.name
            for p in self.segments_dir.iterdir()
            if p.suffix.lower() == ".mp4" and p.name.startswith(("idle", "base_talk"))
        )

    def get_info(self) -> dict:
        return {
            "latentsync_available": self.latentsync_available(),
            "idle_url": "/assets/avatar/segments/idle.mp4",
            "portrait_url": "/assets/avatar/avatar_portrait.png",
            "segments": self.list_segments(),
            "segment_bank_ready": any(self.segments_dir.glob("mouth_*open.mp4")),
        }

    def update_avatar_from_media(self, data: bytes, filename: str) -> dict:
        """Accept a user photo or video and rebuild the 512x512 25fps avatar segment bank."""
        suffix = Path(filename).suffix.lower() or ".png"
        tmp_in = config.TMP_OUTPUT_DIR / f"avatar_src_{uuid.uuid4().hex}{suffix}"
        tmp_in.write_bytes(data)

        portrait_out = config.AVATAR_ASSETS_DIR / "avatar_portrait.png"
        idle_out = self.segments_dir / "idle.mp4"
        talk1_out = self.segments_dir / "base_talk_1.mp4"
        talk2_out = self.segments_dir / "base_talk_2.mp4"
        talk3_out = self.segments_dir / "base_talk_3.mp4"

        try:
            if suffix in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
                # Extract first clear frame as portrait and normalize base video segments
                subprocess.run(
                    [
                        config.FFMPEG_BIN, "-y", "-i", str(tmp_in),
                        "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512",
                        "-frames:v", "1", str(portrait_out),
                    ],
                    check=True, capture_output=True,
                )
                subprocess.run(
                    [
                        config.FFMPEG_BIN, "-y", "-i", str(tmp_in),
                        "-vf", "fps=25,scale=512:512:force_original_aspect_ratio=increase,crop=512:512",
                        "-t", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                        str(talk1_out),
                    ],
                    check=True, capture_output=True,
                )
                shutil.copyfile(talk1_out, idle_out)
                shutil.copyfile(talk1_out, talk2_out)
                shutil.copyfile(talk1_out, talk3_out)
            else:
                subprocess.run(
                    [
                        config.FFMPEG_BIN, "-y", "-i", str(tmp_in),
                        "-vf", "scale=1024:1024:force_original_aspect_ratio=increase,crop=1024:1024",
                        str(portrait_out),
                    ],
                    check=True, capture_output=True,
                )
                filters = [
                    (idle_out, 4, "scale=576:576,zoompan=z='1.02+0.012*sin(2*PI*on/100)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=100:s=512x512:fps=25"),
                    (talk1_out, 5, "scale=576:576,zoompan=z='1.03+0.01*sin(2*PI*on/62.5)':x='iw/2-(iw/zoom/2)+3*sin(2*PI*on/125)':y='ih/2-(ih/zoom/2)+2*cos(2*PI*on/125)':d=125:s=512x512:fps=25"),
                    (talk2_out, 5, "scale=576:576,zoompan=z='1.035+0.01*cos(2*PI*on/62.5)':x='iw/2-(iw/zoom/2)-3*sin(2*PI*on/125)':y='ih/2-(ih/zoom/2)+3*sin(2*PI*on/75)':d=125:s=512x512:fps=25"),
                    (talk3_out, 5, "scale=576:576,zoompan=z='1.025+0.015*sin(2*PI*on/125)':x='iw/2-(iw/zoom/2)+2*cos(2*PI*on/100)':y='ih/2-(ih/zoom/2)-2*sin(2*PI*on/100)':d=125:s=512x512:fps=25"),
                ]
                for out_p, dur, vf in filters:
                    subprocess.run(
                        [
                            config.FFMPEG_BIN, "-y", "-loop", "1", "-i", str(portrait_out),
                            "-vf", vf, "-t", str(dur), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
                            str(out_p),
                        ],
                        check=True, capture_output=True,
                    )
            # Clear cached mouth-state segment clips so they regenerate for the new avatar
            for p in self.segments_dir.glob("mouth_*.mp4"):
                p.unlink(missing_ok=True)
            self._segment_bank_ready = False
        finally:
            tmp_in.unlink(missing_ok=True)

        return {"status": "ok", **self.get_info()}

    def _ensure_mouth_segment_bank(self, segment_name: str = "base_talk_1.mp4") -> dict[str, Path]:
        """Build 5 pre-generated 0.12s (3-frame @ 25fps) feathered mouth-state segments for a base clip."""
        base_vid = self.segments_dir / Path(segment_name).name
        if not base_vid.exists():
            base_vid = self.segments_dir / "base_talk_1.mp4"
        if not base_vid.exists():
            base_vid = self.segments_dir / "idle.mp4"

        stem = base_vid.stem
        states = {
            "closed": self.segments_dir / f"mouth_{stem}_closed.mp4",
            "slight": self.segments_dir / f"mouth_{stem}_slight.mp4",
            "mid": self.segments_dir / f"mouth_{stem}_mid.mp4",
            "wide": self.segments_dir / f"mouth_{stem}_wide.mp4",
            "open": self.segments_dir / f"mouth_{stem}_open.mp4",
        }
        if all(p.exists() for p in states.values()):
            return states

        cap = cv2.VideoCapture(str(base_vid))
        frames: list[np.ndarray] = []
        while len(frames) < 12:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if not frames:
            raise RuntimeError("Base avatar video has no readable frames")

        gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        mouth_cx, mouth_cy = w // 2, int(h * 0.62)
        mouth_rx, mouth_ry = int(w * 0.055), int(h * 0.022)

        face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(face_cascade_path)
        faces = cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            mouth_cx = int(fx + fw * 0.50)
            mouth_cy = int(fy + fh * 0.77)
            mouth_rx = max(14, int(fw * 0.14))
            mouth_ry = max(6, int(fh * 0.05))

        openness_map = {
            "closed": 0.0,
            "slight": 0.28,
            "mid": 0.55,
            "wide": 0.78,
            "open": 1.0,
        }
        for state_name, out_path in states.items():
            open_amt = openness_map[state_name]
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (w, h),
            )
            for idx in range(3):  # 0.12s segment @ 25fps
                fr = frames[idx % len(frames)].copy()
                if open_amt > 0.05:
                    ry_curr = max(2, int(mouth_ry * (0.35 + open_amt * 1.10)))
                    rx_curr = max(10, int(mouth_rx * (0.98 - open_amt * 0.12)))
                    shift = int(round(open_amt * 4))

                    # Soft downward chin/jaw shift
                    chin_y1 = mouth_cy + 2
                    chin_y2 = min(h - 4, mouth_cy + int(h * 0.13))
                    chin_x1 = max(0, mouth_cx - int(mouth_rx * 1.85))
                    chin_x2 = min(w, mouth_cx + int(mouth_rx * 1.85))
                    if shift > 0 and chin_y2 - chin_y1 > shift:
                        patch = fr[chin_y1 : chin_y2 - shift, chin_x1:chin_x2].copy()
                        fr[chin_y1 + shift : chin_y2, chin_x1:chin_x2] = cv2.addWeighted(
                            fr[chin_y1 + shift : chin_y2, chin_x1:chin_x2],
                            0.30,
                            patch,
                            0.70,
                            0,
                        )

                    # Feathered Gaussian-blended lip/mouth aperture (no harsh oval outline)
                    center = (mouth_cx, mouth_cy + shift // 2)
                    mask = np.zeros((h, w), dtype=np.float32)
                    cv2.ellipse(mask, center, (rx_curr, ry_curr), 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
                    ksize = max(7, (ry_curr // 2) * 2 + 5)
                    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=ksize * 0.25)
                    alpha = (mask * (0.58 + 0.16 * open_amt))[..., None]

                    mouth_layer = fr.copy().astype(np.float32)
                    mouth_color = np.array([28.0, 22.0, 36.0], dtype=np.float32)
                    mouth_layer[:] = mouth_color
                    fr = np.clip(fr.astype(np.float32) * (1.0 - alpha) + mouth_layer * alpha, 0, 255).astype(np.uint8)
                writer.write(fr)
            writer.release()

            tmp_h264 = out_path.with_suffix(".h264.mp4")
            subprocess.run(
                [
                    config.FFMPEG_BIN, "-y", "-i", str(out_path),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(tmp_h264),
                ],
                check=True, capture_output=True,
            )
            tmp_h264.replace(out_path)

        return states

    def _generate_via_segments(
        self,
        audio_path: Path,
        out_path: Path,
        segment_name: str = "base_talk_1.mp4",
    ) -> dict:
        """Assemble lip-synced video from pre-generated 5-state video segments using 120ms audio RMS."""
        import soundfile as sf

        t0 = time.perf_counter()
        states = self._ensure_mouth_segment_bank(segment_name=segment_name)

        audio, sr = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        seg_sec = 0.12
        samples_per_seg = max(1, int(sr * seg_sec))
        energies: list[float] = []
        for start in range(0, len(audio), samples_per_seg):
            chunk = audio[start : start + samples_per_seg]
            rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
            energies.append(rms)

        peak = float(np.percentile(energies, 95)) if energies else 1.0
        peak = max(peak, 1e-4)

        concat_txt = config.TMP_OUTPUT_DIR / f"concat_{uuid.uuid4().hex}.txt"
        lines: list[str] = []
        for e in energies:
            norm = min(1.0, e / peak)
            if norm < 0.10:
                seg_file = states["closed"]
            elif norm < 0.28:
                seg_file = states["slight"]
            elif norm < 0.50:
                seg_file = states["mid"]
            elif norm < 0.72:
                seg_file = states["wide"]
            else:
                seg_file = states["open"]
            lines.append(f"file '{seg_file.as_posix()}'")
        concat_txt.write_text("\n".join(lines), encoding="utf-8")

        try:
            subprocess.run(
                [
                    config.FFMPEG_BIN,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-i",
                    str(audio_path),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(out_path),
                ],
                check=True,
                capture_output=True,
            )
        finally:
            concat_txt.unlink(missing_ok=True)

        return {
            "video_path": str(out_path),
            "video_url": f"/outputs/avatar/{out_path.name}",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "mode": "segments",
            "engine": "VideoSegmentBank (120ms 5-state RMS sync)",
        }

    def _generate_via_latentsync(
        self,
        audio_path: Path,
        out_path: Path,
        segment_name: str = "base_talk_1.mp4",
        steps: int = 10,
    ) -> dict:
        """Run isolated ByteDance LatentSync v1.5 subprocess over an existing base segment."""
        t0 = time.perf_counter()
        if not self.latentsync_available():
            res = self._generate_via_segments(audio_path, out_path)
            res["fallback_note"] = "Веса LatentSync не найдены — использован режим видеоотрезков."
            return res

        # Unload Ollama LLM from unified memory before running diffusion UNet + VAE
        if self.rag is not None:
            self.rag.unload_llm()

        seg_path = self.segments_dir / Path(segment_name).name
        if not seg_path.exists():
            seg_path = self.segments_dir / "base_talk_1.mp4"

        runner = Path(__file__).resolve().parent.parent / "latentsync_runner.py"
        cmd = [
            sys.executable,
            str(runner),
            "--latentsync_dir",
            str(self.latentsync_dir),
            "--video_path",
            str(seg_path),
            "--audio_path",
            str(audio_path),
            "--output_path",
            str(out_path),
            "--steps",
            str(max(4, min(25, int(steps)))),
            "--guidance_scale",
            "1.0",
            "--device",
            "auto",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        if proc.returncode != 0 or not out_path.exists():
            # Graceful fallback to segments mode if LatentSync fails on unexpected input
            res = self._generate_via_segments(audio_path, out_path)
            res["fallback_note"] = f"LatentSync завершился с ошибкой ({proc.returncode}); выполнен переход на банк видеоотрезков."
            return res

        return {
            "video_path": str(out_path),
            "video_url": f"/outputs/avatar/{out_path.name}",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "mode": "latentsync",
            "engine": f"ByteDance LatentSync v1.5 ({steps} steps)",
        }

    def generate_avatar_video(
        self,
        audio_path: str | Path,
        mode: str = "segments",
        segment_name: str = "base_talk_1.mp4",
        steps: int = 10,
    ) -> dict:
        audio_p = Path(audio_path)
        key = hashlib.sha256(f"{audio_p.name}:{mode}:{segment_name}:{steps}".encode()).hexdigest()[:16]
        out_path = config.AVATAR_OUTPUT_DIR / f"avatar_{key}.mp4"
        if out_path.exists() and out_path.stat().st_size > 1000:
            return {
                "video_path": str(out_path),
                "video_url": f"/outputs/avatar/{out_path.name}",
                "latency_ms": 5,
                "mode": mode,
                "engine": "Cache hit",
            }

        if mode == "latentsync":
            return self._generate_via_latentsync(audio_p, out_path, segment_name=segment_name, steps=steps)
        return self._generate_via_segments(audio_p, out_path, segment_name=segment_name)
