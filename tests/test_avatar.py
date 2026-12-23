"""Tests for Tab 4: AI Avatar (Video Segments + ByteDance LatentSync v1.5)."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend import config
from backend.app import app

client = TestClient(app)


def _assert_valid_mp4(video_url: str):
    vid_path = config.OUTPUTS_DIR / video_url.removeprefix("/outputs/")
    assert vid_path.exists() and vid_path.stat().st_size > 5000
    probe = subprocess.run(
        [
            config.FFPROBE_BIN,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration",
            "-of",
            "default=noprint_wrappers=1",
            str(vid_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "codec_type=video" in probe.stdout
    assert "codec_type=audio" in probe.stdout


def test_avatar_segments_mode():
    resp = client.post(
        "/api/avatar/ask/text",
        json={
            "question": "Зачем нужна разминка перед тренировкой?",
            "mode": "segments",
            "segment_name": "base_talk_1.mp4",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["mode_used"] == "segments"
    _assert_valid_mp4(data["video_url"])


def test_avatar_latentsync_mode():
    # Use a 0.6s audio clip (single 16-frame diffusion batch) so real LatentSync v1.5 verifies quickly
    short_wav = config.TMP_OUTPUT_DIR / "ls_pytest_06s.wav"
    subprocess.run(
        [
            config.FFMPEG_BIN,
            "-y",
            "-i",
            str(config.DEFAULT_REF_AUDIO),
            "-t",
            "0.6",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(short_wav),
        ],
        check=True,
        capture_output=True,
    )
    res = app.state.avatar.generate_avatar_video(
        short_wav,
        mode="latentsync",
        segment_name="base_talk_1.mp4",
        steps=4,
    )
    assert res["mode"] == "latentsync", res
    assert "LatentSync" in res["engine"] or res["engine"] == "Cache hit"
    assert res.get("fallback_note") is None, res
    _assert_valid_mp4(res["video_url"])
