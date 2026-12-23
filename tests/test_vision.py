"""Tests for Tab 3: Vision RAG (YOLOv8 object detection + RAG answer)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from backend import config
from backend.app import app

client = TestClient(app)


def test_vision_three_kittens():
    img_path = config.TEST_SAMPLES_DIR / "three_kittens.jpg"
    assert img_path.exists()

    with img_path.open("rb") as f:
        resp = client.post(
            "/api/vision/ask",
            data={"question": "Сколько котят на картинке?"},
            files={"image": ("three_kittens.jpg", f, "image/jpeg")},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["counts_en"].get("cat", 0) == 3, f"Expected 3 cats, got: {data['counts_en']}"
    assert data["total_objects"] >= 3
    ans_low = data["answer"].lower()
    assert any(tok in ans_low for tok in ("3", "три", "трёх", "трое"))
    out_img = config.OUTPUTS_DIR / data["annotated_image_url"].removeprefix("/outputs/")
    assert out_img.exists() and out_img.stat().st_size > 1000
