"""YOLOv8 Vision Detection Service with 80-class Russian COCO mapping."""
from __future__ import annotations

import time
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend import config

_CYRILLIC_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
)


def _load_cyrillic_font(size: int) -> ImageFont.FreeTypeFont | None:
    for path in _CYRILLIC_FONTS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return None

COCO_RU = {
    "person": "человек",
    "bicycle": "велосипед",
    "car": "автомобиль",
    "motorcycle": "мотоцикл",
    "airplane": "самолёт",
    "bus": "автобус",
    "train": "поезд",
    "truck": "грузовик",
    "boat": "лодка",
    "traffic light": "светофор",
    "fire hydrant": "пожарный гидрант",
    "stop sign": "знак стоп",
    "parking meter": "паркомат",
    "bench": "скамья",
    "bird": "птица",
    "cat": "кот (котёнок)",
    "dog": "собака",
    "horse": "лошадь",
    "sheep": "овца",
    "cow": "корова",
    "elephant": "слон",
    "bear": "медведь",
    "zebra": "зебра",
    "giraffe": "жираф",
    "backpack": "рюкзак",
    "umbrella": "зонт",
    "handbag": "сумка",
    "tie": "галстук",
    "suitcase": "чемодан",
    "frisbee": "фрисби",
    "skis": "лыжи",
    "snowboard": "сноуборд",
    "sports ball": "спортивный мяч",
    "kite": "воздушный змей",
    "baseball bat": "бита",
    "baseball glove": "бейсбольная перчатка",
    "skateboard": "скейтборд",
    "surfboard": "сёрфборд",
    "tennis racket": "теннисная ракетка",
    "bottle": "бутылка",
    "wine glass": "бокал",
    "cup": "чашка",
    "fork": "вилка",
    "knife": "нож",
    "spoon": "ложка",
    "bowl": "миска",
    "banana": "банан",
    "apple": "яблоко",
    "sandwich": "сэндвич",
    "orange": "апельсин",
    "broccoli": "брокколи",
    "carrot": "морковь",
    "hot dog": "хот-дог",
    "pizza": "пицца",
    "donut": "пончик",
    "cake": "торт",
    "chair": "стул",
    "couch": "диван",
    "potted plant": "комнатное растение",
    "bed": "кровать",
    "dining table": "стол",
    "toilet": "унитаз",
    "tv": "телевизор",
    "laptop": "ноутбук",
    "mouse": "компьютерная мышь",
    "remote": "пульт",
    "keyboard": "клавиатура",
    "cell phone": "телефон",
    "microwave": "микроволновка",
    "oven": "духовка",
    "toaster": "тостер",
    "sink": "раковина",
    "refrigerator": "холодильник",
    "book": "книга",
    "clock": "часы",
    "vase": "ваза",
    "scissors": "ножницы",
    "teddy bear": "плюшевый мишка",
    "hair drier": "фен",
    "toothbrush": "зубная щётка",
}


class YOLOService:
    """Lazy-loaded YOLOv8 detector for Tab 3 (YOLO + RAG)."""

    def __init__(self, weights_path: str = config.YOLO_WEIGHTS):
        self.weights_path = weights_path
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.weights_path)
        return self._model

    def detect(self, image_bytes: bytes, conf: float = 0.28) -> dict:
        t0 = time.perf_counter()
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Не удалось декодировать изображение")

        h, w = img.shape[:2]
        frame_area = float(max(1, h * w))
        model = self._get_model()
        results = model.predict(
            source=img,
            conf=conf,
            iou=0.50,
            agnostic_nms=True,
            verbose=False,
        )
        res = results[0]

        detections: list[dict] = []
        counts_ru: Counter = Counter()
        counts_en: Counter = Counter()

        annotated = img.copy()
        # RGB palette matching warm editorial theme (converted to BGR for OpenCV boxes)
        palette_rgb = [
            (217, 119, 87),   # terracotta
            (34, 197, 94),    # emerald
            (245, 158, 11),   # amber
            (20, 184, 166),   # teal
            (100, 116, 139),  # slate
        ]

        if res.boxes is not None:
            raw_items = []
            for box in res.boxes:
                cls_id = int(box.cls[0])
                score = float(box.conf[0])
                cls_en = res.names.get(cls_id, str(cls_id))
                cls_ru = COCO_RU.get(cls_en, cls_en)
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                raw_items.append((x1, y1, x2, y2, cls_id, cls_en, cls_ru, score))

            # Sort detections left-to-right for natural Russian descriptions
            raw_items.sort(key=lambda item: (item[0], item[1]))

            font_size = max(14, min(22, int(round(min(h, w) * 0.028))))
            font = _load_cyrillic_font(font_size)
            stroke = max(2, min(4, int(round(min(h, w) * 0.004))))

            for x1, y1, x2, y2, cls_id, cls_en, cls_ru, score in raw_items:
                cx = (x1 + x2) / 2.0 / max(1, w)
                cy = (y1 + y2) / 2.0 / max(1, h)
                h_pos = "слева" if cx < 0.35 else ("справа" if cx > 0.65 else "по центру")
                v_pos = "сверху" if cy < 0.33 else ("снизу" if cy > 0.67 else "в центре")
                pos = h_pos if v_pos == "в центре" else f"{h_pos}, {v_pos}"
                area_pct = round(100.0 * max(0, x2 - x1) * max(0, y2 - y1) / frame_area, 1)

                counts_ru[cls_ru] += 1
                counts_en[cls_en] += 1
                detections.append(
                    {
                        "class_en": cls_en,
                        "class_ru": cls_ru,
                        "confidence": round(score, 3),
                        "bbox": [x1, y1, x2, y2],
                        "position": pos,
                        "area_pct": area_pct,
                    }
                )

                rgb = palette_rgb[cls_id % len(palette_rgb)]
                bgr = (rgb[2], rgb[1], rgb[0])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, stroke)

            # Render crisp Russian Cyrillic label pills via Pillow (single BGR<->RGB conversion)
            if font is not None and raw_items:
                pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img)
                pad_x, pad_y = 7, 4
                for x1, y1, _x2, _y2, cls_id, _cls_en, cls_ru, score in raw_items:
                    rgb = palette_rgb[cls_id % len(palette_rgb)]
                    label = f"{cls_ru} {round(score * 100)}%"
                    bbox = draw.textbbox((0, 0), label, font=font)
                    tw = bbox[2] - bbox[0]
                    th = bbox[3] - bbox[1]
                    pill_w = tw + pad_x * 2
                    pill_h = th + pad_y * 2
                    px1 = max(0, min(w - pill_w, x1))
                    py2 = max(pill_h + 2, y1)
                    py1 = py2 - pill_h
                    draw.rounded_rectangle([px1, py1, px1 + pill_w, py2], radius=6, fill=rgb)
                    draw.text((px1 + pad_x, py1 + pad_y - bbox[1]), label, font=font, fill=(255, 255, 255))
                annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            else:
                for x1, y1, _x2, _y2, cls_id, cls_en, _cls_ru, score in raw_items:
                    rgb = palette_rgb[cls_id % len(palette_rgb)]
                    bgr = (rgb[2], rgb[1], rgb[0])
                    label = f"{cls_en} {round(score * 100)}%"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    ty = max(th + 8, y1)
                    cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 10, ty), bgr, -1)
                    cv2.putText(
                        annotated,
                        label,
                        (x1 + 5, ty - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

        out_name = f"yolo_{uuid.uuid4().hex}.jpg"
        out_path = config.VISION_OUTPUT_DIR / out_name
        cv2.imwrite(str(out_path), annotated)

        sorted_counts_ru = dict(counts_ru.most_common())
        sorted_counts_en = dict(counts_en.most_common())

        if detections:
            summary_items = [f"{name}: {cnt} шт." for name, cnt in sorted_counts_ru.items()]
            details = "; ".join(
                f"{d['class_ru']} ({d['position']}, {d['area_pct']}% кадра, уверенность {d['confidence']*100:.0f}%)"
                for d in detections
            )
            vision_summary = (
                f"Результат детектора YOLOv8 по изображению ({w}x{h} пикс.): "
                f"всего обнаружено объектов — {len(detections)}. "
                f"Подсчёт по классам: {', '.join(summary_items)}. "
                f"Детализация (слева направо): {details}."
            )
        else:
            vision_summary = (
                f"Результат детектора YOLOv8 по изображению ({w}x{h} пикс.): "
                "объекты классов COCO с уверенностью выше порога не обнаружены."
            )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "total_objects": len(detections),
            "counts": sorted_counts_ru,
            "counts_en": sorted_counts_en,
            "detections": detections,
            "annotated_image_url": f"/outputs/vision/{out_name}",
            "annotated_image_path": str(out_path),
            "vision_summary": vision_summary,
            "latency_ms": latency_ms,
        }
