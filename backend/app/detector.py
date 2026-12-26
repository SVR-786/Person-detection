"""YOLO person detection: load the model, find people, and draw boxes."""

from functools import lru_cache

import cv2
from ultralytics import YOLO

from app.config import (
    BOX_COLOR,
    BOX_THICKNESS,
    DEFAULT_CONFIDENCE,
    MODEL_NAME,
    PERSON_CLASS_ID,
    TEXT_COLOR,
)


@lru_cache(maxsize=1)
def load_model():
    """Load the YOLO model once and reuse it.

    The first call downloads the model file (about 5-6 MB) if it isn't
    already on the laptop. Later calls reuse the model already in memory.
    """
    return YOLO(MODEL_NAME)


def detect_people(frame, confidence=DEFAULT_CONFIDENCE):
    """Find people in one image or video frame.

    Returns a list of dictionaries, one per person, for example:
        {"box": (x1, y1, x2, y2), "confidence": 0.91}
    """
    model = load_model()
    results = model.predict(frame, conf=confidence, verbose=False)

    detections = list()
    for result in results:
        for box in result.boxes:
            # Keep only people and skip cars, bags, and other objects
            class_id = int(box.cls.item())
            if class_id != PERSON_CLASS_ID:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy.flatten().tolist())
            score = float(box.conf.item())
            detections.append({"box": (x1, y1, x2, y2), "confidence": score})

    return detections


def draw_detections(frame, detections):
    """Draw a box and a 'Person 0.91' label for each detection."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6

    for det in detections:
        x1, y1, x2, y2 = det.get("box")
        score = det.get("confidence")
        label = f"Person {score:.2f}"

        # Box around the person
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

        # Filled background behind the label so it is easy to read
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 2)
        top = max(y1 - text_h - baseline - 4, 0)
        bottom = top + text_h + baseline + 4
        cv2.rectangle(frame, (x1, top), (x1 + text_w + 6, bottom), BOX_COLOR, -1)
        cv2.putText(frame, label, (x1 + 3, top + text_h + 2), font, font_scale, TEXT_COLOR, 2)

    return frame