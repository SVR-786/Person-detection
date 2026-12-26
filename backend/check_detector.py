"""Quick check: run person detection on a sample image and save the result."""

import cv2
from ultralytics.utils import ASSETS

from app.config import OUTPUT_DIR
from app.detector import detect_people, draw_detections

# Sample photo that is included with the Ultralytics package
image_path = ASSETS / "bus.jpg"
image = cv2.imread(str(image_path))
if image is None:
    raise SystemExit(f"Could not read the sample image: {image_path}")

print("Running YOLO person detection...")
detections = detect_people(image)

print(f"People detected: {len(detections)}")
for number, det in enumerate(detections, start=1):
    score = det.get("confidence")
    box = det.get("box")
    print(f"  Person {number}: confidence {score:.2f}, box {box}")

annotated = draw_detections(image.copy(), detections)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "bus_detected.jpg"
cv2.imwrite(str(output_path), annotated)
print(f"Saved result to: {output_path}")