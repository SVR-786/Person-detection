"""Central settings for the Person Detection backend."""

from pathlib import Path

# Folder paths
BASE_DIR = Path(__file__).resolve().parent.parent  # the "backend" folder
OUTPUT_DIR = BASE_DIR / "outputs"                  # processed files go here

# YOLO model
# "n" = nano: the smallest and fastest version, which works well on a CPU.
MODEL_NAME = "yolo11n.pt"

# In the COCO dataset that YOLO was trained on, class 0 is "person".
PERSON_CLASS_ID = 0

# Ignore detections below this confidence (0.0 to 1.0).
DEFAULT_CONFIDENCE = 0.40

# Drawing style. OpenCV uses BGR order, so (0, 255, 0) is green.
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (0, 0, 0)
BOX_THICKNESS = 2