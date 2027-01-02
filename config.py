"""Shared paths, defaults, and device resolution for Factory Safety Monitor."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "integration"

FALL_LOG_CSV = OUTPUT_DIR / "fall_detection_log.csv"
VIOLATION_LOG_CSV = ROOT / "tracked_violation_log.csv"
TRACKED_INCIDENT_REPORT_CSV = ROOT / "tracked_incident_report.csv"
INCIDENTS_CSV = OUTPUT_DIR / "incidents.csv"
REVIEWS_CSV = OUTPUT_DIR / "reviews.csv"
ESCALATIONS_CSV = OUTPUT_DIR / "escalations.csv"
TRIAGE_DB_PATH = OUTPUT_DIR / "triage_checkpoints.sqlite"

RAW_VIDEO_NAME = "integrated_output.mp4"
H264_VIDEO_NAME = "integrated_h264.mp4"

DEFAULT_YOLO_MODEL = ROOT / "best_new_split.pt"
DEFAULT_POSE_MODEL = "yolo11n-pose.pt"
DEFAULT_FALL_CHECKPOINT = (
    ROOT / "fall_model_backup" / "fall_checkpoints" / "best_checkpoint.pt"
)
DEFAULT_FALL_RETRAIN_CHECKPOINT = (
    ROOT / "fall_retrain" / "best_checkpoint_v2.pt"
)

SEQUENCE_LENGTH = 16
STRIDE = 8
DEFAULT_FALL_THRESHOLD = 0.90
DEFAULT_INCIDENT_GAP_S = 1.0
DEFAULT_MIN_DETECTIONS = 5
DEFAULT_REPEAT_HAZARD_COUNT = 3


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device string ('cpu' or 'cuda:0' / '0')."""
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
