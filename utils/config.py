"""Central configuration.

Every tunable number lives here so thresholds and weights stay visible,
explainable and configurable instead of being buried inside the code.
Values marked EXPERIMENTAL are engineering defaults for the demo, not
clinical cut-offs.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
DATA_DIR = ROOT / "data"
BASELINE_DIR = DATA_DIR / "baselines"
SESSION_DIR = DATA_DIR / "sessions"

# --------------------------------------------------------------------------
# Camera and processing cadence
# --------------------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS_TARGET = 30

PROCESS_FPS = 15        # perception-loop cap
UI_REFRESH_MS = 500    # dashboard fragment refresh (2 Hz)
FEATURE_WINDOW_S = 10   # rolling window used for window-level features
BLACK_FRAME_THRESHOLD = 8.0  # mean brightness below this counts as black

# --------------------------------------------------------------------------
# Face landmarker
# --------------------------------------------------------------------------
MAX_FACES = 1
FACE_DETECTION_CONFIDENCE = 0.5
FACE_PRESENCE_CONFIDENCE = 0.5
FACE_TRACKING_CONFIDENCE = 0.5

# --------------------------------------------------------------------------
# Landmark indices (MediaPipe Face Mesh, 478 points)
# --------------------------------------------------------------------------
RIGHT_EYE = {"outer": 33, "inner": 133, "upper": (159, 158), "lower": (145, 153)}
LEFT_EYE = {"outer": 263, "inner": 362, "upper": (386, 385), "lower": (374, 380)}
# Six-point sets for the Eye Aspect Ratio, in the order p1..p6 used by
# the classic EAR formula: (|p2-p6| + |p3-p5|) / (2|p1-p4|).
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)
IRIS_RIGHT = 468
IRIS_LEFT = 473
MOUTH = {"upper": 13, "lower": 14, "left": 61, "right": 291}

# Eye contour polylines used for the overlay.
RIGHT_EYE_CONTOUR = (33, 160, 158, 133, 153, 144, 33)
LEFT_EYE_CONTOUR = (362, 385, 387, 263, 373, 380, 362)
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109, 10,
)

# 3D reference points for head-pose estimation (solvePnP), generic face
# model in millimetres. Order matches HEAD_POSE_LANDMARKS.
HEAD_POSE_MODEL_POINTS = (
    (0.0, 0.0, 0.0),          # nose tip (1)
    (0.0, -63.6, -12.5),      # chin (152)
    (-43.3, 32.7, -26.0),     # right eye outer (33)
    (43.3, 32.7, -26.0),      # left eye outer (263)
    (-28.9, -28.9, -24.1),    # right mouth corner (61)
    (28.9, -28.9, -24.1),     # left mouth corner (291)
)
HEAD_POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)

# --------------------------------------------------------------------------
# Eye / blink thresholds (EXPERIMENTAL)
# --------------------------------------------------------------------------
# EAR below this value counts as "eye closed". The personal baseline later
# adapts the *reference* EAR; this is only the initial default.
EAR_CLOSED_THRESHOLD = 0.20
# A closure shorter than this is not counted as a blink (noise guard).
MIN_BLINK_MS = 60
# A closure longer than this is treated as a prolonged closure, not a blink.
PROLONGED_CLOSURE_MS = 500
PERCLOS_WINDOW_S = 60

# Mouth aspect ratio above this, sustained, is a yawn candidate.
MAR_YAWN_THRESHOLD = 0.45
YAWN_MIN_MS = 1000

# --------------------------------------------------------------------------
# Gaze / head movement (EXPERIMENTAL)
# --------------------------------------------------------------------------
GAZE_WINDOW_S = 10
HEAD_YAW_LIMIT_DEG = 35.0     # beyond this the face is "turned away"
HEAD_PITCH_LIMIT_DEG = 30.0

# --------------------------------------------------------------------------
# Personal baseline + Cognitive Drift Score (EXPERIMENTAL)
# --------------------------------------------------------------------------
CALIBRATION_S = 60                 # recommended calibration length
CALIBRATION_WARMUP_S = 5           # ignore the first seconds (blink-rate warm-up)
CALIBRATION_MIN_FACE_RATIO = 0.70  # quality gate: at least 70% of frames had a face
CALIBRATION_MIN_WINDOWS = 30       # quality gate: at least 30 one-second windows

# Weights are relative and renormalised over the features present. They are
# deliberately configurable; the README explains the reasoning behind each.
SCORE_WEIGHTS = {
    "perclos": 0.25,           # sustained eye closure is the strongest fatigue signal
    "blink_rate_per_min": 0.15,
    "mean_blink_ms": 0.10,
    "gaze_dispersion": 0.15,
    "head_motion": 0.15,
    "head_away_ratio": 0.10,
    "mar_mean": 0.10,          # yawn / mouth opening
    "audio_deviation": 0.10,   # optional, renormalised away when audio is off
}

# Minimum spread used in the denominator of the robust z-score, so a very
# stable baseline cannot turn tiny noise into a huge deviation.
SCORE_FEATURE_FLOORS = {
    "perclos": 0.02,
    "blink_rate_per_min": 2.0,
    "mean_blink_ms": 20.0,
    "gaze_dispersion": 0.02,
    "head_motion": 0.5,
    "head_away_ratio": 0.05,
    "mar_mean": 0.02,
    "audio_deviation": 0.1,
}

Z_SATURATION = 3.0        # |z| at which a feature counts as fully deviated
SMOOTHING_TAU_S = 30.0     # EMA time constant
DEVIATION_THRESHOLD = 0.5  # magnitude d_i above this counts as an indicator

# (upper bound, status key) - first band whose bound the score is below.
STATUS_BANDS = ((20.0, "steady"), (40.0, "eye_strain"), (65.0, "attention"), (101.0, "fatigue"))
STATUS_LABELS = {
    "steady": "Steady",
    "eye_strain": "Possible eye strain",
    "attention": "Possible attention decline",
    "fatigue": "Elevated fatigue indicators",
    "calibrating": "Calibrating",
}

# Break-recommendation rules. The advisor only alerts when the *smoothed*
# score stays above the threshold for a sustained period, and a second,
# higher tier recommends a longer break.
BREAK_SCORE_THRESHOLD = 40.0    # default; adjustable in the dashboard
BREAK_SECOND_TIER_OFFSET = 25.0  # 20-minute break at threshold + 25
BREAK_SUSTAIN_S = 60.0          # must stay above the threshold this long
BREAK_COOLDOWN_S = 300.0        # after acknowledgement, no repeat for 5 min
BREAK_HYSTERESIS = 5.0          # score must fall this far below to clear
BREAK_TIERS = {
    1: {
        "rest_minutes": 10,
        "title": "Eyes-off break recommended",
        "message": (
            "Your drift score has stayed above your threshold for a minute. "
            "Take a 10-minute break: look at something distant, blink fully, "
            "and stretch your shoulders."
        ),
    },
    2: {
        "rest_minutes": 20,
        "title": "Take a longer break (20 min)",
        "message": (
            "Several behavioural indicators have been elevated for a sustained "
            "period. Step away for 20 minutes: walk around, get some water, and "
            "rest your eyes before returning."
        ),
    },
}

# --------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------
STATUS_COLORS = {
    "steady": "#22C55E",
    "eye_strain": "#EAB308",
    "attention": "#F97316",
    "fatigue": "#EF4444",
    "calibrating": "#7C5CFF",
    "no_face": "#64748B",
}
