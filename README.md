# 🧠 ATTENTION DEBT

**Personalised Cognitive Overload Detection System** - a real-time webcam-based
behavioural monitoring prototype that learns *your* normal behaviour, then tracks
how far you drift from it over a session and recommends breaks.

> **Not a medical device.** This is an experimental behavioural estimation
> system, not a diagnostic tool. It cannot detect or diagnose any condition.
> If you feel unwell, unplug and rest - or seek professional help.

---

## 1. The problem

Students and professionals work for hours without noticing that concentration
is fading and mental fatigue is building. Fixed "you blinked too much" rules
fail because everyone is different. ATTENTION DEBT instead measures **change
from your own baseline** across several indicators at once.

## 2. What it does

| Layer | Module | What it measures |
|---|---|---|
| Perception | `face_detection`, `eye_tracking` | 478 face landmarks, Eye Aspect Ratio, eye closure, iris-relative gaze |
| | `blink_detection` | blink count/rate, blink duration, prolonged closures, PERCLOS |
| | `head_pose` | yaw / pitch / roll via solvePnP |
| | `gaze_tracking` | gaze dispersion, head motion, head-away ratio |
| | `facial_indicators` | mouth aspect ratio, sustained-yawn candidates |
| Aggregation | `metrics` | 1 Hz window features + session history |
| Personalisation | `baseline` | 60 s calibration: median + scaled MAD per feature |
| Decision | `cognitive_score` | Personal Cognitive Drift Score (0-100) |
| | `recommendations` | 10-min / 20-min break suggestions with cooldown |
| Persistence | `session_store` | per-second CSV + session metadata JSON |
| UI | `dashboard/*`, `app.py` | Streamlit dark dashboard with Plotly charts |

## 3. Novelty (honest positioning)

- **Personal baseline instead of a fixed threshold.** Every score is relative to
  the same person's calibrated normal, so glasses, resting blink rate or a
  naturally mobile head do not skew the result.
- **Sustained, multi-indicator drift.** A robust z-score is gated by how many
  indicators deviate together and smoothed with a 30 s EMA, so one noisy
  feature or one bad second cannot raise an alert.
- **Direction-aware.** More blinking is not automatically worse, and neither is
  more head movement. Only *deviation* counts, and the explanation panel reports
  whether an indicator went above or below your baseline.
- **Transparent by construction.** Every weight, floor and threshold is in
  `utils/config.py`, and the score decomposes into per-feature contributions.

## 4. The score

For each feature *i* (current value `x`, baseline median `m`, scaled MAD `s`):

```
z_i = (x_i − m_i) / s_i
d_i = min(|z_i| / 3, 1)                    # saturated magnitude
g   = 0.5 + 0.5 · min(k / 3, 1)             # k = indicators with d_i ≥ 0.5
raw = 100 · g · Σ(w_i·d_i) / Σ(w_i)
S_t = a·raw + (1−a)·S_{t−1},   a = 1 − exp(−Δt / 30 s)
```

Weights (configurable) and why:

| Feature | Weight | Reason |
|---|---|---|
| PERCLOS | 0.25 | Sustained eye closure is the best-documented behavioural fatigue signal in this set |
| Blink rate | 0.15 | Changes both up and down with strain - useful only relative to baseline |
| Mean blink duration | 0.10 | Longer blinks accompany drowsiness, but noisy on a single blink |
| Gaze dispersion | 0.15 | Measures scanning; low can mean fixation or staring, high can mean distraction |
| Head motion | 0.15 | Restlessness or nodding off; direction is ambiguous, so deviation-only |
| Head-away ratio | 0.10 | Attention is literally elsewhere; kept low-weight because looking away is also normal |
| Mouth / yawn | 0.10 | Helpful but easily confused with talking; lowest weight of the facial set |
| Audio deviation | 0.10 | Optional; renormalised away when audio is off |

Status bands: **Steady** (<20), **Possible eye strain** (<40), **Possible
attention decline** (<65), **Elevated fatigue indicators** (≥65).

Break suggestions: the smoothed score must stay above the threshold (default
40, adjustable) for **60 s**. Tier 1 suggests a **10-minute break**; threshold +
25 suggests **20 minutes**. After acknowledging, the card is quiet for 5 minutes
unless a higher tier appears.

## 5. Project structure

```
attention_debt/
├── app.py                       # Streamlit dashboard
├── requirements.txt
├── requirements-dev.txt
├── conftest.py
├── .streamlit/config.toml       # dark theme
├── modules/
│   ├── camera.py               # webcam + macOS permission handling
│   ├── face_detection.py       # MediaPipe Face Landmarker (Tasks API)
│   ├── overlay.py              # landmark drawing, badge, JPEG encoding
│   ├── eye_tracking.py         # EAR, closure, iris gaze
│   ├── blink_detection.py      # blink state machine, PERCLOS
│   ├── head_pose.py            # solvePnP yaw/pitch/roll
│   ├── gaze_tracking.py        # gaze dispersion, head motion
│   ├── facial_indicators.py    # mouth aspect ratio, yawn detector
│   ├── metrics.py              # frame -> 1 Hz window features
│   ├── baseline.py             # calibration, median/MAD, save/load
│   ├── cognitive_score.py      # drift score, gate, EMA, status
│   ├── recommendations.py      # break advisor
│   ├── session_store.py        # CSV/JSON session history
│   └── monitor.py              # background thread + shared state
├── dashboard/
│   ├── components.py           # gauge, status pill, KPI cards
│   ├── charts.py               # Plotly time series
│   └── history.py              # session history view
├── utils/config.py             # every tunable value
├── models/face_landmarker.task # downloaded once
├── data/baselines/             # per-profile baseline JSON
├── data/sessions/              # per-session CSV + JSON
└── tests/                      # 49 automated tests
```

## 6. Installation (macOS, Apple Silicon)

```bash
brew install python@3.11
cd attention_debt
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

Download the face model once (3.6 MB):

```bash
mkdir -p models
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 7. Run

```bash
source .venv/bin/activate
streamlit run app.py
```

Open <http://localhost:8501>.

1. **Start monitoring** in the sidebar.
2. **Recalibrate baseline** and sit normally for 60 seconds.
3. Work. The drift gauge, behavioural charts and break cards update live.
4. **Stop monitoring** to save the session, then inspect it under *Session history*.

The break threshold slider is in the sidebar. Weights and thresholds live in
`utils/config.py`.

## 8. Privacy

- All inference is local; no cloud APIs.
- Video frames are processed in memory and **never stored**.
- Baseline and session files hold numeric features only, in `data/`.
- Delete a session from the history view, or remove `data/baselines/default.json`.

## 9. Testing

```bash
pytest tests -q      # 49 passed
```

Covered: landmark wrapper, overlay, EAR/closure/gaze, blink state machine,
PERCLOS, head pose, gaze dispersion, mouth ratio, yawn detector, window
aggregation, calibration quality gates, median/MAD baseline, save/load, score
gating/smoothing/direction/status bands, break tiers, cooldown, hysteresis,
session persistence and the Streamlit app boot.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| Black video, "camera is sending black frames" | Grant camera permission to the terminal app: *System Settings → Privacy & Security → Camera*, then restart Streamlit |
| `ModuleNotFoundError: mediapipe` | Activate `.venv`; check `python -c "import platform; print(platform.machine())"` prints `arm64` |
| `Face model not found` | Run the `curl` command in §6 |
| No face detected | Better lighting, face the camera, move closer, remove backlight |
| Score never moves | Calibrate first; remember the EMA takes ~30 s to react |
| Break card too eager | Raise the threshold slider |
| Port already in use | `streamlit run app.py --server.port 8502` |
| `watchdog` hint | Optional: `pip install watchdog` |

## 11. Limitations

- Behavioural proxies only - not validated against any clinical measure.
- Glasses, lighting, head angle and occlusion degrade landmark accuracy.
- A baseline recorded while already tired makes deviations look smaller.
- The browser-camera snapshot path shows landmarks and metrics, but continuous
  monitoring needs the server webcam.
- Single user, single device, local prototype.

## 12. Demo scenario for judges

See [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md): a 3-minute script that shows
the baseline, a deliberate drift, the break card, and the saved session.

---

Built as a 12-hour hackathon prototype. It estimates behaviour; it does not
diagnose anything.
