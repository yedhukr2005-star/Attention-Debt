"""Webcam diagnostic: open the camera, report frame brightness, save a snapshot.

Usage:
    python scripts/camera_check.py            # camera index 0
    python scripts/camera_check.py --index 1
    python scripts/camera_check.py --browser  # just explain the browser fallback

Exit codes: 0 = frames look real, 2 = black frames (permission), 3 = no camera.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def check(index: int) -> int:
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        print(f"❌ Camera {index} could not be opened. Is it connected / in use by another app?")
        return 3

    print(f"✅ Camera {index} opened. Reading 20 frames...")
    best = None
    for _ in range(20):
        ok, frame = cap.read()
        if ok and frame is not None and (best is None or frame.mean() > best.mean()):
            best = frame
    cap.release()

    if best is None:
        print("❌ Opened, but no frames were returned.")
        return 2

    mean = float(best.mean())
    out = ROOT / "data" / "camera_check.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), best)
    print(f"   Brightest frame mean brightness: {mean:.1f}  (saved {out})")

    if mean < 8:
        print(
            "⚠️  Frames are black. The camera is fine but macOS is blocking this app.\n"
            "   Fix: System Settings → Privacy & Security → Camera → enable the app\n"
            "   that launched this command (Terminal / iTerm / VS Code), then quit\n"
            "   and reopen that app and try again.\n"
            "   Meanwhile the browser camera in the Streamlit app still works."
        )
        return 2
    print("✅ Frames look real - the live feed should work in the app.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Webcam diagnostic")
    parser.add_argument("--index", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--browser", action="store_true", help="explain the browser fallback")
    args = parser.parse_args()
    if args.browser:
        print(
            "Use the 'Camera blocked? Use the browser camera instead' section in the\n"
            "Streamlit app: it asks the browser for permission, which is separate\n"
            "from the terminal's permission."
        )
        return 0
    return check(args.index)


if __name__ == "__main__":
    raise SystemExit(main())
