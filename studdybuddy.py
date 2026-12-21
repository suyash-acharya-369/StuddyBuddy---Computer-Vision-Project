"""Study Buddy: simple, fast focus app with hand remote, phone guard, and board notes.

Setup:
    pip install opencv-python mediapipe ultralytics pyautogui pyttsx3

Usage:
    python studdybuddy.py                     # start webcam focus app
    python studdybuddy.py notes lecture.mp4   # extract clean board/slide images

Controls (press keys while the Study Buddy window is focused):
    S = Start / Pause Pomodoro timer (25 min focus / 5 min break)
    R = Reset timer
    P = Pause / Resume Phone Guard
    M = Mute / Unmute voice alerts
    Q / Esc = Quit

Hand gestures (hold briefly — click YouTube/VLC first so keys control your player):
    4 fingers (open palm) = Play / Pause (Space)
    2 fingers             = Forward (Right Arrow)
    3 fingers             = Back (Left Arrow)
    0 fingers (fist)      = Start / Pause Study Timer (no Wikipedia redirect!)
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
HAND_MODEL = SCRIPT_DIR / "hand_landmarker.task"
YOLO_MODEL = SCRIPT_DIR / "yolo11n.pt"
HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CAM_W, CAM_H = 640, 480
PANEL_W = 320
WINDOW_NAME = "Study Buddy"

PHONE_CLASS_ID = 67  # COCO cell phone class
PHONE_CONF = 0.40
PHONE_IMGSZ = 416
PHONE_INTERVAL = 0.50     # seconds between YOLO checks (keeps CPU light & cool)
PHONE_TRIGGER_SEC = 2.0   # grace time before giving a strike
PHONE_GAP_SEC = 1.5
ROAST_COOLDOWN_SEC = 10.0
ALARM_SEC = 3.5
HOLD_SEC = 0.75
XP_PER_SEC = 2.0
STRIKE_PENALTY = 300
POMODORO_BONUS = 250

# BGR colors
BG_PANEL = (30, 24, 22)
BG_CARD = (44, 36, 33)
BORDER = (72, 60, 56)
TEXT = (242, 240, 238)
MUTED = (165, 160, 155)
GREEN = (94, 197, 34)
AMBER = (11, 158, 245)
RED = (68, 68, 239)
CYAN = (248, 189, 56)

ACTIONS = {
    4: ("space", "Play / Pause"),
    2: ("right", "Forward"),
    3: ("left", "Back"),
    0: (None, "Pause / Resume Timer"),
}

ROASTS = (
    "Excuse me. Is that a phone?",
    "Again? Your syllabus is crying.",
    "Three strikes. Study police have your photo.",
    "At this point the phone should write your exam.",
    "Put the phone down and focus!",
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
FINGERTIPS = (4, 8, 12, 16, 20)


def ensure_file(url: str, dest: Path) -> Path:
    """Download a model file atomically so partial downloads do not break startup."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name}...")
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {dest.name}: {exc}") from exc
    return dest


class SpeechWorker:
    """Background TTS thread reusing pyttsx3 (never freezes the webcam)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            while not self._stop.is_set():
                try:
                    text = self._queue.get(timeout=0.3)
                except queue.Empty:
                    continue
                if text is None or self._stop.is_set():
                    break
                if self.enabled:
                    engine.say(text)
                    engine.runAndWait()
        except Exception as exc:
            print(f"[Voice disabled] {exc}")
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass

    def say(self, text: str) -> None:
        if not self.enabled or not self._thread.is_alive():
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.0)


class PhoneDetector:
    """Runs YOLO in the background on the latest frame so video stays smooth."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop = threading.Event()
        self._pending: np.ndarray | None = None
        self._last_submit = 0.0
        self.ready = False
        self.error: str | None = None
        self._seq = 0
        self._box: tuple[int, int, int, int] | None = None
        self._seen_time = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            import torch
            from ultralytics import YOLO

            if not torch.cuda.is_available():
                torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            model = YOLO(str(self.model_path))
            self.ready = True
        except Exception as exc:
            self.error = str(exc)
            print(f"[Phone guard unavailable] {exc}")
            return

        while not self._stop.is_set():
            if not self._new_frame.wait(timeout=0.25):
                continue
            self._new_frame.clear()
            with self._lock:
                frame = self._pending
                self._pending = None
            if frame is None:
                continue

            t0 = time.monotonic()
            box: tuple[int, int, int, int] | None = None
            try:
                boxes = model(
                    frame,
                    classes=[PHONE_CLASS_ID],
                    conf=PHONE_CONF,
                    imgsz=PHONE_IMGSZ,
                    verbose=False,
                )[0].boxes
                if len(boxes) > 0:
                    x1, y1, x2, y2 = boxes.xyxy[0].int().tolist()
                    box = (x1, y1, x2, y2)
            except Exception as exc:
                self.error = str(exc)

            with self._lock:
                self._box = box
                self._seen_time = time.monotonic()
                self._seq += 1

            wait = PHONE_INTERVAL - (time.monotonic() - t0)
            if wait > 0:
                self._stop.wait(wait)

    def submit(self, frame: np.ndarray, now: float) -> None:
        if not self.ready or self.error or (now - self._last_submit < PHONE_INTERVAL):
            return
        self._last_submit = now
        with self._lock:
            self._pending = frame.copy()
        self._new_frame.set()

    def poll(self) -> tuple[int, tuple[int, int, int, int] | None, float]:
        with self._lock:
            return self._seq, self._box, self._seen_time

    def close(self) -> None:
        self._stop.set()
        self._new_frame.set()
        self._thread.join(timeout=1.5)


class GestureSmoother:
    """Simple majority vote so 1-frame flickers do not reset hold progress."""

    def __init__(self, window: int = 5, min_votes: int = 3) -> None:
        self.history: deque[int] = deque(maxlen=window)
        self.min_votes = min_votes
        self.stable = -1

    def update(self, raw: int) -> int:
        if raw < 0:
            self.history.clear()
            self.stable = -1
            return -1
        self.history.append(raw)
        val, votes = Counter(self.history).most_common(1)[0]
        if votes >= self.min_votes:
            self.stable = val
        return self.stable


def count_fingers(hand) -> int:
    """Rotation-invariant finger count (thumb ignored)."""
    wrist = hand[0]
    raised = 0
    for tip, pip, mcp in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        dt = math.hypot(wrist.x - hand[tip].x, wrist.y - hand[tip].y)
        dp = math.hypot(wrist.x - hand[pip].x, wrist.y - hand[pip].y)
        dm = math.hypot(wrist.x - hand[mcp].x, wrist.y - hand[mcp].y)
        if dt > dp * 1.08 and dt > dm * 1.20:
            raised += 1
    return raised


def draw_hand(frame: np.ndarray, hand) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 4 if i in FINGERTIPS else 2, CYAN if i in FINGERTIPS else TEXT, -1, cv2.LINE_AA)


def save_wanted_poster(frame: np.ndarray, output_dir: Path) -> Path | None:
    """Save a clean aspect-correct WANTED poster image on every 3rd phone strike."""
    h, w = frame.shape[:2]
    target_ratio = 480 / 360
    if w / h > target_ratio:
        nw = int(h * target_ratio)
        x0 = (w - nw) // 2
        crop = frame[:, x0 : x0 + nw]
    else:
        nh = int(w / target_ratio)
        y0 = (h - nh) // 2
        crop = frame[y0 : y0 + nh, :]
    photo = cv2.resize(crop, (480, 360), interpolation=cv2.INTER_AREA)
    poster = cv2.copyMakeBorder(photo, 80, 85, 25, 25, cv2.BORDER_CONSTANT, value=(150, 200, 230))
    font = cv2.FONT_HERSHEY_TRIPLEX
    for text, y, scale in (
        ("WANTED", 58, 2.0),
        ("For scrolling in study hours", 478, 0.72),
        ("Reward: one samosa", 510, 0.72),
    ):
        tw = cv2.getTextSize(text, font, scale, 2)[0][0]
        cv2.putText(poster, text, ((530 - tw) // 2, y), font, scale, (25, 45, 85), 2, cv2.LINE_AA)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"wanted_{int(time.time())}.png"
    return out if cv2.imwrite(str(out), poster) else None


def open_camera(index: int) -> cv2.VideoCapture:
    if sys.platform == "win32":
        cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cam.isOpened():
            cam.release()
            cam = cv2.VideoCapture(index)
    else:
        cam = cv2.VideoCapture(index)
    if cam.isOpened():
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cam


def fmt_mmss(sec: float) -> str:
    total = max(0, int(sec))
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def build_panel_base() -> np.ndarray:
    """Pre-draw the static side panel once so per-frame updates take <0.5 ms."""
    p = np.full((CAM_H, PANEL_W, 3), BG_PANEL, dtype=np.uint8)
    f = cv2.FONT_HERSHEY_SIMPLEX

    # Left divider line
    cv2.line(p, (0, 0), (0, CAM_H), BORDER, 1)

    # Header
    cv2.putText(p, "STUDY BUDDY", (16, 28), f, 0.72, TEXT, 2, cv2.LINE_AA)
    cv2.putText(p, "Focus & Guide Panel", (16, 46), f, 0.42, MUTED, 1, cv2.LINE_AA)
    cv2.line(p, (16, 56), (PANEL_W - 16, 56), BORDER, 1)

    # Card backgrounds
    cv2.rectangle(p, (14, 66), (PANEL_W - 14, 152), BG_CARD, -1)       # Pomodoro card
    cv2.rectangle(p, (14, 162), (PANEL_W - 14, 214), BG_CARD, -1)      # Stats card
    cv2.rectangle(p, (14, 224), (PANEL_W - 14, 372), BG_CARD, -1)      # Gesture guide
    cv2.rectangle(p, (14, 382), (PANEL_W - 14, 468), BG_CARD, -1)      # Controls + tips

    # Gesture Guide static title & tip
    cv2.putText(p, "HAND GESTURES (hold 0.8s)", (24, 244), f, 0.44, CYAN, 1, cv2.LINE_AA)
    cv2.putText(p, "Tip: click YouTube/VLC once so", (24, 344), f, 0.39, MUTED, 1, cv2.LINE_AA)
    cv2.putText(p, "space/arrows control your video.", (24, 360), f, 0.39, MUTED, 1, cv2.LINE_AA)

    # Keyboard controls & notes command
    cv2.putText(p, "KEYS", (24, 400), f, 0.44, CYAN, 1, cv2.LINE_AA)
    cv2.putText(p, "S  Start/Pause    R  Reset timer", (24, 419), f, 0.40, TEXT, 1, cv2.LINE_AA)
    cv2.putText(p, "P  Phone guard    M  Mute voice", (24, 437), f, 0.40, TEXT, 1, cv2.LINE_AA)
    cv2.putText(p, "Q / Esc  Quit   (notes <video>)", (24, 456), f, 0.39, MUTED, 1, cv2.LINE_AA)

    return p


def draw_panel(
    base: np.ndarray,
    *,
    phase: str,
    timer_running: bool,
    time_left: float,
    phase_total: float,
    focused_sec: float,
    xp: float,
    strikes: int,
    guard_status: str,
    guard_color: tuple[int, int, int],
    voice_on: bool,
    fingers: int,
    phone_active: bool,
) -> np.ndarray:
    """Copy cached panel base and draw only the dynamic study numbers & guide highlight."""
    p = base.copy()
    f = cv2.FONT_HERSHEY_SIMPLEX

    # Pomodoro card
    phase_color = GREEN if (timer_running and phase == "FOCUS") else (CYAN if phase == "BREAK" else AMBER)
    state_tag = "RUNNING" if timer_running else "PAUSED"
    cv2.putText(p, f"{phase}  ({state_tag})", (24, 86), f, 0.46, phase_color, 1, cv2.LINE_AA)
    cv2.putText(p, fmt_mmss(time_left), (24, 122), f, 1.05, TEXT, 2, cv2.LINE_AA)
    voice_txt = "Voice: ON" if voice_on else "Voice: OFF"
    cv2.putText(p, voice_txt, (206, 118), f, 0.42, GREEN if voice_on else MUTED, 1, cv2.LINE_AA)
    # Progress bar
    frac = 1.0 - max(0.0, min(1.0, time_left / max(1.0, phase_total)))
    cv2.rectangle(p, (24, 134), (PANEL_W - 24, 141), (65, 58, 54), -1)
    cv2.rectangle(p, (24, 134), (24 + int((PANEL_W - 48) * frac), 141), phase_color, -1)

    # Stats card
    cv2.putText(p, f"Focused: {fmt_mmss(focused_sec)}", (24, 184), f, 0.48, TEXT, 1, cv2.LINE_AA)
    cv2.putText(p, f"XP: {int(xp)}", (190, 184), f, 0.48, CYAN, 1, cv2.LINE_AA)
    s_col = GREEN if strikes == 0 else (AMBER if strikes < 3 else RED)
    cv2.putText(p, f"Strikes: {strikes}", (24, 204), f, 0.44, s_col, 1, cv2.LINE_AA)
    cv2.putText(p, guard_status, (190, 204), f, 0.42, guard_color, 1, cv2.LINE_AA)

    # Gesture Guide live highlight rows
    rows = (
        (4, "4  Palm  -> Play / Pause", 268),
        (2, "2  Fing  -> Forward", 288),
        (3, "3  Fing  -> Back", 308),
        (0, "0  Fist  -> Focus Timer", 328),
    )
    for g_id, label, y in rows:
        active = (not phone_active) and (fingers == g_id)
        if active:
            cv2.rectangle(p, (20, y - 14), (PANEL_W - 20, y + 5), (52, 128, 42), -1)
        cv2.putText(p, label, (26, y), f, 0.43, TEXT if active else (210, 208, 204), 1, cv2.LINE_AA)

    return p


def watch(
    camera_index: int = 0,
    enable_voice: bool = True,
    focus_minutes: int = 25,
    break_minutes: int = 5,
    output_dir: str | Path = ".",
) -> None:
    import mediapipe as mp
    import pyautogui
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    pyautogui.PAUSE = 0.0
    out_dir = Path(output_dir)
    hand_model = ensure_file(HAND_URL, HAND_MODEL)

    cam = open_camera(camera_index)
    if not cam.isOpened():
        sys.exit(f"Could not open webcam {camera_index}. Close other camera apps or pass --camera 1.")

    hands = None
    detector = None
    speaker = SpeechWorker(enabled=enable_voice)
    panel_base = build_panel_base()

    try:
        hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.5,
            )
        )
        detector = PhoneDetector(YOLO_MODEL)

        # Study timer & session state
        phase = "FOCUS"
        focus_total = max(1, focus_minutes) * 60.0
        break_total = max(1, break_minutes) * 60.0
        phase_total = focus_total
        time_left = focus_total
        timer_running = True
        focused_sec = 0.0
        xp = 0.0

        # Gesture & phone state
        guard_enabled = True
        smoother = GestureSmoother()
        gesture, since, fired = -1, time.monotonic(), False
        last_hand = None
        last_raw_fingers = -1
        last_ts_ms = -1

        phone_seq = 0
        phone_since: float | None = None
        phone_last = -1e9
        next_roast = 0.0
        alarm_until = 0.0
        box: tuple[int, int, int, int] | None = None
        strikes = 0

        status_msg = "Focus session started!"
        status_until = time.monotonic() + 3.0
        fps_smooth = 0.0
        frame_no = 0
        read_fails = 0
        prev_time = time.monotonic()

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, CAM_W + PANEL_W, CAM_H)

        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                read_fails += 1
                if read_fails >= 20:
                    print("Webcam disconnected.")
                    break
                time.sleep(0.02)
                continue
            read_fails = 0
            frame_no += 1

            frame = cv2.resize(frame, (CAM_W, CAM_H)) if frame.shape[1] != CAM_W or frame.shape[0] != CAM_H else frame
            frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = min(0.5, max(1e-4, now - prev_time))
            prev_time = now
            fps_smooth = (1.0 / dt) if fps_smooth == 0.0 else fps_smooth * 0.85 + (1.0 / dt) * 0.15

            # 1) Background Phone Guard
            if guard_enabled and detector.ready and not detector.error:
                detector.submit(frame, now)
                new_seq, latest_box, latest_time = detector.poll()
                if new_seq != phone_seq:
                    phone_seq = new_seq
                    box = latest_box
                    if box is not None:
                        if phone_since is None or latest_time - phone_last > PHONE_GAP_SEC:
                            phone_since = latest_time
                        phone_last = latest_time
                        if latest_time - phone_since >= PHONE_TRIGGER_SEC and now >= next_roast:
                            strikes += 1
                            xp = max(0.0, xp - STRIKE_PENALTY)
                            roast = ROASTS[min(strikes, len(ROASTS)) - 1]
                            speaker.say(roast)
                            status_msg = roast
                            status_until = now + 4.5
                            next_roast = now + ROAST_COOLDOWN_SEC
                            alarm_until = now + ALARM_SEC
                            if strikes % 3 == 0:
                                saved = save_wanted_poster(frame, out_dir)
                                if saved:
                                    status_msg = f"Saved {saved.name}"
                    elif now - phone_last > PHONE_GAP_SEC:
                        phone_since = None
            elif not guard_enabled:
                phone_since = None
                box = None

            phone_active = guard_enabled and (now - phone_last) <= PHONE_GAP_SEC
            alarm_active = guard_enabled and now < alarm_until

            # 2) Hand tracking every 2nd frame for smooth ~30 FPS camera feel on CPU
            if frame_no % 2 == 1:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(last_ts_ms + 1, int(now * 1000))
                last_ts_ms = ts_ms
                result = hands.detect_for_video(mp_img, ts_ms)
                if result.hand_landmarks:
                    last_hand = result.hand_landmarks[0]
                    last_raw_fingers = count_fingers(last_hand)
                else:
                    last_hand = None
                    last_raw_fingers = -1

            if last_hand is not None:
                draw_hand(frame, last_hand)

            fingers = smoother.update(-1 if phone_active else last_raw_fingers)
            hold_progress = 0.0
            if fingers != gesture:
                gesture, since, fired = fingers, now, False
            elif fingers in ACTIONS and not fired:
                req = 1.0 if fingers == 0 else HOLD_SEC
                elapsed = now - since
                hold_progress = min(1.0, elapsed / req)
                if elapsed >= req:
                    key, label = ACTIONS[fingers]
                    if key:
                        try:
                            pyautogui.press(key)
                            status_msg = f"Gesture: {label}"
                        except Exception as exc:
                            status_msg = f"Key error: {exc}"
                    else:
                        timer_running = not timer_running
                        status_msg = "Timer resumed" if timer_running else "Timer paused"
                    status_until = now + 2.2
                    fired = True

            # 3) Pomodoro timer & XP
            if timer_running:
                time_left -= dt
                if phase == "FOCUS" and not phone_active:
                    focused_sec += dt
                    xp += dt * XP_PER_SEC
                if time_left <= 0:
                    if phase == "FOCUS":
                        xp += POMODORO_BONUS
                        phase, phase_total, time_left = "BREAK", break_total, break_total
                        status_msg = f"Focus done! +{POMODORO_BONUS} XP. Take a break."
                        speaker.say("Focus session complete. Great job! Take a short break.")
                    else:
                        phase, phase_total, time_left = "FOCUS", focus_total, focus_total
                        status_msg = "Break over! Back to focus."
                        speaker.say("Break is over. Time to focus.")
                    status_until = now + 5.0

            # 4) Minimal camera overlays
            if alarm_active:
                if int(now * 5) % 2 == 0:
                    tint = np.full_like(frame, (20, 20, 220))
                    cv2.addWeighted(frame, 0.78, tint, 0.22, 0, dst=frame)
                if box:
                    x1, y1, x2, y2 = box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 3)
                    cv2.putText(frame, "PUT IT DOWN!", (max(10, x1), max(y1 - 10, 48)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, RED, 2, cv2.LINE_AA)
            elif phone_active and box and phone_since is not None:
                x1, y1, x2, y2 = box
                wait_left = max(0.0, PHONE_TRIGGER_SEC - (now - phone_since))
                cv2.rectangle(frame, (x1, y1), (x2, y2), AMBER, 2)
                cv2.putText(frame, f"Phone: {wait_left:.1f}s", (max(10, x1), max(y1 - 8, 48)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, AMBER, 2, cv2.LINE_AA)

            # Tiny top-left FPS badge
            cv2.rectangle(frame, (8, 8), (108, 30), BG_PANEL, -1)
            cv2.putText(frame, f"{fps_smooth:4.1f} FPS", (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT, 1, cv2.LINE_AA)

            # Bottom status / hold progress bar only when active
            if hold_progress > 0 and not fired and fingers in ACTIONS:
                cv2.rectangle(frame, (12, CAM_H - 36), (CAM_W - 12, CAM_H - 12), BG_PANEL, -1)
                bar_w = int((CAM_W - 28) * hold_progress)
                cv2.rectangle(frame, (14, CAM_H - 34), (14 + bar_w, CAM_H - 14), (52, 128, 42), -1)
                cv2.putText(frame, f"Hold: {ACTIONS[fingers][1]}", (22, CAM_H - 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT, 1, cv2.LINE_AA)
            elif now < status_until:
                cv2.rectangle(frame, (12, CAM_H - 36), (CAM_W - 12, CAM_H - 12), BG_PANEL, -1)
                cv2.putText(frame, status_msg[:58], (20, CAM_H - 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, CYAN, 1, cv2.LINE_AA)

            # Side panel status
            if not guard_enabled:
                g_status, g_col = "Guard: OFF", MUTED
            elif detector.error:
                g_status, g_col = "Guard: ERR", RED
            elif not detector.ready:
                g_status, g_col = "Guard: Load", AMBER
            elif alarm_active:
                g_status, g_col = "PHONE!", RED
            elif phone_active:
                g_status, g_col = "Phone seen", AMBER
            else:
                g_status, g_col = "Guard: OK", GREEN

            panel = draw_panel(
                panel_base,
                phase=phase,
                timer_running=timer_running,
                time_left=time_left,
                phase_total=phase_total,
                focused_sec=focused_sec,
                xp=xp,
                strikes=strikes,
                guard_status=g_status,
                guard_color=g_col,
                voice_on=speaker.enabled,
                fingers=fingers,
                phone_active=phone_active,
            )

            combined = np.hstack((frame, panel))
            cv2.imshow(WINDOW_NAME, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                timer_running = not timer_running
                status_msg = "Timer resumed" if timer_running else "Timer paused"
                status_until = now + 2.0
            elif key == ord("r"):
                phase, phase_total, time_left = "FOCUS", focus_total, focus_total
                status_msg = "Timer reset to focus"
                status_until = now + 2.0
            elif key == ord("m"):
                speaker.enabled = not speaker.enabled
                status_msg = "Voice ON" if speaker.enabled else "Voice OFF"
                status_until = now + 2.0
            elif key == ord("p"):
                guard_enabled = not guard_enabled
                status_msg = "Phone Guard ON" if guard_enabled else "Phone Guard OFF"
                status_until = now + 2.0

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if detector is not None:
            detector.close()
        speaker.close()
        if hands is not None:
            hands.close()
        cam.release()
        cv2.destroyAllWindows()


def compute_median_frame(frames: list[np.ndarray]) -> np.ndarray:
    """Pixelwise median in horizontal strips (fast and low RAM on 1080p+ video)."""
    n = len(frames)
    if n == 1:
        return frames[0].copy()
    h, w, c = frames[0].shape
    out = np.empty((h, w, c), dtype=np.uint8)
    strip_rows = max(1, min(180, (26 * 1024 * 1024) // max(1, n * w * c)))
    for y0 in range(0, h, strip_rows):
        y1 = min(y0 + strip_rows, h)
        strip = np.stack([f[y0:y1] for f in frames], axis=0)
        out[y0:y1] = np.median(strip, axis=0).astype(np.uint8)
    return out


def notes(
    path: str | Path,
    every: int = 60,
    samples: int = 25,
    output_dir: str | Path = ".",
    keep_duplicates: bool = False,
) -> list[Path]:
    """Extract clean board/slide images from a lecture video by removing moving people."""
    if every <= 0 or samples <= 0:
        sys.exit("--every and --samples must be positive integers.")
    video_path = Path(path)
    if not video_path.exists():
        sys.exit(f"Video not found: {video_path}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        sys.exit(f"Could not open video: {video_path}")

    saved: list[Path] = []
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            sys.exit("Could not determine video FPS.")

        chunk_size = max(1, int(round(fps * every)))
        min_tail = int(round(fps * 5))
        prev_thumb: np.ndarray | None = None
        page_num = 0

        def flush(frames: list[np.ndarray], idx: int) -> None:
            nonlocal prev_thumb, page_num
            if not frames:
                return
            clean = compute_median_frame(frames)
            thumb = cv2.resize(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (160, 90))
            if not keep_duplicates and prev_thumb is not None:
                diff = float(np.mean(cv2.absdiff(thumb, prev_thumb)))
                if diff < 2.0:
                    print(f"Chunk {idx}: skipped (unchanged, diff={diff:.2f})")
                    return
            page_num += 1
            out = out_dir / f"notes_{page_num:02d}.png"
            if not cv2.imwrite(str(out), clean):
                raise RuntimeError(f"Failed to write {out}")
            saved.append(out)
            prev_thumb = thumb
            print(f"Chunk {idx}: saved {out} ({len(frames)} frames)")

        if total > 0:
            frame_idx = 0
            chunk_idx = 0
            eof = False
            for start in range(0, total, chunk_size):
                end = min(start + chunk_size, total)
                if start > 0 and (end - start) < min_tail:
                    break
                chunk_idx += 1
                targets = np.unique(np.linspace(start, end - 1, samples, dtype=int))
                tpos = 0
                frames: list[np.ndarray] = []
                while frame_idx < end and tpos < len(targets):
                    if not video.grab():
                        eof = True
                        break
                    if frame_idx == int(targets[tpos]):
                        ok, frame = video.retrieve()
                        if ok and frame is not None:
                            frames.append(frame)
                        tpos += 1
                    frame_idx += 1
                flush(frames, chunk_idx)
                if eof:
                    break
        else:
            stride = max(1, chunk_size // samples)
            frame_idx, chunk_idx, frames = 0, 1, []
            while video.grab():
                if frame_idx > 0 and frame_idx % chunk_size == 0:
                    flush(frames, chunk_idx)
                    frames, chunk_idx = [], chunk_idx + 1
                if (frame_idx % chunk_size) % stride == 0 and len(frames) < samples:
                    ok, frame = video.retrieve()
                    if ok and frame is not None:
                        frames.append(frame)
                frame_idx += 1
            if frames:
                flush(frames, chunk_idx)
    finally:
        video.release()

    print(f"Done: saved {len(saved)} note page(s).")
    return saved


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="studdybuddy.py", description="Study Buddy: simple focus app & board notes.")
    sub = p.add_subparsers(dest="command")

    pw = sub.add_parser("watch", help="Run webcam focus app (default).")
    pw.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    pw.add_argument("--no-voice", action="store_true", help="Start muted.")
    pw.add_argument("--focus", type=int, default=25, help="Focus minutes per Pomodoro (default: 25).")
    pw.add_argument("--break-min", type=int, default=5, help="Break minutes (default: 5).")
    pw.add_argument("--output", default=".", help="Folder for saved WANTED posters.")

    pn = sub.add_parser("notes", help="Extract clean board/slide images from a lecture video.")
    pn.add_argument("video", help="Path to lecture video.")
    pn.add_argument("--every", type=int, default=60, help="Seconds per page (default: 60).")
    pn.add_argument("--samples", type=int, default=25, help="Frames sampled per page (default: 25).")
    pn.add_argument("--output", default=".", help="Folder to save notes_XX.png.")
    pn.add_argument("--keep-duplicates", action="store_true", help="Keep unchanged consecutive slides.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command is None:
        watch()
    elif args.command == "watch":
        watch(
            camera_index=args.camera,
            enable_voice=not args.no_voice,
            focus_minutes=args.focus,
            break_minutes=args.break_min,
            output_dir=args.output,
        )
    elif args.command == "notes":
        notes(
            args.video,
            every=args.every,
            samples=args.samples,
            output_dir=args.output,
            keep_duplicates=args.keep_duplicates,
        )


if __name__ == "__main__":
    main()
