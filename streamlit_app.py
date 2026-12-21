"""Study Buddy — Streamlit Web App (deployable to a live URL).

Run locally:
    streamlit run streamlit_app.py

Deploy free to a live URL:
    Push this repo to GitHub -> https://share.streamlit.io -> New app ->
    select this repo and `streamlit_app.py` -> Deploy.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import zipfile

import av
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import studdybuddy as sb

try:
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

    HAS_WEBRTC = True
except ImportError:
    HAS_WEBRTC = False
    VideoProcessorBase = object  # type: ignore[assignment,misc]

RTC_CONFIG = (
    RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
    )
    if HAS_WEBRTC
    else None
)

YOLO_LOCK = threading.Lock()
WEB_W, WEB_H = 480, 360   # smaller frame = ~2x faster WebRTC encode/decode & less lag
MP_W, MP_H = 320, 240     # fast MediaPipe input size (normalized coords fit any frame)
WEB_YOLO_IMGSZ = 320
WEB_HOLD_SEC = 0.50       # snappy hold time
WEB_FIST_HOLD_SEC = 0.75
YOLO_COOLDOWN_SEC = 1.20  # rest *after* each YOLO run so cloud CPU stays responsive
MP_COOLDOWN_SEC = 0.03    # tiny breather so WebRTC encoding is never starved

WEB_ACTIONS = {
    4: "Play / Pause Timer",
    2: "+5 min Focus",
    3: "-5 min Focus",
    0: "Reset Timer",
}

st.set_page_config(
    page_title="Study Buddy — Focus App",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached models & shared helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading Hand Tracking model...")
def get_hand_model_path() -> str:
    return str(sb.ensure_file(sb.HAND_URL, sb.HAND_MODEL))


@st.cache_resource(show_spinner="Loading Phone Guard model (YOLO11n)...")
def get_yolo_model():
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        torch.set_num_threads(1)  # single thread avoids fighting MediaPipe & WebRTC encoder
    model_ref = str(sb.YOLO_MODEL) if sb.YOLO_MODEL.exists() else "yolo11n.pt"
    return YOLO(model_ref)


def build_wanted_poster_bytes(frame_bgr: np.ndarray) -> bytes:
    """Create a vintage WANTED poster as in-memory PNG bytes for download."""
    h, w = frame_bgr.shape[:2]
    target_ratio = 480 / 360
    if w / h > target_ratio:
        nw = int(h * target_ratio)
        x0 = (w - nw) // 2
        crop = frame_bgr[:, x0 : x0 + nw]
    else:
        nh = int(w / target_ratio)
        y0 = (h - nh) // 2
        crop = frame_bgr[y0 : y0 + nh, :]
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
    ok, buf = cv2.imencode(".png", poster)
    return buf.tobytes() if ok else b""


def browser_speak(text: str) -> None:
    """Speak alerts in the user's browser via Web Speech API (works on live URLs)."""
    safe_text = json.dumps(text)
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance({safe_text});
            u.rate = 1.02;
            window.speechSynthesis.speak(u);
        }}
        </script>
        """,
        height=0,
    )


def detect_phone_with_model(model, frame_bgr: np.ndarray, conf: float) -> tuple[int, int, int, int] | None:
    with YOLO_LOCK:
        boxes = model(
            frame_bgr,
            classes=[sb.PHONE_CLASS_ID],
            conf=conf,
            imgsz=WEB_YOLO_IMGSZ,
            verbose=False,
        )[0].boxes
    if len(boxes) > 0:
        x1, y1, x2, y2 = boxes.xyxy[0].int().tolist()
        return (x1, y1, x2, y2)
    return None


def draw_top_badge(img: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    tw = cv2.getTextSize(text, font, 0.5, 1)[0][0]
    cv2.rectangle(img, (10, 10), (min(img.shape[1] - 10, tw + 28), 34), sb.BG_PANEL, -1)
    cv2.putText(img, text, (18, 27), font, 0.5, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Thread-safe shared session state (used by UI + WebRTC video thread)
# ---------------------------------------------------------------------------


class FocusState:
    def __init__(self, focus_min: int = 25, break_min: int = 5) -> None:
        self.lock = threading.Lock()
        self.focus_total = focus_min * 60.0
        self.break_total = break_min * 60.0
        self.phase = "FOCUS"
        self.time_left = self.focus_total
        self.running = False
        self.last_tick = time.monotonic()

        self.focused_sec = 0.0
        self.xp = 0.0
        self.strikes = 0
        self.phone_active = False
        self.alarm_active = False
        self.fingers = -1
        self.frames_processed = 0
        self.hand_status = "Waiting for camera frames..."
        self.hand_error = ""
        self.status_msg = "Press Start or show an Open Palm (4 fingers) to begin!"
        self.speech_event_id = 0
        self.speech_text = ""
        self.poster_bytes: bytes | None = None

        # Live settings synced from sidebar
        self.phone_guard = True
        self.gestures = True
        self.voice = True
        self.phone_conf = 0.45

    def configure(
        self,
        focus_min: int,
        break_min: int,
        phone_guard: bool,
        gestures: bool,
        voice: bool,
        phone_conf: float,
    ) -> None:
        with self.lock:
            new_focus = max(1, int(focus_min)) * 60.0
            new_break = max(1, int(break_min)) * 60.0
            if new_focus != self.focus_total and not self.running and self.phase == "FOCUS":
                self.time_left = new_focus
            if new_break != self.break_total and not self.running and self.phase == "BREAK":
                self.time_left = new_break
            self.focus_total = new_focus
            self.break_total = new_break
            self.phone_guard = phone_guard
            self.gestures = gestures
            self.voice = voice
            self.phone_conf = phone_conf
            if not phone_guard:
                self.phone_active = False
                self.alarm_active = False

    def toggle_running(self) -> None:
        with self.lock:
            self.running = not self.running
            self.last_tick = time.monotonic()
            self.status_msg = "Focus timer running!" if self.running else "Timer paused."

    def reset_timer(self) -> None:
        with self.lock:
            self.running = False
            self.phase = "FOCUS"
            self.time_left = self.focus_total
            self.last_tick = time.monotonic()
            self.status_msg = "Timer reset to Focus."

    def adjust_minutes(self, delta_min: int) -> None:
        with self.lock:
            cap = self.focus_total + 3600.0 if self.phase == "FOCUS" else self.break_total + 1800.0
            self.time_left = max(60.0, min(cap, self.time_left + delta_min * 60.0))
            sign = "+" if delta_min > 0 else ""
            self.status_msg = f"Timer adjusted ({sign}{delta_min} min)."

    def _queue_speech_locked(self, text: str) -> None:
        self.speech_event_id += 1
        self.speech_text = text

    def tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            dt = min(2.0, max(0.0, now - self.last_tick))
            self.last_tick = now
            if not self.running:
                return
            self.time_left -= dt
            if self.phase == "FOCUS" and not self.phone_active:
                self.focused_sec += dt
                self.xp += dt * sb.XP_PER_SEC
            if self.time_left <= 0:
                if self.phase == "FOCUS":
                    self.xp += sb.POMODORO_BONUS
                    self.phase = "BREAK"
                    self.time_left = self.break_total
                    self.status_msg = f"Focus complete! +{sb.POMODORO_BONUS} XP. Take a break."
                    self._queue_speech_locked("Focus session complete. Great job! Take a short break.")
                else:
                    self.phase = "FOCUS"
                    self.time_left = self.focus_total
                    self.status_msg = "Break over! Back to focus."
                    self._queue_speech_locked("Break is over. Time to focus.")

    def record_strike(self, frame_bgr: np.ndarray) -> None:
        with self.lock:
            self.strikes += 1
            self.xp = max(0.0, self.xp - sb.STRIKE_PENALTY)
            roast = sb.ROASTS[min(self.strikes, len(sb.ROASTS)) - 1]
            self.status_msg = f"Strike #{self.strikes}: {roast}"
            self._queue_speech_locked(roast)
            if self.strikes % 3 == 0:
                poster = build_wanted_poster_bytes(frame_bgr)
                if poster:
                    self.poster_bytes = poster
                    self.status_msg = f"Strike #{self.strikes}! WANTED poster ready below."

    def snapshot(self) -> dict:
        self.tick()
        with self.lock:
            return {
                "phase": self.phase,
                "time_left": self.time_left,
                "running": self.running,
                "focused_sec": self.focused_sec,
                "xp": self.xp,
                "strikes": self.strikes,
                "phone_active": self.phone_active,
                "alarm_active": self.alarm_active,
                "fingers": self.fingers,
                "frames_processed": self.frames_processed,
                "hand_status": self.hand_status,
                "hand_error": self.hand_error,
                "status_msg": self.status_msg,
                "speech_event_id": self.speech_event_id,
                "speech_text": self.speech_text,
                "poster_bytes": self.poster_bytes,
            }


# ---------------------------------------------------------------------------
# WebRTC real-time video processor
# ---------------------------------------------------------------------------


class StudyBuddyProcessor(VideoProcessorBase):
    """Non-blocking WebRTC processor: recv() never waits for MediaPipe or YOLO."""

    def __init__(self, state: FocusState, hand_model_path: str, yolo_model=None) -> None:
        self.state = state
        self.hand_model_path = hand_model_path
        self.yolo_model = yolo_model

        # Async MediaPipe hand tracking slot (separate exec lock so recv() never blocks!)
        self._hands_lock = threading.Lock()
        self._hands_exec_lock = threading.Lock()
        self._hands = None
        self._hands_busy = False
        self._last_hands_done = 0.0
        self._hand_error = ""
        self._closed = False
        self._last_hand = None
        self._last_raw = -1
        self._last_ts_ms = -1

        # Async YOLO phone check slot (model passed in directly — no cache lookup in thread!)
        self._yolo_lock = threading.Lock()
        self._yolo_busy = False
        self._last_yolo_done = 0.0
        self._latest_box: tuple[int, int, int, int] | None = None
        self._phone_since: float | None = None
        self._phone_last = -1e9
        self._next_roast = 0.0
        self._alarm_until = 0.0
        self._yolo_error = ""

        # Gesture smoothing & FPS tracking
        self._smoother = sb.GestureSmoother(window=3, min_votes=2)
        self._gesture = -1
        self._since = time.monotonic()
        self._fired = False
        self._status_until = 0.0
        self._overlay_msg = ""
        self._prev_recv = time.monotonic()
        self._fps_smooth = 0.0

    def _ensure_hands(self):
        if self._hands is not None or self._hand_error or self._closed:
            return self._hands
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            self._hands = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=self.hand_model_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
            )
        except Exception as exc:
            self._hand_error = f"{type(exc).__name__}: {exc}"[:90]
        return self._hands

    def _run_hands_async(self, small_bgr: np.ndarray) -> None:
        try:
            with self._hands_exec_lock:
                with self._hands_lock:
                    if self._closed:
                        return
                hands = self._ensure_hands()
                if hands is None:
                    return
                import mediapipe as mp

                rgb = np.ascontiguousarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
                self._last_ts_ms = ts_ms
                result = hands.detect_for_video(mp_img, ts_ms)
                if result.hand_landmarks:
                    hand_lm = result.hand_landmarks[0]
                    raw_val = sb.count_fingers(hand_lm)
                else:
                    hand_lm = None
                    raw_val = -1
            with self._hands_lock:
                self._last_hand = hand_lm
                self._last_raw = raw_val
        except Exception as exc:
            with self._hands_lock:
                self._hand_error = f"{type(exc).__name__}: {exc}"[:90]
        finally:
            with self._hands_lock:
                self._hands_busy = False
                self._last_hands_done = time.monotonic()

    def _run_yolo_async(self, frame_copy: np.ndarray, conf: float) -> None:
        try:
            if self.yolo_model is None:
                return
            box = detect_phone_with_model(self.yolo_model, frame_copy, conf)
            now = time.monotonic()
            with self._yolo_lock:
                self._latest_box = box
                self._yolo_error = ""
                if box is not None:
                    if self._phone_since is None or now - self._phone_last > sb.PHONE_GAP_SEC:
                        self._phone_since = now
                    self._phone_last = now
                    if now - self._phone_since >= sb.PHONE_TRIGGER_SEC and now >= self._next_roast:
                        self._next_roast = now + sb.ROAST_COOLDOWN_SEC
                        self._alarm_until = now + sb.ALARM_SEC
                        trigger = True
                    else:
                        trigger = False
                else:
                    trigger = False
                    if now - self._phone_last > sb.PHONE_GAP_SEC:
                        self._phone_since = None
            if trigger:
                self.state.record_strike(frame_copy)
        except Exception as exc:
            with self._yolo_lock:
                self._yolo_error = f"{type(exc).__name__}: {exc}"[:60]
        finally:
            with self._yolo_lock:
                self._yolo_busy = False
                self._last_yolo_done = time.monotonic()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        if img.shape[1] != WEB_W or img.shape[0] != WEB_H:
            img = cv2.resize(img, (WEB_W, WEB_H), interpolation=cv2.INTER_LINEAR)
        img = cv2.flip(img, 1)

        now = time.monotonic()
        dt = max(1e-3, now - self._prev_recv)
        self._prev_recv = now
        inst_fps = 1.0 / dt
        self._fps_smooth = inst_fps if self._fps_smooth == 0.0 else self._fps_smooth * 0.85 + inst_fps * 0.15

        with self.state.lock:
            phone_guard = self.state.phone_guard
            gestures_on = self.state.gestures
            phone_conf = self.state.phone_conf

        # 1) Submit YOLO only when idle and cooled down (never blocks recv!)
        if phone_guard and self.yolo_model is not None:
            with self._yolo_lock:
                can_yolo = (not self._yolo_busy) and (now - self._last_yolo_done >= YOLO_COOLDOWN_SEC)
                if can_yolo:
                    self._yolo_busy = True
                box = self._latest_box
                phone_since = self._phone_since
                phone_last = self._phone_last
                alarm_until = self._alarm_until
            if can_yolo:
                threading.Thread(
                    target=self._run_yolo_async, args=(img.copy(), phone_conf), daemon=True
                ).start()
            phone_active = (now - phone_last) <= sb.PHONE_GAP_SEC
            alarm_active = now < alarm_until
        else:
            box, phone_since, phone_active, alarm_active = None, None, False, False

        # 2) Submit MediaPipe on a tiny 320x240 copy when idle (never blocks recv!)
        if gestures_on:
            with self._hands_lock:
                can_hands = (
                    (not self._hands_busy)
                    and (not self._closed)
                    and (not self._hand_error)
                    and (now - self._last_hands_done >= MP_COOLDOWN_SEC)
                )
                if can_hands:
                    self._hands_busy = True
                cached_hand = self._last_hand
                raw_fingers = self._last_raw
                hand_err = self._hand_error
            if can_hands:
                small = cv2.resize(img, (MP_W, MP_H), interpolation=cv2.INTER_LINEAR)
                threading.Thread(target=self._run_hands_async, args=(small,), daemon=True).start()
            if cached_hand is not None:
                sb.draw_hand(img, cached_hand)
        else:
            raw_fingers = -1
            hand_err = ""
            with self._hands_lock:
                self._last_hand = None
                self._last_raw = -1

        fingers = self._smoother.update(-1 if phone_active else raw_fingers)
        hold_prog = 0.0
        if fingers != self._gesture:
            self._gesture, self._since, self._fired = fingers, now, False
        elif fingers in WEB_ACTIONS and not self._fired:
            req = WEB_FIST_HOLD_SEC if fingers == 0 else WEB_HOLD_SEC
            elapsed = now - self._since
            hold_prog = min(1.0, elapsed / req)
            if elapsed >= req:
                if fingers == 4:
                    self.state.toggle_running()
                elif fingers == 2:
                    self.state.adjust_minutes(5)
                elif fingers == 3:
                    self.state.adjust_minutes(-5)
                elif fingers == 0:
                    self.state.reset_timer()
                self._overlay_msg = f"Triggered: {WEB_ACTIONS[fingers]}"
                self._status_until = now + 2.0
                self._fired = True

        # Clear human-readable hand status for video badge and live UI panel
        if not gestures_on:
            hand_status, badge_color = "Hand: OFF", sb.MUTED
        elif hand_err:
            hand_status, badge_color = f"Hand ERR: {hand_err[:32]}", sb.RED
        elif phone_active:
            hand_status, badge_color = "Hand: paused (phone)", sb.AMBER
        elif raw_fingers >= 0:
            action = WEB_ACTIONS.get(raw_fingers, "unmapped")
            hand_status, badge_color = f"Hand: {raw_fingers} ({action})", sb.GREEN
        else:
            hand_status, badge_color = "Hand: none", sb.TEXT

        with self.state.lock:
            self.state.phone_active = phone_active
            self.state.alarm_active = alarm_active
            self.state.fingers = fingers
            self.state.frames_processed += 1
            self.state.hand_status = hand_status
            self.state.hand_error = hand_err

        # 3) Lightweight overlays (no heavy full-frame alpha blending on slow CPUs)
        draw_top_badge(img, f"{self._fps_smooth:4.1f} FPS | {hand_status}", badge_color)

        if alarm_active:
            if int(now * 4) % 2 == 0:
                cv2.rectangle(img, (0, 0), (WEB_W - 1, WEB_H - 1), sb.RED, 8)
            if box:
                x1, y1, x2, y2 = box
                cv2.rectangle(img, (x1, y1), (x2, y2), sb.RED, 3)
                cv2.putText(img, "PUT IT DOWN!", (max(10, x1), max(y1 - 8, 52)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, sb.RED, 2, cv2.LINE_AA)
        elif phone_active and box and phone_since is not None:
            x1, y1, x2, y2 = box
            wait_left = max(0.0, sb.PHONE_TRIGGER_SEC - (now - phone_since))
            cv2.rectangle(img, (x1, y1), (x2, y2), sb.AMBER, 2)
            cv2.putText(img, f"Phone: {wait_left:.1f}s", (max(10, x1), max(y1 - 8, 52)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, sb.AMBER, 2, cv2.LINE_AA)

        if hold_prog > 0 and not self._fired and fingers in WEB_ACTIONS:
            cv2.rectangle(img, (10, WEB_H - 32), (WEB_W - 10, WEB_H - 10), sb.BG_PANEL, -1)
            bar_w = int((WEB_W - 24) * hold_prog)
            cv2.rectangle(img, (12, WEB_H - 30), (12 + bar_w, WEB_H - 12), (52, 128, 42), -1)
            cv2.putText(img, f"Hold: {WEB_ACTIONS[fingers]}", (18, WEB_H - 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, sb.TEXT, 1, cv2.LINE_AA)
        elif now < self._status_until and self._overlay_msg:
            cv2.rectangle(img, (10, WEB_H - 32), (WEB_W - 10, WEB_H - 10), sb.BG_PANEL, -1)
            cv2.putText(img, self._overlay_msg, (18, WEB_H - 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, sb.CYAN, 1, cv2.LINE_AA)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def on_ended(self) -> None:
        with self._hands_lock:
            self._closed = True
        with self._hands_exec_lock:
            if self._hands is not None:
                try:
                    self._hands.close()
                except Exception:
                    pass
                self._hands = None


# ---------------------------------------------------------------------------
# Snapshot fallback (works even if WebRTC is blocked on college Wi-Fi)
# ---------------------------------------------------------------------------


def process_snapshot(image_bytes: bytes, state: FocusState, hand_model_path: str, yolo_model=None) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.flip(cv2.resize(img, (sb.CAM_W, sb.CAM_H)), 1)

    with state.lock:
        phone_guard = state.phone_guard
        gestures_on = state.gestures
        phone_conf = state.phone_conf

    phone_found = False
    if phone_guard and yolo_model is not None:
        box = detect_phone_with_model(yolo_model, img, phone_conf)
        if box is not None:
            phone_found = True
            clean_copy = img.copy()
            x1, y1, x2, y2 = box
            cv2.rectangle(img, (x1, y1), (x2, y2), sb.RED, 3)
            cv2.putText(img, "PHONE DETECTED!", (max(10, x1), max(y1 - 10, 56)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, sb.RED, 2, cv2.LINE_AA)
            state.record_strike(clean_copy)

    fingers = -1
    hand_error = ""
    if gestures_on and not phone_found:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        hands = None
        try:
            hands = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=hand_model_path),
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                )
            )
            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            result = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                sb.draw_hand(img, hand)
                fingers = sb.count_fingers(hand)
        except Exception as exc:
            hand_error = f"{type(exc).__name__}: {exc}"[:90]
        finally:
            if hands is not None:
                hands.close()

    if phone_found:
        badge, col = "Phone detected (gestures paused)", sb.RED
    elif hand_error:
        badge, col = f"Hand ERR: {hand_error[:38]}", sb.RED
    elif fingers >= 0:
        badge, col = f"Hand: {fingers} ({WEB_ACTIONS.get(fingers, 'unmapped')})", sb.GREEN
    else:
        badge, col = "Hand: none detected", sb.AMBER
    draw_top_badge(img, badge, col)

    with state.lock:
        state.phone_active = phone_found
        state.alarm_active = phone_found
        state.fingers = fingers
        state.frames_processed += 1
        state.hand_status = badge
        state.hand_error = hand_error

    if fingers in WEB_ACTIONS and not phone_found:
        if fingers == 4:
            state.toggle_running()
        elif fingers == 2:
            state.adjust_minutes(5)
        elif fingers == 3:
            state.adjust_minutes(-5)
        elif fingers == 0:
            state.reset_timer()

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# App UI
# ---------------------------------------------------------------------------


if "focus_state" not in st.session_state:
    st.session_state.focus_state = FocusState()
if "last_spoken_id" not in st.session_state:
    st.session_state.last_spoken_id = 0
if "last_snapshot_hash" not in st.session_state:
    st.session_state.last_snapshot_hash = ""
if "last_snapshot_rgb" not in st.session_state:
    st.session_state.last_snapshot_rgb = None
if "extracted_pages" not in st.session_state:
    st.session_state.extracted_pages = []

state: FocusState = st.session_state.focus_state

# ---- Sidebar: Tutorials & Controls ----
with st.sidebar:
    st.title("📚 Study Buddy")
    st.caption("Simple, distraction-free focus app")

    st.subheader("Focus Settings")
    c1, c2 = st.columns(2)
    focus_min = c1.number_input("Focus (min)", min_value=1, max_value=120, value=25)
    break_min = c2.number_input("Break (min)", min_value=1, max_value=30, value=5)

    phone_guard = st.toggle("Phone Guard (YOLO)", value=True)
    gestures_on = st.toggle("Hand Gestures", value=True)
    voice_on = st.toggle("Voice Alerts (Browser)", value=True)
    phone_conf = st.slider("Phone sensitivity", min_value=0.25, max_value=0.75, value=0.45, step=0.05)
    state.configure(focus_min, break_min, phone_guard, gestures_on, voice_on, phone_conf)

    st.divider()
    st.subheader("Hand Gesture Guide")
    st.markdown(
        """
- **4 fingers (Open Palm)** → Play / Pause timer
- **2 fingers** → +5 min
- **3 fingers** → −5 min
- **0 fingers (Fist)** → Reset timer *(hold 0.8s)*

*Tip:* Raise your full hand upright in good lighting until **`AI ON | Hand: ...`** turns green at the top-left of the video. Turn **Phone Guard** off briefly if you want to test gestures alone.
"""
    )

    st.divider()
    st.subheader("How Phone Guard Works")
    st.markdown(
        """
- **Amber box:** 2.0s grace period to put the phone away
- **Strike:** −300 XP + voice alert in your browser
- **Every 3rd strike:** downloadable **WANTED** poster
- *Local desktop app (`studdybuddy.py`)* also controls YouTube/VLC directly.
"""
    )

# ---- Main Header & Tabs ----
st.header("Study Buddy — Live Focus Studio")
tab_focus, tab_notes = st.tabs(["🎥 Live Focus", "📝 Board Notes Extractor"])


@st.fragment(run_every=2.0)
def render_live_stats(stream_playing: bool = False) -> None:
    snap = state.snapshot()
    m1, m2, m3, m4 = st.columns(4)
    phase_tag = "Running" if snap["running"] else "Paused"
    m1.metric(f"{snap['phase']} ({phase_tag})", sb.fmt_mmss(snap["time_left"]))
    m2.metric("Focused", sb.fmt_mmss(snap["focused_sec"]))
    m3.metric("Focus XP", int(snap["xp"]))
    m4.metric("Phone Strikes", snap["strikes"])

    if snap["hand_error"]:
        st.error(f"Hand tracking error: {snap['hand_error']}")
    elif stream_playing and snap["frames_processed"] == 0:
        st.warning(
            "Camera is on, waiting for video frames to reach the AI server... "
            "If you don't see **`AI ON | Hand: ...`** on the video after a few seconds, "
            "your network may be blocking WebRTC — switch to **Snapshot Check (Fallback)**."
        )
    elif snap["alarm_active"]:
        st.error(snap["status_msg"])
    elif snap["phone_active"]:
        st.warning("Phone detected! Put it away within 2 seconds (gestures paused).")
    else:
        st.info(f"{snap['status_msg']}  •  {snap['hand_status']}")

    if voice_on and snap["speech_event_id"] > st.session_state.last_spoken_id:
        st.session_state.last_spoken_id = snap["speech_event_id"]
        browser_speak(snap["speech_text"])

    if snap["poster_bytes"]:
        with st.expander("🚨 Latest WANTED Poster (Every 3rd strike)", expanded=False):
            st.image(snap["poster_bytes"], width=360)
            st.download_button(
                "Download WANTED Poster",
                data=snap["poster_bytes"],
                file_name=f"wanted_study_buddy_{snap['strikes']}.png",
                mime="image/png",
                key=f"dl_poster_{snap['strikes']}",
            )


with tab_focus:
    b1, b2, b3, b4 = st.columns([1.2, 1, 1, 2.5])
    if b1.button("Start / Pause", type="primary", use_container_width=True):
        state.toggle_running()
    if b2.button("Reset", use_container_width=True):
        state.reset_timer()
    if b3.button("+5 min", use_container_width=True):
        state.adjust_minutes(5)

    mode_options = ["Live Stream (WebRTC)", "Snapshot Check (Fallback)"] if HAS_WEBRTC else ["Snapshot Check (Fallback)"]
    cam_mode = b4.radio("Camera mode", mode_options, horizontal=True, label_visibility="collapsed")

    is_playing = False
    if cam_mode == "Live Stream (WebRTC)" and HAS_WEBRTC:
        hand_path = get_hand_model_path()
        yolo_model = get_yolo_model()
        ctx = webrtc_streamer(
            key="study-buddy-webrtc",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIG,
            video_processor_factory=lambda: StudyBuddyProcessor(state, hand_path, yolo_model),
            media_stream_constraints={
                "video": {"width": {"ideal": WEB_W}, "height": {"ideal": WEB_H}, "frameRate": {"ideal": 15, "max": 20}},
                "audio": False,
            },
            video_receiver_size=1,
            async_processing=True,
        )
        is_playing = bool(ctx.state.playing)
        if not is_playing:
            st.caption(
                "Click **START** above and allow webcam access. "
                "Tip: cloud servers share CPU—toggle **Phone Guard** off if you only need gestures, "
                "or run `python studdybuddy.py` locally for zero-lag 30 FPS."
            )
    else:
        photo = st.camera_input("Take a quick check photo (detects phone & hand gesture)")
        if photo is not None:
            raw_bytes = photo.getvalue()
            img_hash = hashlib.md5(raw_bytes).hexdigest()
            if img_hash != st.session_state.last_snapshot_hash:
                st.session_state.last_snapshot_hash = img_hash
                st.session_state.last_snapshot_rgb = process_snapshot(
                    raw_bytes, state, get_hand_model_path(), get_yolo_model()
                )
        if st.session_state.last_snapshot_rgb is not None:
            st.image(st.session_state.last_snapshot_rgb, caption="Analyzed snapshot", use_container_width=True)

    render_live_stats(stream_playing=is_playing)

with tab_notes:
    st.subheader("Extract Clean Board / Slide Images from a Lecture Video")
    st.caption("Removes the moving teacher/presenter using a fast temporal median and skips unchanged slides.")

    uploaded = st.file_uploader("Upload a lecture video", type=["mp4", "mkv", "mov", "avi", "webm"])
    n1, n2, n3 = st.columns(3)
    every_sec = n1.number_input("Seconds per page", min_value=5, max_value=300, value=60)
    samples = n2.number_input("Samples per page", min_value=5, max_value=60, value=25)
    keep_dups = n3.checkbox("Keep unchanged slides", value=False)

    if uploaded is not None and st.button("Extract Clean Notes", type="primary"):
        with st.status("Processing lecture video...", expanded=True) as status:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                vid_path = td_path / uploaded.name
                vid_path.write_bytes(uploaded.getvalue())
                out_dir = td_path / "notes_out"
                try:
                    saved_paths = sb.notes(
                        vid_path,
                        every=int(every_sec),
                        samples=int(samples),
                        output_dir=out_dir,
                        keep_duplicates=keep_dups,
                    )
                    st.session_state.extracted_pages = [(p.name, p.read_bytes()) for p in saved_paths]
                    status.update(label=f"Done! Extracted {len(saved_paths)} clean page(s).", state="complete")
                except Exception as exc:
                    status.update(label=f"Failed: {exc}", state="error")

    pages = st.session_state.extracted_pages
    if pages:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, raw in pages:
                zf.writestr(name, raw)
        st.download_button(
            f"Download All {len(pages)} Page(s) as ZIP",
            data=zip_buf.getvalue(),
            file_name="study_buddy_notes.zip",
            mime="application/zip",
            type="primary",
        )
        cols = st.columns(2)
        for idx, (name, raw) in enumerate(pages):
            with cols[idx % 2]:
                st.image(raw, caption=name, use_container_width=True)
