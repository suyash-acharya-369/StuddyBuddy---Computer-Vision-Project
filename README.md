# Study Buddy — Computer Vision Project

A lightweight, fast Python focus app for students that combines a webcam hand-gesture video remote, a background phone-distraction guard, a built-in Pomodoro timer, and a clean lecture-board notes extractor—all inside a single OpenCV window.

## Features

- **Focus & Guide Side Panel**: Live `640×480` webcam feed next to a cached `320×480` panel showing your Pomodoro timer, focused time, XP, strikes, phone guard status, keyboard shortcuts, and live-highlighted gesture guide.
- **Hand-Gesture Video Remote** *(MediaPipe Hand Landmarker)*: Hold a gesture briefly (with a progress bar and majority-vote smoothing) to control YouTube/VLC hands-free.
  - **4 fingers (Open Palm)** → Play / Pause (`Space`)
  - **2 fingers** → Forward (`Right Arrow`)
  - **3 fingers** → Back (`Left Arrow`)
  - **0 fingers (Closed Fist)** → Start / Pause Focus Timer
- **Phone Guard** *(YOLOv11n, background thread)*: Runs asynchronously on CPU so the webcam stays smooth. Shows a `2.0s` amber warning countdown before issuing a strike (`-300 XP`, voice alert via background `pyttsx3` thread). Every 3rd strike saves a `wanted_<timestamp>.png` poster.
- **Pomodoro Timer**: `25 min` focus / `5 min` break cycle with auto-switch, voice cue, and `+250 XP` bonus per completed round.
- **Clean Board Notes Extractor**: Samples lecture videos sequentially (`grab()` / `retrieve()`), computes a strip-based temporal median to erase the moving teacher, and skips unchanged consecutive slides.

## Setup

Python **3.9–3.12** recommended.

```bash
pip install -r requirements.txt
```

*(Linux only: `sudo apt install espeak-ng` for spoken alerts.)*

`hand_landmarker.task` and `yolo11n.pt` are downloaded automatically on first run.

## Usage

```bash
# Start the webcam focus app
python studdybuddy.py

# Optional flags
python studdybuddy.py watch --camera 0 --focus 30 --break-min 5 --no-voice --output outputs

# Extract clean board/slide images from a lecture video
python studdybuddy.py notes lecture.mp4 --every 60 --samples 25 --output notes_out
```

*Tip:* Click your video player (YouTube / VLC) once after launching so `Space` / arrow gestures control playback.

## Keyboard Controls *(while Study Buddy window is focused)*

| Key | Action |
|-----|--------|
| `S` | Start / Pause Pomodoro timer |
| `R` | Reset timer to Focus |
| `P` | Pause / Resume Phone Guard |
| `M` | Mute / Unmute voice alerts |
| `Q` / `Esc` | Quit |
