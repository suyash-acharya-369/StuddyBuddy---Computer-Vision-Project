# Study Buddy — Computer Vision Project

A lightweight focus app for students that combines a webcam hand-gesture remote, a background phone-distraction guard, a Pomodoro timer, and a clean lecture-board notes extractor.

Available in **two modes**:
1. **Web App (`streamlit_app.py`)** — access from any browser via a live URL (Streamlit Community Cloud).
2. **Desktop App (`studdybuddy.py`)** — ultra-fast local OpenCV window with real OS-level YouTube/VLC key controls (`Space`, `Left`, `Right`).

---

## Deploy Live URL (Streamlit Community Cloud — Free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → select this repo (`suyash-acharya-369/SuddyBuddy---Computer-Vision-Project`), branch `main`, main file **`streamlit_app.py`**.
3. Click **Deploy** — you'll get a live `https://*.streamlit.app` URL in ~2 minutes!

`hand_landmarker.task` and `yolo11n.pt` download automatically on first run. `packages.txt` and `requirements.txt` are already configured for Streamlit Cloud.

---

## Run Locally

### Option 1: Streamlit Web App
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Option 2: Desktop OpenCV App (controls YouTube/VLC directly)
```bash
pip install -r requirements.txt pyautogui pyttsx3
python studdybuddy.py
```
*(Linux only: `sudo apt install espeak-ng` for spoken desktop alerts.)*

Extract clean board notes from the CLI:
```bash
python studdybuddy.py notes lecture.mp4 --every 60 --samples 25 --output notes_out
```

---

## Hand Gestures

| Gesture | Desktop App (`studdybuddy.py`) | Web App (`streamlit_app.py`) |
|---------|-------------------------------|------------------------------|
| **4 fingers (Open Palm)** | Play / Pause video (`Space`) | Play / Pause Focus Timer |
| **2 fingers** | Forward (`Right Arrow`) | +5 min Focus |
| **3 fingers** | Back (`Left Arrow`) | −5 min Focus |
| **0 fingers (Fist)** | Start / Pause Focus Timer | Reset Focus Timer |

*(Browsers do not allow websites to send OS keystrokes to other tabs, so the web app controls the built-in Focus Timer instead.)*

## Desktop Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `S` | Start / Pause Pomodoro timer |
| `R` | Reset timer to Focus |
| `P` | Pause / Resume Phone Guard |
| `M` | Mute / Unmute voice alerts |
| `Q` / `Esc` | Quit |
