# Jumbo Informer — AI Elephant Detection System

Real-time elephant detection system built for oil palm plantation surveillance. Uses YOLOv8 on live 4G CCTV RTSP streams and sends instant Telegram alerts with photo evidence when elephants are detected near protected areas.

## Features

- **Real-time elephant detection** via YOLOv8 (custom-trained model)
- **Motion-gated inference** — skips YOLO when no motion detected (80–90% GPU power savings during idle periods)
- **24/7 surveillance pipeline** with auto-reconnect (exponential backoff, 3s → 30s cap) for unreliable 4G networks
- **Low-latency RTSP** via FFMPEG `nobuffer | low_delay` flags for 4G lag reduction
- **Telegram alerts** with annotated photo evidence and cooldown to prevent spam
- **Disk space monitoring** — auto-cleanup of old evidence when disk is low
- **Detection history** with SQLite database and searchable UI
- **Login system** with hashed password storage
- **Packaged as Windows .exe** via PyInstaller for non-technical field deployment

## Tech Stack

- **ML:** YOLOv8 (Ultralytics), PyTorch, OpenCV
- **GUI:** CustomTkinter (Tkinter wrapper with modern dark theme)
- **Storage:** SQLite
- **Alerts:** Telegram Bot API
- **Packaging:** PyInstaller

## Screenshots

*(Add screenshots of login screen, main dashboard, and detection history here)*

## Installation

### Prerequisites
- Python 3.10+
- NVIDIA GPU (recommended for real-time inference) — CPU works but slower
- Webcam or RTSP-enabled IP camera

### Setup

```bash
# Clone repo
git clone https://github.com/Shafwan1902/Final_Elephant_Dataset.git
cd Final_Elephant_Dataset

# Install dependencies
pip install ultralytics opencv-python customtkinter pillow requests

# Copy example config
cp config.example.json config.json

# Place your trained model at:
# runs/detect/elephant_v2_small/weights/best.pt
# (or train your own — see Training section)
```

### Configure Telegram alerts
Edit `elephant_guard_app.py`:
```python
TELEGRAM_TOKEN = "your_bot_token_from_botfather"
CHAT_ID = "your_chat_id"
```

## Usage

### Run the desktop app
```bash
python elephant_guard_app.py
```

On first run, create an account (username + password). Then enter your camera source:
- Webcam: `0`
- Video file: `path/to/video.mp4`
- IP Camera: `rtsp://admin:password@192.168.1.100:554/Streaming/Channels/102`

### Camera RTSP format (Hikvision)
- **Main Stream (1080p):** `rtsp://user:pass@IP:554/Streaming/Channels/101`
- **Sub Stream (720p, 4G-friendly):** `rtsp://user:pass@IP:554/Streaming/Channels/102`

## Training a Custom Model

```bash
# Place images + labels in train/, valid/, test/ folders
# Update data.yaml with your class names
python train.py
```

Training uses YOLOv8s with augmentation tuned for plantation/thermal imagery. See [train.py](train.py) for hyperparameters.

## Project Structure

```
.
├── elephant_guard_app.py       # Main application (GUI + detection pipeline)
├── train.py                    # YOLOv8 training script
├── evaluate_model.py           # Model evaluation
├── production_guard.py         # Headless production script
├── real_plantation_system.py   # Alternative simple detection script
├── cctv_frame_capture.py       # Utility: capture frames from RTSP
├── run_video.py                # Utility: test model on video file
├── data.yaml                   # YOLO dataset config
├── config.example.json         # Example app config
└── general/                    # UI assets (icons, logos)
```

## Motion-Gated Inference

To reduce GPU power consumption during 24/7 operation, YOLO only runs when motion is detected. Motion detection uses cheap frame-diff (CPU only, ~1ms per frame):

```python
diff = cv2.absdiff(prev_gray, gray)
_, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
if cv2.countNonZero(thresh) > MOTION_THRESHOLD:
    # Only then run YOLO inference
    results = model(frame, conf=confidence)
```

Result: GPU load near-zero during idle periods, full inference only when something moves.

## Deployment Notes

Designed for 24/7 operation on field laptops with unreliable 4G CCTV connections:
- Auto-reconnect on network drop (tested with multi-hour outages)
- Sleep-prevention (keeps laptop awake even when lid closed)
- Low-bandwidth codec handling (H.264 sub-stream recommended over 4G)
- Detection history survives crashes (SQLite with WAL mode)

## License

Developed for FPMSB Bukit Kuantan plantation. Released for educational/research use.

## Author

**Muhammad Shafwan bin Anis** — [github.com/Shafwan1902](https://github.com/Shafwan1902)
