import cv2
import time
import os

# --- CONFIGURATION ---
# Change this to your RTSP camera URL
RTSP_URL = "rtsp://admin:password@192.168.1.100:554/stream2"
SAVE_FOLDER = "collected_data"
CAPTURE_INTERVAL = 5  # Save 1 frame every N seconds
# ---------------------

# Ensure folder exists
os.makedirs(SAVE_FOLDER, exist_ok=True)

print("=" * 50)
print("  CCTV Frame Capture Tool")
print("=" * 50)
print(f"  Source:   {RTSP_URL}")
print(f"  Save to:  {SAVE_FOLDER}/")
print(f"  Interval: 1 frame every {CAPTURE_INTERVAL} seconds")
print(f"  Press 'Q' to stop")
print("=" * 50)

cap = cv2.VideoCapture(RTSP_URL)

if not cap.isOpened():
    print(f"\nERROR: Cannot connect to {RTSP_URL}")
    print("Check the RTSP URL, username, password, and camera IP.")
    exit(1)

print("\nConnected! Capturing frames...\n")

last_save_time = 0
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Lost connection. Reconnecting in 3 seconds...")
        cap.release()
        time.sleep(3)
        cap = cv2.VideoCapture(RTSP_URL)
        continue

    current_time = time.time()

    # Save frame at interval
    if current_time - last_save_time >= CAPTURE_INTERVAL:
        timestamp = int(current_time)
        filename = f"{SAVE_FOLDER}/frame_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        frame_count += 1
        print(f"  [{frame_count}] Saved: {filename}")
        last_save_time = current_time

    # Show preview with frame count overlay
    display = frame.copy()
    cv2.putText(display, f"Captured: {frame_count} frames", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display, f"Next save in: {max(0, int(CAPTURE_INTERVAL - (current_time - last_save_time)))}s",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(display, "Press Q to stop", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    cv2.imshow("CCTV Frame Capture", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nDone! Captured {frame_count} frames to {SAVE_FOLDER}/")
print(f"Next step: Run 'python stage_negatives.py' to prepare them for training.")
