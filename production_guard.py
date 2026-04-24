import cv2
from ultralytics import YOLO
import time
import requests
import threading
import os

# --- REAL PLANTATION CONFIGURATION ---
MODEL_PATH = "runs/detect/elephant_v2_small/weights/best.pt"
VIDEO_SOURCE = "Thermal red elephant.mp4"  # Change to 0 or RTSP link for CCTV
EVIDENCE_FOLDER = "alert_evidence"
CONFIDENCE = 0.4                  # Slightly lower to catch hiding elephants
ALERT_COOLDOWN = 10               # Wait 60s before sending another alert

# TELEGRAM SECRETS (INSERT YOURS HERE)
TELEGRAM_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
CHAT_ID = "YOUR_TELEGRAM_CHAT_ID"
# -------------------------------------

# Ensure folder exists
os.makedirs(EVIDENCE_FOLDER, exist_ok=True)

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_SOURCE)

last_alert_time = 0

def send_telegram_with_photo(image_path):
    """Uploads the photo to Telegram so you see what triggered the alarm"""
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        
        # Open the image file in binary mode
        with open(image_path, "rb") as photo_file:
            payload = {"chat_id": CHAT_ID, "caption": "🚨 DANGER: Elephant Detected! (See Evidence)"}
            files = {"photo": photo_file}
            
            # Send the request
            response = requests.post(url, data=payload, files=files)
            
        if response.status_code == 200:
            print(">>>  Photo Alert sent successfully!")
        else:
            print(f">>>  Failed to send photo: {response.text}")
            
    except Exception as e:
        print(f"Error sending Telegram: {e}")

print(" Plantation Guard System Active...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # 1. Detection
    results = model(frame, conf=CONFIDENCE, verbose=False)
    elephant_detected = False
    
    # We want to send the image WITH the red box so you see what AI saw
    annotated_frame = frame.copy() 

    for r in results:
        annotated_frame = r.plot() # Draw boxes
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                elephant_detected = True

    # 2. Alert Logic
    if elephant_detected:
        current_time = time.time()
        
        if current_time - last_alert_time > ALERT_COOLDOWN:
            print(" Elephant Detected! Preparing Alert...")
            
            # A. Save the Evidence Image (With Boxes)
            timestamp = int(current_time)
            filename = f"{EVIDENCE_FOLDER}/alert_{timestamp}.jpg"
            cv2.imwrite(filename, annotated_frame)
            
            # B. Send to Telegram (Background Thread)
            # We use a thread so the video doesn't freeze while uploading
            threading.Thread(target=send_telegram_with_photo, args=(filename,)).start()
            
            last_alert_time = current_time

    # 3. Display (Optional for Headless/Server mode)
    cv2.imshow("Plantation Security Feed", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()