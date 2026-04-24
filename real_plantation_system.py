import cv2
from ultralytics import YOLO
import time
import requests
import threading
import os

# --- REAL PLANTATION CONFIGURATION ---
MODEL_PATH = "runs/detect/elephant_v2_small/weights/best.pt"

# REPLACE THIS WITH YOUR REAL CAMERA RTSP LINK
# Example format: "rtsp://username:password@IP_ADDRESS:PORT/Streaming/channels/102"
# "102" usually means Channel 1, Sub-stream (Low Data Mode)
VIDEO_SOURCE = "rtsp://admin:12345@203.111.22.33:554/cam/realmonitor?channel=1&subtype=1" 

EVIDENCE_FOLDER = "alert_evidence"
CONFIDENCE = 0.5                  
ALERT_COOLDOWN = 60               

# TELEGRAM SECRETS
TELEGRAM_TOKEN = "YOUR_TOKEN" 
CHAT_ID = "YOUR_CHAT_ID" 
# -------------------------------------

os.makedirs(EVIDENCE_FOLDER, exist_ok=True)
model = YOLO(MODEL_PATH)

# Reconnecting Logic (Crucial for Wireless CCTV)
# If internet drops, this loop forces it to try again
while True:
    try:
        print(f" Connecting to CCTV: {VIDEO_SOURCE} ...")
        cap = cv2.VideoCapture(VIDEO_SOURCE)
        
        if not cap.isOpened():
            print(" Connection failed. Retrying in 5 seconds...")
            time.sleep(5)
            continue

        print(" CCTV Connected! Monitoring Started.")
        
        last_alert_time = 0
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print(" Signal lost! Attempting reconnect...")
                break # Break inner loop to trigger outer loop (Reconnect)

            # 1. Detection
            results = model(frame, conf=CONFIDENCE, verbose=False)
            elephant_detected = False
            annotated_frame = frame.copy() 

            for r in results:
                annotated_frame = r.plot()
                for box in r.boxes:
                    if int(box.cls[0]) == 0:
                        elephant_detected = True

            # 2. Alert Logic
            if elephant_detected:
                current_time = time.time()
                if current_time - last_alert_time > ALERT_COOLDOWN:
                    print(" DANGER: Elephant Detected!")
                    timestamp = int(current_time)
                    filename = f"{EVIDENCE_FOLDER}/alert_{timestamp}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    
                    # Send Telegram in background
                    def send_tg():
                        try:
                            url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
                            with open(filename, "rb") as f:
                                payload = {"chat_id": CHAT_ID, "caption": "🚨 Elephant Detected @ Main Gate!"}
                                requests.post(url, data=payload, files={"photo": f})
                        except: pass
                    
                    threading.Thread(target=send_tg).start()
                    last_alert_time = current_time

            # Optional: Show video on Laptop Screen
            cv2.imshow("HQ Control Room", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                exit() # Full stop

        cap.release()
        
    except Exception as e:
        print(f" Error: {e}")
        time.sleep(5)