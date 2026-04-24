from ultralytics import YOLO
import cv2

# 1. Load your new "A+" Brain
# (Make sure this path matches where your best.pt actually is)
model = YOLO("runs/detect/elephant_v2_small/weights/best.pt")

# 2. Open the video file
# Replace 'thermal_test.mp4' with your actual video filename
video_path = "Day elephat NatGeo.mp4" 
cap = cv2.VideoCapture(video_path)

# 3. Loop through the video
while cap.isOpened():
    success, frame = cap.read()
    
    if success:
        # Run the detection on this frame
        results = model(frame, conf=0.5) # Confidence 0.5 (50% sure)

        # Draw the boxes on the frame
        annotated_frame = results[0].plot()

        # Show the video on your screen
        cv2.imshow("Elephant Detection System - Prototype v1", annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Loop the video automatically when it ends
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

cap.release()
cv2.destroyAllWindows()