import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tkinter as tk
from tkinter import filedialog
import cv2
from ultralytics import YOLO
from twilio.rest import Client

# Twilio credentials
TWILIO_ACCOUNT_SID = 'ACb8c9b54e1fd1f65c4ca8a7c5633c5a9e'
TWILIO_AUTH_TOKEN = '7d46779ac910cf5f33e2bbf7d011aa3b'
TWILIO_PHONE_NUMBER = '+15045886013'
PERSONAL_PHONE_NUMBER = '+919385789540'

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

def send_alert():
    try:
        message = twilio_client.messages.create(
            body="🚨 Accident detected on road! Please take immediate action.",
            from_=TWILIO_PHONE_NUMBER,
            to=PERSONAL_PHONE_NUMBER
        )
        print(f"✅ Alert sent successfully! SID: {message.sid}")
    except Exception as e:
        print(f"[ERROR] Failed to send alert: {e}")

# Load model
model = YOLO('best.pt')
class_names = model.names
print("✅ Loaded model with classes:", class_names)

# Detect accidents in frame
def detect_accident(frame):
    results = model.predict(source=frame, imgsz=640, conf=0.25, verbose=False)

    detected = False
    annotated_frame = frame.copy()

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = class_names[cls_id]

            # Check if this class is accident-like (case insensitive)
            if "accident" in label.lower() and conf > 0.3:
                detected = True

            # Draw all bounding boxes for debugging
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = (0, 0, 255) if "accident" in label.lower() else (0, 255, 0)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    return detected, annotated_frame

def main():
    alert_sent = False

    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="Select a video file",
        filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
    )
    if not video_path:
        print("No file selected. Exiting.")
        return

    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        accident_detected, annotated = detect_accident(frame)

        if accident_detected and not alert_sent:
            print("🚨 Accident detected! Sending alert...")
            send_alert()
            alert_sent = True

        label = "ACCIDENT DETECTED!" if accident_detected else "Normal"
        color = (0, 0, 255) if accident_detected else (0, 255, 0)
        cv2.putText(annotated, label, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)

        cv2.imshow('Accident Detection', annotated)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
