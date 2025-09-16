# 🚨 Accident Detection System

This project implements a deep learning-based **Accident Detection System** that processes video files to detect road accidents in real time. Upon detecting an accident, the system displays the detection status on the video and automatically sends an SMS alert via **Twilio**.

---

## ✅ Features
- Real-time accident detection in video files using a trained TensorFlow model.
- Visual feedback with clear labels: "Normal" or "ACCIDENT DETECTED!".
- Automated SMS alert system using Twilio to notify predefined contacts.
- Simple file picker interface to select any video file (`.mp4`, `.avi`, `.mov`, `.mkv`).
- Configurable thresholds for prediction accuracy and motion sensitivity.

---

## 🚀 How to Run

### 1️⃣ Prerequisites
- Python 3.x
- Install required dependencies:
  ```bash
  pip install opencv-python tensorflow twilio
