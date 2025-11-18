import streamlit as st
from ultralytics import YOLO
import cv2
import time
from reportlab.pdfgen import canvas

# Load YOLOv8 model
model = YOLO("best.pt")

st.title("📦 Cargo-Vision: AI Damage Detection System")

camera = cv2.VideoCapture(0)

start_demo = st.button("Start Camera")

status_placeholder = st.empty()
frame_placeholder = st.empty()

if start_demo:
    while True:
        ret, frame = camera.read()
        if not ret:
            st.write("Camera Error!")
            break

        # Run model prediction
        results = model(frame, conf=0.5)[0]

        damaged = False

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls == 0:   # 0 = damage
                damaged = True

        # Display frame
        frame_placeholder.image(frame, channels="BGR")

        # Decision
        if damaged:
            status_placeholder.error("❌ REJECTED — Damage Detected")
        else:
            status_placeholder.success("✅ APPROVED — No Damage")

        time.sleep(0.1)
