# 🔍 YOLOv8 Detection Streamlit App

This is a Streamlit-based web application for performing real-time **YOLOv8 inference** on **images**, **videos**, and **webcam input** using multiple model types:

- 🧍 Pose Detection  
- 📦 Object Detection  
- 🏷️ Classification  
- 🖌️ Segmentation  

Built using the [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) framework.

---

## 🚀 Features

- ✅ Supports Image, Video, and Webcam inputs
- 🔄 Live webcam inference with OpenCV integration
- 📁 Upload and process your own image/video files
- 📦 Download processed videos with detections drawn
- 🔧 Modular model support (easily swap YOLO versions or tasks)

---

## 🛠️ Requirements

Make sure to install the following packages:

```bash
pip install streamlit opencv-python pillow numpy ultralytics
