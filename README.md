# 🕺 Human Pose Estimation Web App

A Streamlit web application that uses **OpenCV** with a frozen TensorFlow **OpenPose-style model** to detect body keypoints and draw a skeleton on photos and videos.

---

## 🚀 Features
- 🖼️ **Image mode:** upload a photo or use a demo image.
- 📷 **Webcam mode:** take a snapshot and analyse it.
- 📚 **Batch mode:** process several images and download them as a ZIP.
- 🎬 **Video mode:** get an annotated WebM video (without audio).
- 🏋️ **Rep counter:** squats and bicep curls, with an angle chart.
- 📐 **Joint angles:** elbows, shoulders, hips and knees.
- 💾 **Export:** PNG, CSV and JSON.
- ⚙️ Adjustable confidence, model input size, colour, line thickness, joint size and skeleton-only view.

---

## ▶️ Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run estimation_app.py
```

Command line:

```bash
python pose_estimation.py run.jpg -o result.png
```

Tests:

```bash
python -m unittest -v
```

---

## ⚠️ Limitations
- Detects **one person** only. Photos with several people give mixed results.
- Joints can be missed or misplaced, especially when hidden.
- Angles are 2D, so film from the side for exercises.
- The rep counter is a simple estimate, not a coaching or medical tool.

---

## 🛠️ Tech Stack
Python 3, OpenCV 4 (`cv2.dnn`), NumPy, pandas, Pillow, Streamlit.
