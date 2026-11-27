# -----------------------------
# 📦 Libraries Import
# -----------------------------
import io
import json
import os
import tempfile
import zipfile

import pandas as pd
import streamlit as st
from PIL import Image

import pose_core as core

HERE = os.path.dirname(os.path.abspath(__file__))

# Demo images: jo file project me maujood hogi wahi dikhegi
DEMO_IMAGES = {
    "Running Person": "run.jpg",
    "Standing Person": "stand.jpg",
    "Yoga Pose": "yoga.jpg",
}

IMAGE_TYPES = ["jpg", "jpeg", "png"]


# -----------------------------
# 🤖 Model Load aur detection (cached)
# -----------------------------
@st.cache_resource
def load_model():
    return core.load_net()


@st.cache_data(max_entries=50, show_spinner="Detecting pose...")
def detect_cached(image, input_size):
    return core.detect(load_model(), image, input_size)


def to_png(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def keypoint_table(keypoints, threshold):
    return pd.DataFrame([
        {"joint": n, "x": x, "y": y, "confidence": round(c, 3),
         "detected": c > threshold}
        for n, (x, y, c) in keypoints.items()
    ])


# -----------------------------
# 🖼️ Single image result
# -----------------------------
def show_result(image):
    keypoints = detect_cached(image, input_size)
    output = core.draw_skeleton(image, keypoints, threshold, **draw_options)
    detected = core.visible_points(keypoints, threshold)

    left, right = st.columns(2)
    left.image(image, caption="Original Image", width="stretch")
    right.image(output, caption="Detected Skeleton", width="stretch")
    st.metric("Joints detected", f"{len(detected)} / {len(core.JOINT_NAMES)}")
    if not detected:
        st.warning("No joints found. Try lowering the confidence or using a clearer photo.")

    table = keypoint_table(keypoints, threshold)
    angles = pd.DataFrame(
        [{"angle": n, "degrees": round(v, 1)}
         for n, v in core.joint_angles(keypoints, threshold).items()])

    joints_tab, angles_tab = st.tabs(["📍 Joints", "📐 Angles"])
    joints_tab.dataframe(table, hide_index=True, width="stretch")
    if angles.empty:
        angles_tab.info("Not enough joints detected to measure any angle.")
    else:
        angles_tab.caption("Angles are measured in the 2D picture, so camera view affects them.")
        angles_tab.dataframe(angles, hide_index=True, width="stretch")

    report = {
        "threshold": threshold,
        "joints": table.to_dict(orient="records"),
        "angles": angles.to_dict(orient="records"),
    }
    c1, c2, c3 = st.columns(3)
    c1.download_button("📥 Image (PNG)", to_png(output), "pose_estimation.png", "image/png")
    c2.download_button("📄 Joints (CSV)", table.to_csv(index=False), "joints.csv", "text/csv")
    c3.download_button("🧾 Report (JSON)", json.dumps(report, indent=2), "pose.json",
                       "application/json")


# -----------------------------
# 📚 Batch mode
# -----------------------------
def show_batch(files):
    archive = io.BytesIO()
    tables, failed = [], []
    progress = st.progress(0.0)
    with zipfile.ZipFile(archive, "w") as zf:
        for i, file in enumerate(files, start=1):
            try:
                image = core.load_image(file)
                keypoints = core.detect(load_model(), image, input_size)
                output = core.draw_skeleton(image, keypoints, threshold, **draw_options)
            except Exception as error:  # ek kharab file se poora batch na ruke
                failed.append(f"{file.name}: {error}")
            else:
                stem = os.path.splitext(file.name)[0]
                zf.writestr(f"{i:02d}_{stem}_pose.png", to_png(output))
                table = keypoint_table(keypoints, threshold)
                table.insert(0, "image", file.name)
                tables.append(table)
                st.image(output, caption=file.name, width="stretch")
            progress.progress(i / len(files))
        if tables:
            combined = pd.concat(tables, ignore_index=True)
            zf.writestr("joints.csv", combined.to_csv(index=False))

    for message in failed:
        st.error(message)
    if tables:
        st.download_button("📦 Download all (ZIP)", archive.getvalue(),
                           "pose_results.zip", "application/zip")


# -----------------------------
# 🎬 Video mode
# -----------------------------
def video_mode():
    file = st.file_uploader("📤 Upload a Video", type=["mp4", "mov", "avi", "webm", "mkv"])
    exercise = st.selectbox("Count repetitions", ["None", *core.EXERCISES])
    max_seconds = st.slider("Process up to (seconds)", 5, 120, 30, step=5)
    frame_step = st.slider("Process every Nth frame (higher is faster)", 1, 5, 1)
    if exercise != "None":
        st.caption("Film from the side with the whole body (squat) or arm (curl) visible.")
    if file is None:
        return

    # Settings badalne par purana result na dikhe
    key = (file.file_id, exercise, max_seconds, frame_step, threshold, input_size,
           tuple(sorted(draw_options.items())))

    if st.button("▶️ Process video", type="primary"):
        progress = st.progress(0.0, text="Processing video...")
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "input" + os.path.splitext(file.name)[1])
            target = os.path.join(folder, "output.webm")
            with open(source, "wb") as handle:
                handle.write(file.getvalue())
            try:
                summary, rows = core.process_video(
                    load_model(), source, target, threshold, input_size,
                    exercise=None if exercise == "None" else exercise,
                    max_seconds=max_seconds, frame_step=frame_step,
                    progress=lambda v: progress.progress(v, text="Processing video..."),
                    **draw_options)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
                return
            with open(target, "rb") as handle:
                st.session_state["video"] = (key, handle.read(), summary, rows)
        progress.empty()

    stored = st.session_state.get("video")
    if not stored or stored[0] != key:
        return
    _, data, summary, rows = stored
    st.video(data, format="video/webm")
    if summary["truncated"]:
        st.info("Only the first part of the video was processed.")
    frame_data = pd.DataFrame(rows)
    if summary["reps"] is not None:
        a, b = st.columns(2)
        a.metric("Repetitions", summary["reps"])
        b.metric("Frames with a measurable angle",
                 f"{summary['frames_with_angle']} / {summary['frames_processed']}")
        if summary["frames_with_angle"]:
            st.line_chart(frame_data, x="time_s", y="angle")
        else:
            st.warning("The needed joints were never detected, so no reps could be counted.")
    st.download_button("📥 Download video", data, "pose_video.webm", "video/webm")
    st.download_button("📄 Frame data (CSV)", frame_data.to_csv(index=False),
                       "frames.csv", "text/csv")


# -----------------------------
# 🎨 Streamlit UI
# -----------------------------
st.set_page_config(page_title="Human Pose Estimation", page_icon="🕺", layout="wide")
st.title("🕺 Human Pose Estimation App")
st.write("Detect the pose of **one person** in a photo, webcam snapshot or video.")

st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio("Mode", ["Image", "Webcam", "Batch", "Video"])
threshold = st.sidebar.slider("Detection Confidence (%)", 5, 95, 20, step=5) / 100.0
input_size = st.sidebar.select_slider(
    "Model input size", options=[256, 368, 432, 496], value=368,
    help="Larger is slower. It can change which joints are found, so try a few.")
line_thickness = st.sidebar.slider("Line Thickness", 1, 10, 3)
point_radius = st.sidebar.slider("Joint Point Size", 2, 15, 5)
hex_color = st.sidebar.color_picker("Skeleton Line Color", "#00FF00")
skeleton_only = st.sidebar.checkbox("Skeleton only (black background)")

draw_options = {
    "line_color": tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5)),
    "line_thickness": line_thickness,
    "point_radius": point_radius,
    "skeleton_only": skeleton_only,
}

if mode == "Image":
    img_file = st.file_uploader("📤 Upload an Image", type=IMAGE_TYPES)
    if img_file is None:
        demos = {k: os.path.join(HERE, v) for k, v in DEMO_IMAGES.items()
                 if os.path.exists(os.path.join(HERE, v))}
        if not demos:
            st.info("Upload an image to begin.")
            st.stop()
        img_file = demos[st.selectbox("Or select a demo image:", list(demos))]
    try:
        image = core.load_image(img_file)
    except OSError:
        st.error("This file could not be read as an image.")
        st.stop()
    show_result(image)
elif mode == "Webcam":
    snapshot = st.camera_input("📷 Take a picture")
    if snapshot is not None:
        show_result(core.load_image(snapshot))
elif mode == "Batch":
    files = st.file_uploader("📤 Upload Images", type=IMAGE_TYPES, accept_multiple_files=True)
    if files:
        show_batch(files)
else:
    video_mode()
