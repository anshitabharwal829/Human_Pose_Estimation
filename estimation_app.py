# -----------------------------
# 📦 Libraries Import
# -----------------------------
import streamlit as st           # Web app banane ke liye
from PIL import Image            # Image read/convert karne ke liye
import numpy as np               # Arrays handle karne ke liye
import cv2                       # Computer Vision (OpenCV)
import io                        # Download ke liye in-memory stream

# -----------------------------
# 🖼️ Demo Images (Options)
# -----------------------------
DEMO_IMAGES = {
    "Standing Person": "stand.jpg",
    "Group of People": "group.jpg",
    "Yoga Pose": "yoga.jpg"
}

# Body Parts mapping (OpenPose model ke hisaab se index)
BODY_PARTS = {
    "Nose": 0, "Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4,
    "LShoulder": 5, "LElbow": 6, "LWrist": 7, "RHip": 8, "RKnee": 9,
    "RAnkle": 10, "LHip": 11, "LKnee": 12, "LAnkle": 13, "REye": 14,
    "LEye": 15, "REar": 16, "LEar": 17, "Background": 18
}

# Do body parts ko connect karne ke liye pose pairs (skeleton lines)
POSE_PAIRS = [
    ["Neck", "RShoulder"], ["Neck", "LShoulder"], ["RShoulder", "RElbow"],
    ["RElbow", "RWrist"], ["LShoulder", "LElbow"], ["LElbow", "LWrist"],
    ["Neck", "RHip"], ["RHip", "RKnee"], ["RKnee", "RAnkle"],
    ["Neck", "LHip"], ["LHip", "LKnee"], ["LKnee", "LAnkle"],
    ["Neck", "Nose"], ["Nose", "REye"], ["REye", "REar"],
    ["Nose", "LEye"], ["LEye", "LEar"]
]

# Model ko fixed input size chahiye hota hai
inWidth, inHeight = 368, 368

# -----------------------------
# 🤖 Model Load (cached)
# -----------------------------
@st.cache_resource
def load_model():
    # Pre-trained OpenPose graph load karte hain
    return cv2.dnn.readNetFromTensorflow("graph_opt.pb")

net = load_model()

# -----------------------------
# 🧍 Pose Detector Function
# -----------------------------
@st.cache_data
def pose_detector(frame: np.ndarray, threshold: float,
                  line_color: tuple, line_thickness: int,
                  point_radius: int) -> np.ndarray:
    """
    Human pose detect karke skeleton draw karta hai.
    """

    frameWidth, frameHeight = frame.shape[1], frame.shape[0]

    # Image ko blob (NN input format) me convert karo
    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (inWidth, inHeight),
        (127.5, 127.5, 127.5),
        swapRB=True, crop=False
    )

    # Model ko input do aur forward pass run karo
    net.setInput(blob)
    out = net.forward()
    out = out[:, :19, :, :]   # Sirf 19 body parts ka heatmap

    points = []
    for i in range(len(BODY_PARTS)):
        heatMap = out[0, i, :, :]               # Har joint ka heatmap
        _, conf, _, point = cv2.minMaxLoc(heatMap)

        # Original image size me scale karo
        x = int(frameWidth * point[0] / out.shape[3])
        y = int(frameHeight * point[1] / out.shape[2])

        points.append((x, y) if conf > threshold else None)

    # Skeleton draw karna
    for pair in POSE_PAIRS:
        partFrom, partTo = pair
        idFrom, idTo = BODY_PARTS[partFrom], BODY_PARTS[partTo]

        if points[idFrom] and points[idTo]:
            cv2.line(frame, points[idFrom], points[idTo],
                     line_color, line_thickness)        # Skeleton line
            cv2.circle(frame, points[idFrom], point_radius,
                       (0, 0, 255), -1)                  # Joints red circle
            cv2.circle(frame, points[idTo], point_radius,
                       (0, 0, 255), -1)

    return frame

# -----------------------------
# 🎨 Streamlit UI
# -----------------------------
st.title("🕺 Human Pose Estimation App")
st.write("Upload your image or select a demo image to detect human poses.")

# Sidebar controls
st.sidebar.header("⚙️ Settings")

# Threshold confidence
threshold = st.sidebar.slider("Detection Confidence (%)", 10, 100, 20, step=5) / 100.0

# Skeleton customization
line_thickness = st.sidebar.slider("Line Thickness", 1, 10, 3)
point_radius = st.sidebar.slider("Joint Point Size", 2, 15, 5)

# Color picker (Streamlit returns hex, convert to BGR tuple)
hex_color = st.sidebar.color_picker("Skeleton Line Color", "#00FF00")
line_color = tuple(int(hex_color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))[::-1]

# Image upload or demo selection
img_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])
if img_file is not None:
    image = np.array(Image.open(img_file))
else:
    demo_choice = st.selectbox("Or select a demo image:", list(DEMO_IMAGES.keys()))
    try:
        image = np.array(Image.open(DEMO_IMAGES[demo_choice]))
    except FileNotFoundError:
        st.error("Demo image missing! Please upload manually.")
        st.stop()

# Show original image
st.subheader("📸 Original Image")
st.image(image, caption="Original Image", use_column_width=True)

# Processing with spinner
with st.spinner("Detecting poses..."):
    output = pose_detector(image.copy(), threshold, line_color, line_thickness, point_radius)

# Show output
st.subheader("✅ Pose Estimated")
st.image(output, caption="Detected Skeleton", use_column_width=True)



# Download button
buf = io.BytesIO()
result_img = Image.fromarray(output)
result_img.save(buf, format="PNG")
byte_im = buf.getvalue()
st.download_button("📥 Download Result", data=byte_im, file_name="pose_estimation.png", mime="image/png")
