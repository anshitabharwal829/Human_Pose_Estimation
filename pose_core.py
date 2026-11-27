"""
Pose estimation ka shared logic (web app aur command line dono use karte hain).
Saari images yahan RGB format me expect hoti hain.
"""
import math
import os
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_opt.pb")

# Model ke output heatmaps ka order (19th channel background hai, use nahi hota)
JOINT_NAMES = [
    "Nose", "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder", "LElbow",
    "LWrist", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle", "REye",
    "LEye", "REar", "LEar",
]

POSE_PAIRS = [
    ("Neck", "RShoulder"), ("Neck", "LShoulder"), ("RShoulder", "RElbow"),
    ("RElbow", "RWrist"), ("LShoulder", "LElbow"), ("LElbow", "LWrist"),
    ("Neck", "RHip"), ("RHip", "RKnee"), ("RKnee", "RAnkle"),
    ("Neck", "LHip"), ("LHip", "LKnee"), ("LKnee", "LAnkle"),
    ("Neck", "Nose"), ("Nose", "REye"), ("REye", "REar"),
    ("Nose", "LEye"), ("LEye", "LEar"),
]

# Angle ka naam -> (point A, vertex, point C)
ANGLES = {
    "Right elbow": ("RShoulder", "RElbow", "RWrist"),
    "Left elbow": ("LShoulder", "LElbow", "LWrist"),
    "Right shoulder": ("RHip", "RShoulder", "RElbow"),
    "Left shoulder": ("LHip", "LShoulder", "LElbow"),
    "Right hip": ("RShoulder", "RHip", "RKnee"),
    "Left hip": ("LShoulder", "LHip", "LKnee"),
    "Right knee": ("RHip", "RKnee", "RAnkle"),
    "Left knee": ("LHip", "LKnee", "LAnkle"),
}

# Exercise -> angles, "bent" limit aur "straight" limit (degrees)
EXERCISES = {
    "Squat": {"angles": ("Right knee", "Left knee"), "bent": 100, "straight": 160},
    "Bicep curl": {"angles": ("Right elbow", "Left elbow"), "bent": 60, "straight": 150},
}

JOINT_COLOR = (255, 0, 0)  # RGB red


def load_net(path=MODEL_PATH):
    return cv2.dnn.readNetFromTensorflow(path)


# cv2.dnn network thread-safe nahi hota, Streamlit multiple threads use karta hai
_net_lock = threading.Lock()


def load_image(source):
    """File path ya file object se RGB array. Phone photo ki rotation bhi sahi hoti hai."""
    image = ImageOps.exif_transpose(Image.open(source))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        # Transparent area ko white background par rakho
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)
    return np.array(image.convert("RGB"))


def detect(net, rgb, input_size=368):
    """
    Har joint ka (x, y, confidence) return karta hai. Ek hi person ke liye.
    """
    height, width = rgb.shape[:2]
    # Ye model BGR input par behtar chalta hai, isliye RGB frame ko swap karte hain
    blob = cv2.dnn.blobFromImage(
        rgb, 1.0, (input_size, input_size), (127.5, 127.5, 127.5),
        swapRB=True, crop=False,
    )
    with _net_lock:
        net.setInput(blob)
        out = net.forward()

    keypoints = {}
    for i, name in enumerate(JOINT_NAMES):
        _, conf, _, point = cv2.minMaxLoc(out[0, i, :, :])
        x = int(width * point[0] / out.shape[3])
        y = int(height * point[1] / out.shape[2])
        keypoints[name] = (x, y, float(conf))
    return keypoints


def visible_points(keypoints, threshold):
    """Sirf wo joints jinka confidence threshold se zyada hai."""
    return {n: (x, y) for n, (x, y, c) in keypoints.items() if c > threshold}


def draw_skeleton(rgb, keypoints, threshold, line_color=(0, 255, 0),
                  line_thickness=3, point_radius=5, skeleton_only=False):
    """Nayi image return karta hai, input change nahi hota."""
    canvas = np.zeros_like(rgb) if skeleton_only else rgb.copy()
    points = visible_points(keypoints, threshold)
    for start, end in POSE_PAIRS:
        if start in points and end in points:
            cv2.line(canvas, points[start], points[end], line_color,
                     line_thickness, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(canvas, point, point_radius, JOINT_COLOR, -1, cv2.LINE_AA)
    return canvas


def angle_between(a, b, c):
    """Point b par bana angle (0-180 degrees). Points overlap hon to None."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*v1) * math.hypot(*v2)
    if norm == 0:
        return None
    cosine = (v1[0] * v2[0] + v1[1] * v2[1]) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def joint_angles(keypoints, threshold):
    """Jin angles ke teeno joints dikh rahe hain, unki value (2D image angle)."""
    points = visible_points(keypoints, threshold)
    result = {}
    for label, names in ANGLES.items():
        if all(n in points for n in names):
            value = angle_between(*(points[n] for n in names))
            if value is not None:
                result[label] = value
    return result


def exercise_angle(keypoints, threshold, exercise):
    """Exercise ke liye us side ka angle jiska detection zyada confident hai."""
    angles = joint_angles(keypoints, threshold)
    candidates = [a for a in EXERCISES[exercise]["angles"] if a in angles]
    if not candidates:
        return None
    best = max(candidates, key=lambda a: min(keypoints[n][2] for n in ANGLES[a]))
    return angles[best]


class RepCounter:
    """
    Straight -> bent -> straight = 1 rep.
    Pichle 3 values ka median lete hain taaki ek galat frame se count na bade.
    """

    def __init__(self, bent, straight):
        self.bent = bent
        self.straight = straight
        self.count = 0
        self.stage = None
        self._recent = []

    def update(self, angle):
        if angle is None:
            return self.count
        self._recent = (self._recent + [angle])[-3:]
        smooth = float(np.median(self._recent))
        if smooth >= self.straight:
            if self.stage == "bent":
                self.count += 1
            self.stage = "straight"
        elif smooth <= self.bent and self.stage is not None:
            self.stage = "bent"
        return self.count


def process_video(net, input_path, output_path, threshold, input_size=368,
                  exercise=None, max_seconds=30, frame_step=1, progress=None,
                  **draw_options):
    """
    Video ke frames par skeleton draw karke WebM file banata hai (audio nahi hota).
    Returns: summary dict aur har processed frame ki list.
    """
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise ValueError("Could not open the video file.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps <= 240 else 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(fps * max_seconds)
    if total > 0:
        limit = min(limit, total)

    counter = None
    if exercise:
        config = EXERCISES[exercise]
        counter = RepCounter(config["bent"], config["straight"])

    writer, size, rows, index = None, None, [], 0
    try:
        while index < limit:
            ok, frame = capture.read()
            if not ok:
                break
            if index % frame_step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                keypoints = detect(net, rgb, input_size)
                output = draw_skeleton(rgb, keypoints, threshold, **draw_options)
                row = {
                    "time_s": round(index / fps, 3),
                    "joints_detected": len(visible_points(keypoints, threshold)),
                }
                if counter:
                    angle = exercise_angle(keypoints, threshold, exercise)
                    counter.update(angle)
                    row["angle"] = None if angle is None else round(angle, 1)
                    row["reps"] = counter.count
                    scale = max(output.shape[0] / 600, 0.6)
                    cv2.putText(output, f"{exercise} reps: {counter.count}",
                                (10, int(35 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                                scale, (255, 255, 0), max(int(2 * scale), 1),
                                cv2.LINE_AA)
                rows.append(row)

                if writer is None:
                    # VP8 ko even width/height chahiye
                    size = (output.shape[1] // 2 * 2, output.shape[0] // 2 * 2)
                    writer = cv2.VideoWriter(
                        output_path, cv2.VideoWriter_fourcc(*"VP80"),
                        fps / frame_step, size)
                    if not writer.isOpened():
                        raise RuntimeError("This OpenCV build cannot write WebM video.")
                writer.write(cv2.resize(cv2.cvtColor(output, cv2.COLOR_RGB2BGR), size))
            index += 1
            if progress:
                progress(min(index / limit, 1.0) if limit else 0.0)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if not rows:
        raise ValueError("No frames could be read from the video.")

    summary = {
        "frames_processed": len(rows),
        "reps": counter.count if counter else None,
        "frames_with_angle": sum(r.get("angle") is not None for r in rows),
        "truncated": total > limit,
    }
    return summary, rows
