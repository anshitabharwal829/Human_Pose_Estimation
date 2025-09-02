import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----- BODY PARTS dictionary -----
# Har ek body part ka ek index hota hai (heatmap ke output me)
BODY_PARTS = { 
    "Nose": 0, "Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4,
    "LShoulder": 5, "LElbow": 6, "LWrist": 7, "RHip": 8, "RKnee": 9,
    "RAnkle": 10, "LHip": 11, "LKnee": 12, "LAnkle": 13, "REye": 14,
    "LEye": 15, "REar": 16, "LEar": 17, "Background": 18 
}

# ----- POSE PAIRS -----
# Ye batata hai ki kaunse do points ko connect karna hai ek line se
POSE_PAIRS = [ 
    ["Neck", "RShoulder"], ["Neck", "LShoulder"], 
    ["RShoulder", "RElbow"], ["RElbow", "RWrist"], 
    ["LShoulder", "LElbow"], ["LElbow", "LWrist"], 
    ["Neck", "RHip"], ["RHip", "RKnee"], ["RKnee", "RAnkle"], 
    ["Neck", "LHip"], ["LHip", "LKnee"], ["LKnee", "LAnkle"], 
    ["Neck", "Nose"], ["Nose", "REye"], ["REye", "REar"], 
    ["Nose", "LEye"], ["LEye", "LEar"] 
]

# Input image ka size (model ko dena hota hai fixed)
inWidth, inHeight = 368, 368  

# Pre-trained pose estimation model load karna
net = cv2.dnn.readNetFromTensorflow("graph_opt.pb")

# Confidence threshold - agar ek point ka confidence isse kam hai to ignore kar denge
thres = 0.2


def poseDetector(frame):
    """
    Ye function input image me pose detect karta hai
    aur skeleton draw karke return karta hai
    """

    # Frame ka width aur height lena
    frameWidth, frameHeight = frame.shape[1], frame.shape[0]

    # Model ko input dena (blob ek special format hota hai input ke liye)
    net.setInput(cv2.dnn.blobFromImage(
        frame, 1.0, (inWidth, inHeight), 
        (127.5, 127.5, 127.5), swapRB=True, crop=False
    ))

    # Forward pass (model se output lena)
    out = net.forward()

    # Sirf 19 body parts ka output lena
    out = out[:, :19, :, :]

    # Ensure karna ki output ke channels aur body parts same ho
    assert(len(BODY_PARTS) == out.shape[1])

    points = []  # sabhi detected points store karne ke liye

    # Har ek body part ke liye
    for i in range(len(BODY_PARTS)):
        # Heatmap of body part (yaha probability hoti hai har location ki)
        heatMap = out[0, i, :, :]

        # Heatmap se maximum confidence point nikalna
        _, conf, _, point = cv2.minMaxLoc(heatMap)

        # Coordinates ko frame ke size ke according scale karna
        x = (frameWidth * point[0]) / out.shape[3]
        y = (frameHeight * point[1]) / out.shape[2]

        # Agar confidence threshold se zyada hai to use store karo
        points.append((int(x), int(y)) if conf > thres else None)

    # Ab skeleton draw karna (points connect karna)
    for pair in POSE_PAIRS:
        partFrom, partTo = pair  # do points ka naam
        idFrom, idTo = BODY_PARTS[partFrom], BODY_PARTS[partTo]  # unke index

        # Agar dono points detect hue hain to line draw karo
        if points[idFrom] and points[idTo]:
            cv2.line(frame, points[idFrom], points[idTo], (0, 255, 0), 3)  # green line
            cv2.ellipse(frame, points[idFrom], (3, 3), 0, 0, 360, (0, 0, 255), cv2.FILLED)  # red dot
            cv2.ellipse(frame, points[idTo], (3, 3), 0, 0, 360, (0, 0, 255), cv2.FILLED)  # red dot

    # Model performance profiling (time taken)
    t, _ = net.getPerfProfile()

    return frame


# Input image read karna
input_img = cv2.imread('stand.jpg')

# Pose detection function call karna
output_img = poseDetector(input_img)

# Output save karna
cv2.imwrite("OutPut-image.png", output_img)

# Window open karne ke liye (optional visualization)
cv2.imshow("Pose Estimation Output", output_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
