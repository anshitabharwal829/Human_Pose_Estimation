"""
Command line se ek image par pose estimation.

    python pose_estimation.py run.jpg
    python pose_estimation.py run.jpg -o result.png --threshold 0.3 --show
"""
import argparse
import os
import sys

import cv2

import pose_core as core


def main():
    parser = argparse.ArgumentParser(description="Detect a human pose in an image.")
    parser.add_argument("image", nargs="?",
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.jpg"))
    parser.add_argument("-o", "--output", help="output file (default: <image>_pose.png)")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--show", action="store_true",
                        help="open a window (needs opencv-python, not the headless package)")
    args = parser.parse_args()

    try:
        image = core.load_image(args.image)
    except OSError as error:
        sys.exit(f"Could not read image: {error}")

    keypoints = core.detect(core.load_net(), image)
    output = core.draw_skeleton(image, keypoints, args.threshold)
    result = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    path = args.output or os.path.splitext(args.image)[0] + "_pose.png"
    if not cv2.imwrite(path, result):
        sys.exit(f"Could not write {path}")

    detected = core.visible_points(keypoints, args.threshold)
    print(f"Joints detected: {len(detected)} / {len(core.JOINT_NAMES)}")
    for name, value in core.joint_angles(keypoints, args.threshold).items():
        print(f"  {name}: {value:.1f} deg")
    print(f"Saved: {path}")

    if args.show:
        try:
            cv2.imshow("Pose Estimation Output", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("This OpenCV package cannot open windows; open the saved file instead.")


if __name__ == "__main__":
    main()
