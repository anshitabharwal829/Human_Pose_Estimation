import io
import os
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

import pose_core as core

HERE = os.path.dirname(os.path.abspath(__file__))


class PoseCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = core.load_net()
        cls.image = core.load_image(os.path.join(HERE, "run.jpg"))

    def test_detects_joints_and_keeps_input_unchanged(self):
        before = self.image.copy()
        keypoints = core.detect(self.net, self.image)
        output = core.draw_skeleton(self.image, keypoints, 0.2)
        self.assertGreaterEqual(len(core.visible_points(keypoints, 0.2)), 10)
        self.assertTrue(np.array_equal(before, self.image))
        self.assertFalse(np.array_equal(before, output))

    def test_colours_are_rgb(self):
        blank = np.zeros((100, 100, 3), np.uint8)
        keypoints = {"Neck": (20, 50, 1.0), "Nose": (80, 50, 1.0)}
        output = core.draw_skeleton(blank, keypoints, 0.2, line_color=(255, 255, 0))
        self.assertEqual(tuple(output[50, 20]), (255, 0, 0))
        self.assertEqual(tuple(output[50, 50]), (255, 255, 0))

    def test_gray_and_transparent_images_load_as_rgb(self):
        for mode in ("L", "RGBA", "P"):
            buf = io.BytesIO()
            Image.new(mode, (40, 30)).save(buf, "PNG")
            self.assertEqual(core.load_image(buf).shape, (30, 40, 3), mode)

    def test_phone_rotation_is_applied(self):
        exif = Image.Exif()
        exif[274] = 6  # rotate 90 degrees
        buf = io.BytesIO()
        Image.new("RGB", (40, 30)).save(buf, "JPEG", exif=exif)
        self.assertEqual(core.load_image(buf).shape, (40, 30, 3))

    def test_angles(self):
        self.assertAlmostEqual(core.angle_between((0, 1), (0, 0), (1, 0)), 90)
        self.assertAlmostEqual(core.angle_between((-1, 0), (0, 0), (1, 0)), 180)
        self.assertIsNone(core.angle_between((0, 0), (0, 0), (1, 0)))

    def test_rep_counter(self):
        counter = core.RepCounter(bent=100, straight=160)
        cycle = [170] * 3 + [80] * 3 + [170] * 3
        for angle in cycle + cycle + [None, 30, 170, 170]:  # last dip is one noisy frame
            counter.update(angle)
        self.assertEqual(counter.count, 2)

    def test_video_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "in.avi")
            target = os.path.join(folder, "out.webm")
            height, width = self.image.shape[:2]
            writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
            for _ in range(6):
                writer.write(cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR))
            writer.release()

            summary, rows = core.process_video(
                self.net, source, target, 0.2, exercise="Squat", frame_step=2)
            self.assertEqual(summary["frames_processed"], 3)
            self.assertEqual(summary["reps"], 0)
            self.assertEqual(len(rows), 3)
            capture = cv2.VideoCapture(target)
            self.assertTrue(capture.read()[0])
            capture.release()


if __name__ == "__main__":
    unittest.main()
