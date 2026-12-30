"""Regression checks using public MediaPipe sample photos (requires internet)."""

import unittest
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np

from gesture import classify_gesture


class GestureTest(unittest.TestCase):
    def test_photos(self):
        samples = [
            ("thumb_up", "Thumbs Up"),
            ("thumb_up", "Thumbs Down"),  # Rotate the same hand by 180 degrees.
            ("victory", "Peace"),
            ("fist", ""),
        ]
        with mp.solutions.hands.Hands(static_image_mode=True, min_detection_confidence=0.7) as hands:
            for name, expected in samples:
                with urlopen(f"https://storage.googleapis.com/mediapipe-assets/{name}.jpg", timeout=15) as response:
                    image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
                if expected == "Thumbs Down":
                    image = cv2.flip(image, -1)
                for mirrored in (False, True):
                    with self.subTest(expected=expected, mirrored=mirrored):
                        frame = cv2.flip(image, 1) if mirrored else image
                        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        self.assertTrue(result.multi_hand_landmarks)
                        hand = result.multi_hand_landmarks[0]
                        aspect = frame.shape[1] / frame.shape[0]
                        self.assertEqual(classify_gesture(hand.landmark, aspect), expected)
