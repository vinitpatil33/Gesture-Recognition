"""Recognize one upright hand in a mirrored webcam feed."""


from math import dist


def classify_gesture(points, aspect=1.0):
    """Use MediaPipe landmarks, with x and depth measured in image widths."""
    coords = [(p.x, p.y / aspect, p.z) for p in points]

    def straight(tip):
        # A curled finger has a short base-to-tip distance even when inverted.
        joints = coords[tip - 3:tip + 1]
        length = sum(dist(a, b) for a, b in zip(joints, joints[1:]))
        return dist(joints[0], joints[-1]) > 0.88 * length

    fingers = tuple(straight(i) for i in (8, 12, 16, 20))
    palm = dist(coords[0], coords[9])
    if not palm:
        return ""
    if not any(fingers):
        dx = coords[4][0] - coords[2][0]
        dy = coords[4][1] - coords[2][1]
        offset = coords[4][1] - coords[5][1]
        if straight(4) and abs(dy) > abs(dx) and abs(offset) > 0.4 * palm and dy * offset > 0:
            return "Thumbs Up" if dy < 0 else "Thumbs Down"
        return ""
    if straight(4) and dist(coords[4], coords[5]) > 0.65 * palm:
        return ""
    return {
        (True, True, False, False): "Peace",
        (True, False, False, True): "Devil Horns",
        (False, True, False, False): "Middle Finger",
    }.get(fingers, "")


def main():
    import cv2
    import mediapipe as mp

    camera = cv2.VideoCapture(0)
    try:
        with mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Cannot read webcam 0. Check camera access.")
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for hand in result.multi_hand_landmarks or []:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand, mp.solutions.hands.HAND_CONNECTIONS
                    )
                    cv2.putText(frame, classify_gesture(hand.landmark, frame.shape[1] / frame.shape[0]), (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Gesture Recognition", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
