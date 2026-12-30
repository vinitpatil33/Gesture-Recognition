"""Recognize one upright hand in a mirrored webcam feed."""


def classify_gesture(points):
    fingers = tuple(points[i].y < points[i - 2].y for i in (8, 12, 16, 20))
    tip, joint = points[4], points[3]
    # The index-to-pinky direction reverses with the hand and camera mirror.
    outward = (tip.x - joint.x) * (points[5].x - points[17].x) > 0
    if not any(fingers):
        if tip.y > max(joint.y, points[0].y):
            return "Thumbs Down"
        if tip.y < min(joint.y, points[5].y):
            return "Thumbs Up"
    if outward:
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
                    cv2.putText(frame, classify_gesture(hand.landmark), (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Gesture Recognition", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
