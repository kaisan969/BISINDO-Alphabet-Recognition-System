
import cv2
import numpy as np

from config import GREEN, PINK

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def normalize_landmarks(landmarks):

    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in landmarks],
        dtype=np.float32
    )

    points = points - points[0]

    scale = np.max(np.abs(points[:, :2]))

    if scale > 0:
        points = points / scale

    return points.flatten()


def extract_features(hand_landmarks):

    hand_features = np.zeros((2, 63), dtype=np.float32)

    detected_hands = []

    for landmarks in hand_landmarks:

        normalized = normalize_landmarks(landmarks)

        center_x = np.mean([lm.x for lm in landmarks])

        detected_hands.append((center_x, normalized))

    detected_hands.sort(key=lambda item: item[0])

    for slot, (_, normalized) in enumerate(detected_hands[:2]):
        hand_features[slot] = normalized

    return hand_features.flatten()


def draw_hand_landmarks(frame, hand_landmarks):

    height, width, _ = frame.shape

    for landmarks in hand_landmarks:

        points = []

        for lm in landmarks:

            x = int(lm.x * width)
            y = int(lm.y * height)

            points.append((x, y))

        for start, end in HAND_CONNECTIONS:

            cv2.line(
                frame,
                points[start],
                points[end],
                GREEN,
                2
            )

        for point in points:

            cv2.circle(
                frame,
                point,
                4,
                PINK,
                -1
            )
