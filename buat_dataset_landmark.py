
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================
# 1. KONFIGURASI
# =====================================

DATASET_PATH = Path("dataset/01. Original Images")
MODEL_PATH = "models/hand_landmarker.task"
OUTPUT_PATH = "dataset_landmark.csv"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 21 landmark x 3 koordinat x 2 tangan
FEATURE_COUNT = 126


# =====================================
# 2. INISIALISASI MEDIAPIPE
# =====================================

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)


# =====================================
# 3. FUNGSI NORMALISASI LANDMARK
# =====================================

def normalize_landmarks(hand_landmarks):

    points = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand_landmarks
    ], dtype=np.float32)

    # Menjadikan pergelangan tangan sebagai titik awal
    points = points - points[0]

    # Menyamakan skala koordinat
    scale = np.max(np.abs(points[:, :2]))

    if scale > 0:
        points = points / scale

    return points.flatten()


# =====================================
# 4. MEMERIKSA DATASET
# =====================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Folder dataset tidak ditemukan: {DATASET_PATH}"
    )

rows = []

total_images = 0
total_valid = 0
total_failed = 0

print("\nMULAI EKSTRAKSI LANDMARK")
print("=" * 55)


# =====================================
# 5. EKSTRAKSI SETIAP HURUF
# =====================================

for class_folder in sorted(DATASET_PATH.iterdir()):

    if not class_folder.is_dir():
        continue

    letter = class_folder.name

    images = sorted([
        path for path in class_folder.rglob("*")
        if path.suffix.lower() in EXTENSIONS
    ])

    class_valid = 0
    class_failed = 0

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            class_failed += 1
            continue

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if not result.hand_landmarks:
            class_failed += 1
            continue

        # Menyiapkan dua slot tangan, masing-masing 63 fitur
        hand_features = np.zeros((2, 63), dtype=np.float32)

        detected_hands = []

        # Mengambil landmark dan posisi tengah setiap tangan
        for landmarks in result.hand_landmarks:

            normalized = normalize_landmarks(landmarks)

            center_x = np.mean([
                lm.x for lm in landmarks
            ])

            detected_hands.append(
                (center_x, normalized)
            )

        # Mengurutkan tangan berdasarkan posisi kiri ke kanan
        detected_hands.sort(key=lambda item: item[0])

        # Memasukkan fitur ke slot pertama dan kedua
        for slot, (_, normalized) in enumerate(detected_hands[:2]):
            hand_features[slot] = normalized

        # Menggabungkan kedua slot menjadi 126 fitur
        features = hand_features.flatten()

        row = {
            "label": letter,
            **{
                f"feature_{i+1}": features[i]
                for i in range(FEATURE_COUNT)
            }
        }

        rows.append(row)
        class_valid += 1

    total_images += len(images)
    total_valid += class_valid
    total_failed += class_failed

    print(
        f"Huruf {letter}: "
        f"{class_valid} berhasil | "
        f"{class_failed} dilewati"
    )


# =====================================
# 6. MENYIMPAN DATASET CSV
# =====================================

detector.close()

if rows:

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 55)
    print("EKSTRAKSI SELESAI")
    print(f"Total gambar: {total_images}")
    print(f"Berhasil diekstrak: {total_valid}")
    print(f"Dilewati: {total_failed}")
    print(f"Jumlah data CSV: {len(df)}")
    print(f"Jumlah fitur: {FEATURE_COUNT}")
    print(f"File tersimpan: {OUTPUT_PATH}")

else:
    print("Tidak ada landmark yang berhasil diekstrak.")
