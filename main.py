
import cv2
import mediapipe as mp
import joblib
import time
import numpy as np

from config import *
from hand_utils import extract_features, draw_hand_landmarks
from word_builder import WordBuilder
from dashboard import create_dashboard


# ==========================================
# OPTIMASI OPENCV
# ==========================================

cv2.setNumThreads(2)


# ==========================================
# CEK FILE MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

if not HAND_MODEL_PATH.exists():
    raise FileNotFoundError(f"Hand model tidak ditemukan: {HAND_MODEL_PATH}")


# ==========================================
# MEMUAT MODEL
# ==========================================

print("Memuat model Random Forest...")

model = joblib.load(MODEL_PATH)

print("Model berhasil dimuat!")
print("Jumlah kelas:", len(model.classes_))


# ==========================================
# INISIALISASI MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==========================================
# INISIALISASI WEBCAM
# ==========================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Webcam tidak dapat dibuka.")

# Resolusi lebih ringan, tetap rasio 16:9
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

# Mengurangi antrean frame webcam
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("\nWebcam berhasil dibuka!")
print("Resolusi:", int(camera.get(3)), "x", int(camera.get(4)))
print("Q = Keluar")
print("Backspace = Hapus huruf terakhir")
print("C = Reset kata")


# ==========================================
# INISIALISASI WORD BUILDER
# ==========================================

word_builder = WordBuilder()


# ==========================================
# PROSES UTAMA
# ==========================================

try:

    with HandLandmarker.create_from_options(options) as detector:

        while camera.isOpened():

            success, frame = camera.read()

            if not success:
                print("Gagal membaca frame.")
                break

            current_time = time.monotonic()

            # ----------------------------------
            # KONVERSI GAMBAR
            # ----------------------------------

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            # ----------------------------------
            # DETEKSI TANGAN
            # ----------------------------------

            result = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            predicted_letter = "-"
            confidence = 0.0

            hand_detected = bool(result.hand_landmarks)

            # ----------------------------------
            # PREDIKSI HURUF
            # ----------------------------------

            if hand_detected:

                draw_hand_landmarks(
                    frame,
                    result.hand_landmarks
                )

                features = extract_features(
                    result.hand_landmarks
                ).reshape(1, -1)

                # Satu kali proses untuk huruf dan confidence
                probabilities = model.predict_proba(features)[0]

                best_index = int(np.argmax(probabilities))

                predicted_letter = str(
                    model.classes_[best_index]
                )

                confidence = float(
                    probabilities[best_index]
                )

            # ----------------------------------
            # PENYUSUNAN KATA
            # ----------------------------------

            stable_letter = word_builder.update(
                hand_detected,
                predicted_letter,
                confidence,
                current_time
            )

            # ----------------------------------
            # TAMPILAN DASHBOARD
            # ----------------------------------

            display_frame = cv2.flip(frame, 1)

            dashboard = create_dashboard(
                display_frame,
                predicted_letter,
                stable_letter,
                confidence,
                hand_detected,
                word_builder.word
            )

            cv2.imshow(
                "BISINDO - Sign Language Recognition",
                dashboard
            )

            # ----------------------------------
            # KONTROL KEYBOARD
            # ----------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == 8 or key == 127:
                word_builder.remove_last()

            elif key == ord("c") or key == ord("C"):
                word_builder.reset()


finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nProgram BISINDO selesai.")
    print("Hasil kata:", "".join(word_builder.word))
