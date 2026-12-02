
import cv2
import time
import webbrowser
import threading
import numpy as np
import mediapipe as mp
import joblib

from flask import Flask, request, jsonify, render_template
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import MODEL_PATH, HAND_MODEL_PATH
from hand_utils import extract_features
from word_builder import WordBuilder


# ==========================================
# FLASK
# ==========================================

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static"
)


# ==========================================
# MEMUAT MODEL MACHINE LEARNING
# ==========================================

model = joblib.load(MODEL_PATH)


# ==========================================
# INISIALISASI MEDIAPIPE
# ==========================================

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode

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

detector = HandLandmarker.create_from_options(options)


# ==========================================
# WORD BUILDER
# ==========================================

word_builder = WordBuilder()


# ==========================================
# PENGAMAN PROSES
# ==========================================

process_lock = threading.Lock()
last_timestamp = 0


# ==========================================
# HALAMAN UTAMA
# ==========================================

@app.route("/")
def index():
    return render_template("index.html")


# ==========================================
# PROSES DETEKSI TANGAN DAN HURUF
# ==========================================

@app.route("/process", methods=["POST"])
def process_frame():

    global last_timestamp

    if "frame" not in request.files:
        return jsonify({
            "error": "Frame tidak ditemukan"
        }), 400

    file = request.files["frame"]

    image_bytes = np.frombuffer(
        file.read(),
        np.uint8
    )

    frame = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify({
            "error": "Gagal membaca frame"
        }), 400

    with process_lock:

        now = time.monotonic()

        # Konversi BGR ke RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp untuk MediaPipe VIDEO
        timestamp = time.monotonic_ns() // 1_000_000

        timestamp = max(
            timestamp,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        # Deteksi tangan
        result = detector.detect_for_video(
            mp_image,
            timestamp
        )

        if result.hand_landmarks:

            # Ekstraksi fitur sesuai dataset training
            features = extract_features(
                result.hand_landmarks
            )

            features = features.reshape(1, -1)

            # Prediksi Random Forest
            probabilities = model.predict_proba(
                features
            )[0]

            best_index = np.argmax(probabilities)

            letter = str(
                model.classes_[best_index]
            )

            confidence = float(
                probabilities[best_index]
            )

            # Penyusunan kata
            stable_letter = word_builder.update(
                True,
                letter,
                confidence,
                now
            )

            hand_detected = True

        else:

            letter = "-"
            confidence = 0.0

            stable_letter = word_builder.update(
                False,
                "-",
                0.0,
                now
            )

            hand_detected = False

        # Mengirim hasil ke halaman web
        return jsonify({
            "hand_detected": hand_detected,
            "letter": letter,
            "stable_letter": stable_letter,
            "confidence": round(
                confidence * 100,
                2
            ),
            "word": "".join(word_builder.word)
        })


# ==========================================
# MENGHAPUS HURUF TERAKHIR
# ==========================================

@app.route("/backspace", methods=["POST"])
def backspace():

    with process_lock:

        word_builder.remove_last()

        return jsonify({
            "word": "".join(word_builder.word)
        })


# ==========================================
# RESET KATA
# ==========================================

@app.route("/reset", methods=["POST"])
def reset_word():

    with process_lock:

        word_builder.reset()

        return jsonify({
            "word": ""
        })


# ==========================================
# MENJALANKAN WEB
# ==========================================

if __name__ == "__main__":

    threading.Timer(
        1.5,
        lambda: webbrowser.open(
            "http://127.0.0.1:5000"
        )
    ).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True
    )
