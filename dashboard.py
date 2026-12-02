import cv2
import numpy as np


# ==========================================
# PALET WARNA BGR
# ==========================================

BLUE = (215, 185, 145)        # Biru muda
DARK_BLUE = (175, 135, 85)    # Biru sedikit lebih gelap
ORANGE = (35, 140, 245)       # Oranye

WHITE = (255, 255, 255)
BACKGROUND = (250, 252, 253)
CARD = (255, 255, 255)

TEXT = (65, 75, 85)
MUTED = (145, 150, 155)

LIGHT_BLUE = (245, 248, 250)
LIGHT_ORANGE = (225, 240, 255)

GREEN = (75, 165, 95)
LIGHT_GREEN = (230, 245, 235)

RED = (65, 75, 225)
LIGHT_RED = (235, 235, 255)

BORDER = (225, 232, 239)


# ==========================================
# UKURAN DASHBOARD
# ==========================================

WIDTH = 1280
HEIGHT = 800


# ==========================================
# FUNGSI TEKS
# ==========================================

def draw_text(
    image,
    text,
    position,
    size=0.6,
    color=TEXT,
    thickness=1
):

    cv2.putText(
        image,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA
    )


# ==========================================
# PANEL ROUNDED
# ==========================================

def rounded_panel_solid(
    image,
    x1,
    y1,
    x2,
    y2,
    color,
    radius=14
):

    radius = min(
        radius,
        (x2 - x1) // 2,
        (y2 - y1) // 2
    )

    cv2.rectangle(
        image,
        (x1 + radius, y1),
        (x2 - radius, y2),
        color,
        -1
    )

    cv2.rectangle(
        image,
        (x1, y1 + radius),
        (x2, y2 - radius),
        color,
        -1
    )

    for x, y in [
        (x1 + radius, y1 + radius),
        (x2 - radius, y1 + radius),
        (x1 + radius, y2 - radius),
        (x2 - radius, y2 - radius)
    ]:

        cv2.circle(
            image,
            (x, y),
            radius,
            color,
            -1
        )


def rounded_panel(
    image,
    x1,
    y1,
    x2,
    y2,
    color,
    radius=14,
    alpha=0.85
):

    overlay = image.copy()

    rounded_panel_solid(
        overlay,
        x1, y1, x2, y2,
        color,
        radius
    )

    cv2.addWeighted(
        overlay,
        alpha,
        image,
        1 - alpha,
        0,
        image
    )


# ==========================================
# GARIS PEMBATAS
# ==========================================

def draw_line(image, x1, y1, x2, y2, color=BORDER):

    cv2.line(
        image,
        (x1, y1),
        (x2, y2),
        color,
        1,
        cv2.LINE_AA
    )


# ==========================================
# BAR CONFIDENCE
# ==========================================

def draw_confidence_bar(image, x, y, width, confidence):

    rounded_panel(
        image,
        x,
        y,
        x + width,
        y + 10,
        BORDER,
        5
    )

    progress = max(
        0,
        min(1, confidence)
    )

    fill_width = int(width * progress)

    if fill_width > 0:

        rounded_panel(
            image,
            x,
            y,
            x + max(10, fill_width),
            y + 10,
            ORANGE,
            5
        )


# ==========================================
# DASHBOARD UTAMA
# ==========================================

def create_dashboard(
    frame,
    predicted_letter,
    stable_letter,
    confidence,
    hand_detected,
    word
):

    canvas = np.full(
        (HEIGHT, WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    # ======================================
    # HEADER
    # ======================================

# HEADER TRANSPARAN

    rounded_panel(
        canvas,
        0, 0,
        WIDTH, 100,
        BLUE,
        radius=0,
        alpha=0.72
    )

    # Logo / nama aplikasi

    draw_text(
        canvas,
        "BISINDO",
        (38, 58),
        1.35,
        WHITE,
        3
    )

    cv2.rectangle(
        canvas,
        (245, 30),
        (250, 70),
        ORANGE,
        -1
    )

    draw_text(
        canvas,
        "SIGN LANGUAGE",
        (270, 46),
        0.55,
        WHITE,
        2
    )

    draw_text(
        canvas,
        "RECOGNITION SYSTEM",
        (270, 68),
        0.42,
        (220, 235, 248),
        1
    )

    # LIVE indicator

    rounded_panel(
    canvas,
    30, 185,
    835, 710,
    CARD,
    15,
    alpha=0.78
)

    cv2.circle(
        canvas,
        (1150, 50),
        5,
        (100, 230, 130),
        -1
    )

    draw_text(
        canvas,
        "LIVE",
        (1163, 56),
        0.55,
        WHITE,
        2
    )

    # ======================================
    # JUDUL HALAMAN
    # ======================================

    draw_text(
        canvas,
        "Dashboard Pengenalan BISINDO",
        (35, 137),
        0.75,
        TEXT,
        2
    )

    draw_text(
        canvas,
        "Pengenalan abjad bahasa isyarat secara real-time",
        (35, 163),
        0.43,
        MUTED,
        1
    )

    # ======================================
    # KARTU WEBCAM
    # ======================================

    rounded_panel(
    canvas,
    855, 185,
    1250, 710,
    CARD,
    15,
    alpha=0.78
)

    draw_text(
        canvas,
        "WEBCAM DETECTION",
        (55, 225),
        0.58,
        BLUE,
        2
    )

    draw_line(
        canvas,
        55, 245,
        810, 245
    )

    # Frame webcam

    camera_x = 55
    camera_y = 265
    camera_w = 755
    camera_h = 425

    resized_frame = cv2.resize(
        frame,
        (camera_w, camera_h),
        interpolation=cv2.INTER_AREA
    )

    canvas[
        camera_y:camera_y + camera_h,
        camera_x:camera_x + camera_w
    ] = resized_frame

    # Border webcam

    cv2.rectangle(
        canvas,
        (camera_x, camera_y),
        (camera_x + camera_w, camera_y + camera_h),
        BORDER,
        2
    )

    # Status kamera

    if hand_detected:

        status_text = "HAND DETECTED"
        status_color = GREEN
        status_bg = LIGHT_GREEN

    else:

        status_text = "NO HAND DETECTED"
        status_color = RED
        status_bg = LIGHT_RED

    rounded_panel(
        canvas,
        55, 675,
        245, 702,
        status_bg,
        8
    )

    draw_text(
        canvas,
        status_text,
        (68, 694),
        0.40,
        status_color,
        2
    )

    draw_text(
        canvas,
        "CAMERA ACTIVE",
        (675, 694),
        0.36,
        MUTED,
        1
    )

    # ======================================
    # PANEL PREDIKSI
    # ======================================

    rounded_panel(
        canvas,
        855, 185,
        1250, 710,
        CARD,
        15
    )

    draw_text(
        canvas,
        "PREDICTION RESULT",
        (880, 225),
        0.58,
        BLUE,
        2
    )

    draw_line(
        canvas,
        880, 245,
        1225, 245
    )

    # Label huruf

    draw_text(
        canvas,
        "DETECTED LETTER",
        (880, 280),
        0.40,
        MUTED,
        1
    )

    # Kotak huruf

    rounded_panel(
        canvas,
        880, 300,
        1225, 405,
        LIGHT_ORANGE,
        12
    )

    letter_display = predicted_letter

    if letter_display == "-":
        letter_display = "—"

    text_size = 2.6

    text_width = cv2.getTextSize(
        str(letter_display),
        cv2.FONT_HERSHEY_SIMPLEX,
        text_size,
        4
    )[0][0]

    text_x = 1052 - text_width // 2

    draw_text(
        canvas,
        letter_display,
        (text_x, 375),
        text_size,
        ORANGE,
        4
    )

    # Stable letter

    draw_text(
        canvas,
        "STABLE LETTER",
        (880, 445),
        0.40,
        MUTED,
        1
    )

    stable_display = stable_letter

    if stable_display == "-":
        stable_display = "Menunggu..."

    draw_text(
        canvas,
        stable_display,
        (880, 480),
        0.70,
        GREEN,
        2
    )

    # Confidence

    draw_text(
        canvas,
        "CONFIDENCE",
        (880, 525),
        0.40,
        MUTED,
        1
    )

    draw_text(
        canvas,
        f"{confidence * 100:.1f}%",
        (880, 563),
        0.80,
        BLUE,
        2
    )

    draw_confidence_bar(
        canvas,
        880,
        580,
        345,
        confidence
    )

    # ======================================
    # WORD BUILDER
    # ======================================

    draw_line(
        canvas,
        880, 615,
        1225, 615
    )

    draw_text(
        canvas,
        "WORD BUILDER",
        (880, 648),
        0.55,
        BLUE,
        2
    )

    word_text = "".join(word)

    if not word_text:
        word_text = "_ _ _"

    display_word = word_text[-14:]

    draw_text(
        canvas,
        display_word,
        (880, 683),
        0.58,
        ORANGE,
        2
    )

    # ======================================
    # FOOTER
    # ======================================

    cv2.rectangle(
        canvas,
        (0, 750),
        (WIDTH, HEIGHT),
        BLUE,
        -1
    )

    draw_text(
        canvas,
        "BISINDO ALPHABET RECOGNITION SYSTEM",
        (30, 780),
        0.40,
        WHITE,
        1
    )

    draw_text(
        canvas,
        "BACKSPACE : HAPUS",
        (720, 780),
        0.38,
        WHITE,
        1
    )

    draw_text(
        canvas,
        "C : RESET",
        (945, 780),
        0.38,
        WHITE,
        1
    )

    draw_text(
        canvas,
        "Q : EXIT",
        (1110, 780),
        0.38,
        (255, 210, 150),
        1
    )

    return canvas
