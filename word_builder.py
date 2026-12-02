
from collections import deque, Counter

from config import (
    CONFIDENCE_THRESHOLD,
    STABLE_FRAMES,
    BUFFER_SIZE,
    STABLE_DURATION,
    ADD_COOLDOWN,
    RELEASE_DURATION
)


class WordBuilder:

    def __init__(self):

        self.word = []

        self.buffer = deque(maxlen=BUFFER_SIZE)

        self.candidate_letter = None
        self.candidate_since = None

        self.last_added_letter = None
        self.last_add_time = 0

        self.no_hand_since = None

    def update(self, hand_detected, letter, confidence, now):

        # ==================================
        # TANGAN TIDAK TERDETEKSI
        # ==================================

        if not hand_detected:

            self.buffer.clear()

            self.candidate_letter = None
            self.candidate_since = None

            if self.no_hand_since is None:
                self.no_hand_since = now

            if now - self.no_hand_since >= RELEASE_DURATION:
                self.last_added_letter = None

            return "-"

        self.no_hand_since = None

        # ==================================
        # CONFIDENCE TERLALU RENDAH
        # ==================================

        if confidence < CONFIDENCE_THRESHOLD:

            self.buffer.clear()

            self.candidate_letter = None
            self.candidate_since = None

            return "-"

        # ==================================
        # MENAMPUNG PREDIKSI
        # ==================================

        self.buffer.append(letter)

        counts = Counter(self.buffer)

        stable_candidate, count = counts.most_common(1)[0]

        # Belum cukup prediksi yang sama
        if count < STABLE_FRAMES:

            self.candidate_letter = None
            self.candidate_since = None

            return "-"

        # ==================================
        # MEMERIKSA STABILITAS HURUF
        # ==================================

        if self.candidate_letter != stable_candidate:

            self.candidate_letter = stable_candidate
            self.candidate_since = now

        stable_duration = now - self.candidate_since

        cooldown_done = (
            now - self.last_add_time >= ADD_COOLDOWN
        )

        # ==================================
        # MENAMBAHKAN HURUF
        # ==================================

        if (
            stable_duration >= STABLE_DURATION
            and cooldown_done
            and stable_candidate != self.last_added_letter
        ):

            self.word.append(stable_candidate)

            self.last_added_letter = stable_candidate
            self.last_add_time = now

            print(
                "Huruf ditambahkan:",
                stable_candidate,
                "| Kata:",
                "".join(self.word)
            )

        return stable_candidate

    # ==================================
    # MENGHAPUS HURUF TERAKHIR
    # ==================================

    def remove_last(self):

        if self.word:

            removed = self.word.pop()

            print("Huruf dihapus:", removed)

            # Kunci huruf terakhir tetap berlaku.
            # Pengguna perlu melepas tangan sebelum
            # huruf yang sama dapat dimasukkan kembali.

    # ==================================
    # RESET KATA
    # ==================================

    def reset(self):

        self.word.clear()

        self.buffer.clear()

        self.candidate_letter = None
        self.candidate_since = None
        self.no_hand_since = None

        print("Kata berhasil direset.")
