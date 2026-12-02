const video = document.getElementById("video");
const canvas = document.getElementById("captureCanvas");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

const cameraStatus = document.getElementById("cameraStatus");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");

const detectedLetter = document.getElementById("detectedLetter");
const confidenceText = document.getElementById("confidence");
const confidenceBar = document.getElementById("confidenceBar");
const wordDisplay = document.getElementById("wordDisplay");


// ==========================================
// VARIABLE
// ==========================================

let cameraStream = null;
let processing = false;
let cameraRunning = false;


// ==========================================
// KONEKSI LANDMARK TANGAN
// ==========================================

const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
];


// ==========================================
// MENGGAMBAR LANDMARK TANGAN
// ==========================================

function drawLandmarks(hands) {

    overlayCanvas.width = video.videoWidth;
    overlayCanvas.height = video.videoHeight;

    overlayCtx.clearRect(
        0,
        0,
        overlayCanvas.width,
        overlayCanvas.height
    );

    hands.forEach(hand => {

        // Menggambar garis penghubung
        overlayCtx.strokeStyle = "#38D6A0";
        overlayCtx.lineWidth = 3;

        HAND_CONNECTIONS.forEach(([start, end]) => {

            overlayCtx.beginPath();

            overlayCtx.moveTo(
                hand[start][0] * overlayCanvas.width,
                hand[start][1] * overlayCanvas.height
            );

            overlayCtx.lineTo(
                hand[end][0] * overlayCanvas.width,
                hand[end][1] * overlayCanvas.height
            );

            overlayCtx.stroke();

        });

        // Menggambar titik landmark
        hand.forEach(point => {

            const x = point[0] * overlayCanvas.width;
            const y = point[1] * overlayCanvas.height;

            overlayCtx.beginPath();

            overlayCtx.arc(
                x,
                y,
                5,
                0,
                Math.PI * 2
            );

            overlayCtx.fillStyle = "#FF9B42";
            overlayCtx.fill();

            overlayCtx.strokeStyle = "#FFFFFF";
            overlayCtx.lineWidth = 1.5;
            overlayCtx.stroke();

        });

    });

}


// ==========================================
// MEMULAI KAMERA
// ==========================================

async function startCamera() {

    try {

        cameraStream = await navigator.mediaDevices.getUserMedia({

            video: {
                width: { ideal: 640 },
                height: { ideal: 360 },
                facingMode: "user"
            },

            audio: false

        });

        video.srcObject = cameraStream;

        await new Promise(resolve => {
            video.onloadedmetadata = resolve;
        });

        await video.play();

        video.style.display = "block";
        cameraPlaceholder.style.display = "none";

        cameraRunning = true;

        startBtn.disabled = true;
        stopBtn.disabled = false;

        cameraStatus.textContent = "ONLINE";
        cameraStatus.style.background = "#e2f8ed";
        cameraStatus.style.color = "#269b65";

        processCamera();

    } catch (error) {

        alert("Kamera gagal diaktifkan. Periksa izin kamera Chrome.");

        console.error(error);

    }

}


// ==========================================
// MEMATIKAN KAMERA
// ==========================================

function stopCamera() {

    cameraRunning = false;

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

        cameraStream = null;

    }

    video.srcObject = null;
    video.style.display = "none";

    cameraPlaceholder.style.display = "block";

    overlayCtx.clearRect(
        0,
        0,
        overlayCanvas.width,
        overlayCanvas.height
    );

    startBtn.disabled = false;
    stopBtn.disabled = true;

    cameraStatus.textContent = "OFFLINE";
    cameraStatus.style.background = "#fff1df";
    cameraStatus.style.color = "#d78332";

    detectedLetter.textContent = "-";

    confidenceText.textContent = "0%";
    confidenceBar.style.width = "0%";

}


// ==========================================
// MENGIRIM FRAME KE FLASK
// ==========================================

async function processCamera() {

    if (!cameraRunning) return;

    if (video.readyState >= 2 && !processing) {

        processing = true;

        try {

            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;

            // Mengambil frame kamera tanpa mirror
            ctx.drawImage(
                video,
                0,
                0,
                canvas.width,
                canvas.height
            );

            const blob = await new Promise(resolve => {

                canvas.toBlob(
                    resolve,
                    "image/jpeg",
                    0.75
                );

            });

            if (!blob) {
                throw new Error("Gagal mengambil frame kamera.");
            }

            const formData = new FormData();

            formData.append(
                "frame",
                blob,
                "frame.jpg"
            );

            const response = await fetch("/process", {

                method: "POST",
                body: formData

            });

            if (!response.ok) {
                throw new Error("Server gagal memproses frame.");
            }

            const result = await response.json();

            updateDisplay(result);

        } catch (error) {

            console.error("Kesalahan deteksi:", error);

        } finally {

            processing = false;

        }

    }

    if (cameraRunning) {

        setTimeout(processCamera, 50);

    }

}


// ==========================================
// MEMPERBARUI TAMPILAN
// ==========================================

function updateDisplay(result) {

    // Menampilkan huruf
    detectedLetter.textContent = result.letter || "-";

    // Menampilkan confidence
    const confidence = result.confidence || 0;

    confidenceText.textContent =
        confidence.toFixed(2) + "%";

    confidenceBar.style.width =
        Math.min(100, Math.max(0, confidence)) + "%";

    // Menampilkan susunan kata
    if (result.word && result.word.length > 0) {

        wordDisplay.textContent = result.word;

    } else {

        wordDisplay.textContent = "Belum ada kata";

    }

    // Menggambar titik dan garis landmark
    drawLandmarks(result.hands || []);

}


// ==========================================
// MENGHAPUS HURUF TERAKHIR
// ==========================================

async function backspaceWord() {

    try {

        const response = await fetch("/backspace", {
            method: "POST"
        });

        const result = await response.json();

        wordDisplay.textContent =
            result.word || "Belum ada kata";

    } catch (error) {

        console.error(error);

    }

}


// ==========================================
// RESET KATA
// ==========================================

async function resetWord() {

    try {

        const response = await fetch("/reset", {
            method: "POST"
        });

        const result = await response.json();

        wordDisplay.textContent =
            result.word || "Belum ada kata";

    } catch (error) {

        console.error(error);

    }

}


// ==========================================
// EVENT BUTTON
// ==========================================

startBtn.addEventListener(
    "click",
    startCamera
);

stopBtn.addEventListener(
    "click",
    stopCamera
);

document.getElementById("backspaceBtn")
    .addEventListener("click", backspaceWord);

document.getElementById("resetBtn")
    .addEventListener("click", resetWord);


// ==========================================
// MATIKAN KAMERA SAAT HALAMAN DITUTUP
// ==========================================

window.addEventListener("beforeunload", () => {

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

    }

});
