# RGB Face Liveness & Biometric Office Access Control

An enterprise-grade, real-time RGB webcam office access control web application built exclusively with **pre-trained open-source Python libraries** (`deepface`, `opencv-python`, `flask`, `tf-keras`, `pandas`) — no custom model training required. Works out of the box on macOS, Windows, Linux, and mobile browsers (iPhone, iPad, Android).

---

## One-Line Quick Start (macOS / Linux — Zero Gatekeeper Prompts)

```bash
git clone https://github.com/Srijan-SI/rgb-face-liveness-access-control.git && cd rgb-face-liveness-access-control && bash scripts/run.sh
```

> **Windows:** Clone the repository and double-click `scripts\run.bat` (or run `scripts\run.bat` in Command Prompt).

`scripts/run.sh` and `scripts/run.bat` automatically create `venv/`, install `requirements.txt` if missing, pre-load pre-trained weights, launch the Flask server on **`0.0.0.0:5001`** (avoiding macOS AirPlay conflicts on port 5000), and open **http://127.0.0.1:5001** in your browser.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["Cross-Device Camera Sources"]
        HOST["Host Server Webcam<br/>/video_feed (MJPEG 30+ FPS)"]
        WEBRTC["Device Browser Camera<br/>iPhone / iPad / Android / Laptop<br/>WebRTC -> /api/analyze_frame"]
    end

    subgraph Pipeline["core/ Biometric Security Pipeline (Async Worker)"]
        DET["1. core/detector.py<br/>RetinaFace + EMA/Template Tracking<br/>+15% Head Padding"]
        SINGLE{"Single Face?"}
        LIVE["2. core/liveness.py<br/>MiniFASNet RGB Anti-Spoofing"]
        REAL{"is_real == True?"}
        SHARP["Laplacian Sharpness Gate"]
        REC["3. core/recognizer.py<br/>LAB-CLAHE + ArcFace 512-D<br/>cosine <= 0.54 & top-2 gap >= 0.10"]
        ADAPT["Adaptive Template Learning<br/>(Cap: 5 templates/user)"]
        LOG["4. core/logger.py<br/>15s Per-Person Cooldown -> access_log.csv"]
        SSE["GET /api/stream (SSE)<br/>Real-Time Dashboard Push"]
    end

    HOST --> DET
    WEBRTC --> DET
    DET --> SINGLE
    SINGLE -- "> 1 Face" --> B1["BLOCK: MULTIPLE PEOPLE DETECTED"]
    SINGLE -- "1 Face" --> LIVE
    LIVE --> REAL
    REAL -- "False" --> B2["BLOCK: SPOOF DETECTED"]
    REAL -- "True" --> SHARP
    SHARP --> REC
    REC -- "Exact Match" --> ADAPT --> LOG --> OK["ACCESS GRANTED"] --> SSE
    REC -- "Mismatch / Twin" --> B3["BLOCK: IMPOSTOR / TWIN MISMATCH"] --> SSE
```

---

## Repository Structure

```text
rgb-face-liveness-access-control/
├── app.py                     # Flask entry point, REST/WebRTC/MJPEG routes & server config
├── core/
│   ├── __init__.py            # Public exports
│   ├── config.py              # Centralized thresholds, camera defaults, security constants
│   ├── detector.py            # RetinaFace, +15% head padding, EMA+template tracking, motion wake-up, safe badges
│   ├── liveness.py            # MiniFASNet RGB anti-spoofing module
│   ├── recognizer.py          # LAB-CLAHE + ArcFace twin-safe matcher + adaptive templates + async engine
│   └── logger.py              # Thread-safe CSV audit logger with strict per-person 15s cooldown & export
├── templates/
│   └── index.html             # Executive biometric dashboard with offline screen & power toggle
├── static/
│   ├── css/style.css          # Dark-slate (#0F172A / #1E293B), emerald & rose UI theme (object-fit: contain)
│   └── js/app.js              # SSE EventSource telemetry, WebRTC/MJPEG controller, 1-click enrollment
├── scripts/
│   ├── run.sh                 # Zero-Gatekeeper macOS/Linux auto-setup & launch script
│   └── run.bat                # Windows one-click auto-setup & launch script
├── authorized_faces/          # Local face gallery (private photos ignored by Git)
│   └── .gitkeep
├── main.py                    # Optional terminal OpenCV CLI runner (uses core/)
├── register.py                # Optional terminal CLI enrollment script (uses core/)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key Security & Engineering Features

### 1. Four-Stage Biometric Security Pipeline
1. **Single-Person Entry Only (`core/detector.py`)** — Detects all faces with `RetinaFace`. If more than one person is in view (`len(detections) > 1`), entry is immediately blocked: `MULTIPLE PEOPLE DETECTED - ONE PERSON AT A TIME`.
2. **RGB Liveness / Anti-Spoofing (`core/liveness.py`)** — Runs pre-trained **MiniFASNet** (`Silent-Face-Anti-Spoofing`) on the untouched live RGB frame to block printed photos, phone screens, and video replays. If `is_real` is `False`, displays `SPOOF DETECTED - ACCESS DENIED` and skips face recognition completely.
3. **Register Once, Work Every Day — Lighting Invariance + Twin Safety (`core/recognizer.py`)**
   - **LAB-CLAHE Luminance Normalization**: Applies Contrast Limited Adaptive Histogram Equalization strictly on the CIE LAB luminance (`L`) channel of every aligned face crop before ArcFace embedding extraction so shadows, warm/cool lamps, and daylight shifts do not break recognition.
   - **Twin-Safe Thresholding (`<= 0.54` + Top-2 Gap `>= 0.10`)**: Recognizes authorized users across different days and outfits while rejecting identical twins or close lookalikes whose #1 and #2 distinct-person distances are separated by less than `0.10` (`IMPOSTOR / TWIN MISMATCH - ACCESS DENIED`).
   - **Adaptive Template Learning (Capped at 5 Templates/User)**: When an authorized employee passes with high liveness (`>= 0.95`) and a strong ArcFace match (`cosine <= 0.38`) under noticeably new room lighting, up to 2 additional reference snapshots (`adaptive_1.jpg`, `adaptive_2.jpg`) are automatically learned and indexed—improving daily accuracy with zero manual re-registration.
4. **Thread-Safe Audit Logging with 15-Second Per-Person Cooldown (`core/logger.py`)**
   - Logs `timestamp, name, distance_score, status` to `access_log.csv` with a **15-second per-person cooldown** (`--cooldown 15.0`) keyed strictly by individual identity:
     - Same employee remaining in view holds `ACCESS GRANTED` cleanly with a live countdown badge (`Door Unlocked — Cooldown: 14s` → `0s`) while suppressing duplicate CSV rows and terminal spam.
     - A different employee stepping in right after is evaluated immediately with zero delay—Person A's cooldown never blocks Person B.
   - Includes live search/filter and 1-click CSV download (`/api/logs/download`).

### 2. Efficiency, Smooth Tracking & Real-Time Controls
- **Motion / Face Proximity Wake-Up (~70% Idle CPU Savings)**: Uses lightweight `cv2.absdiff` on downscaled 160×120 grayscale frames; pauses heavy neural inference into `STANDBY - Awaiting Subject` after 3 seconds with no movement or face, waking instantaneously on motion.
- **Native Server-Sent Events (`GET /api/stream`)**: Pushes real-time biometric verdicts, live cooldown countdowns, and audit log updates over `text/event-stream` (`EventSource`) for zero-lag UI updates and instant disconnect detection.
- **Instant Offline Screen & One-Click Camera Power Toggle (`POST /api/camera/toggle`)**: Pressing `CTRL+C` or clicking **Turn Off Camera** immediately hides the video stream and shows a clean dark `WEBCAM IS OFF` screen (releasing the webcam hardware) and automatically reconnects when the server restarts.
- **Butter-Smooth 30+ FPS Video & Non-Clipping Overlays**: Async background inference (`--frame-skip 6` at `640x480`) paired with `SmoothBoxTracker` (quarter-res template tracking + EMA smoothing + `+15%` vertical head padding) and edge-clamped status/cosine badges rendered inside `object-fit: contain` viewports.

### 3. Cross-Device Camera Support (Mac, Windows, iPhone, iPad, Android)
- **Host Webcam Mode (`/video_feed`)**: Streams the host computer's webcam (`--camera 1` default on macOS with auto-fallback `[1, 0, 2]`).
- **This Device Camera Mode (WebRTC `getUserMedia`)**: Any phone, tablet, or laptop browser can switch directly to its own front camera—streaming frames to `POST /api/analyze_frame` and `POST /api/register_frame` with smooth 60 FPS client-side EMA canvas tracking.
  - *Note:* Mobile browsers require `localhost` or HTTPS to grant WebRTC camera permissions over Wi-Fi; over plain HTTP LAN, Host Webcam mode works immediately on all devices.

---

## Usage & CLI Options

### Web Dashboard (Recommended)

```bash
bash scripts/run.sh
# Or manually inside venv:
python app.py --host 0.0.0.0 --port 5001 --camera 1 --threshold 0.54 --margin 0.10 --frame-skip 6
```

Open **http://127.0.0.1:5001** (or the LAN URL printed in the terminal from your phone/tablet).

### REST & Streaming Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Renders the executive biometric security dashboard |
| `GET` | `/video_feed` | Live host webcam MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) |
| `GET` | `/api/stream` | Real-time Server-Sent Events (`text/event-stream`) pushing verdicts, cooldowns & logs |
| `GET` | `/api/status` | Snapshot JSON of latest verdict, liveness confidence, similarity %, cooldown & logs |
| `POST` | `/api/camera/toggle` | Powers off (releases hardware) or restarts the host webcam from the dashboard |
| `POST` | `/api/analyze_frame` | Analyzes a WebRTC camera frame from any mobile/desktop browser |
| `POST` | `/api/register_frame` | Enrolls a single live pose (`front`, `left`, `right`) from a WebRTC device camera |
| `POST` | `/api/register` | Enrolls via 3 uploaded photos or host webcam capture, then refreshes the CLAHE index |
| `GET` | `/api/users` | Lists enrolled employees, base angles, and adaptive template counts |
| `GET` | `/api/logs/download` | Downloads `access_log.csv` |

### Optional Terminal CLI Runners

```bash
# Enroll 3 angles (front, left, right) via terminal OpenCV window
python register.py --name "Jane Doe"

# Run standalone OpenCV terminal access control window
python main.py --camera 1 --threshold 0.54 --margin 0.10 --frame-skip 6
```

---

## Privacy & Git Safety

`.gitignore` excludes all private runtime data:
- `authorized_faces/*` (personal enrollment & adaptive photos plus `.npz`/`.pkl` embedding indices, preserving only `.gitkeep`)
- `access_log.csv`
- `venv/` and `__pycache__/`

---

## Open-Source Credits

- **[serengil/deepface](https://github.com/serengil/deepface)** — Open-source Python face recognition and anti-spoofing framework.
- **[ArcFace (InsightFace)](https://github.com/deepinsight/insightface)** — Additive Angular Margin Loss for Deep Face Recognition (Deng et al., CVPR 2019).
- **[RetinaFace](https://github.com/deepinsight/insightface/tree/master/detection/retinaface)** — Single-stage dense face localization in the wild (Deng et al., CVPR 2020).
- **[minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)** — Pre-trained MiniFASNet RGB face anti-spoofing models.
- **[OpenCV (`opencv-python`)](https://github.com/opencv/opencv-python)** — Real-time capture, LAB-CLAHE normalization, template tracking, and HUD rendering.
- **[Flask](https://github.com/pallets/flask)** — Lightweight WSGI web server powering the dashboard, MJPEG stream, and WebRTC APIs.
