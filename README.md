# RGB Face Liveness & Biometric Office Access Control

A production-grade, real-time RGB webcam biometric access control platform built with **pre-trained open-source Python AI libraries** (`deepface`, `opencv-python`, `flask`, `tf-keras`, `pandas`, `SQLAlchemy`, `gunicorn`)—architected to scale cleanly from zero-config local SQLite development to multi-user **PostgreSQL** and distributed **IoT/Edge** deployments.

---

## One-Line Quick Start (macOS / Linux — Zero Gatekeeper Prompts)

```bash
git clone https://github.com/Srijan-SI/rgb-face-liveness-access-control.git && cd rgb-face-liveness-access-control && bash scripts/run.sh
```

> **Windows:** Clone the repository and run `scripts\run.bat`.

`scripts/run.sh` automatically copies `.env.example` → `.env` (if missing), creates `venv/`, installs `requirements.txt`, launches the server on **`0.0.0.0:5001`**, and opens **http://127.0.0.1:5001**.

---

## Production Architecture

```mermaid
flowchart LR
    subgraph Clients["Cross-Device Clients (Mac, Windows, iPhone, iPad, Android)"]
        UI["Executive Web Dashboard<br/>EventSource (/api/stream) + WebRTC"]
        HOST["Host Server Webcam<br/>/video_feed (30+ FPS MJPEG)"]
    end

    subgraph API["app/api/ (Flask Blueprints)"]
        R["routes.py<br/>/ & /api/health"]
        S["stream.py<br/>/video_feed, /api/stream (SSE)<br/>/api/camera/toggle, /api/analyze_frame"]
        U["users.py<br/>/api/users, /api/register<br/>/api/register_frame, /api/logs/download"]
    end

    subgraph SVC["app/services/access_service.py"]
        AS["AccessControlService<br/>HostCameraStreamManager + TelemetryBroadcaster"]
    end

    subgraph ML["app/ml/ (Biometric Pipeline)"]
        M["MotionWakeDetector<br/>cv2.absdiff (~70% Idle CPU Saved)"]
        D["detector.py<br/>RetinaFace + EMA/Template Tracking"]
        L["liveness.py<br/>MiniFASNet RGB Anti-Spoofing"]
        REC["recognizer.py<br/>LAB-CLAHE + ArcFace (<=0.54, gap>=0.10)<br/>Adaptive Learning (cap 5/user)"]
        P["pipeline.py<br/>15s Per-Person Cooldown Orchestrator"]
    end

    subgraph DB["app/db/ (SQLAlchemy 2.x ORM)"]
        ORM["User | FaceEmbedding | AccessLog | DeviceNode<br/>SQLite (local) <-> PostgreSQL (DATABASE_URL)"]
        CSV["access_log.csv Audit Mirror"]
    end

    UI <--> API
    HOST --> S
    API --> AS
    AS --> M --> D --> L --> REC --> P
    P --> ORM
    P --> CSV
```

---

## Repository Structure

```text
rgb-face-liveness-access-control/
├── app/
│   ├── __init__.py            # Flask app factory (create_app) & error handlers
│   ├── config.py              # Environment-driven Settings loader (.env via python-dotenv)
│   ├── api/
│   │   ├── routes.py          # Dashboard page & /api/health readiness probe
│   │   ├── stream.py          # /video_feed MJPEG, /api/stream SSE, /api/camera/toggle, WebRTC
│   │   └── users.py           # Hardened enrollment (/api/register, /api/register_frame), users, CSV export
│   ├── ml/
│   │   ├── detector.py        # RetinaFace + +15% head padding + EMA/template tracker + MotionWakeDetector
│   │   ├── liveness.py        # MiniFASNet RGB passive anti-spoofing
│   │   ├── recognizer.py      # ArcFace 512-D + LAB-CLAHE + twin-safe matcher + adaptive templates
│   │   ├── pipeline.py        # 4-rule real-time pipeline & strict 15s per-person cooldown tracker
│   │   └── model_registry.py  # Explicit manifest of AI models & auto-download cache checks
│   ├── db/
│   │   ├── database.py        # SQLAlchemy 2.x engine/sessions (SQLite default, PostgreSQL via DATABASE_URL)
│   │   └── models.py          # ORM models: User, FaceEmbedding, AccessLog, DeviceNode
│   └── services/
│       └── access_service.py  # Business logic decoupling Flask routes from DB & ML layers
├── models/
│   └── README.md              # Model manifest & why binaries are auto-fetched, never committed
├── static/
│   ├── css/style.css          # Dark-slate (#0F172A / #1E293B) responsive UI (object-fit: contain)
│   └── js/app.js              # SSE EventSource telemetry, offline screen, WebRTC & 1-click enrollment
├── templates/
│   └── index.html             # Executive biometric security dashboard
├── scripts/
│   ├── run.sh                 # Zero-Gatekeeper macOS/Linux auto-setup & launch script
│   ├── run.bat                # Windows one-click auto-setup & launch script
│   └── download_models.py     # Pre-fetches & verifies all AI model weights
├── tests/
│   └── test_security_and_api.py # Automated functional, cooldown, motion & adversarial input QA suite
├── authorized_faces/
│   └── .gitkeep               # Local face storage (all private photos gitignored)
├── wsgi.py                    # Production WSGI entry point (Gunicorn / Waitress)
├── app.py                     # Thin local runner calling create_app()
├── main.py                    # Optional standalone OpenCV CLI runner
├── register.py                # Optional standalone OpenCV CLI enrollment script
├── .env.example               # Safe environment template (no secrets)
├── .gitignore                 # Strict privacy & model-binary exclusions
├── requirements.txt           # Pinned production dependencies
└── README.md
```

---

## Core Security & Engineering Guarantees

1. **Single-Person Entry Only (`RetinaFace`)** — Immediately blocks entry (`MULTIPLE PEOPLE DETECTED - ONE PERSON AT A TIME`) whenever `len(faces) > 1`.
2. **Passive RGB Liveness (`MiniFASNet`)** — Blocks printed photos, phone/tablet screens, and video replays (`SPOOF DETECTED - ACCESS DENIED`) and skips face matching completely.
3. **Register Once, Work Every Day (`LAB-CLAHE` + `ArcFace` + Adaptive Learning)**
   - Applies CLAHE on the CIE LAB luminance channel before ArcFace embedding extraction for strong lighting/outfit invariance.
   - Enforces cosine distance `<= 0.54` AND strict top-2 distinct-person separation margin `>= 0.10` to reject identical twins and close lookalikes (`IMPOSTOR / TWIN MISMATCH - ACCESS DENIED`).
   - **Adaptive Template Learning** (capped at 5 templates/user) saves up to 2 extra lighting snapshots automatically when `liveness >= 0.95` and `cosine <= 0.38` under new illumination.
4. **Strict Per-Person 15-Second Cooldown** — Keyed strictly by individual identity:
   - Same person standing in view holds `ACCESS GRANTED` cleanly with a live UI badge (`Door Unlocked — Cooldown: 14s` → `0s`) while suppressing duplicate terminal prints and CSV/DB rows.
   - A different person stepping in front of the camera right after is verified immediately with zero cooldown delay.
5. **Efficiency & Resilience**
   - **Motion Proximity Wake-Up (`MotionWakeDetector`)**: Pauses heavy AI into `STANDBY - Awaiting Subject` after 3s with no motion or face (~70% idle CPU reduction), waking instantaneously on movement.
   - **Real-Time SSE (`/api/stream`)** + **Instant Offline Screen**: Zero-lag UI updates; on `CTRL+C` or camera power-off (`POST /api/camera/toggle`), immediately hides the video stream and shows a dark `WEBCAM IS OFF` screen, auto-reconnecting when the server returns.
   - **Input Hardening**: Enrollment strictly blocks path traversal (`../`), SQL injection, XSS payloads, oversized uploads (`413`), and corrupted images (`400`); all database queries use parameterized SQLAlchemy 2.x ORM statements.

---

## Configuration (`.env`) & PostgreSQL Scaling

Copy `.env.example` to `.env` and adjust any setting:

```bash
cp .env.example .env
```

### Scaling to Multi-User PostgreSQL

By default, `DATABASE_URL=sqlite:///access_control.db` requires zero setup. To scale to a centralized **PostgreSQL** database shared across multiple office doors / edge nodes:

1. Create a PostgreSQL database and user:
   ```sql
   CREATE DATABASE biometric_access;
   CREATE USER access_user WITH ENCRYPTED PASSWORD 'your-strong-password';
   GRANT ALL PRIVILEGES ON DATABASE biometric_access TO access_user;
   ```
2. Set `DATABASE_URL` and a unique `DEVICE_NODE_ID` per door in `.env`:
   ```env
   APP_ENV=production
   SECRET_KEY=<generate-via-python-secrets-token-hex-32>
   DATABASE_URL=postgresql+psycopg2://access_user:your-strong-password@db-host:5432/biometric_access
   DEVICE_NODE_ID=door-lobby-west
   DEVICE_LOCATION=West Lobby Turnstile
   ```
3. Tables (`users`, `face_embeddings`, `access_logs`, `device_nodes`) are initialized automatically on startup via SQLAlchemy.

---

## Production WSGI & IoT / Edge Deployment

### Pre-Fetch AI Weights (Offline / Container Build)

```bash
source venv/bin/activate
python scripts/download_models.py
```

### Run with Gunicorn (Production WSGI)

Use **1 worker with multiple threads** (`--workers 1 --threads 8`) so a single process holds exclusive access to the local webcam hardware while serving concurrent SSE, MJPEG, and REST clients smoothly:

```bash
gunicorn --workers 1 --threads 8 --bind 0.0.0.0:5001 wsgi:app
```

Check deployment readiness via the health probe:

```bash
curl http://127.0.0.1:5001/api/health
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Executive biometric security dashboard UI |
| `GET` | `/api/health` | Production healthcheck (database, device node, camera, model manifest) |
| `GET` | `/video_feed` | Live host webcam MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) |
| `GET` | `/api/stream` | Real-time Server-Sent Events (`text/event-stream`) telemetry stream |
| `GET` | `/api/status` | Snapshot JSON of latest verdict, liveness, similarity %, cooldown & logs |
| `POST` | `/api/camera/toggle` | Power off (release hardware) or restart the host webcam |
| `POST` | `/api/analyze_frame` | Verify a live WebRTC frame from iPhone, iPad, Android, Mac, or Windows |
| `POST` | `/api/register_frame` | Enroll one pose (`front`/`left`/`right`) from a WebRTC device camera |
| `POST` | `/api/register` | Enroll via 3 uploaded photos or host webcam capture |
| `GET` | `/api/users` | List enrolled employees, base angles, and adaptive template counts |
| `GET` | `/api/logs/download` | Download `access_log.csv` audit trail |

---

## Running Automated Verification Tests

```bash
source venv/bin/activate
python -m unittest discover -s tests -v
```

---

## Open-Source Credits

- **[serengil/deepface](https://github.com/serengil/deepface)** — Open-source Python face recognition & anti-spoofing framework.
- **[ArcFace (InsightFace)](https://github.com/deepinsight/insightface)** — Additive Angular Margin Loss for Deep Face Recognition (Deng et al., CVPR 2019).
- **[RetinaFace](https://github.com/deepinsight/insightface/tree/master/detection/retinaface)** — Single-stage dense face localization in the wild (Deng et al., CVPR 2020).
- **[minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)** — Pre-trained MiniFASNet RGB anti-spoofing models.
- **[OpenCV](https://github.com/opencv/opencv-python)**, **[Flask](https://github.com/pallets/flask)**, **[SQLAlchemy](https://www.sqlalchemy.org/)**, and **[Gunicorn](https://gunicorn.org/)**.
