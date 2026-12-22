# RGB Face Liveness & Biometric Office Access Control

An enterprise-grade, zero-photo RGB biometric access control platform built with pre-trained open-source computer vision models (`RetinaFace`, `MiniFASNet`, `ArcFace`) and a modular Flask / SQLAlchemy / Gunicorn backend. Designed for deterministic operation across local SQLite evaluation, centralized multi-user **PostgreSQL**, and containerized **IoT/Edge** deployments.

---

## Key Capabilities

- **Zero-Photo Privacy Architecture:** Raw enrollment and live frames are processed strictly in volatile memory (RAM) and discarded immediately after 512-D ArcFace vector extraction. No `.jpg` or `.png` facial images are ever written to disk.
- **Encryption at Rest (Optional):** Stored 512-D vectors in `face_embeddings` support authenticated Fernet symmetric encryption (`AES-128-CBC + HMAC-SHA256`) via `EMBEDDING_ENCRYPTION_KEY`.
- **Administrative API Authorization:** Privileged operations (`POST /api/register`, `POST /api/register_frame`, `DELETE /api/users/<folder>`, `GET /api/logs/export`) enforce constant-time `ADMIN_API_KEY` verification via `X-Admin-Key` / `Authorization: Bearer` headers.
- **Four-Stage Biometric Security Pipeline:**
  1. **Single-Person Enforcement (`RetinaFace`):** Immediately rejects frames containing more than one face (`MULTIPLE PEOPLE DETECTED - ONE PERSON AT A TIME`).
  2. **Passive RGB Anti-Spoofing (`MiniFASNet`):** Blocks printed photographs, mobile displays, and video replays (`SPOOF DETECTED - ACCESS DENIED`) before invoking recognition.
  3. **Illumination-Invariant Twin-Safe Recognition (`LAB-CLAHE` + `ArcFace`):** Enforces a `<= 0.54` cosine ceiling and a `>= 0.10` top-2 distinct-person separation margin (`IMPOSTOR / TWIN MISMATCH - ACCESS DENIED`), augmented by capped zero-photo Adaptive Template Learning (up to 5 vectors/user).
  4. **Isolated 15-Second Per-Person Cooldown & Relational Audit Trail:** Suppresses duplicate database writes for a verified subject remaining in frame (displaying a live UI countdown badge) without introducing delay when a different individual approaches.
- **Real-Time Performance & Cross-Device Transport:**
  - `MotionWakeDetector` (`cv2.absdiff`) suspends heavy inference into low-CPU `STANDBY` after 3s of stillness (~70% idle CPU reduction).
  - Asynchronous inference (`--frame-skip 6`) paired with `SmoothBoxTracker` (EMA + quarter-res template tracking + 15% vertical head padding) maintains 30+ FPS video delivery.
  - Native Server-Sent Events (`GET /api/stream`) provide zero-lag UI updates, instant `WEBCAM IS OFF` disconnect handling, one-click camera hardware power toggle (`POST /api/camera/toggle`), and dual camera modes (Host Server Webcam MJPEG and Cross-Device WebRTC).

---

## Repository Structure

```text
rgb-face-liveness-access-control/
├── app/
│   ├── __init__.py                # Flask application factory (create_app) & JSON error handlers
│   ├── config.py                  # Environment-driven Settings loader (.env via python-dotenv)
│   ├── api/
│   │   ├── auth.py                # Constant-time ADMIN_API_KEY authorization decorator
│   │   ├── routes.py              # Dashboard route, /api/health probe, /api/auth/verify
│   │   ├── stream.py              # /video_feed MJPEG, /api/stream SSE, camera toggle, WebRTC
│   │   └── users.py               # Protected zero-photo enrollment, user deletion, DB CSV export
│   ├── ml/
│   │   ├── detector.py            # RetinaFace, +15% padding, SmoothBoxTracker, MotionWakeDetector
│   │   ├── liveness.py            # MiniFASNet passive RGB anti-spoofing evaluator
│   │   ├── recognizer.py          # LAB-CLAHE + ArcFace matcher, adaptive vectors, input validation
│   │   ├── pipeline.py            # 4-gate real-time orchestrator & 15s per-person cooldown tracker
│   │   └── model_registry.py      # Explicit AI model manifest & cache verification
│   ├── db/
│   │   ├── crypto.py              # Fernet authenticated encryption at rest for 512-D embeddings
│   │   ├── database.py            # SQLAlchemy 2.x engine & session pool (SQLite / PostgreSQL)
│   │   └── models.py              # ORM schema: User, FaceEmbedding, AccessLog, DeviceNode
│   └── services/
│       └── access_service.py      # Service layer isolating HTTP routes from DB and ML internals
├── docs/
│   ├── ARCHITECTURE.md            # End-to-end architecture diagrams, model specs & threat model
│   └── OPERATIONS_AND_HANDOVER.md # Provisioning, PostgreSQL, Gunicorn/Docker & troubleshooting
├── models/
│   └── README.md                  # Pre-trained weight provenance & binary exclusion policy
├── static/                        # Responsive dark-slate CSS & SSE/WebRTC JS controller
├── templates/                     # Executive biometric dashboard template
├── scripts/
│   ├── run.sh                     # macOS/Linux environment bootstrap & launcher
│   ├── run.bat                    # Windows environment bootstrap & launcher
│   └── download_models.py         # Pre-fetches and verifies RetinaFace, MiniFASNet & ArcFace
├── tests/
│   └── test_security_and_api.py   # Automated security, zero-photo, adversarial & DB test suite
├── Dockerfile                     # Non-root Python 3.12 Slim Gunicorn container image
├── docker-compose.yml             # Multi-service orchestration (Gunicorn app + PostgreSQL 16)
├── wsgi.py                        # Production WSGI entry point (Gunicorn / Waitress)
├── app.py                         # Local development runner invoking create_app()
├── .env.example                   # Fully documented configuration & key-generation template
├── .gitignore                     # Strict exclusion of secrets, DBs, images & model binaries
└── requirements.txt               # Pinned production dependencies
```

---

## Quick Start

### Local Development (macOS / Linux)

```bash
git clone https://github.com/Srijan-SI/rgb-face-liveness-access-control.git && cd rgb-face-liveness-access-control && bash scripts/run.sh
```

The server binds `0.0.0.0:5001` and opens **http://127.0.0.1:5001**.

### Production WSGI (Gunicorn)

```bash
source venv/bin/activate
python scripts/download_models.py
gunicorn --workers 1 --threads 8 --timeout 120 --bind 0.0.0.0:5001 wsgi:app
```

### Containerized Production Stack (Docker Compose + PostgreSQL 16)

```bash
cp .env.example .env
# Populate SECRET_KEY, ADMIN_API_KEY, EMBEDDING_ENCRYPTION_KEY, and POSTGRES_PASSWORD in .env
docker compose up --build -d
```

---

## API Surface

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Executive biometric dashboard UI |
| `GET` | `/api/health` | Public | Readiness probe (DB dialect, encryption state, camera, model manifest) |
| `POST` | `/api/auth/verify` | Key | Validates operator `ADMIN_API_KEY` for dashboard session unlock |
| `GET` | `/video_feed` | Public | Host webcam MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) |
| `GET` | `/api/stream` | Public | Server-Sent Events (`text/event-stream`) pushing real-time telemetry & logs |
| `GET` | `/api/status` | Public | Snapshot JSON of live verdict, liveness, similarity %, cooldown & audit logs |
| `POST` | `/api/camera/toggle` | Public | Releases or re-initializes host webcam hardware |
| `POST` | `/api/analyze_frame` | Public | Verifies a WebRTC frame strictly in RAM |
| `GET` | `/api/users` | Public | Lists enrolled user profiles and stored vector counts |
| `POST` | `/api/register` | **`ADMIN_API_KEY`** | Zero-photo enrollment (3 uploaded images or host camera) |
| `POST` | `/api/register_frame` | **`ADMIN_API_KEY`** | Zero-photo single-angle enrollment from WebRTC camera |
| `DELETE` | `/api/users/<folder>` | **`ADMIN_API_KEY`** | Deletes user record and cascade-purges all stored embeddings |
| `GET` | `/api/logs/export` | **`ADMIN_API_KEY`** | Streams RFC-4180 CSV directly from SQLAlchemy `access_logs` |

---

## Documentation & Verification

- **System Architecture & Threat Model:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Operations, PostgreSQL & Handover Guide:** [docs/OPERATIONS_AND_HANDOVER.md](docs/OPERATIONS_AND_HANDOVER.md)
- **Model Governance:** [models/README.md](models/README.md)
- **Run Verification Suite:**
  ```bash
  source venv/bin/activate
  python -m unittest discover -s tests -v
  ```

---

## Open-Source Acknowledgments

- **[serengil/deepface](https://github.com/serengil/deepface)** — Face recognition and anti-spoofing inference framework.
- **[InsightFace (ArcFace & RetinaFace)](https://github.com/deepinsight/insightface)** — Pre-trained facial localization and angular-margin embedding models.
- **[minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)** — Pre-trained MiniFASNet passive RGB liveness models.
- **[OpenCV](https://github.com/opencv/opencv-python)**, **[Flask](https://github.com/pallets/flask)**, **[SQLAlchemy](https://www.sqlalchemy.org/)**, **[cryptography](https://cryptography.io/)**, and **[Gunicorn](https://gunicorn.org/)**.
