# Operations, Deployment & Engineering Handover Manual

## 1. Prerequisites & Local Environment Provisioning

### System Requirements
- **Python**: 3.10 – 3.13 (64-bit; macOS Apple Silicon / Intel, Linux x86_64/ARM64, Windows 10/11)
- **Camera**: Standard USB/built-in RGB webcam (or browser WebRTC front camera over `localhost`/HTTPS)
- **Database**: Local SQLite (bundled with Python) for standalone evaluation; PostgreSQL 15+ for multi-node production deployments

### Automated Bootstrap (macOS / Linux)
```bash
git clone https://github.com/Srijan-SI/rgb-face-liveness-access-control.git
cd rgb-face-liveness-access-control
bash scripts/run.sh
```

### Automated Bootstrap (Windows)
```bat
git clone https://github.com/Srijan-SI/rgb-face-liveness-access-control.git
cd rgb-face-liveness-access-control
scripts\run.bat
```

### Manual Virtual Environment Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python scripts/download_models.py
python app.py
```

---

## 2. Cryptographic Key & `.env` Security Configuration

All secrets and operational thresholds are loaded exclusively from `.env` via `app/config.py`. Before deploying to a shared host or production server, generate unique cryptographic secrets:

```bash
# 1. Flask SECRET_KEY (64-char hex)
python3 -c "import secrets; print(secrets.token_hex(32))"

# 2. Administrative API Key (ADMIN_API_KEY)
python3 -c "import secrets; print(secrets.token_urlsafe(32))"

# 3. Embedding Encryption Key (Fernet AES-128-CBC + HMAC-SHA256)
python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Populate `.env`:
```env
APP_ENV=production
SECRET_KEY=<generated-secret-key>
ADMIN_API_KEY=<generated-admin-api-key>
EMBEDDING_ENCRYPTION_KEY=<generated-fernet-key>
DATABASE_URL=postgresql+psycopg2://access_user:<db-password>@postgres:5432/biometric_access
DEVICE_NODE_ID=door-main-lobby
DEVICE_LOCATION=Main Lobby Turnstile
```

> **Key Rotation & Backup Notice:** Store `EMBEDDING_ENCRYPTION_KEY` in an enterprise secrets manager (e.g., AWS Secrets Manager, HashiCorp Vault, or GCP Secret Manager). Losing this key renders encrypted `face_embeddings` rows unrecoverable and requires re-enrollment of personnel.

---

## 3. PostgreSQL Migration & Multi-Node IoT Scaling

By default, `DATABASE_URL=sqlite:///access_control.db` stores users, vectors, device heartbeats, and audit logs locally. To migrate to centralized PostgreSQL:

1. Provision the PostgreSQL database and dedicated least-privilege role:
   ```sql
   CREATE DATABASE biometric_access;
   CREATE USER access_user WITH ENCRYPTED PASSWORD 'strong-random-password';
   GRANT ALL PRIVILEGES ON DATABASE biometric_access TO access_user;
   ```
2. Set `DATABASE_URL=postgresql+psycopg2://access_user:<password>@<host>:5432/biometric_access` in `.env` on each edge terminal.
3. Assign a unique `DEVICE_NODE_ID` and `DEVICE_LOCATION` per physical entrance in each node's `.env`.
4. Launch the application (`wsgi.py` or `app.py`). SQLAlchemy (`DatabaseManager.init_db()`) creates `users`, `face_embeddings`, `device_nodes`, and `access_logs` idempotently.
5. Verify database connectivity and dialect via the health probe:
   ```bash
   curl -s http://127.0.0.1:5001/api/health
   ```

---

## 4. Production Deployment (Gunicorn WSGI & Docker Compose)

### 4.1 Direct Gunicorn WSGI Deployment
Always run Gunicorn with **`--workers 1 --threads 8`** when attached to a local USB/built-in webcam. Multiple OS worker processes compete for exclusive OpenCV hardware handles, whereas a single multithreaded process shares one `HostCameraStreamManager` cleanly across concurrent SSE, MJPEG, and REST clients:

```bash
source venv/bin/activate
python scripts/download_models.py
gunicorn --workers 1 --threads 8 --timeout 120 --bind 0.0.0.0:5001 wsgi:app
```

### 4.2 Containerized Deployment (`Dockerfile` + `docker-compose.yml`)
```bash
# 1. Configure production .env (SECRET_KEY, ADMIN_API_KEY, EMBEDDING_ENCRYPTION_KEY, POSTGRES_PASSWORD)
cp .env.example .env

# 2. Build and launch PostgreSQL + Biometric Access Control service
docker compose up --build -d

# 3. Inspect readiness healthcheck
docker compose ps
curl -s http://127.0.0.1:5001/api/health
```

- **Linux Edge USB Camera Passthrough:** Uncomment the `devices: ["/dev/video0:/dev/video0"]` section in `docker-compose.yml` and set `CAMERA_INDEX=0` in `.env`.
- **Cross-Device WebRTC Mode (TLS Required on LAN):** Mobile Safari/Chrome require a secure context (`https://` or `http://localhost`) for `navigator.mediaDevices.getUserMedia`. Place Nginx, Caddy, or Traefik in front of port `5001` with TLS termination (disabling proxy buffering on `/api/stream` and `/video_feed`).

---

## 5. Administrative Workflows (Zero-Photo Operations)

All mutating and sensitive administrative endpoints require `X-Admin-Key: <ADMIN_API_KEY>` (or `Authorization: Bearer <ADMIN_API_KEY>`):

1. **Dashboard Operator Unlock:** Click **Unlock Admin** in the header bar and enter `ADMIN_API_KEY` (held strictly in browser `sessionStorage`, never written to DOM or disk).
2. **Guided 3-Angle Enrollment (`POST /api/register` / `POST /api/register_frame`):** Click **+ Enroll Employee**, enter full name, and run the 5-second Front/Left/Right capture (or upload 3 reference images). Images are validated and converted to 512-D vectors strictly in RAM; zero image files are persisted.
3. **User Revocation (`DELETE /api/users/<folder_name>`):** Click **Remove** beside an employee in **Enrolled Vector Profiles** (or send an authenticated `DELETE` request). SQLAlchemy cascade-deletes all base and adaptive `FaceEmbedding` rows and immediately evicts the user from RAM.
4. **Database CSV Audit Export (`GET /api/logs/export`):** Click **Export CSV** in the Audit Log card or run:
   ```bash
   curl -H "X-Admin-Key: $ADMIN_API_KEY" http://127.0.0.1:5001/api/logs/export -o biometric_audit_logs.csv
   ```

---

## 6. Operational Troubleshooting Matrix

| Symptom | Root Cause | Resolution |
| --- | --- | --- |
| **Port 5000 / 5001 already in use** | macOS AirPlay Receiver occupies port `5000`, or a prior instance is active on `5001`. | Default port is `5001`. Override `PORT` in `.env` or terminate the stale process. |
| **Wrong webcam opened on macOS** | iPhone Continuity Camera takes OpenCV index `0`, shifting MacBook built-in camera to index `1`. | Keep `CAMERA_INDEX=1` (automatic fallback probes `[1, 0, 2]`). |
| **`401 Unauthorized` / `403 Forbidden` on Enrollment or CSV Export** | Missing or mismatched `X-Admin-Key` header against `.env` `ADMIN_API_KEY`. | Unlock Admin Mode in the dashboard header with the exact `ADMIN_API_KEY` value from `.env`. |
| **WebRTC "This Device Camera" fails on mobile LAN IP** | Mobile browsers block `getUserMedia` over non-localhost plain `http://`. | Use **Host Webcam** mode over plain HTTP LAN, or terminate HTTPS via a reverse proxy (Caddy/Nginx). |
| **Startup fails with `Invalid EMBEDDING_ENCRYPTION_KEY`** | Malformed Fernet key string in `.env`. | Regenerate a valid URL-safe base64 32-byte key via `Fernet.generate_key()` and update `.env`. |
| **Dashboard shows `WEBCAM IS OFF — Server Disconnected`** | Backend process exited (`CTRL+C`) or container restarted. | Restart `app.py` / Gunicorn; the dashboard `EventSource` reconnects automatically and restores the live feed. |
| **Legitimate user rejected under dim lighting** | Face sharpness dropped below `MIN_FACE_SHARPNESS` (`30.0`) or cosine exceeded `0.54`. | Improve ambient frontal lighting; allow Adaptive Template Learning (`ADAPTIVE_LEARNING_ENABLED=true`) to store up to 2 extra vectors in varied lighting. |
| **High idle CPU usage** | Constant background motion preventing `MotionWakeDetector` standby. | Increase `MOTION_MIN_RATIO` slightly (e.g., `0.015`) or adjust `IDLE_STANDBY_SEC` in `.env`. |
