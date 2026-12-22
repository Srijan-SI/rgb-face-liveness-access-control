# System Architecture Specification

## 1. Architectural Overview

The RGB Biometric Office Access Control platform implements a real-time, privacy-preserving physical access verification service using pre-trained open-source neural networks and standard RGB camera sensors. The system enforces **zero-photo persistence**: raw video frames and enrollment images exist strictly in volatile memory (RAM) for the duration of feature extraction and are discarded immediately once 512-dimensional ArcFace embeddings are computed and stored (optionally Fernet-encrypted at rest) in a relational database.

The architecture follows a strict layered separation of concerns:

| Layer | Package | Responsibility |
| --- | --- | --- |
| **HTTP / Transport** | `app/api/` | Flask blueprints (`routes.py`, `stream.py`, `users.py`) and constant-time `ADMIN_API_KEY` authorization (`auth.py`). Performs request parsing and delegates all domain logic to the service layer. |
| **Application Service** | `app/services/` | `AccessControlService`, `HostCameraStreamManager`, and `TelemetryBroadcaster`. Coordinates webcam lifecycle, SSE pub/sub, zero-photo enrollment, user deletion, and transactional persistence. |
| **Biometric ML Pipeline** | `app/ml/` | `MotionWakeDetector`, `RetinaFace` localization (`detector.py`), `MiniFASNet` passive RGB liveness (`liveness.py`), `LAB-CLAHE` + `ArcFace` twin-safe recognition (`recognizer.py`), `BiometricPipeline` with 15s per-person cooldown (`pipeline.py`), and `model_registry.py`. |
| **Persistence & Cryptography** | `app/db/` | SQLAlchemy 2.x ORM (`User`, `FaceEmbedding`, `AccessLog`, `DeviceNode`), dialect-normalized connection pooling (`database.py`), and Fernet symmetric encryption at rest (`crypto.py`). |
| **Configuration** | `app/config.py` | Environment-variable loader (`python-dotenv`) encapsulating all secrets, thresholds, and runtime parameters in `Settings`. |

---

## 2. End-to-End Processing Pipeline

### 2.1 Mermaid System Diagram

```mermaid
flowchart LR
    subgraph Input["1. Video Acquisition"]
        CAM["Host Webcam (30+ FPS)<br/>or Browser WebRTC Stream"]
    end

    subgraph Gate0["2. Motion Proximity Gate"]
        MW["MotionWakeDetector<br/>cv2.absdiff (160x120 gray)<br/>Idle >= 3s -> STANDBY"]
    end

    subgraph Gate1["3. Localization & Tracking"]
        RF["RetinaFace Detector<br/>640x480 Inference + 15% Head Pad<br/>SmoothBoxTracker (EMA + Template)"]
        MULTI{"len(faces) == 1?"}
    end

    subgraph Gate2["4. Passive RGB Anti-Spoofing"]
        FAS["MiniFASNet (Silent-Face-Anti-Spoofing)<br/>Untouched RGB Texture Inspection"]
        REAL{"is_real == True?"}
    end

    subgraph Gate3["5. Recognition & Twin Separation"]
        SHARP["Laplacian Sharpness Gate (>= 30.0)"]
        CLAHE["CIE LAB-CLAHE Luminance Normalization"]
        ARC["ArcFace ResNet-100 (512-D Unit Vector)<br/>cosine <= 0.54 AND top-2 gap >= 0.10"]
        ADAPT["Zero-Photo Adaptive Template<br/>liveness >= 0.95 & cosine <= 0.38<br/>(Cap: 5 Vectors/User)"]
    end

    subgraph Persist["6. Encrypted Relational Storage"]
        CIPHER["EmbeddingCipher (Fernet AES-128-CBC + HMAC-SHA256)"]
        DB["SQLAlchemy 2.x<br/>SQLite (Local) / PostgreSQL (Production)<br/>User | FaceEmbedding | AccessLog | DeviceNode"]
    end

    subgraph Serve["7. WSGI & Real-Time UI"]
        WSGI["Flask / Gunicorn WSGI<br/>/video_feed (MJPEG) + /api/stream (SSE)"]
        DASH["Executive Biometric Dashboard<br/>Live Verdict, Cooldown, Admin Auth, CSV Export"]
    end

    CAM --> MW
    MW -- "Idle >= 3s" --> WSGI
    MW -- "Active / Woke" --> RF
    RF --> MULTI
    MULTI -- "> 1 Face" --> B1["DENY: MULTIPLE PEOPLE DETECTED"] --> WSGI
    MULTI -- "1 Face" --> FAS --> REAL
    REAL -- "False" --> B2["DENY: SPOOF DETECTED"] --> WSGI
    REAL -- "True" --> SHARP --> CLAHE --> ARC
    ARC -- "Mismatch / Twin" --> B3["DENY: IMPOSTOR / TWIN MISMATCH"] --> WSGI
    ARC -- "Verified Match" --> ADAPT --> CIPHER --> DB
    ARC -- "15s Per-Person Cooldown" --> DB
    DB --> WSGI --> DASH
```

### 2.2 ASCII Pipeline Reference

```text
[RGB Camera / WebRTC]
        |
        v
[MotionWakeDetector] --(no motion & no face >= 3.0s)--> [STANDBY (~70% CPU Saved)]
        | (motion detected or active face)
        v
[RetinaFace @ 640x480] + [SmoothBoxTracker (EMA + 15% Vertical Padding)]
        |
        +-- len(faces) > 1 ---------> [BLOCK: MULTIPLE PEOPLE DETECTED]
        |
        v (single face)
[MiniFASNet Passive RGB Liveness]
        |
        +-- is_real == False -------> [BLOCK: SPOOF DETECTED (Matching Skipped)]
        |
        v (is_real == True)
[Laplacian Sharpness Gate >= 30.0] --(blurry)--> [HOLD STILL - FOCUSING]
        | (sharp)
        v
[CIE LAB-CLAHE Luminance Normalization] -> [ArcFace 512-D Unit Vector]
        |
        v
[Encrypted DB Embeddings (RAM Gallery): cosine <= 0.54 AND top2_gap >= 0.10]
        |
        +-- fail -------------------> [BLOCK: IMPOSTOR / TWIN MISMATCH]
        |
        v (pass)
[Per-Person 15s Cooldown] -> [Zero-Photo Adaptive Vector (if live>=0.95 & cos<=0.38)]
        |
        v
[SQLAlchemy AccessLog (SQLite/PostgreSQL)] -> [Flask/Gunicorn SSE /api/stream] -> [Web Dashboard]
```

---

## 3. Model Specifications & Threshold Rationale

| Component | Model | Architecture / Output | Decision Boundary | Engineering Rationale |
| --- | --- | --- | --- | --- |
| **Face Detector** | RetinaFace | Single-stage dense landmark localization (`retina-face`) | `len(faces) == 1`; min `75x75` px | Prevents tailgating by enforcing strict single-subject entry and supplies five-point landmark alignment for ArcFace. |
| **Passive Liveness** | MiniFASNet | Multi-scale CNN (`MiniFASNetV2` + `MiniFASNetV1SE`) | `is_real is True` (fail-closed) | Analyzes frequency-domain RGB cues (screen moire, paper reflection, depth boundary distortion) without requiring IR or structured-light hardware. Evaluated strictly on the untouched RGB frame before CLAHE. |
| **Feature Extractor** | ArcFace | ResNet-100 trained with Additive Angular Margin Loss; 512-D L2-normalized vector | Best-template cosine `<= 0.54`; distinct-person gap `>= 0.10` | DeepFace's unconstrained default (`0.68`) permits false accepts between identical twins. Pairing LAB-CLAHE normalization with a `0.54` ceiling maintains robustness across daily illumination and attire changes while the `0.10` top-2 margin rejects ambiguous twin or lookalike matches. |
| **Focus Gate** | Laplacian Variance | 2nd-order spatial derivative variance on grayscale face crop | `>= 30.0` (live), `>= 40.0` (enrollment) | Prevents motion-blurred transition frames during entry from generating spurious impostor alerts or degraded enrollment vectors. |
| **Adaptive Learning** | Vector-Only Gallery Expansion | In-RAM + DB `FaceEmbedding` append | `liveness >= 0.95`, `cosine <= 0.38`, `LAB_L_delta >= 12.0`, cap `5` vectors/user | Captures genuine illumination variance (e.g., morning sunlight vs. overhead fluorescent lighting) across up to 2 extra vectors per employee while preserving zero-photo privacy and preventing gallery drift. |

---

## 4. Relational Schema & Encryption at Rest

All persistent state resides in four relational tables defined in `app/db/models.py`:

- **`users`**: Canonical employee records (`id`, `folder_name`, `display_name`, `is_active`, `created_at`, `updated_at`).
- **`face_embeddings`**: Zero-photo biometric vectors linked via `user_id` (`ON DELETE CASCADE`), storing `angle` (`front`, `left`, `right`, `adaptive_1`, `adaptive_2`), logical `image_rel_path` key (`<folder>/<angle>`), `embedding_json` (JSON 512-D array or `fernet:<token>` ciphertext), `mean_luminance`, and `is_adaptive`.
- **`device_nodes`**: Edge terminal registry (`node_id`, `location`, `camera_source`, `status`, `last_heartbeat_at`) enabling centralized multi-door PostgreSQL deployments.
- **`access_logs`**: Immutable access audit records (`user_id`, `device_node_id`, `person_name`, `distance_score`, `liveness_score`, `status`, `created_at`) exported on demand via `GET /api/logs/export`.

When `EMBEDDING_ENCRYPTION_KEY` is configured in `.env`, `EmbeddingCipher` (`app/db/crypto.py`) encrypts every serialized vector with **Fernet (AES-128-CBC with PKCS7 padding and HMAC-SHA256 authentication)** prior to SQL `INSERT`/`UPDATE` and decrypts vectors into RAM exclusively during gallery hydration.

---

## 5. Security Controls & Threat Mitigation

| Threat Vector | Mitigation Implemented |
| --- | --- |
| **Presentation Attacks (Photos / Phone Screens / Video Replays)** | MiniFASNet evaluated on untouched RGB frame prior to recognition; any non-True verdict immediately short-circuits ArcFace. |
| **Tailgating / Multi-Subject Spoofing** | RetinaFace multiplicity gate (`len(faces) > 1`) blocks entry immediately before liveness or recognition. |
| **Identical Twins & Close Lookalikes** | Strict `<= 0.54` cosine ceiling combined with mandatory `>= 0.10` top-2 distinct-person separation margin. |
| **Biometric Image Leakage on Compromise** | Zero-photo architecture: raw frames are processed strictly in RAM and never written to disk; stored vectors support Fernet encryption at rest. |
| **Unauthorized Enrollment / Deletion / Log Exfiltration** | `ADMIN_API_KEY` validated via constant-time `hmac.compare_digest` on `POST /api/register`, `POST /api/register_frame`, `DELETE /api/users/<folder>`, and `GET /api/logs/export`. Fails closed in `APP_ENV=production` if unset. |
| **Path Traversal, SQL Injection, XSS, DoS Uploads** | Strict allow-list regex (`validate_and_sanitize_name`), parameterized SQLAlchemy 2.x queries, HTML escaping in frontend rendering, `MAX_CONTENT_LENGTH` (`413`), and non-verbose `500` error handlers. |
