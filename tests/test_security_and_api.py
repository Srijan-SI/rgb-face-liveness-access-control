"""
Module Purpose:
    Comprehensive automated functional, zero-photo privacy, administrative
    authorization, encryption-at-rest, adversarial input, PostgreSQL schema,
    container syntax, and documentation-hygiene verification suite.

Invoked By:
    `python -m unittest discover -s tests -v`.

Dependencies & Data Flow:
    Instantiates isolated `create_app(..., start_hardware=False)` instances
    backed by ephemeral SQLite databases with Fernet encryption and
    `ADMIN_API_KEY` enabled, validating every HTTP route, security gate, and
    persistence guarantee without requiring physical camera hardware.

Configurable Parameters:
    Uses explicit test `Settings.from_env(...)` overrides (`ADMIN_API_KEY`,
    `EMBEDDING_ENCRYPTION_KEY`, `DATABASE_URL`, `MAX_UPLOAD_MB=1`).
"""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app import Settings, create_app
from app.config import (
    MSG_CAMERA_OFF,
    MSG_MULTIPLE_PEOPLE,
    MSG_SPOOF_DETECTED,
    PROJECT_ROOT,
    normalize_database_url,
)
from app.db.crypto import ENCRYPTED_PREFIX
from app.db.models import AccessLog, Base, DeviceNode, FaceEmbedding, User
from app.ml.detector import FaceDetection, MotionWakeDetector, draw_box_badge
from app.ml.pipeline import AccessDecision, PerPersonCooldownTracker
from app.ml.recognizer import (
    FaceRecognizer,
    TemplateRecord,
    apply_clahe_luminance,
    validate_and_sanitize_name,
)


def _make_sample_jpeg(width: int = 320, height: int = 240) -> bytes:
    """Create a synthetic high-entropy JPEG byte buffer strictly in RAM."""
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic JPEG test frame.")
    return buf.tobytes()


class TestEnterpriseSecurityAndAPI(unittest.TestCase):
    """End-to-end zero-photo, authorization, adversarial, DB, and container QA suite."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.sqlite_path = self.tmp_path / "test_access.db"
        self.admin_key = "test-admin-secret-key-987654321"
        self.fernet_key = Fernet.generate_key().decode("ascii")

        self.settings = Settings.from_env(
            app_env="testing",
            admin_api_key=self.admin_key,
            embedding_encryption_key=self.fernet_key,
            database_url=f"sqlite:///{self.sqlite_path.as_posix()}",
            cooldown_sec=15.0,
            max_upload_mb=1,
        )
        self.flask_app = create_app(settings=self.settings, start_hardware=False)
        self.client = self.flask_app.test_client()
        self.service = self.flask_app.extensions["access_service"]
        self.auth_headers = {"X-Admin-Key": self.admin_key}

    def tearDown(self) -> None:
        self.service.shutdown()
        self._tmpdir.cleanup()

    def _fake_detection(self) -> FaceDetection:
        rng = np.random.default_rng(11)
        crop = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
        return FaceDetection(
            box=(90, 70, 140, 260),
            raw_box=(100, 100, 120, 200),
            infer_box=(100, 100, 120, 200),
            aligned_face_bgr=crop,
            confidence=0.99,
            is_real=True,
            antispoof_score=0.98,
        )

    # ------------------------------------------------------------------
    # 1. Core API Endpoints: /api/health, /api/users, /api/stream, /api/camera/toggle
    # ------------------------------------------------------------------
    def test_health_dashboard_and_auth_verify(self) -> None:
        r_index = self.client.get("/")
        self.assertEqual(r_index.status_code, 200)
        html = r_index.get_data(as_text=True)
        self.assertIn("/static/css/style.css", html)
        self.assertIn("/static/js/app.js", html)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        payload = r_health.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["storage_mode"], "zero-photo-embeddings-only")
        self.assertTrue(payload["encryption_at_rest"])
        self.assertTrue(payload["admin_auth_enabled"])
        self.assertTrue(payload["database"]["connected"])
        self.assertEqual(
            {m["key"] for m in payload["models"]},
            {"detector", "liveness", "recognizer"},
        )

        # Operator key verification endpoint
        self.assertEqual(self.client.post("/api/auth/verify", json={}).status_code, 401)
        self.assertEqual(
            self.client.post("/api/auth/verify", json={"api_key": "wrong-key"}).status_code,
            403,
        )
        r_ok = self.client.post("/api/auth/verify", headers=self.auth_headers)
        self.assertEqual(r_ok.status_code, 200)
        self.assertTrue(r_ok.get_json()["authenticated"])

    def test_sse_stream_users_and_camera_toggle(self) -> None:
        self.service.worker.set_decision(
            AccessDecision(
                status_text="ACCESS GRANTED - Welcome Jane Doe",
                state="granted",
                color_bgr=(16, 185, 129),
                granted=True,
                matched_name="Jane Doe",
                distance_score=0.26,
                similarity_pct=74.0,
                liveness_verdict="REAL",
                antispoof_score=0.98,
                cooldown_remaining_sec=15.0,
            )
        )
        r_sse = self.client.get("/api/stream")
        self.assertEqual(r_sse.status_code, 200)
        self.assertIn("text/event-stream", r_sse.content_type)
        chunk = next(r_sse.response).decode("utf-8")
        r_sse.close()

        self.assertTrue(chunk.startswith("data: "))
        sse_data = json.loads(chunk[len("data: ") :].strip())
        self.assertTrue(sse_data["granted"])
        self.assertEqual(sse_data["name"], "Jane Doe")
        self.assertTrue(sse_data["encryption_at_rest"])

        r_users = self.client.get("/api/users")
        self.assertEqual(r_users.status_code, 200)
        self.assertEqual(r_users.get_json()["count"], 0)

        # Camera power toggle + missing hardware graceful handling
        r_off = self.client.post("/api/camera/toggle", json={"enabled": False})
        self.assertEqual(r_off.status_code, 200)
        self.assertEqual(self.service.worker.latest_decision.status_text, MSG_CAMERA_OFF)

        with patch("app.services.access_service.open_webcam", return_value=(None, None)):
            r_on = self.client.post("/api/camera/toggle", json={"enabled": True})
            self.assertEqual(r_on.status_code, 200)
            self.assertFalse(r_on.get_json()["camera_online"])

        self.assertEqual(
            self.client.post("/api/camera/toggle", json={"enabled": "invalid"}).status_code,
            400,
        )

    # ------------------------------------------------------------------
    # 2. Zero-Photo Storage & Fernet Encryption-at-Rest Enforcement
    # ------------------------------------------------------------------
    def test_zero_photo_enrollment_encryption_and_deletion(self) -> None:
        jpg = _make_sample_jpeg()
        unit_vec = np.zeros(512, dtype=np.float32)
        unit_vec[0] = 1.0
        fake_det = self._fake_detection()

        with (
            patch(
                "app.services.access_service.validate_frame_for_registration",
                return_value=(True, "OK", fake_det),
            ),
            patch(
                "app.services.access_service.extract_arcface_embedding",
                return_value=unit_vec,
            ),
        ):
            r_enroll = self.client.post(
                "/api/register",
                headers=self.auth_headers,
                data={
                    "name": "Alice ZeroPhoto",
                    "front": (io.BytesIO(jpg), "front.jpg"),
                    "left": (io.BytesIO(jpg), "left.jpg"),
                    "right": (io.BytesIO(jpg), "right.jpg"),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(r_enroll.status_code, 201, r_enroll.get_json())
            self.assertEqual(r_enroll.get_json()["storage_mode"], "zero-photo-embeddings-only")

        # Assert ZERO image files were written anywhere in tmp_path or repository
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        tmp_images = [p for p in self.tmp_path.rglob("*") if p.suffix.lower() in image_exts]
        self.assertEqual(tmp_images, [], f"Zero-photo violated in tmp_path: {tmp_images}")

        repo_images = [
            p
            for p in PROJECT_ROOT.rglob("*")
            if p.is_file()
            and "venv" not in p.parts
            and ".git" not in p.parts
            and p.suffix.lower() in image_exts
        ]
        self.assertEqual(repo_images, [], f"Zero-photo violated in repo: {repo_images}")

        # Assert embeddings exist in SQLAlchemy AND are Fernet-encrypted at rest
        with self.service.db.session_scope() as session:
            rows = session.execute(select(FaceEmbedding)).scalars().all()
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertTrue(
                    row.embedding_json.startswith(ENCRYPTED_PREFIX),
                    "Stored embedding must be Fernet-encrypted at rest",
                )
                self.assertNotIn("1.0", row.embedding_json)

        # Assert hydration decrypts cleanly back into RAM
        hydrated = self.service.hydrate_embeddings_from_db()
        self.assertEqual(hydrated, 3)

        # Assert adaptive template learning also persists encrypted vectors with ZERO image files
        bright_crop = np.full((112, 112, 3), 240, dtype=np.uint8)
        learned = self.service.pipeline.recognizer.maybe_create_adaptive_template(
            folder="Alice_ZeroPhoto",
            display_name="Alice ZeroPhoto",
            aligned_face_bgr=bright_crop,
            embedding=unit_vec,
            liveness_score=0.98,
            cosine_dist=0.12,
        )
        self.assertIsNotNone(learned)
        self.service._persist_single_template(learned)
        with self.service.db.session_scope() as session:
            all_rows = session.execute(select(FaceEmbedding)).scalars().all()
            self.assertEqual(len(all_rows), 4)
            adaptive_rows = [r for r in all_rows if r.is_adaptive]
            self.assertEqual(len(adaptive_rows), 1)
            self.assertTrue(adaptive_rows[0].embedding_json.startswith(ENCRYPTED_PREFIX))
        tmp_images_after_adaptive = [
            p for p in self.tmp_path.rglob("*") if p.suffix.lower() in image_exts
        ]
        self.assertEqual(tmp_images_after_adaptive, [])

        # Assert authorized user deletion purges User + cascading FaceEmbeddings
        r_del = self.client.delete(
            "/api/users/Alice_ZeroPhoto", headers=self.auth_headers
        )
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(self.client.get("/api/users").get_json()["count"], 0)
        self.assertFalse(self.service.pipeline.recognizer.has_templates())

    # ------------------------------------------------------------------
    # 3. Administrative Authorization Enforcement (401 / 403 / Fail-Closed)
    # ------------------------------------------------------------------
    def test_admin_authorization_enforced_on_protected_endpoints(self) -> None:
        jpg = _make_sample_jpeg()
        b64 = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")

        # Missing ADMIN_API_KEY -> 401 Unauthorized on all protected routes
        self.assertEqual(
            self.client.post("/api/register", json={"name": "Alice"}).status_code, 401
        )
        self.assertEqual(
            self.client.post(
                "/api/register_frame",
                json={"name": "Alice", "angle": "front", "image": b64},
            ).status_code,
            401,
        )
        self.assertEqual(self.client.delete("/api/users/Alice").status_code, 401)
        self.assertEqual(self.client.get("/api/logs/export").status_code, 401)

        # Invalid ADMIN_API_KEY -> 403 Forbidden on all protected routes
        bad_hdr = {"X-Admin-Key": "wrong-operator-key"}
        self.assertEqual(
            self.client.post(
                "/api/register", headers=bad_hdr, json={"name": "Alice"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/api/register_frame",
                headers=bad_hdr,
                json={"name": "Alice", "angle": "front", "image": b64},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.delete("/api/users/Alice", headers=bad_hdr).status_code, 403
        )
        self.assertEqual(
            self.client.get("/api/logs/export", headers=bad_hdr).status_code, 403
        )

        # Valid Authorization: Bearer <key> streams CSV directly from SQLAlchemy
        self.service._persist_grant_event("Jane Doe", None, 0.2345, 0.98)
        r_exp = self.client.get(
            "/api/logs/export", headers={"Authorization": f"Bearer {self.admin_key}"}
        )
        self.assertEqual(r_exp.status_code, 200)
        self.assertIn("text/csv", r_exp.content_type)
        csv_body = r_exp.get_data(as_text=True)
        self.assertIn("timestamp,name,distance_score,liveness_score,status", csv_body)
        self.assertIn("Jane Doe,0.2345,0.98,ACCESS GRANTED", csv_body)

        # Fail-closed check: APP_ENV=production with unset ADMIN_API_KEY rejects with 403
        prod_settings = Settings.from_env(
            app_env="production",
            admin_api_key=None,
            database_url="sqlite:///:memory:",
        )
        prod_app = create_app(settings=prod_settings, start_hardware=False)
        try:
            prod_client = prod_app.test_client()
            self.assertEqual(prod_client.get("/api/logs/export").status_code, 403)
        finally:
            prod_app.extensions["access_service"].shutdown()

    # ------------------------------------------------------------------
    # 4. Adversarial & Malformed Inputs (4xx, Zero Crashes)
    # ------------------------------------------------------------------
    def test_adversarial_usernames_and_malformed_uploads(self) -> None:
        jpg = _make_sample_jpeg()
        b64 = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
        malicious_names = [
            "../../etc/passwd",
            "../outside",
            "foo/bar",
            "foo\\bar",
            "'; DROP TABLE users;--",
            "admin' OR '1'='1",
            "<script>alert(1)</script>",
            "   ",
            "A" * 100,
        ]
        for bad_name in malicious_names:
            safe, err = validate_and_sanitize_name(bad_name)
            self.assertIsNone(safe)
            self.assertIsNotNone(err)

            r_reg = self.client.post(
                "/api/register_frame",
                headers=self.auth_headers,
                json={"name": bad_name, "angle": "front", "image": b64},
            )
            self.assertEqual(r_reg.status_code, 400, f"Expected 400 for {bad_name!r}")

            r_up = self.client.post(
                "/api/register",
                headers=self.auth_headers,
                data={
                    "name": bad_name,
                    "front": (io.BytesIO(jpg), "front.jpg"),
                    "left": (io.BytesIO(jpg), "left.jpg"),
                    "right": (io.BytesIO(jpg), "right.jpg"),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(r_up.status_code, 400)

        # Path traversal & injection payloads on DELETE /api/users/<folder> must be rejected (400/404)
        for bad_path in (
            "..%2F..%2Fetc%2Fpasswd",
            "../../etc/passwd",
            "'; DROP TABLE users;--",
            "<script>alert(1)</script>",
        ):
            r_del_bad = self.client.delete(
                f"/api/users/{bad_path}", headers=self.auth_headers
            )
            self.assertIn(r_del_bad.status_code, (400, 404))

        # Empty & corrupted uploads -> 400
        r_empty = self.client.post(
            "/api/register",
            headers=self.auth_headers,
            data={
                "name": "Alice Valid",
                "front": (io.BytesIO(b""), "front.jpg"),
                "left": (io.BytesIO(b""), "left.jpg"),
                "right": (io.BytesIO(b""), "right.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_empty.status_code, 400)

        r_corrupt = self.client.post(
            "/api/analyze_frame",
            json={"image": base64.b64encode(b"not-a-valid-image").decode("ascii")},
        )
        self.assertEqual(r_corrupt.status_code, 400)

        # Oversized payload (> 1 MB test limit) -> 413 JSON
        oversized = b"x" * (1024 * 1024 + 50_000)
        r_big = self.client.post(
            "/api/analyze_frame",
            data={"image": (io.BytesIO(oversized), "huge.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_big.status_code, 413)
        self.assertFalse(r_big.get_json()["ok"])

        # Missing host camera hardware on live register -> 503 graceful error
        r_nocam = self.client.post(
            "/api/register",
            headers=self.auth_headers,
            json={"name": "Alice Valid", "mode": "capture_angle", "angle": "front"},
        )
        self.assertEqual(r_nocam.status_code, 503)

    # ------------------------------------------------------------------
    # 5. Biometric Rules, 15s Cooldown Isolation, Motion Standby & Overlay
    # ------------------------------------------------------------------
    def test_cooldown_motion_biometric_rules_and_clamped_overlay(self) -> None:
        # 15s per-person cooldown isolation
        tracker = PerPersonCooldownTracker(cooldown_sec=15.0)
        self.assertTrue(tracker.check_and_record("Alice Smith", now=100.0)[0])
        self.assertFalse(tracker.check_and_record("Alice Smith", now=104.0)[0])
        self.assertTrue(tracker.check_and_record("Bob Lee", now=105.0)[0])
        self.assertAlmostEqual(tracker.remaining("Alice Smith", now=105.0), 10.0)
        self.assertTrue(tracker.check_and_record("Alice Smith", now=115.5)[0])

        # MotionWakeDetector standby & wake-up
        motion = MotionWakeDetector(idle_standby_sec=3.0)
        static = np.full((480, 640, 3), 100, dtype=np.uint8)
        moved = static.copy()
        moved[120:320, 200:420] = 230
        self.assertTrue(motion.observe(static, has_active_face=False, now=0.0)[0])
        self.assertFalse(motion.observe(static, has_active_face=False, now=3.2)[0])
        run_woke, just_woke, _ = motion.observe(moved, has_active_face=False, now=4.0)
        self.assertTrue(run_woke and just_woke)

        # Single-person, spoof, CLAHE & twin separation
        rng = np.random.default_rng(99)
        frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        det_real = self._fake_detection()
        det_spoof = FaceDetection(
            box=(90, 70, 140, 260),
            raw_box=(100, 100, 120, 200),
            infer_box=(100, 100, 120, 200),
            aligned_face_bgr=det_real.aligned_face_bgr,
            confidence=0.99,
            is_real=False,
            antispoof_score=0.14,
        )

        with patch("app.ml.pipeline.detect_faces", return_value=(frame, [det_real, det_real])):
            self.assertEqual(
                self.service.pipeline.evaluate_frame(frame).status_text,
                MSG_MULTIPLE_PEOPLE,
            )

        with (
            patch("app.ml.pipeline.detect_faces", return_value=(frame, [det_spoof])),
            patch("app.ml.pipeline.extract_arcface_embedding") as m_emb,
        ):
            self.assertEqual(
                self.service.pipeline.evaluate_frame(frame).status_text,
                MSG_SPOOF_DETECTED,
            )
            self.assertEqual(m_emb.call_count, 0)

        self.assertEqual(
            apply_clahe_luminance(det_real.aligned_face_bgr).shape,
            det_real.aligned_face_bgr.shape,
        )

        rec = FaceRecognizer(self.settings)
        v_a = np.zeros(512, dtype=np.float32)
        v_a[0] = 1.0
        v_twin = np.zeros(512, dtype=np.float32)
        v_twin[0] = 0.90
        v_twin[1] = np.sqrt(1.0 - 0.90**2)
        rec.load_records(
            [
                TemplateRecord("Twin_A", "Twin A", "front", "Twin_A/front", v_a, 100.0),
                TemplateRecord("Twin_B", "Twin B", "front", "Twin_B/front", v_twin, 100.0),
            ]
        )
        q_ambig = np.zeros(512, dtype=np.float32)
        q_ambig[0] = 0.65
        q_ambig[1] = 0.05
        q_ambig /= np.linalg.norm(q_ambig)
        self.assertFalse(rec.match_embedding(q_ambig).is_match)

        # Clamped bounding-box overlay badge
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        badge = draw_box_badge(canvas, (0, 10, 100, 160), "Jane Doe | cos 0.24 | CD 14s", (16, 185, 129))
        self.assertGreaterEqual(badge[0], 12)
        self.assertLessEqual(badge[0] + badge[2], 640 - 12)

    # ------------------------------------------------------------------
    # 6. PostgreSQL Schema Compatibility & Container Definition Checks
    # ------------------------------------------------------------------
    def test_postgresql_schema_and_container_manifests(self) -> None:
        self.assertEqual(
            normalize_database_url("postgres://u:p@db.internal:5432/biometric"),
            "postgresql+psycopg2://u:p@db.internal:5432/biometric",
        )
        pg_dialect = postgresql.dialect()
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=pg_dialect))
            self.assertIn("CREATE TABLE", ddl)

        # Verify CRUD across User, FaceEmbedding, DeviceNode, AccessLog
        with self.service.db.session_scope() as session:
            user = User(folder_name="Jane_Doe", display_name="Jane Doe")
            session.add(user)
            session.flush()
            node = session.execute(
                select(DeviceNode).where(DeviceNode.node_id == self.settings.device_node_id)
            ).scalar_one()
            session.add(
                AccessLog(
                    user_id=user.id,
                    device_node_id=node.id,
                    person_name="Jane Doe",
                    distance_score=0.24,
                    liveness_score=0.98,
                    status="ACCESS GRANTED",
                )
            )
        self.assertEqual(len(self.service.get_recent_logs(limit=5)), 1)

        # Validate Dockerfile & docker-compose.yml structural integrity
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("FROM python:", dockerfile)
        self.assertIn("USER appuser", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("gunicorn", dockerfile)
        self.assertIn("wsgi:app", dockerfile)

        compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("services:", compose)
        self.assertIn("postgres:", compose)
        self.assertIn("biometric-access:", compose)
        self.assertIn("postgres_data:", compose)
        self.assertIn("service_healthy", compose)

    # ------------------------------------------------------------------
    # 7. DOM Consistency, Standardized Headers, Tone & Zero Personal Paths
    # ------------------------------------------------------------------
    def test_dom_ids_headers_tone_and_no_legacy_artifacts(self) -> None:
        js_text = (PROJECT_ROOT / "static/js/app.js").read_text(encoding="utf-8")
        html_text = (PROJECT_ROOT / "templates/index.html").read_text(encoding="utf-8")
        js_ids = set(re.findall(r"""getElementById\(["']([^"']+)["']\)""", js_text))
        html_ids = set(re.findall(r"""\bid=["']([^"']+)["']""", html_text))
        self.assertEqual(js_ids - html_ids, set())

        # Verify legacy CLI scripts and redundant CSV file were removed
        for obsolete in ("main.py", "register.py", "access_log.csv", "authorized_faces"):
            self.assertFalse(
                (PROJECT_ROOT / obsolete).exists(),
                f"Legacy artifact should be removed: {obsolete}",
            )

        # Verify standardized 4-section header in every .py file and static/js/app.js
        required_sections = (
            "Module Purpose:",
            "Invoked By:",
            "Dependencies & Data Flow:",
            "Configurable Parameters:",
        )
        forbidden_prefix = "/" + "Users" + "/"
        checked_files = [
            p
            for p in PROJECT_ROOT.rglob("*.py")
            if "venv" not in p.parts and ".venv" not in p.parts
        ] + [PROJECT_ROOT / "static/js/app.js"]

        for src_file in checked_files:
            content = src_file.read_text(encoding="utf-8")
            self.assertNotIn(
                forbidden_prefix, content, f"Hardcoded user path in {src_file}"
            )
            for section in required_sections:
                self.assertIn(
                    section, content, f"Missing header section '{section}' in {src_file}"
                )

        # Enforce strict academic/enterprise tone across all Markdown docs and source comments
        forbidden_tone = (
            "beginner-friendly",
            "non-coder",
            "for non-coders",
            "easy to understand",
            "no coding knowledge",
        )
        for doc_file in (
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "docs/ARCHITECTURE.md",
            PROJECT_ROOT / "docs/OPERATIONS_AND_HANDOVER.md",
            PROJECT_ROOT / "models/README.md",
        ):
            self.assertTrue(doc_file.exists(), f"Missing doc: {doc_file}")
            lower_doc = doc_file.read_text(encoding="utf-8").lower()
            for phrase in forbidden_tone:
                self.assertNotIn(
                    phrase, lower_doc, f"Informal phrase '{phrase}' in {doc_file}"
                )

        # Verify every env variable used in app/ and docker-compose.yml is documented in .env.example
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        env_keys = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", env_example, re.M))
        cfg_text = (PROJECT_ROOT / "app/config.py").read_text(encoding="utf-8")
        cfg_keys = set(
            re.findall(r'_env_(?:str|optional_str|int|float|bool)\("([A-Z0-9_]+)"', cfg_text)
        )
        compose_text = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        compose_keys = set(re.findall(r"\$\{([A-Z0-9_]+)(?::-[^}]*)?\}", compose_text))
        self.assertEqual(cfg_keys - env_keys, set())
        self.assertEqual(compose_keys - env_keys, set())
        self.assertIn("DEEPFACE_HOME", env_keys)


if __name__ == "__main__":
    unittest.main()
