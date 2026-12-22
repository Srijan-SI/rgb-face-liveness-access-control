"""
Automated functional, biometric-rule, database, and adversarial QA test suite
for the production RGB Face Liveness & Biometric Office Access Control app.

Run with:
    python -m unittest discover -s tests -v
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
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class TestProductionSecurityAndAPI(unittest.TestCase):
    """End-to-end functional, adversarial, biometric, and DB test suite."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.db_dir = self.tmp_path / "authorized_faces"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.log_csv = self.tmp_path / "access_log.csv"
        self.sqlite_path = self.tmp_path / "test_access.db"

        self.settings = Settings.from_env(
            app_env="testing",
            db_dir=self.db_dir,
            log_file=self.log_csv,
            database_url=f"sqlite:///{self.sqlite_path.as_posix()}",
            cooldown_sec=15.0,
            max_upload_mb=1,
        )
        self.flask_app = create_app(settings=self.settings, start_hardware=False)
        self.client = self.flask_app.test_client()
        self.service = self.flask_app.extensions["access_service"]

    def tearDown(self) -> None:
        self.service.shutdown()
        self._tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 1. Core API Endpoints: /api/health, /api/users, /api/stream, /api/camera/toggle
    # ------------------------------------------------------------------
    def test_health_and_dashboard_routes(self) -> None:
        r_index = self.client.get("/")
        self.assertEqual(r_index.status_code, 200)
        html = r_index.get_data(as_text=True)
        self.assertIn("/static/css/style.css", html)
        self.assertIn("/static/js/app.js", html)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        payload = r_health.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["database"]["connected"])
        self.assertEqual(payload["database"]["dialect"], "sqlite")
        model_keys = {m["key"] for m in payload["models"]}
        self.assertEqual(model_keys, {"detector", "liveness", "recognizer"})

    def test_sse_stream_and_users_endpoints(self) -> None:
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
        data = json.loads(chunk[len("data: ") :].strip())
        self.assertTrue(data["granted"])
        self.assertEqual(data["name"], "Jane Doe")
        self.assertEqual(data["liveness"], "REAL")
        self.assertEqual(data["similarity_pct"], 74.0)

        r_users = self.client.get("/api/users")
        self.assertEqual(r_users.status_code, 200)
        self.assertEqual(r_users.get_json()["count"], 0)

    def test_camera_toggle_and_missing_hardware_graceful(self) -> None:
        # Power off works cleanly even when camera is off
        r_off = self.client.post("/api/camera/toggle", json={"enabled": False})
        self.assertEqual(r_off.status_code, 200)
        self.assertFalse(r_off.get_json()["camera_enabled"])
        self.assertEqual(self.service.worker.latest_decision.status_text, MSG_CAMERA_OFF)

        # Missing hardware when attempting to power on returns cleanly without crashing
        with patch("app.services.access_service.open_webcam", return_value=(None, None)):
            r_on = self.client.post("/api/camera/toggle", json={"enabled": True})
            self.assertEqual(r_on.status_code, 200)
            self.assertFalse(r_on.get_json()["camera_online"])

        # Bad input type on camera toggle returns 400
        r_bad = self.client.post("/api/camera/toggle", json={"enabled": "not-a-bool"})
        self.assertEqual(r_bad.status_code, 400)

        # Registering from host camera when camera is offline returns 503 cleanly
        r_no_cam = self.client.post(
            "/api/register",
            json={"name": "Jane Doe", "mode": "capture_angle", "angle": "front"},
        )
        self.assertEqual(r_no_cam.status_code, 503)

    # ------------------------------------------------------------------
    # 2. Adversarial & Malformed Input Protection (4xx, zero crashes)
    # ------------------------------------------------------------------
    def test_adversarial_usernames_blocked(self) -> None:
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
            self.assertIsNone(safe, f"Should have rejected: {bad_name!r}")
            self.assertIsNotNone(err)

            r_reg = self.client.post(
                "/api/register_frame",
                json={"name": bad_name, "angle": "front", "image": b64},
            )
            self.assertEqual(r_reg.status_code, 400, f"Expected 400 for {bad_name!r}")

            r_up = self.client.post(
                "/api/register",
                data={
                    "name": bad_name,
                    "front": (io.BytesIO(jpg), "front.jpg"),
                    "left": (io.BytesIO(jpg), "left.jpg"),
                    "right": (io.BytesIO(jpg), "right.jpg"),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(r_up.status_code, 400, f"Expected 400 upload for {bad_name!r}")

        # Verify SQLite users table is completely intact after SQLi attempts
        self.assertTrue(self.service.db.health_check())
        with self.service.db.session_scope() as session:
            self.assertEqual(session.execute(select(User)).scalars().all(), [])

    def test_empty_corrupted_and_oversized_image_uploads(self) -> None:
        # Empty image upload -> 400
        r_empty = self.client.post(
            "/api/register",
            data={
                "name": "Alice Valid",
                "front": (io.BytesIO(b""), "front.jpg"),
                "left": (io.BytesIO(b""), "left.jpg"),
                "right": (io.BytesIO(b""), "right.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_empty.status_code, 400)

        # Corrupted non-image bytes -> 400
        r_corrupt = self.client.post(
            "/api/register",
            data={
                "name": "Alice Valid",
                "front": (io.BytesIO(b"corrupted-not-jpeg"), "front.jpg"),
                "left": (io.BytesIO(b"corrupted-not-jpeg"), "left.jpg"),
                "right": (io.BytesIO(b"corrupted-not-jpeg"), "right.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_corrupt.status_code, 400)

        # Malformed base64 on /api/analyze_frame -> 400
        r_bad_b64 = self.client.post(
            "/api/analyze_frame",
            json={"image": "data:image/jpeg;base64,!!!not_valid_base64!!!"},
        )
        self.assertEqual(r_bad_b64.status_code, 400)

        # Corrupted bytes on /api/analyze_frame -> 400
        r_bad_img = self.client.post(
            "/api/analyze_frame",
            json={"image": base64.b64encode(b"random garbage bytes").decode("ascii")},
        )
        self.assertEqual(r_bad_img.status_code, 400)

        # Oversized payload (> 1 MB configured limit) -> 413 JSON
        oversized = b"x" * (1024 * 1024 + 50_000)
        r_big = self.client.post(
            "/api/analyze_frame",
            data={"image": (io.BytesIO(oversized), "huge.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_big.status_code, 413)
        self.assertFalse(r_big.get_json()["ok"])

    # ------------------------------------------------------------------
    # 3. Biometric Rules, Per-Person 15s Cooldown, Motion Standby & Overlay
    # ------------------------------------------------------------------
    def test_per_person_15s_cooldown_isolation(self) -> None:
        tracker = PerPersonCooldownTracker(cooldown_sec=15.0)

        # Person A granted at t=100 -> logs immediately
        log_a1, rem_a1, _ = tracker.check_and_record("Alice Smith", now=100.0)
        self.assertTrue(log_a1)
        self.assertAlmostEqual(rem_a1, 15.0)

        # Person A again 4s later -> suppressed, 11s remaining
        log_a2, rem_a2, _ = tracker.check_and_record("Alice Smith", now=104.0)
        self.assertFalse(log_a2)
        self.assertAlmostEqual(rem_a2, 11.0)

        # Person B steps in at t=105 (while Alice still has 10s left) -> ZERO delay!
        log_b1, rem_b1, _ = tracker.check_and_record("Bob Lee", now=105.0)
        self.assertTrue(log_b1)
        self.assertAlmostEqual(rem_b1, 15.0)
        self.assertAlmostEqual(tracker.remaining("Alice Smith", now=105.0), 10.0)

        # Person A after 15s expires -> logs again cleanly
        log_a3, _, _ = tracker.check_and_record("Alice Smith", now=115.5)
        self.assertTrue(log_a3)

    def test_motion_wake_detector_standby_and_wakeup(self) -> None:
        motion = MotionWakeDetector(idle_standby_sec=3.0)
        static = np.full((480, 640, 3), 100, dtype=np.uint8)
        moved = static.copy()
        moved[120:320, 200:420] = 230

        run0, woke0, _ = motion.observe(static, has_active_face=False, now=0.0)
        self.assertTrue(run0)
        self.assertFalse(woke0)

        # Still idle after 3.2s -> enters STANDBY
        run1, _, _ = motion.observe(static, has_active_face=False, now=3.2)
        self.assertFalse(run1)
        self.assertTrue(motion.in_standby)

        # Motion arrives -> immediate wake-up
        run2, woke2, ratio2 = motion.observe(moved, has_active_face=False, now=4.0)
        self.assertTrue(run2)
        self.assertTrue(woke2)
        self.assertFalse(motion.in_standby)
        self.assertGreater(ratio2, 0.05)

        # Standing still while face is actively tracked stays awake
        run3, _, _ = motion.observe(moved, has_active_face=True, now=15.0)
        self.assertTrue(run3)
        self.assertFalse(motion.in_standby)

    def test_biometric_security_rules_and_twin_separation(self) -> None:
        rng = np.random.default_rng(99)
        frame = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        crop = frame[100:212, 100:212].copy()
        det_real = FaceDetection(
            box=(90, 70, 140, 260),
            raw_box=(100, 100, 120, 200),
            infer_box=(100, 100, 120, 200),
            aligned_face_bgr=crop,
            confidence=0.99,
            is_real=True,
            antispoof_score=0.97,
        )
        det_spoof = FaceDetection(
            box=(90, 70, 140, 260),
            raw_box=(100, 100, 120, 200),
            infer_box=(100, 100, 120, 200),
            aligned_face_bgr=crop,
            confidence=0.99,
            is_real=False,
            antispoof_score=0.14,
        )

        # Rule 1: Multiple faces blocked immediately
        with patch("app.ml.pipeline.detect_faces", return_value=(frame, [det_real, det_real])):
            dec = self.service.pipeline.evaluate_frame(frame)
            self.assertEqual(dec.status_text, MSG_MULTIPLE_PEOPLE)
            self.assertFalse(dec.granted)

        # Rule 2: Spoof blocked immediately without running ArcFace
        with (
            patch("app.ml.pipeline.detect_faces", return_value=(frame, [det_spoof])),
            patch("app.ml.pipeline.extract_arcface_embedding") as m_emb,
        ):
            dec = self.service.pipeline.evaluate_frame(frame)
            self.assertEqual(dec.status_text, MSG_SPOOF_DETECTED)
            self.assertFalse(dec.granted)
            self.assertEqual(m_emb.call_count, 0)

        # Rule 3: CLAHE + Twin-safe matching (<= 0.54 & gap >= 0.10)
        clahe_out = apply_clahe_luminance(crop)
        self.assertEqual(clahe_out.shape, crop.shape)

        rec = FaceRecognizer(self.settings)
        v_a = np.zeros(512, dtype=np.float32)
        v_a[0] = 1.0
        v_twin = np.zeros(512, dtype=np.float32)
        v_twin[0] = 0.90
        v_twin[1] = np.sqrt(1.0 - 0.90**2)
        rec._records = [
            TemplateRecord("Twin_A", "Twin A", "Twin_A/front.jpg", v_a, 100.0),
            TemplateRecord("Twin_B", "Twin B", "Twin_B/front.jpg", v_twin, 100.0),
        ]
        # Ambiguous twin vector (gap < 0.10) -> rejected
        q_ambig = np.zeros(512, dtype=np.float32)
        q_ambig[0] = 0.65
        q_ambig[1] = 0.05
        q_ambig /= np.linalg.norm(q_ambig)
        self.assertFalse(rec.match_embedding(q_ambig).is_match)

        # Overlay badge clamping on extreme left/right boxes
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        badge_l = draw_box_badge(canvas, (0, 10, 100, 160), "Jane Doe | cos 0.24 | CD 14s", (16, 185, 129))
        self.assertGreaterEqual(badge_l[0], 12)
        self.assertLessEqual(badge_l[0] + badge_l[2], 640 - 12)

    # ------------------------------------------------------------------
    # 4. SQLAlchemy Schema & PostgreSQL DATABASE_URL Compatibility
    # ------------------------------------------------------------------
    def test_sqlalchemy_models_and_postgresql_compatibility(self) -> None:
        # DATABASE_URL normalization for Heroku/Render/PostgreSQL
        self.assertEqual(
            normalize_database_url("postgres://u:p@db.example.com:5432/biometric"),
            "postgresql+psycopg2://u:p@db.example.com:5432/biometric",
        )
        self.assertEqual(
            normalize_database_url("postgresql://u:p@db.example.com:5432/biometric"),
            "postgresql+psycopg2://u:p@db.example.com:5432/biometric",
        )

        # Compile every ORM table cleanly against PostgreSQL dialect
        pg_dialect = postgresql.dialect()
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=pg_dialect))
            self.assertIn("CREATE TABLE", ddl)

        # Verify CRUD + foreign keys on User, FaceEmbedding, DeviceNode, AccessLog
        with self.service.db.session_scope() as session:
            user = User(folder_name="Jane_Doe", display_name="Jane Doe")
            session.add(user)
            session.flush()

            emb = FaceEmbedding(
                user_id=user.id,
                angle="front",
                image_rel_path="Jane_Doe/front.jpg",
                embedding_json=json.dumps([0.0] * 512),
                mean_luminance=118.5,
            )
            node = session.execute(
                select(DeviceNode).where(DeviceNode.node_id == self.settings.device_node_id)
            ).scalar_one()
            log = AccessLog(
                user_id=user.id,
                device_node_id=node.id,
                person_name="Jane Doe",
                distance_score=0.24,
                liveness_score=0.98,
                status="ACCESS GRANTED",
            )
            session.add_all([emb, log])

        logs = self.service.get_recent_logs(limit=10)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["name"], "Jane Doe")

    # ------------------------------------------------------------------
    # 5. Frontend DOM Integrity & Zero Hardcoded Personal Paths
    # ------------------------------------------------------------------
    def test_js_dom_ids_match_index_html_and_no_hardcoded_personal_paths(self) -> None:
        js_text = (PROJECT_ROOT / "static/js/app.js").read_text(encoding="utf-8")
        html_text = (PROJECT_ROOT / "templates/index.html").read_text(encoding="utf-8")
        js_ids = set(re.findall(r"""getElementById\(["']([^"']+)["']\)""", js_text))
        html_ids = set(re.findall(r"""\bid=["']([^"']+)["']""", html_text))
        self.assertEqual(js_ids - html_ids, set())

        # Ensure zero personal home paths are hardcoded in any Python source file
        forbidden_prefix = "/" + "Users" + "/"
        for py_file in PROJECT_ROOT.rglob("*.py"):
            if "venv" in py_file.parts or ".venv" in py_file.parts:
                continue
            content = py_file.read_text(encoding="utf-8")
            self.assertNotIn(
                forbidden_prefix, content, f"Hardcoded user path found in {py_file}"
            )


if __name__ == "__main__":
    unittest.main()
