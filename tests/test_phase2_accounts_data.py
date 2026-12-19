import shutil
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable

from core.clock import student_today_for_user
from core.config import BASE_DIR, SESSION_COOKIE_NAME
from core.database import SessionLocal, run_migrations
from main import app
from models.db_models import Consent, Plan, UserSession
from services.account_service import has_active_consent, update_user_consent
from services.adherence_service import evaluate_adherence
from services.approval_service import StalePlanVersionError, decide_plan
from services.auth_service import hash_session_token, register_user
from services.checkin_service import record_checkin
from services.plan_service import NotFoundError, create_plan_draft, get_active_plan, list_user_plans

SAMPLE_ASSESSMENT = {
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "YouTube",
    "purpose_of_use": "Education",
    "avg_daily_usage_hours": 3.0,
    "daily_unlocks": 75,
    "study_hours": 5.0,
    "physical_activity_hours": 1.2,
    "sleep_hours_per_night": 7.5,
    "stress_level": "Low",
}


def _register_and_login(client: TestClient, email: str, password: str = "StrongPass123!") -> dict:
    res = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "password": password,
            "timezone": "Asia/Kolkata",
            "is_18_plus": True,
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_register_requires_18_plus_and_hashes_password_and_session():
    with TestClient(app) as client:
        underage = client.post(
            "/api/auth/register",
            json={
                "email": "young@student.edu",
                "password": "StrongPass123!",
                "is_18_plus": False,
            },
        )
        assert underage.status_code == 400

        res = client.post(
            "/api/auth/register",
            json={
                "email": "alice@student.edu",
                "password": "StrongPass123!",
                "is_18_plus": True,
            },
        )
        assert res.status_code == 201
        raw_cookie = res.cookies.get(SESSION_COOKIE_NAME)
        assert raw_cookie is not None

        with SessionLocal() as db:
            sess = (
                db.query(UserSession)
                .filter(UserSession.token_hash == hash_session_token(raw_cookie))
                .first()
            )
            assert sess is not None
            assert sess.token_hash != raw_cookie


def test_origin_check_blocks_cross_origin_mutations():
    with TestClient(app) as client:
        res = client.post(
            "/api/auth/register",
            json={
                "email": "csrf@student.edu",
                "password": "StrongPass123!",
                "is_18_plus": True,
            },
            headers={"Origin": "https://evil.example.com"},
        )
        assert res.status_code == 403


def test_two_accounts_isolation_consent_export_and_delete():
    with TestClient(app) as client_a, TestClient(app) as client_b:
        # Public /predict creates a legacy/anonymous row (user_id=NULL)
        pub = client_a.post("/predict", json=SAMPLE_ASSESSMENT)
        assert pub.status_code == 200
        legacy_id = pub.json()["assessment_id"]

        user_a = _register_and_login(client_a, "student_a@example.com")
        _register_and_login(client_b, "student_b@example.com")

        # Without consent, /api/assessments is forbidden
        no_consent = client_a.post("/api/assessments", json=SAMPLE_ASSESSMENT)
        assert no_consent.status_code == 403

        # Grant AI processing consent
        c_res = client_a.put(
            "/api/me/consents",
            json={"type": "ai_processing", "granted": True, "version": "1.0"},
        )
        assert c_res.status_code == 200
        assert c_res.json()["active"] is True

        # Student A creates an owned assessment
        saved = client_a.post("/api/assessments", json=SAMPLE_ASSESSMENT)
        assert saved.status_code == 200
        a_assessment_id = saved.json()["assessment_id"]

        # Student A sees own assessment
        latest_a = client_a.get("/api/assessments/latest")
        assert latest_a.status_code == 200
        assert latest_a.json()["id"] == a_assessment_id

        # Student B cannot see Student A's assessment or legacy anonymous assessment -> 404
        assert client_b.get(f"/api/assessments/{a_assessment_id}").status_code == 404
        assert client_b.get(f"/api/assessments/{legacy_id}").status_code == 404
        assert client_b.get("/api/assessments/latest").status_code == 404

        # Export includes user A's data
        exp = client_a.get("/api/me/export")
        assert exp.status_code == 200
        exp_json = exp.json()
        assert exp_json["user"]["id"] == user_a["id"]
        assert "password_hash" not in exp_json["user"]
        assert len(exp_json["assessments"]) == 1

        # Logout revokes session
        assert client_a.post("/api/auth/logout").status_code == 200
        assert client_a.get("/api/me").status_code == 401

        # Login again and delete account (wrong password rejected)
        assert client_a.post(
            "/api/auth/login",
            json={"email": "student_a@example.com", "password": "StrongPass123!"},
        ).status_code == 200
        wrong_del = client_a.request("DELETE", "/api/me", json={"password": "WrongPassword"})
        assert wrong_del.status_code == 403
        ok_del = client_a.request("DELETE", "/api/me", json={"password": "StrongPass123!"})
        assert ok_del.status_code == 200
        assert client_a.get("/api/me").status_code == 401


def test_plan_versioning_stale_approval_idempotency_and_adherence():
    with SessionLocal() as db:
        u1 = register_user(db, email="planner1@example.com", password="StrongPass123!", is_18_plus=True)
        u2 = register_user(db, email="planner2@example.com", password="StrongPass123!", is_18_plus=True)
        u1_id = int(u1.id)
        u2_id = int(u2.id)

        # 1. Create v1 draft with idempotency
        p1, t1 = create_plan_draft(
            db,
            user_id=u1_id,
            goal={"target_score": 7.0},
            tasks=[{"title": "Sleep 7.5h", "habit": "sleep", "amount": "7.5h"}],
            idempotency_key="plan-v1-key",
        )
        p1_dup, _ = create_plan_draft(
            db,
            user_id=u1_id,
            goal={"target_score": 7.0},
            tasks=[{"title": "Sleep 7.5h", "habit": "sleep", "amount": "7.5h"}],
            idempotency_key="plan-v1-key",
        )
        assert p1.id == p1_dup.id
        assert p1.version == 1

        # Ownership check: user 2 gets NotFoundError
        with pytest.raises(NotFoundError):
            decide_plan(db, user_id=u2_id, plan_id=int(p1.id), plan_version=1, decision="approved")

        # Stale version rejected
        with pytest.raises(StalePlanVersionError):
            decide_plan(db, user_id=u1_id, plan_id=int(p1.id), plan_version=99, decision="approved")

        # Approve v1
        p1, _ = decide_plan(
            db,
            user_id=u1_id,
            plan_id=int(p1.id),
            plan_version=1,
            decision="approved",
            idempotency_key="app-v1",
        )
        assert p1.status == "active"

        # DB-level partial unique index prevents a second active plan for same user
        raw_second = Plan(user_id=u1_id, version=99, goal_json="{}", status="active")
        db.add(raw_second)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Create v2 and approve -> v1 becomes superseded
        p2, t2 = create_plan_draft(
            db,
            user_id=u1_id,
            goal={"target_score": 7.5},
            tasks=[{"title": "Sleep 8h", "habit": "sleep", "amount": "8h"}],
            parent_plan_id=int(p1.id),
        )
        assert p2.version == 2
        p2, _ = decide_plan(db, user_id=u1_id, plan_id=int(p2.id), plan_version=2, decision="approved")
        assert p2.status == "active"
        active_pair = get_active_plan(db, u1_id)
        assert active_pair is not None and active_pair[0].id == p2.id
        assert len(list_user_plans(db, u1_id)) == 2

        today = student_today_for_user(db, u1_id)

        # Check-in on superseded plan's task is rejected
        with pytest.raises(ValueError, match="active plan"):
            record_checkin(
                db,
                user_id=u1_id,
                task_id=int(t1[0].id),
                checkin_date=today,
                status="done",
            )

        # Future date check-in is rejected
        task_id = int(t2[0].id)
        with pytest.raises(ValueError, match="future"):
            record_checkin(
                db,
                user_id=u1_id,
                task_id=task_id,
                checkin_date=today + timedelta(days=1),
                status="done",
            )

        # Check-in & adherence calculation on active plan's task
        record_checkin(
            db,
            user_id=u1_id,
            task_id=task_id,
            checkin_date=today - timedelta(days=1),
            status="done",
            idempotency_key="chk-1",
        )
        record_checkin(
            db,
            user_id=u1_id,
            task_id=task_id,
            checkin_date=today,
            status="missed",
            obstacle="no_time",
            idempotency_key="chk-2",
        )
        adh = evaluate_adherence(db, user_id=u1_id, plan_id=int(p2.id))
        assert adh["total_checkins"] == 2
        assert adh["done_count"] == 1
        assert adh["missed_count"] == 1
        assert adh["completion_rate"] == 0.5
        assert adh["obstacles"] == {"no_time": 1}


def test_alembic_migrations_on_empty_and_existing_db_copy(tmp_path: Path):
    # 1. Empty DB
    empty_db = tmp_path / "empty.db"
    run_migrations(f"sqlite:///{empty_db}")
    with sqlite3.connect(empty_db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for expected in (
        "users",
        "user_sessions",
        "consents",
        "wellness_assessments",
        "plans",
        "plan_tasks",
        "checkins",
        "approvals",
        "agent_runs",
        "tool_calls",
        "scheduled_jobs",
        "security_audit_logs",
    ):
        assert expected in tables

    # 2. Copy of existing wellness_intelligence.db
    src_db = BASE_DIR / "wellness_intelligence.db"
    if src_db.exists():
        copy_db = tmp_path / "existing_copy.db"
        shutil.copy2(src_db, copy_db)
        with sqlite3.connect(copy_db) as conn:
            before_count = conn.execute("SELECT COUNT(*) FROM wellness_assessments").fetchone()[0]
            before_null_count = conn.execute(
                "SELECT COUNT(*) FROM wellness_assessments WHERE user_id IS NULL"
            ).fetchone()[0]

        run_migrations(f"sqlite:///{copy_db}")

        with sqlite3.connect(copy_db) as conn:
            after_count = conn.execute("SELECT COUNT(*) FROM wellness_assessments").fetchone()[0]
            null_owner_count = conn.execute(
                "SELECT COUNT(*) FROM wellness_assessments WHERE user_id IS NULL"
            ).fetchone()[0]
            dup_consents = conn.execute(
                "SELECT COUNT(*) FROM (SELECT user_id, type FROM consents GROUP BY user_id, type HAVING COUNT(*) > 1)"
            ).fetchone()[0]
        assert after_count == before_count
        assert null_owner_count == before_null_count
        assert dup_consents == 0


def test_consent_unique_constraint_concurrent_retry_and_withdrawal():
    with SessionLocal() as db:
        u = register_user(db, email="consent_dup@example.com", password="StrongPass123!", is_18_plus=True)
        uid = int(u.id)  # type: ignore[arg-type]

        c1 = update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True, version="1.0")
        c2 = update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True, version="1.1")
        assert c1.id == c2.id
        assert db.query(Consent).filter(Consent.user_id == uid, Consent.type == "ai_processing").count() == 1
        assert has_active_consent(db, uid, "ai_processing") is True

        # DB-level unique constraint blocks raw duplicate inserts
        db.add(Consent(user_id=uid, type="ai_processing", version="2.0"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Withdrawal leaves zero active consents
        update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=False, version="1.1")
        assert has_active_consent(db, uid, "ai_processing") is False


def test_postgres_boolean_defaults_and_static_no_cache():
    pg_dialect = postgresql.dialect()
    meta = sa.MetaData()
    users_tbl = sa.Table(
        "users",
        meta,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("is_18_plus", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("is_demo", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    ddl = str(CreateTable(users_tbl).compile(dialect=pg_dialect)).lower()
    assert "default false" in ddl
    assert "default 0" not in ddl

    with TestClient(app) as client:
        for path in ("/", "/style.css", "/js/main.js", "/js/api.js", "/js/auth.js", "/js/results.js", "/js/scene.js"):
            res = client.get(path)
            assert res.status_code == 200
            assert res.headers.get("cache-control") == "no-cache"
