"""Gmail sender and the test email button. No real email is sent."""

import httpx
import pytest
from fastapi.testclient import TestClient

from core.config import SESSION_COOKIE_NAME
from core.database import SessionLocal
from main import app
from services import email_service
from services.account_service import update_user_consent
from services.auth_service import create_user_session, register_user
from services.email_service import EmailDeliveryError, GmailScriptSender

URL = "https://script.google.com/macros/s/abc/exec"
ORIGIN = {"Origin": "http://127.0.0.1:8000"}
MAIL = {"recipient": "a@b.com", "subject": "s", "text": "t", "unsubscribe_url": "https://x"}


def _answer(monkeypatch, status=200, body=None):
    seen = []

    def post(_self, url, json):
        seen.append((url, json))
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", post)
    return seen


def test_gmail_sender_needs_a_confirmed_answer(monkeypatch):
    seen = _answer(monkeypatch, body={"ok": True, "id": "m1"})
    assert GmailScriptSender(URL, "secret").send(**MAIL) == "m1"
    assert seen[0][1]["to"] == "a@b.com"
    _answer(monkeypatch, body={"ok": False, "error": "wrong secret"})
    with pytest.raises(EmailDeliveryError, match="wrong secret"):
        GmailScriptSender(URL, "secret").send(**MAIL)


def test_gmail_sender_refuses_other_addresses():
    with pytest.raises(EmailDeliveryError):
        GmailScriptSender("https://evil.example/exec", "secret").send(**MAIL)


def test_test_email_goes_only_to_the_login_address_after_opt_in(monkeypatch):
    sent = []

    class Sender:
        provider_name = "gmail"

        def send(self, **mail):
            sent.append(mail)
            return "m1"

    monkeypatch.setattr(email_service, "get_default_email_sender", lambda: Sender())
    with SessionLocal() as db:
        uid = int(register_user(db, email="mail.test@student.local", password="StrongPassword123!", is_18_plus=True).id)
        _, token = create_user_session(db, uid)
        client = TestClient(app)
        client.cookies.set(SESSION_COOKIE_NAME, token)
        assert client.post("/api/reminders/test-email", headers=ORIGIN).status_code == 409
        update_user_consent(db, user_id=uid, consent_type="email_reminders", granted=True, version="1.0")
    assert client.put("/api/reminders/preferences", json={"enabled": True}, headers=ORIGIN).status_code == 200
    assert client.post("/api/reminders/test-email", headers=ORIGIN).json() == {"status": "sent"}
    assert [m["recipient"] for m in sent] == ["mail.test@student.local"]
    assert "score" not in sent[0]["subject"].lower()
    assert TestClient(app).post("/api/reminders/test-email", headers=ORIGIN).status_code == 401
