import os
import time

import pytest
from fastapi.testclient import TestClient

from gegen import api, auth


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = auth.Auth(tmp_path / "auth.json")
    monkeypatch.setattr(auth, "auth", store)
    monkeypatch.setenv("GEGEN_PUBLIC_ORIGIN", "https://gegen.example.test")
    return TestClient(api.app, base_url="https://gegen.example.test"), store


def _login(client, username="coach", password="test password only"):
    return client.post("/api/auth/login", json={"username": username, "password": password},
                       headers={"Origin": "https://gegen.example.test"})


def test_unconfigured_and_unauthenticated_access_is_closed(client):
    web, store = client
    assert web.get("/api/auth/session").json() == {"configured": False, "authenticated": False}
    assert web.get("/api/matches").status_code == 503
    assert web.get("/api/matches/1/video/original").status_code == 503
    assert web.get("/docs").status_code == 503
    auth.save_credentials(store.path, "coach", "test password only")
    assert web.get("/api/matches").status_code == 401
    assert web.get("/api/matches/1/video/original").status_code == 401
    assert web.get("/openapi.json").status_code == 401


def test_login_logout_and_origin_protection(client):
    web, store = client
    auth.save_credentials(store.path, "coach", "test password only")
    assert os.stat(store.path).st_mode & 0o777 == 0o600
    assert "test password only" not in store.path.read_text()
    assert _login(web, password="wrong password").status_code == 401
    assert web.post("/api/auth/login", json={"username": "coach", "password": "test password only"}).status_code == 403
    response = _login(web)
    assert response.status_code == 200
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=strict" in cookie
    assert web.get("/api/auth/session").json()["authenticated"] is True
    assert web.get("/api/matches").status_code == 200
    assert web.post("/api/auth/logout", headers={"Origin": "https://evil.example.test"}).status_code == 403
    assert web.post("/api/auth/logout", headers={"Origin": "https://gegen.example.test"}).status_code == 200
    assert web.get("/api/matches").status_code == 401


def test_lockout_expiration_and_account_replacement(client):
    web, store = client
    auth.save_credentials(store.path, "coach", "test password only")
    for _ in range(auth.MAX_ATTEMPTS):
        assert _login(web, password="wrong password").status_code == 401
    assert _login(web).status_code == 429
    store.attempts.clear()
    assert _login(web).status_code == 200
    token = web.cookies.get(auth.COOKIE)
    store.sessions[token] = time.monotonic() - 1
    assert web.get("/api/matches").status_code == 401
    assert _login(web).status_code == 200
    auth.save_credentials(store.path, "coach", "other test password", replace=True)
    assert web.get("/api/matches").status_code == 401
    assert _login(web, password="other test password").status_code == 200
