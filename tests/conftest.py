import pytest
from fastapi.testclient import TestClient

from gegen import api, auth


@pytest.fixture
def authenticated_client(tmp_path, monkeypatch):
    store = auth.Auth(tmp_path / "auth.json")
    auth.save_credentials(store.path, "coach", "test password only")
    monkeypatch.setattr(auth, "auth", store)
    monkeypatch.delenv("GEGEN_PUBLIC_ORIGIN", raising=False)
    client = TestClient(api.app, headers={"Origin": "http://testserver"})
    response = client.post("/api/auth/login", json={"username": "coach", "password": "test password only"})
    assert response.status_code == 200
    return client
