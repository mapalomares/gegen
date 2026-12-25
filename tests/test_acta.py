import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from gegen import acta, api, db, process
from gegen.acta import ActaError, parse_html


def _page(game):
    return f'<script id="__NEXT_DATA__" type="application/json">{json.dumps({"props": {"pageProps": {"game": game}}})}</script>'


def test_parses_acta_rosters_goals_cards_and_substitutions():
    game = {
        "codacta": "123",
        "fecha": "2025-02-01",
        "nombre_competicion": "Liga",
        "jornada": "3",
        "equipo_local": "Home",
        "goles_local": "1",
        "jugadores_equipo_local": [
            {"codjugador": "10", "nombre_jugador": "Starter", "dorsal": "9", "titular": "1", "participacion": "1"},
            {"codjugador": "11", "nombre_jugador": "Sub", "dorsal": "14", "titular": "0", "suplente": "1", "participacion": "1"},
        ],
        "goles_equipo_local": [{"codjugador": "10", "nombre_jugador": "Starter", "minuto": "17"}],
        "tarjetas_equipo_local": [{"codjugador": "10", "codigo_tipo_amonestacion": "100", "segunda_amarilla": "1", "minuto": "30"}],
        "sustituciones_equipo_local": [{"codjugador_sale": "10", "codjugador_entra": "11", "minuto": "60"}],
        "equipo_visitante": "Away",
        "goles_visitante": "0",
        "jugadores_equipo_visitante": [
            {"codjugador": "20", "nombre_jugador": "Keeper", "dorsal": "1", "titular": "1", "portero": "1"},
        ],
        "goles_equipo_visitante": [],
        "tarjetas_equipo_visitante": [],
        "sustituciones_equipo_visitante": [],
    }

    report = parse_html(_page(game), "https://www.rffm.es/acta-partido/123?temporada=22")

    assert (report["home"]["name"], report["home"]["score"]) == ("Home", 1)
    assert [p["starter"] for p in report["home"]["players"]] == [True, False]
    assert report["home"]["players"][1]["substitute"] is True
    assert report["home"]["goals"][0]["player"] == "Starter"
    assert report["home"]["cards"][0]["kind"] == "second_yellow"
    assert report["home"]["substitutions"] == [{
        "minute": "60", "player_in": "Sub", "player_out": "Starter",
    }]
    assert report["away"]["players"][0]["goalkeeper"] is True


@pytest.mark.parametrize("url", [
    "http://www.rffm.es/acta-partido/123",
    "https://example.com/acta-partido/123",
    "https://www.rffm.es/otra-ruta/123",
])
def test_rejects_non_rffm_acta_urls(url):
    with pytest.raises(ActaError):
        parse_html("<html></html>", url)


def test_rejects_page_for_a_different_acta_id():
    game = {"codacta": "456"}
    with pytest.raises(ActaError, match="did not match"):
        parse_html(_page(game), "https://www.rffm.es/acta-partido/123")


def test_upload_stores_optional_acta_url_and_rejects_invalid(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "ROOT", tmp_path)
    monkeypatch.setattr(process, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(process, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(process, "ensure_worker", lambda: None)
    client = TestClient(api.app)
    url = "https://www.rffm.es/acta-partido/123?temporada=22"

    response = client.put("/api/uploads", params={"filename": "match.mp4", "acta_url": url}, content=b"video")
    assert response.status_code == 200
    job = process.load(response.json()["id"])
    assert job["acta_url"] == url and job["state"] == "queued"
    assert (tmp_path / job["video"]).read_bytes() == b"video"

    response = client.put("/api/uploads", params={"filename": "match.mp4", "acta_url": "https://example.com/acta-partido/123"}, content=b"video")
    assert response.status_code == 422
    assert len(list((tmp_path / "jobs").glob("*.json"))) == 1

    response = client.put("/api/uploads", params={"filename": "no-acta.mp4"}, content=b"video")
    assert response.status_code == 200 and response.json()["acta_url"] is None


@pytest.mark.parametrize("failure", [False, True])
def test_queued_acta_is_saved_or_retryable(tmp_path, monkeypatch, failure):
    engine = create_engine(f"sqlite:///{tmp_path}/match.db")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "ROOT", tmp_path)
    db.init()
    with Session(engine) as s:
        match = db.Match(title="Match", imported_at="today", run_dir="run", duration_min=90)
        s.add(match)
        s.commit()
        match_id = match.id
    url = "https://www.rffm.es/acta-partido/123"
    job = {"title": "Match", "acta_url": url, "warnings": [], "run": "run", "video": "video.mp4"}

    def fetch(_url):
        if failure:
            raise ActaError("RFFM unavailable.")
        return url, {"acta_id": "123"}

    monkeypatch.setattr(acta, "fetch", fetch)
    monkeypatch.setattr(db, "import_run", lambda *args: match_id)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "stats.json").write_text("{}")
    runner = process.Runner(job)
    monkeypatch.setattr(runner, "stage", lambda *args: None)
    runner.import_()
    with Session(engine) as s:
        match = s.get(db.Match, match_id)
        assert match.acta_url == url
        assert match.acta_report == (None if failure else {"acta_id": "123"})
    assert bool(job["warnings"]) == failure
    if failure:
        assert "retry" in job["warnings"][0]


def test_queued_acta_does_not_replace_existing_report(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path}/match.db")
    monkeypatch.setattr(db, "engine", engine)
    db.init()
    with Session(engine) as s:
        match = db.Match(title="Match", imported_at="today", run_dir="run", duration_min=90,
                         acta_url="https://www.rffm.es/acta-partido/456", acta_report={"acta_id": "456"})
        s.add(match)
        s.commit()
        match_id = match.id
    job = {"match_id": match_id, "acta_url": "https://www.rffm.es/acta-partido/123",
           "warnings": [], "run": "run", "video": "video.mp4"}
    def unexpected_fetch(_url):
        pytest.fail("Existing report must not be fetched or overwritten")
    monkeypatch.setattr(acta, "fetch", unexpected_fetch)
    process.Runner(job).import_acta()
    with Session(engine) as s:
        assert s.get(db.Match, match_id).acta_report == {"acta_id": "456"}
