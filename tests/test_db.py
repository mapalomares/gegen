"""Match history import: a tiny fake run folder goes into a throwaway SQLite database."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from gegen import db


def _fake_run(d):
    rows = []
    for f in range(40):   # team 0 left half (keeper role 10 near x=5), team 1 right half
        t = f * 0.08
        for team, base in ((0, 30.0), (1, 75.0)):
            for role in (0, 10):
                x = (5.0 if team == 0 else 100.0) if role == 10 else base + f * 0.1
                rows.append(dict(frame=f, t=t, kind="player", id=team * 10 + role, team=team, role=role, role_frame=role,
                                 px=x, py=34.0))
    pd.DataFrame(rows).to_parquet(d / "tracks.parquet")
    pd.DataFrame([dict(t=1.0, kind="pass", team=0, frm=0, to=10, frm_role=0, to_role=10, x0=30, y0=34, x1=5, y1=34),
                  dict(t=2.0, kind="turnover", team=0, frm=0, to=11, frm_role=0, to_role=-1, x0=31, y0=34, x1=np.nan, y1=np.nan)]
                 ).to_csv(d / "events.csv", index=False)
    pd.DataFrame([dict(t=2.5, team=1, role=0, outcome="goal", x=95.0, y=34.0, xg=0.3)]).to_csv(d / "shots.csv", index=False)
    (d / "stats.json").write_text(json.dumps(dict(duration_min=1.0, team_colors=["#ff0000", "#ffffff"], team_names=["Reds", "Whites"],
                                                  teams={"0": dict(goals=0), "1": dict(goals=1)})))


@pytest.mark.parametrize(("names", "report", "expected"), [
    (["Away", "Home"], {"home": {"name": "Home"}, "away": {"name": "Away"}}, 1),
    (["Away", "Different local name"], {"home": {"name": "Home"}, "away": {"name": "Away"}}, 1),
    (["Hóme", "Away"], {"home": {"name": "HOME"}, "away": {"name": "Away"}}, 0),
    (["Team A", "Team B"], {"home": {"name": "Home"}, "away": {"name": "Away"}}, None),
    (["Away", "Away"], {"home": {"name": "Home"}, "away": {"name": "Away"}}, None),
    (["Away", "Home"], {"acta_id": "123"}, None),
    (["Away", "Home"], None, None),
])
def test_acta_home_side(names, report, expected):
    match = db.Match(acta_report=report)
    match.teams = [db.Team(side=side, name=name) for side, name in enumerate(names)]
    assert db.acta_home_side(match) == expected


def test_official_home_side_in_match_responses(tmp_path, monkeypatch):
    from gegen import api, export

    run = tmp_path / "run"
    run.mkdir()
    _fake_run(run)
    engine = create_engine(f"sqlite:///{tmp_path}/match.db")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(api, "engine", engine)
    mid = db.import_run(run)
    with Session(engine) as session:
        match = session.get(db.Match, mid)
        match.teams[0].name, match.teams[1].name = "Away", "Home"
        match.acta_report = {"home": {"name": "Home"}, "away": {"name": "Away"}}
        session.commit()

    summary, detail = api.matches()[0], api.match(mid)
    assert summary["home_side"] == detail["home_side"] == 1
    assert [t["name"] for t in detail["teams"]] == ["Away", "Home"]
    assert export.tables(detail)["Teams"][0] == ["", "Home", "Away"]


def test_migrates_legacy_halftime_to_both_period_edges():
    old_engine = db.engine
    with tempfile.TemporaryDirectory() as tmp:
        engine = create_engine(f"sqlite:///{tmp}/legacy.db")
        with engine.begin() as c:
            c.exec_driver_sql("CREATE TABLE match (id INTEGER PRIMARY KEY, halftime_s FLOAT)")
            c.exec_driver_sql("INSERT INTO match (id, halftime_s) VALUES (1, 123.0)")
        db.engine = engine
        try:
            db.init()
            with engine.connect() as c:
                first, second = c.exec_driver_sql(
                    "SELECT first_half_end_s, second_half_start_s FROM match WHERE id=1"
                ).one()
                columns = {row[1] for row in c.exec_driver_sql("PRAGMA table_info(match)")}
                player_columns = {row[1] for row in c.exec_driver_sql("PRAGMA table_info(player)")}
            assert first == second == 123.0
            assert {"acta_url", "acta_report"} <= columns
            assert {"start_s", "end_s"} <= player_columns
        finally:
            db.engine = old_engine


def test_migrates_existing_players_to_full_match_intervals():
    old_engine = db.engine
    with tempfile.TemporaryDirectory() as tmp:
        engine = create_engine(f"sqlite:///{tmp}/legacy.db")
        with engine.begin() as c:
            c.exec_driver_sql("CREATE TABLE match (id INTEGER PRIMARY KEY, duration_min FLOAT)")
            c.exec_driver_sql("INSERT INTO match (id, duration_min) VALUES (1, 5.0)")
            c.exec_driver_sql(
                "CREATE TABLE player (id INTEGER PRIMARY KEY, match_id INTEGER, side INTEGER, role INTEGER, "
                "position TEXT, name TEXT, number INTEGER, x FLOAT, y FLOAT, stats JSON)"
            )
            c.exec_driver_sql(
                "INSERT INTO player (id, match_id, side, role, position, name, number, x, y, stats) "
                "VALUES (1, 1, 0, 0, 'centre mid', 'Starter', 9, 10, 20, '{}')"
            )
        db.engine = engine
        try:
            db.init()
            with engine.connect() as c:
                start_s, end_s = c.exec_driver_sql("SELECT start_s, end_s FROM player WHERE id=1").one()
            assert (start_s, end_s) == (0, 300)
        finally:
            db.engine = old_engine


def test_half_time_excludes_stats_without_deleting_events_and_is_reversible(tmp_path, monkeypatch):
    from gegen import api, export

    run = tmp_path / "run"
    run.mkdir()
    _fake_run(run)
    engine = create_engine(f"sqlite:///{tmp_path}/match.db")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(api, "engine", engine)
    mid = db.import_run(run, "Match")
    with Session(engine) as s:
        m = s.get(db.Match, mid)
        m.shots.extend([db.Shot(t=t, side=0, role=0, outcome="goal", source="human", review="confirmed")
                        for t in (0.5, 1.0, 2.0)])
        s.commit()
        pid = next(p.id for p in m.players if p.side == 0 and p.role == 0)

    period = [{"passes": 0, "possession_pct": 50.0}, {"passes": 0, "possession_pct": 50.0}]
    monkeypatch.setattr(api, "_cached_period_stats", lambda *args: {"first": period, "second": period, "full": period})
    api.set_halftime_marker(mid, "first-end", api.HalftimeEdit(t=1.0))
    assert len(api.events(mid)) == 2  # one marker alone must not exclude anything
    api.set_halftime_marker(mid, "second-start", api.HalftimeEdit(t=2.0))
    from fastapi.testclient import TestClient
    client = TestClient(api.app)
    assert [event["t"] for event in client.get(f"/api/matches/{mid}/events").json()] == [2.0]
    assert [event["t"] for event in client.get(f"/api/matches/{mid}/events?include_break=true").json()] == [1.0, 2.0]
    assert [event["t"] for event in client.get(f"/api/matches/{mid}/events?include_break=true&kind=pass").json()] == [1.0]
    match = api.match(mid)
    p = next(p for p in match["players"] if p["id"] == pid)
    assert [e["t"] for e in api.events(mid)] == [2.0]
    assert p["stats"]["passes"] == 0 and p["stats"]["lost"] == 1
    assert p["stats"]["goals"] == 2 and match["teams"][0]["stats"]["goals"] == 2
    assert [shot["t"] for shot in api.player(pid)["shots"]] == [0.5, 2.0]
    assert len(export.tables(match)["Shots"]) == 4  # header, two active goals and the other team's shot
    with Session(engine) as s:
        assert len(s.get(db.Match, mid).events) == 2
        assert len(s.get(db.Match, mid).shots) == 4

    api.clear_halftime_marker(mid, "second-start")
    restored = api.match(mid)
    p = next(p for p in restored["players"] if p["id"] == pid)
    assert p["stats"]["passes"] == 1 and p["stats"]["goals"] == 3
    assert restored["teams"][0]["stats"]["goals"] == 3
    assert len(api.events(mid)) == 2


def test_import_run_and_keep_names():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run, "Reds v Whites")
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            assert [t.name for t in m.teams] == ["Reds", "Whites"]
            p = {(x.side, x.role): x for x in m.players}
            assert p[(0, 10)].position == "goalkeeper"
            assert p[(0, 0)].stats["passes"] == 1 and p[(0, 0)].stats["lost"] == 1
            assert p[(1, 0)].stats["goals"] == 1
            p[(0, 0)].name, p[(0, 0)].number = "Someone", 9
            m.first_half_end_s, m.second_half_start_s, m.first_half_left_team = 5.0, 8.0, 1
            m.acta_url = "https://www.rffm.es/acta-partido/123"
            m.acta_report = {"acta_id": "123"}
            s.commit()
        assert db.import_run(run, "Reds v Whites") == mid   # re-import keeps the id...
        with Session(db.engine) as s:
            again = {(x.side, x.role): x for x in s.get(db.Match, mid).players}
            assert (again[(0, 0)].name, again[(0, 0)].number) == ("Someone", 9)   # ...and typed names
            match = s.get(db.Match, mid)
            assert (match.first_half_end_s, match.second_half_start_s) == (5.0, 8.0)
            assert match.first_half_left_team == 1
            assert (match.acta_url, match.acta_report) == (
                "https://www.rffm.es/acta-partido/123", {"acta_id": "123"},
            )


def test_direction_normalizes_positions_and_preserves_input():
    rows = pd.DataFrame([dict(t=1.0, px=20.0, py=15.0), dict(t=5.0, px=80.0, py=45.0)])
    result = db.normalized_coordinates(rows, 3.0, 5.0, 0, 100.0, 60.0, [("px", "py")])
    assert result[["px", "py"]].values.tolist() == [[20.0, 15.0], [20.0, 15.0]]
    assert rows.iloc[1].px == 80.0
    assert db.normalized_coordinates(rows, 3.0, 5.0, None, 100.0, 60.0, [("px", "py")]).equals(rows)


def test_direction_change_rebuilds_events_without_changing_reviewed_shots(tmp_path, monkeypatch):
    from gegen import api

    run = tmp_path / "run"
    run.mkdir()
    _fake_run(run)
    engine = create_engine(f"sqlite:///{tmp_path}/match.db")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(api, "engine", engine)
    mid = db.import_run(run)
    with Session(engine) as session:
        match = session.get(db.Match, mid)
        match.first_half_end_s, match.second_half_start_s = 1.0, 2.0
        match.acta_report = {"acta_id": "123"}
        match.shots[0].review = "confirmed"
        match.shots.append(db.Shot(t=0.5, side=0, role=-1, outcome="goal", source="human", review="confirmed"))
        session.commit()
        shots = [(s.id, s.t, s.side, s.outcome, s.review) for s in match.shots]

    calls = []
    def regenerate(run_dir, first_end, second_start, first_left, output):
        calls.append((first_end, second_start, first_left))
        frame = pd.read_csv(run_dir / "events.csv")
        frame.loc[0, "x0"] = 40 if first_left is not None and second_start is not None else 30
        frame.to_csv(output, index=False)
    monkeypatch.setattr(api, "_regenerate_direction_events", regenerate)

    api.set_directions(mid, api.DirectionEdit(first_half_left_team=0))
    with Session(engine) as session:
        match = session.get(db.Match, mid)
        assert match.first_half_left_team == 0 and match.acta_report == {"acta_id": "123"}
        assert [(s.id, s.t, s.side, s.outcome, s.review) for s in match.shots] == shots
        assert match.events[0].x0 == 40
    assert pd.read_csv(run / "events.csv").iloc[0].x0 == 40
    api.clear_halftime_marker(mid, "second-start")
    assert calls[-1] == (1.0, None, 0)
    assert pd.read_csv(run / "events.csv").iloc[0].x0 == 30
    api.set_halftime_marker(mid, "second-start", api.HalftimeEdit(t=2.0))
    api.set_directions(mid, api.DirectionEdit(first_half_left_team=None))
    assert calls[-1] == (1.0, 2.0, None)
    assert pd.read_csv(run / "events.csv").iloc[0].x0 == 30


def test_direction_failed_commit_restores_csv_and_database(tmp_path, monkeypatch):
    from gegen import api

    run = tmp_path / "run"
    run.mkdir()
    _fake_run(run)
    engine = create_engine(f"sqlite:///{tmp_path}/match.db")
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(api, "engine", engine)
    mid = db.import_run(run)
    with Session(engine) as session:
        match = session.get(db.Match, mid)
        match.first_half_end_s, match.second_half_start_s = 1.0, 2.0
        session.commit()
    original = (run / "events.csv").read_bytes()
    def regenerate(run_dir, first_end, second_start, first_left, output):
        frame = pd.read_csv(run_dir / "events.csv")
        frame.loc[0, "x0"] = 40
        frame.to_csv(output, index=False)
    monkeypatch.setattr(api, "_regenerate_direction_events", regenerate)
    def fail_commit(self):
        raise RuntimeError("commit failed")
    monkeypatch.setattr(Session, "commit", fail_commit)
    with pytest.raises(RuntimeError, match="commit failed"):
        api.set_directions(mid, api.DirectionEdit(first_half_left_team=0))
    assert (run / "events.csv").read_bytes() == original
    with Session(engine) as session:
        match = session.get(db.Match, mid)
        assert match.first_half_left_team is None and match.events[0].x0 == 30


def test_shot_reviews_survive_reimport():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            m.shots[0].review = "rejected"
            m.shots.append(db.Shot(t=1.5, side=0, role=0, outcome="saved", source="human", review="confirmed"))
            s.commit()
            assert db.shot_totals(m.shots) == dict(shots=1, shots_on_target=1, goals=0, xg=0.0)   # the rejected goal is out
        pd.DataFrame([dict(t=3.5, team=1, role=0, outcome="goal", x=95.0, y=34.0, xg=0.3)]).to_csv(run / "shots.csv", index=False)
        db.import_run(run)   # re-detected 1 s later: same shot, verdict kept; the hand-added one stays
        with Session(db.engine) as s:
            got = sorted((x.t, x.source, x.review) for x in s.get(db.Match, mid).shots)
            assert got == [(1.5, "human", "confirmed"), (3.5, "detector", "rejected")]


def test_shot_edits_survive_reimport():
    """A person moved a detected shot's time and changed its outcome: re-detection finds the same shot, the edit stays."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            x = s.get(db.Match, mid).shots[0]
            x.original = dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome)
            x.t, x.outcome, x.review = 20.0, "saved", "confirmed"
            s.commit()
        db.import_run(run)
        with Session(db.engine) as s:
            (x,) = s.get(db.Match, mid).shots
            assert (x.t, x.outcome, x.review, x.original["t"]) == (20.0, "saved", "confirmed", 2.5)
            assert db.shot_totals([x])["goals"] == 0   # the score follows the edit


def test_substitution_splits_stats_and_survives_reimport():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            starter = next(p for p in m.players if p.side == 0 and p.role == 0)
            starter.name, starter.number, starter.end_s = "Starter", 9, 1.5
            sub = db.Player(
                match_id=mid, side=starter.side, role=starter.role, position=starter.position,
                name="Substitute", number=14, start_s=1.5, end_s=60,
                x=starter.x, y=starter.y, stats={},
            )
            m.players.append(sub)
            m.shots.extend([
                db.Shot(match_id=mid, t=1.4, side=0, role=0, outcome="goal", source="human", review="confirmed"),
                db.Shot(match_id=mid, t=1.5, side=0, role=0, outcome="saved", source="human", review="confirmed"),
            ])
            db.recalculate_player_stats(m)
            s.commit()
            assert starter.stats["passes"] == 1 and starter.stats["lost"] == 0
            assert starter.stats["goals"] == 1 and starter.stats["shots"] == 1
            assert sub.stats["passes"] == 0 and sub.stats["lost"] == 1
            assert sub.stats["goals"] == 0 and sub.stats["shots"] == 1

        db.import_run(run)
        with Session(db.engine) as s:
            appearances = sorted(
                (p for p in s.get(db.Match, mid).players if p.side == 0 and p.role == 0),
                key=lambda p: p.start_s,
            )
            assert [(p.name, p.number, p.start_s, p.end_s) for p in appearances] == [
                ("Starter", 9, 0, 1.5), ("Substitute", 14, 1.5, 60),
            ]
            assert [(p.stats["passes"], p.stats["lost"], p.stats["shots"]) for p in appearances] == [
                (1, 0, 1), (0, 1, 1),
            ]


def test_substitution_api_adds_and_removes_an_appearance():
    from fastapi import HTTPException

    old_engine = db.engine
    api_module = None
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        engine = create_engine(f"sqlite:///{tmp}/t.db")
        db.engine = engine
        try:
            from gegen import api as api_module

            api_module.engine = engine
            mid = db.import_run(run)
            with Session(engine) as s:
                starter = next(p for p in s.get(db.Match, mid).players if p.side == 0 and p.role == 0)
                starter.name, starter.number = "Starter", 9
                starter_id = starter.id
                s.commit()
            incoming = api_module.add_substitution(
                mid, api_module.SubstitutionIn(time_s=1.5, player_out_id=starter_id, player_in_name="Substitute", player_in_number=14)
            )
            assert incoming["start_s"] == 1.5 and incoming["end_s"] == 60
            with Session(engine) as s:
                appearances = sorted(
                    (p for p in s.get(db.Match, mid).players if p.side == 0 and p.role == 0),
                    key=lambda p: p.start_s,
                )
                assert [(p.name, p.start_s, p.end_s) for p in appearances] == [
                    ("Starter", 0, 1.5), ("Substitute", 1.5, 60),
                ]
                assert [p.stats["passes"] for p in appearances] == [1, 0]
            assert api_module.delete_substitution(incoming["id"]) == {"deleted": incoming["id"]}
            with Session(engine) as s:
                (starter,) = [p for p in s.get(db.Match, mid).players if p.side == 0 and p.role == 0]
                assert (starter.name, starter.start_s, starter.end_s, starter.stats["passes"], starter.stats["lost"]) == (
                    "Starter", 0, 60, 1, 1,
                )
            with pytest.raises(HTTPException) as err:
                api_module.add_substitution(
                    mid, api_module.SubstitutionIn(time_s=60, player_out_id=starter_id, player_in_name="Substitute")
                )
            assert err.value.status_code == 422
        finally:
            if api_module is not None:
                api_module.engine = old_engine
            db.engine = old_engine
            engine.dispose()


def test_detected_shot_next_to_a_hand_added_one_is_not_doubled():
    """A person added a shot the detector missed; a later run detects it too: the match keeps one shot, theirs."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        pd.DataFrame(columns=["t", "team", "role", "outcome", "x", "y", "xg"]).to_csv(run / "shots.csv", index=False)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            m.shots.append(db.Shot(t=10.0, side=1, role=-1, outcome="saved", source="human", review="confirmed"))
            s.commit()
        pd.DataFrame([dict(t=11.0, team=1, role=0, outcome="blocked", x=95.0, y=34.0, xg=0.1)]).to_csv(run / "shots.csv", index=False)
        db.import_run(run)
        with Session(db.engine) as s:
            (x,) = s.get(db.Match, mid).shots
            assert (x.source, x.t, x.outcome) == ("human", 10.0, "saved")


def test_reviewed_detected_shot_next_to_a_hand_added_one_stays():
    """A person confirmed a detected shot and added another right next to it (a block, then the goal): both stay."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        run.mkdir()
        _fake_run(run)
        db.engine = create_engine(f"sqlite:///{tmp}/t.db")
        mid = db.import_run(run)   # detector shot at 2.5 s, team 1
        with Session(db.engine) as s:
            m = s.get(db.Match, mid)
            m.shots[0].review = "confirmed"
            m.shots.append(db.Shot(t=1.6, side=1, role=-1, outcome="goal", source="human", review="confirmed"))
            s.commit()
        db.import_run(run)
        with Session(db.engine) as s:
            got = sorted((x.source, x.t, x.review) for x in s.get(db.Match, mid).shots)
            assert got == [("detector", 2.5, "confirmed"), ("human", 1.6, "confirmed")]
