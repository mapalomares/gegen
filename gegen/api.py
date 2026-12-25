"""Web API for the match history: matches, teams, players, events, videos and per-player maps.

Usage: python -m gegen.api   (http://127.0.0.1:8000; serves the built web app from web/dist when present)
Dev:   uvicorn gegen.api:app --reload, plus `npm run dev` in web/ (proxies /api to port 8000)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache, wraps
from typing import Literal
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from . import auth, db
from .db import Drawing, Event, Match, Player, Shot, engine

app = FastAPI(title="gegen")
auth.install(app)
db.init()
_match_mutation_lock = threading.RLock()


def _serialize_match_mutation(fn):
    @wraps(fn)
    def locked(*args, **kwargs):
        with _match_mutation_lock:
            return fn(*args, **kwargs)
    return locked


def _match(s, match_id):
    m = s.get(Match, match_id)
    if not m:
        raise HTTPException(404, "match not found")
    return m


def _player(p):
    return dict(id=p.id, side=p.side, role=p.role, position=p.position, name=p.name, number=p.number,
                start_s=p.start_s, end_s=p.end_s, x=p.x, y=p.y, stats=p.stats)


@lru_cache(maxsize=8)
def _cached_period_stats(run_dir, first_half_end_s, second_half_start_s,
                         first_half_left_team, tracks_mtime_ns, events_mtime_ns, camera_mtime_ns):
    from .periods import from_run
    return from_run(run_dir, first_half_end_s, second_half_start_s, first_half_left_team)


def _period_stats(m):
    if m.first_half_end_s is None or m.second_half_start_s is None:
        return None
    run = Path(m.run_dir)
    tracks, events = run / "tracks.parquet", run / "events.csv"
    if not tracks.exists() or not events.exists():
        raise HTTPException(409, "tracking data is missing; half-time stats cannot be calculated")
    camera = run / "camera.parquet"
    base = _cached_period_stats(
        str(run), m.first_half_end_s, m.second_half_start_s,
        m.first_half_left_team,
        tracks.stat().st_mtime_ns, events.stat().st_mtime_ns,
        camera.stat().st_mtime_ns if camera.exists() else 0,
    )
    result = {}
    for period, stats in base.items():
        rows = []
        for side in (0, 1):
            shots = [x for x in m.shots if x.side == side and (
                x.t < m.first_half_end_s if period == "first" else
                x.t >= m.second_half_start_s if period == "second" else
                db.in_play(x.t, m.first_half_end_s, m.second_half_start_s)
            )]
            rows.append(stats[side] | db.shot_totals(shots, match=m))
        result[period] = rows
    return result


def _media(m):
    run = Path(m.run_dir)
    have = dict(review=(run / "review.mp4").exists(),   # gegen.review: pitch lines, players, ball over the video
                original=bool(m.video and Path(m.video).exists()), annotated=(run / "annotated.mp4").exists(),
                tactical=(run / "tracks.parquet").exists())   # drawn live in the browser from the tracking data
    return [k for k, v in have.items() if v]


def camera_view(fit):
    """Camera height and distance back from the near touchline, from a stitched-view pitch fit (gegen.panofit:
    h = camera height, Y = distance to the pitch's long axis, metres). A low or far-back camera squashes the far
    side: far players and the ball become a few pixels. Judged on what the user can change (raise it, move it
    closer), not the viewing angle alone, which a big pitch keeps low even with a full mast.
    level: low (< 5 m high or > 20 m back), limited (< 6.5 m or > 12 m), else good."""
    if not fit or not all(k in fit for k in ("h", "Y", "W")):
        return None
    h, back = float(fit["h"]), float(fit["Y"] - fit["W"] / 2)
    level = "low" if h < 5 or back > 20 else "limited" if h < 6.5 or back > 12 else "good"
    return dict(height=round(h, 1), behind=round(back, 1), level=level)


def _camera(run):
    run = Path(run)
    if (run / "pitch_paint.json").exists():   # measured on the paint: camera foot in pitch metres, height
        C, pz = np.load(run / "camera_C.npy"), json.loads((run / "pitch.json").read_text())
        back = max(C[1] - pz["W"], -C[1], 0.0)
        return camera_view(dict(h=-C[2], Y=back + pz["W"] / 2, W=pz["W"]))
    for f, key in (("pitchmap_used.json", "fit"), ("pitchmap_fit.json", None)):
        if (run / f).exists():
            d = json.loads((run / f).read_text())
            return camera_view(d[key] if key else d)
    if (run / "camera_C.npy").exists() and (run / "pitch.json").exists():   # any other fitted camera (gegen.steady, by hand)
        C, pz = np.load(run / "camera_C.npy"), json.loads((run / "pitch.json").read_text())
        if len(C) >= 3 and abs(C[2]) > 0.5:   # zeros: an image-only follow with no camera position
            back = max(C[1] - pz["W"], -C[1], 0.0)
            return camera_view(dict(h=abs(C[2]), Y=back + pz["W"] / 2, W=pz["W"]))
    return None


@app.get("/api/matches")
def matches():
    with Session(engine) as s:
        return [dict(id=m.id, title=m.title, played_on=m.played_on, duration_min=m.duration_min,
                     home_side=db.acta_home_side(m),
                     to_review=sum(sh.review is None and db.in_play(sh.t, m.first_half_end_s, m.second_half_start_s) for sh in m.shots),
                     teams=[dict(id=t.id, side=t.side, name=t.name, color=t.color,
                                 goals=db.shot_totals(m.shots, t.side, first_half_end_s=m.first_half_end_s,
                                                      second_half_start_s=m.second_half_start_s)["goals"]) for t in m.teams])
                for m in s.scalars(select(Match).order_by(Match.played_on.desc(), Match.id.desc()))]


@app.get("/api/matches/{match_id}")
def match(match_id: int):
    with Session(engine) as s:
        m = _match(s, match_id)
        periods = _period_stats(m)
        def live(p):   # shot numbers follow the review: rejected shots don't count
            d = _player(p)
            tot = db.shot_totals(m.shots, p.side, p.role, p.start_s, p.end_s, m.first_half_end_s, m.second_half_start_s, match=m)
            d["stats"] = d["stats"] | dict(shots=tot["shots"], goals=tot["goals"], xg=tot["xg"])
            return d
        return dict(id=m.id, title=m.title, played_on=m.played_on, duration_min=m.duration_min, media=_media(m), camera=_camera(m.run_dir),
                    home_side=db.acta_home_side(m),
                    first_half_end_s=m.first_half_end_s, second_half_start_s=m.second_half_start_s,
                    first_half_left_team=m.first_half_left_team,
                    acta_url=m.acta_url, acta_report=m.acta_report,
                    period_stats=periods,
                    pitch=[m.pitch_l, m.pitch_w],
                    teams=[dict(id=t.id, side=t.side, name=t.name, color=t.color,
                                stats=(periods["full"][t.side] if periods else t.stats)
                                      | {k: v for k, v in db.shot_totals(
                                          m.shots, t.side, first_half_end_s=m.first_half_end_s,
                                          second_half_start_s=m.second_half_start_s).items()
                                         if k in ("shots", "shots_on_target", "goals")})
                           for t in m.teams],
                    players=[live(p) for p in m.players],
                    shots=[_shot(x, m) for x in sorted(m.shots, key=lambda x: x.t)])


class TeamNames(BaseModel):
    names: tuple[str, str]


class ActaLink(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


@app.put("/api/matches/{match_id}/acta")
def load_acta(match_id: int, body: ActaLink):
    from .acta import ActaError, ActaURLInvalid, fetch
    try:
        url, report = fetch(body.url)
    except ActaURLInvalid as e:
        raise HTTPException(422, str(e)) from e
    except ActaError as e:
        raise HTTPException(502, str(e)) from e
    with Session(engine) as s:
        m = _match(s, match_id)
        m.acta_url, m.acta_report = url, report
        s.commit()
        return dict(acta_url=m.acta_url, acta_report=m.acta_report)


@app.patch("/api/matches/{match_id}/teams")
def edit_team_names(match_id: int, body: TeamNames):
    names = [name.strip() for name in body.names]
    if any(not name or len(name) > 120 for name in names):
        raise HTTPException(422, "team names must contain 1–120 characters")
    with Session(engine) as s:
        m = _match(s, match_id)
        teams = {t.side: t for t in m.teams}
        if set(teams) != {0, 1}:
            raise HTTPException(409, "match must have two teams")
        for side, name in enumerate(names):
            teams[side].name = name
        s.commit()
        return [dict(id=teams[k].id, side=k, name=teams[k].name) for k in (0, 1)]


class HalftimeEdit(BaseModel):
    t: float = Field(gt=0)


def _check_half_time(m, t):
    if t >= m.duration_min * 60:
        raise HTTPException(422, "half-time marker must be before the end of the video")


def _regenerate_direction_events(run, first_end, second_start, first_left, output):
    command = [sys.executable, "-m", "gegen.directions", str(run), str(output)]
    for flag, value in (("--first-end", first_end), ("--second-start", second_start), ("--first-left", first_left)):
        if value is not None:
            command.extend((flag, str(value)))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(command, cwd=db.ROOT, env=env, capture_output=True, text=True)
    if result.returncode:
        raise HTTPException(409, f"Could not recalculate match events: {result.stderr.strip()}")


def _commit_direction_events(s, m):
    run = Path(m.run_dir)
    job_file = run / "calib_job.json"
    if job_file.exists():
        job = json.loads(job_file.read_text())
        if job.get("state") == "running":
            from .process import alive
            if not job.get("pid") or alive(job["pid"]):
                raise HTTPException(409, "Wait for pitch calibration to finish before changing directions")
    events_file = run / "events.csv"
    if not events_file.exists():
        raise HTTPException(409, "Tracking events are missing; direction cannot be recalculated")
    fd, candidate_name = tempfile.mkstemp(prefix=".direction-events-", suffix=".part", dir=run)
    os.close(fd)
    candidate = Path(candidate_name)
    backup = None
    replaced = False
    try:
        _regenerate_direction_events(run, m.first_half_end_s, m.second_half_start_s,
                                     m.first_half_left_team, candidate)
        frame = pd.read_csv(candidate)
        s.execute(delete(Event).where(Event.match_id == m.id))
        s.add_all(Event(
            match_id=m.id, t=float(r.t), kind=r.kind, side=int(r.team),
            from_role=int(r.frm_role), to_role=int(r.to_role),
            x0=db._num(r.x0), y0=db._num(r.y0), x1=db._num(r.x1), y1=db._num(r.y1),
        ) for r in frame.itertuples())
        db.recalculate_player_stats(m, events=frame)
        s.flush()
        fd, backup_name = tempfile.mkstemp(prefix=".direction-events-backup-", suffix=".part", dir=run)
        os.close(fd)
        backup = Path(backup_name)
        shutil.copy2(events_file, backup)
        candidate.replace(events_file)
        replaced = True
        try:
            s.commit()
        except BaseException:
            backup.replace(events_file)
            replaced = False
            backup = None
            raise
        replaced = False
    finally:
        candidate.unlink(missing_ok=True)
        if backup is not None and not replaced:
            backup.unlink(missing_ok=True)


def _update_half_time_stats(s, m, previous):
    current = (m.first_half_end_s, m.second_half_start_s)
    if current != previous and (all(t is not None for t in previous) or all(t is not None for t in current)):
        if m.first_half_left_team is not None:
            _commit_direction_events(s, m)
        else:
            db.recalculate_player_stats(m)


class DirectionEdit(BaseModel):
    first_half_left_team: Literal[0, 1] | None


@app.put("/api/matches/{match_id}/directions")
@_serialize_match_mutation
def set_directions(match_id: int, body: DirectionEdit):
    with Session(engine) as s:
        m = _match(s, match_id)
        if body.first_half_left_team is not None and (m.first_half_end_s is None or m.second_half_start_s is None):
            raise HTTPException(422, "Mark both half-time boundaries before setting attack directions")
        if m.first_half_left_team != body.first_half_left_team:
            m.first_half_left_team = body.first_half_left_team
            _commit_direction_events(s, m)
        return dict(first_half_left_team=m.first_half_left_team)


@app.put("/api/matches/{match_id}/halftime/{marker}")
@_serialize_match_mutation
def set_halftime_marker(match_id: int, marker: Literal["first-end", "second-start"], body: HalftimeEdit):
    with Session(engine) as s:
        m = _match(s, match_id)
        previous = (m.first_half_end_s, m.second_half_start_s)
        _check_half_time(m, body.t)
        if marker == "first-end":
            if m.second_half_start_s is not None and body.t > m.second_half_start_s:
                raise HTTPException(422, "first-half end must not be after second-half start")
            m.first_half_end_s = body.t
        else:
            if m.first_half_end_s is not None and body.t < m.first_half_end_s:
                raise HTTPException(422, "second-half start must not be before first-half end")
            m.second_half_start_s = body.t
        _update_half_time_stats(s, m, previous)
        s.commit()
        return dict(first_half_end_s=m.first_half_end_s, second_half_start_s=m.second_half_start_s)


@app.delete("/api/matches/{match_id}/halftime/{marker}")
@_serialize_match_mutation
def clear_halftime_marker(match_id: int, marker: Literal["first-end", "second-start"]):
    with Session(engine) as s:
        m = _match(s, match_id)
        previous = (m.first_half_end_s, m.second_half_start_s)
        if marker == "first-end":
            m.first_half_end_s = None
        else:
            m.second_half_start_s = None
        _update_half_time_stats(s, m, previous)
        s.commit()
        return dict(first_half_end_s=m.first_half_end_s, second_half_start_s=m.second_half_start_s)


@app.put("/api/matches/{match_id}/halftime")
@_serialize_match_mutation
def mark_halftime(match_id: int, body: HalftimeEdit):
    with Session(engine) as s:
        m = _match(s, match_id)
        previous = (m.first_half_end_s, m.second_half_start_s)
        _check_half_time(m, body.t)
        m.first_half_end_s = body.t
        m.second_half_start_s = body.t
        _update_half_time_stats(s, m, previous)
        s.commit()
        return dict(first_half_end_s=m.first_half_end_s, second_half_start_s=m.second_half_start_s)


@app.delete("/api/matches/{match_id}/halftime")
@_serialize_match_mutation
def clear_halftime(match_id: int):
    with Session(engine) as s:
        m = _match(s, match_id)
        previous = (m.first_half_end_s, m.second_half_start_s)
        m.first_half_end_s = None
        m.second_half_start_s = None
        _update_half_time_stats(s, m, previous)
        s.commit()
        return dict(first_half_end_s=None, second_half_start_s=None)


@app.get("/api/matches/{match_id}/report.{kind}")
def report(match_id: int, kind: Literal["pdf", "xlsx"]):
    """The match stats as a PDF report or an Excel workbook."""
    from . import export
    m = match(match_id)
    if kind == "pdf":
        evs = [e for e in events(match_id) if e["kind"] in ("pass", "turnover") and e["x0"] is not None and e["x1"] is not None]
        if m["first_half_left_team"] is not None and m["first_half_end_s"] is not None and m["second_half_start_s"] is not None:
            length, width = m["pitch"]
            for e in evs:
                if e["t"] >= m["second_half_start_s"]:
                    e["x0"], e["x1"] = length - e["x0"], length - e["x1"]
                    e["y0"] = width - e["y0"] if e["y0"] is not None else None
                    e["y1"] = width - e["y1"] if e["y1"] is not None else None
            for shot in m["shots"]:
                if shot["t"] >= m["second_half_start_s"] and shot["x"] is not None and shot["y"] is not None:
                    shot["x"], shot["y"] = length - shot["x"], width - shot["y"]
        maps = {p["id"]: dict(heat=player_heat(p["id"], 42, 28)["cells"],   # the dashboard's 2.5 m zones
                              passes=[e for e in evs if e["side"] == p["side"] and e["from_role"] == p["role"]
                                      and p["start_s"] <= e["t"] < p["end_s"]])
                for p in m["players"]} if "tactical" in m["media"] else {}
        body = export.pdf(m, maps)
    else:
        body = export.xlsx(m)
    mime = "application/pdf" if kind == "pdf" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return Response(body, media_type=mime, headers={"Content-Disposition": f'attachment; filename="gegen-match-{match_id}.{kind}"'})


def _shot(x, match=None):
    return dict(id=x.id, t=x.t, side=x.side, role=x.role, outcome=x.outcome, x=x.x, y=x.y, xg=db.shot_xg(x, match), source=x.source, review=x.review,
                edited=bool(x.original))


def _forget_shot_map(s, x):
    m = s.get(Match, x.match_id)
    for player in m.players:
        if player.side == x.side and player.role == x.role:
            folder = Path(m.run_dir) / "platform"
            prefix = f"{player.id}_{player.start_s:g}_{player.end_s:g}"
            (folder / f"{prefix}_shots.png").unlink(missing_ok=True)
            for path in folder.glob(f"{prefix}_*_*_shots.png"):
                path.unlink(missing_ok=True)


Outcome = Literal["goal", "saved", "blocked", "off target", "on target / unclear"]


class ShotEdit(BaseModel):
    """Only the fields sent are changed. review None clears the verdict."""
    review: Literal["confirmed", "rejected"] | None = None
    t: float | None = Field(None, ge=0)
    side: Literal[0, 1] | None = None
    role: int | None = Field(None, ge=-1, le=10)
    outcome: Outcome | None = None
    reset: bool = False   # back to what the detector said, unreviewed


@app.patch("/api/shots/{shot_id}")
def edit_shot(shot_id: int, body: ShotEdit):
    """A person's verdict on a shot, or a correction of its time, team, player or outcome (which also confirms it)."""
    sent = body.model_fields_set
    with Session(engine) as s:
        x = s.get(Shot, shot_id)
        if not x:
            raise HTTPException(404, "shot not found")
        m = s.get(Match, x.match_id)
        if body.t is not None and body.t > m.duration_min * 60 + 60:
            raise HTTPException(422, "time is past the end of the video")
        fix = {k: getattr(body, k) for k in ("t", "side", "role", "outcome") if k in sent and getattr(body, k) is not None}
        _forget_shot_map(s, x)
        if body.reset:
            if x.original:
                for k, v in x.original.items():
                    setattr(x, k, v)
            x.original, x.review = None, None
            _forget_shot_map(s, x)
            s.commit()
            return _shot(x, m)
        if fix:
            if x.source != "human" and not x.original:   # keep what the detector said, to find the shot again on re-import
                x.original = dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome)
            if "side" in fix and "role" not in fix:
                fix["role"] = -1   # a player of the old team can't be the shooter for the new one
            for k, v in fix.items():
                setattr(x, k, v)
            x.review = "confirmed"
        if "review" in sent:
            x.review = body.review
        _forget_shot_map(s, x)
        s.commit()
        return _shot(x, m)


class NewShot(BaseModel):
    t: float = Field(ge=0)
    side: Literal[0, 1]
    role: int = Field(ge=-1, le=10)
    outcome: Outcome


@app.post("/api/matches/{match_id}/shots")
def add_shot(match_id: int, body: NewShot):
    """A shot the detector missed, added by a person at a video time."""
    with Session(engine) as s:
        m = _match(s, match_id)
        if body.t > m.duration_min * 60 + 60:
            raise HTTPException(422, "time is past the end of the video")
        x = Shot(match_id=m.id, t=body.t, side=body.side, role=body.role, outcome=body.outcome, source="human", review="confirmed")
        spot = _shot_spot(m.id, body.t, body.side)
        if spot:   # where the ball was, so the shot lands on the maps; shooter = nearest team-mate unless the person chose one
            x.x, x.y, x.xg = spot["x"], spot["y"], spot["xg"]
            if x.role < 0:
                x.role = spot["role"]
        s.add(x)
        s.flush()
        _forget_shot_map(s, x)
        s.commit()
        return _shot(x, m)


SPOT_BEFORE_S, SPOT_AFTER_S = 1.5, 0.5   # ball sighting accepted this long around the time a person gave
SHOOTER_MAX_M = 5.0   # nearest team-mate counts as the shooter only within this distance of the ball


def _shot_spot(match_id, t, side):
    """Ball position, likely shooter and xG at video time t, from the tracking; None when the ball wasn't seen."""
    from . import goals as G, pitch as P
    try:
        frames = tracking(match_id, max(0.0, t - 60), t + 60)["frames"]
    except (FileNotFoundError, HTTPException):
        return None
    near = [f for f in frames if t - SPOT_BEFORE_S <= f[0] <= t + SPOT_AFTER_S and f[2]]
    if not near:
        return None
    ft, rows, (bx, by) = min(near, key=lambda f: abs(f[0] - t))
    mates = [r for r in rows if r[1] == side and r[2] >= 0 and not r[5]]
    d, role = min(((np.hypot(r[3] - bx, r[4] - by), r[2]) for r in mates), default=(np.inf, -1))
    xs = [[r[3] for f in frames for r in f[1] if r[1] == k and not r[5]] for k in (0, 1)]
    with Session(engine) as s:
        m = s.get(Match, match_id)
        pl, pw = m.pitch_l, m.pitch_w
        if m.first_half_left_team is not None and m.first_half_end_s is not None and m.second_half_start_s is not None:
            from .periods import goal_sides
            own = goal_sides(m.first_half_left_team, m.second_half_start_s, pl)(t)[side]
            goal_x = pl if own == 0 else 0.0
            xg = float(G.xg(bx, by - pw / 2 + P.W / 2, goal_x))
            return dict(x=bx, y=by, xg=round(xg, 3), role=role if d <= SHOOTER_MAX_M else -1)
    if not all(xs):
        return dict(x=bx, y=by, xg=None, role=role if d <= SHOOTER_MAX_M else -1)
    goal_x = pl if np.median(xs[side]) < np.median(xs[1 - side]) else 0.0   # a team attacks away from where its shape sits
    xg = float(G.xg(bx, by - pw / 2 + P.W / 2, goal_x))   # xg() measures y from the default pitch's middle
    return dict(x=bx, y=by, xg=round(xg, 3), role=role if d <= SHOOTER_MAX_M else -1)


@app.delete("/api/shots/{shot_id}")
def delete_shot(shot_id: int):
    """Only shots a person added can be deleted; detected ones are rejected instead (so re-imports remember)."""
    with Session(engine) as s:
        x = s.get(Shot, shot_id)
        if not x:
            raise HTTPException(404, "shot not found")
        if x.source != "human":
            raise HTTPException(409, "detected shots can't be deleted: reject them instead")
        _forget_shot_map(s, x)
        s.delete(x)
        s.commit()
        return {"deleted": shot_id}


@app.get("/api/matches/{match_id}/events")
def events(match_id: int, kind: str | None = None, include_break: bool = False):
    with Session(engine) as s:
        m = _match(s, match_id)
        q = select(Event).where(Event.match_id == match_id).order_by(Event.t)
        if kind:
            q = q.where(Event.kind == kind)
        return [dict(t=e.t, kind=e.kind, side=e.side, from_role=e.from_role, to_role=e.to_role,
                     x0=e.x0, y0=e.y0, x1=e.x1, y1=e.y1) for e in s.scalars(q)
                if include_break or db.in_play(e.t, m.first_half_end_s, m.second_half_start_s)]


@app.get("/api/matches/{match_id}/video/{which}")
def video(match_id: int, which: str):
    """Original upload, annotated (boxes, ball, possession) or tactical (2D pitch) video; supports seeking."""
    with Session(engine) as s:
        m = _match(s, match_id)
        path = {"original": m.video and Path(m.video), "annotated": Path(m.run_dir) / "annotated.mp4", "review": Path(m.run_dir) / "review.mp4",
                "tactical": Path(m.run_dir) / "tactical.mp4"}.get(which)
    if not path or not path.exists():
        raise HTTPException(404, "no such video")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/players/{player_id}")
def player(player_id: int):
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        m = s.get(Match, p.match_id)
        shots = s.scalars(select(Shot).where(
            Shot.match_id == p.match_id, Shot.side == p.side, Shot.role == p.role,
            Shot.t >= p.start_s, Shot.t < p.end_s,
        ).order_by(Shot.t))
        return _player(p) | dict(match_id=p.match_id, shots=[_shot(x, m) for x in shots
                                    if db.in_play(x.t, m.first_half_end_s, m.second_half_start_s)])


class PlayerEdit(BaseModel):
    name: str | None = None
    number: int | None = None


class SubstitutionIn(BaseModel):
    time_s: float = Field(gt=0)
    player_out_id: int = Field(gt=0)
    player_in_name: str = Field(min_length=1, max_length=120)
    player_in_number: int | None = Field(None, ge=0, le=99)


@app.post("/api/matches/{match_id}/substitutions")
def add_substitution(match_id: int, body: SubstitutionIn):
    name = body.player_in_name.strip()
    if not name:
        raise HTTPException(422, "enter the incoming player's name")
    with Session(engine) as s:
        m = _match(s, match_id)
        if body.time_s >= m.duration_min * 60:
            raise HTTPException(422, "substitution time must be before the end of the video")
        outgoing = s.get(Player, body.player_out_id)
        if not outgoing or outgoing.match_id != m.id:
            raise HTTPException(404, "outgoing player not found in this match")
        if not outgoing.start_s < body.time_s < outgoing.end_s:
            raise HTTPException(409, "the selected player is not on the pitch at that video time")
        active = s.scalar(select(Player).where(
            Player.match_id == m.id, Player.side == outgoing.side, Player.role == outgoing.role,
            Player.start_s <= body.time_s, Player.end_s > body.time_s,
        ))
        if active is None or active.id != outgoing.id:
            raise HTTPException(409, "the selected role has already changed at that video time")
        already_on_pitch = s.scalars(select(Player).where(
            Player.match_id == m.id, Player.side == outgoing.side,
            Player.start_s <= body.time_s, Player.end_s > body.time_s,
        )).all()
        if any(
            p.id != outgoing.id and (
                (body.player_in_number is not None and p.number == body.player_in_number) or
                p.name is not None and p.name.casefold() == name.casefold()
            )
            for p in already_on_pitch
        ):
            raise HTTPException(409, "the incoming player is already assigned to an active role")
        end_s = outgoing.end_s
        outgoing.end_s = body.time_s
        incoming = Player(
            match_id=m.id, side=outgoing.side, role=outgoing.role, position=outgoing.position,
            name=name, number=body.player_in_number, start_s=body.time_s, end_s=end_s,
            x=outgoing.x, y=outgoing.y, stats={},
        )
        s.add(incoming)
        s.flush()
        db.recalculate_player_stats(m)
        s.commit()
        return _player(incoming)


@app.delete("/api/players/{player_id}/substitution")
def delete_substitution(player_id: int):
    with Session(engine) as s:
        incoming = s.get(Player, player_id)
        if not incoming:
            raise HTTPException(404, "player appearance not found")
        if incoming.start_s <= 0:
            raise HTTPException(409, "a starter appearance cannot be removed")
        outgoing = s.scalar(select(Player).where(
            Player.match_id == incoming.match_id, Player.side == incoming.side,
            Player.role == incoming.role, Player.end_s == incoming.start_s,
        ))
        if not outgoing:
            raise HTTPException(409, "the preceding appearance is missing")
        outgoing.end_s = incoming.end_s
        m = s.get(Match, incoming.match_id)
        s.delete(incoming)
        s.flush()
        db.recalculate_player_stats(m)
        s.commit()
        return {"deleted": player_id}


@app.patch("/api/players/{player_id}")
def edit_player(player_id: int, body: PlayerEdit):
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        p.name = (body.name or "").strip() or None
        p.number = body.number
        s.commit()
        return _player(p)


def _positions(run_dir):
    f = Path(run_dir) / "tracks.parquet"
    return _positions_at(str(f), f.stat().st_mtime)   # re-read when the match is re-processed


@lru_cache(maxsize=2)
def _positions_at(path, mtime):
    t = pd.read_parquet(path, columns=["t", "kind", "team", "role", "role_frame", "px", "py"])
    return db.player_rows(t)


TRACK_WINDOW_S = 120   # longest stretch of tracking one request may ask for


def _tracking(run_dir):
    f, q = Path(run_dir) / "tracks.parquet", Path(run_dir) / "people.parquet"
    return _tracking_at(str(f), (f.stat().st_mtime, q.stat().st_mtime if q.exists() else 0))   # re-read on re-processing


@lru_cache(maxsize=2)
def _tracking_at(path, mtimes):
    run_dir = Path(path).parent
    t = pd.read_parquet(Path(run_dir) / "tracks.parquet", columns=["t", "kind", "team", "role_frame", "id", "px", "py", "decoy"])
    t = t[t.px.notna() & t.px.between(-10, 130) & t.py.between(-10, 95)]   # any pitch size up to 120 x 90
    real = ~t.decoy.astype("boolean").fillna(False).astype(bool)
    t = t[(t.kind == "player") | ((t.kind == "ball") & real)].sort_values("t").reset_index(drop=True)
    b = t[t.kind == "ball"].drop_duplicates("t")
    t = t.drop(b.index[~steady_ball(b.t.values, b.px.values, b.py.values)])
    t["est"] = False
    people = Path(run_dir) / "people.parquet"   # every player all match, off-camera stretches estimated (gegen.people)
    if people.exists():
        q = pd.read_parquet(people)
        if "hide" in q:   # only what the camera sees is drawn (gegen.offcam.drawn); guesses are kept for distances
            q = q[~q.hide]
        # dot id = tracker piece: a dot stays on one box; when the name moves to another box only the label moves
        pid = np.where(q.drawn, 200_000 + q.piece, np.where(q.person >= 0, q.person, 200_000 + q.piece)) if "drawn" in q \
            else np.where(q.person >= 0, q.person, 200_000 + q.piece) if "piece" in q else q.person
        q = pd.DataFrame(dict(t=q.t, kind="player", team=q.team, role_frame=q.role, id=pid, px=q.px, py=q.py,
                              decoy=False, est=~q.seen))
        rest = t[(t.kind == "ball") | (t.team < 0)]                # officials and unteamed people still from tracking,
        rest = rest.assign(id=rest.id + 100_000)                   # ...their tracker ids moved off the people ids (0..199)
        t = pd.concat([rest, q])
    return t.sort_values("t", kind="stable").reset_index(drop=True)


def steady_ball(t, x, y, gap=0.5, speed=20.0, slack=1.5, min_run=4, hold=1.0):
    """True for ball positions in a steady run: >= min_run detections in a row, each within slack + speed*dt metres
    of the one before and at most gap s later. Lone jumps (boots, bottles picked as the ball) are dropped. When two
    steady runs disagree (the next starts within hold s of the last, too far away to reach), only the longer stays:
    a still bottle or boot also makes steady runs, in between the real ball's."""
    keep = np.zeros(len(t), bool)
    if len(t) == 0:
        return keep
    dt = np.diff(t)
    link = (dt <= gap) & (np.hypot(np.diff(x), np.diff(y)) <= slack + speed * dt)
    run = np.r_[0, np.cumsum(~link)]
    size = np.bincount(run)
    acc = []   # (first, last) index of each kept run
    for r in np.where(size >= min_run)[0]:
        i, j = np.searchsorted(run, r), np.searchsorted(run, r, "right") - 1
        if acc:
            a, b = acc[-1]; g = t[i] - t[b]
            if g < hold and np.hypot(x[i] - x[b], y[i] - y[b]) > 2 * slack + 1.5 * speed * g:
                if j - i > b - a:
                    acc[-1] = (i, j)
                continue
        acc.append((i, j))
    for i, j in acc:
        keep[i:j + 1] = True
    return keep


@app.get("/api/matches/{match_id}/tracking")
def tracking(match_id: int, t0: float = Query(0, ge=0), t1: float = Query(60, ge=0)):
    """Pitch positions for video time [t0, t1): per analysed frame [t, players, ball], each player
    [track id, team (-1 = none), role (-1 = none), x, y, estimated (1 = off camera, position guessed)] in metres,
    ball [x, y] or null. With a people.parquet players come from it: one dot per box on camera, the label from the
    whole-match person (role)."""
    if not 0 < t1 - t0 <= TRACK_WINDOW_S:
        raise HTTPException(422, f"window must be 0–{TRACK_WINDOW_S} s")
    with Session(engine) as s:
        run = _match(s, match_id).run_dir
    import numpy as np
    d = _tracking(run)
    w = d.iloc[d.t.searchsorted(t0):d.t.searchsorted(t1)]
    p = w[w.kind == "player"].drop_duplicates(["t", "id"])
    b = w[w.kind == "ball"].drop_duplicates("t")
    ts = np.unique(w.t.values)
    rows = np.column_stack([p.id, p.team.fillna(-1), p.role_frame.fillna(-1), p.px.round(1), p.py.round(1), p.est]).tolist()
    rows = [[int(r[0]), int(r[1]), int(r[2]), r[3], r[4], int(r[5])] for r in rows]
    cut = np.searchsorted(p.t.values, ts).tolist() + [len(rows)]   # p is sorted by t like w
    ball = {t: [round(float(x), 1), round(float(y), 1)] for t, x, y in zip(b.t.values, b.px.values, b.py.values)}
    frames = [[round(float(t), 2), rows[cut[k]:cut[k + 1]], ball.get(t)] for k, t in enumerate(ts)]
    return dict(t0=t0, t1=t1, frames=frames)


@app.get("/api/players/{player_id}/heat")
def player_heat(player_id: int, nx: int = Query(21, ge=4, le=105), ny: int = Query(14, ge=4, le=68)):
    """Where a player was: share of their on-camera time per pitch cell (nx by ny over the match's pitch)."""
    import numpy as np
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        mt = s.get(Match, p.match_id)
        run, side, role, pl, pw = mt.run_dir, p.side, p.role, mt.pitch_l, mt.pitch_w
        start_s, end_s = p.start_s, p.end_s
        first_end, second_start, first_left = mt.first_half_end_s, mt.second_half_start_s, mt.first_half_left_team
    rows = _positions(run)
    r = rows[(rows.team == side) & (rows.role == role) & (rows.t >= start_s) & (rows.t < end_s)]
    r = db.playing_rows(r, first_end, second_start)
    r = db.normalized_coordinates(r, first_end, second_start, first_left, pl, pw, [("px", "py")])
    h, _, _ = np.histogram2d(r.px, r.py, bins=(nx, ny), range=((0, pl), (0, pw)))
    total = h.sum()
    return dict(nx=nx, ny=ny, cells=(h / total).round(4).T.tolist() if total else [[0] * nx] * ny)


@app.get("/api/players/{player_id}/map/{kind}.png")
def player_map(player_id: int, kind: str):
    """Heat map, pass map or shot map for one player, rendered once and cached in the run folder."""
    if kind not in ("heat", "passes", "shots"):
        raise HTTPException(404, "unknown map")
    with Session(engine) as s:
        p = s.get(Player, player_id)
        if not p:
            raise HTTPException(404, "player not found")
        m = s.get(Match, p.match_id)
        run, color = Path(m.run_dir), m.teams[p.side].color
        first_end, second_start = m.first_half_end_s, m.second_half_start_s
        first_left, length, width = m.first_half_left_team, m.pitch_l, m.pitch_w
        period_key = f"_{first_end:g}_{second_start:g}" if first_end is not None and second_start is not None else ""
        direction_key = f"_left{first_left}" if first_left is not None and period_key else ""
        cache = run / "platform" / f"{p.id}_{p.start_s:g}_{p.end_s:g}{period_key}{direction_key}_{kind}.png"
        if cache.exists():
            return FileResponse(cache)
        ev = s.scalars(select(Event).where(
            Event.match_id == p.match_id, Event.side == p.side, Event.from_role == p.role,
            Event.t >= p.start_s, Event.t < p.end_s, Event.kind.in_(("pass", "turnover")),
            Event.x0.is_not(None), Event.x1.is_not(None),
        ))
        passes = pd.DataFrame([dict(t=e.t, x0=e.x0, y0=e.y0, x1=e.x1, y1=e.y1, complete=e.kind == "pass") for e in ev
                               if db.in_play(e.t, first_end, second_start)],
                              columns=["t", "x0", "y0", "x1", "y1", "complete"])
        shots = pd.DataFrame([dict(t=x.t, x=x.x, y=x.y, outcome=x.outcome, xg=db.shot_xg(x, m)) for x in
                              s.scalars(select(Shot).where(
                                  Shot.match_id == p.match_id, Shot.side == p.side, Shot.role == p.role,
                                  Shot.t >= p.start_s, Shot.t < p.end_s, Shot.x.is_not(None),
                                  Shot.review.is_distinct_from("rejected"),
                              )) if db.in_play(x.t, first_end, second_start)],
                             columns=["t", "x", "y", "outcome", "xg"])
        passes = db.normalized_coordinates(passes, first_end, second_start, first_left, length, width,
                                          [("x0", "y0"), ("x1", "y1")])
        shots = db.normalized_coordinates(shots, first_end, second_start, first_left, length, width, [("x", "y")])
        side, role, start_s, end_s = p.side, p.role, p.start_s, p.end_s
    import matplotlib.pyplot as plt
    from . import maps
    fig, ax = plt.subplots(figsize=(6, 4), facecolor="#111")
    if kind == "heat":
        rows = _positions(str(run))
        rows = rows[(rows.team == side) & (rows.role == role) & (rows.t >= start_s) & (rows.t < end_s)]
        rows = db.playing_rows(rows, first_end, second_start)
        rows = db.normalized_coordinates(rows, first_end, second_start, first_left, length, width, [("px", "py")])
        maps.heatmap(ax, rows[["px", "py"]].values[::3], color)
    elif kind == "passes":
        maps.passmap(ax, passes, color)
    else:
        maps.shotmap(ax, shots)
    fig.tight_layout()
    cache.parent.mkdir(exist_ok=True)
    fig.savefig(cache, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return FileResponse(cache)


MAX_SHAPES, MAX_POINTS = 300, 4000   # per drawing / per shape: plenty for hand drawing, bounded for the database


class ShapeIn(BaseModel):
    tool: Literal["pen", "arrow", "line", "circle", "ellipse", "rect"]   # circle = old centre+radius drawings
    color: str = Field(max_length=40)
    pts: list[tuple[float, float]] = Field(min_length=1, max_length=MAX_POINTS)


class DrawingIn(BaseModel):
    t: float | None = Field(None, ge=0)
    shapes: list[ShapeIn] | None = Field(None, max_length=MAX_SHAPES)
    visible: bool | None = None
    duration: float | None = Field(None, ge=1, le=24 * 3600)   # seconds on the board; long enough = rest of the match


DRAWING_DEFAULT_S = 20.0


def _drawing(d):
    return dict(id=d.id, t=d.t, shapes=d.shapes, visible=d.visible, duration=d.duration or DRAWING_DEFAULT_S)


@app.get("/api/matches/{match_id}/drawings")
def drawings(match_id: int):
    with Session(engine) as s:
        return [_drawing(d) for d in s.scalars(select(Drawing).where(Drawing.match_id == match_id).order_by(Drawing.t))]


@app.post("/api/matches/{match_id}/drawings")
def add_drawing(match_id: int, body: DrawingIn):
    """A new drawn moment: shapes on the tactical board at video time t."""
    if body.t is None or not body.shapes:
        raise HTTPException(422, "t and at least one shape are required")
    with Session(engine) as s:
        _match(s, match_id)
        from datetime import datetime
        d = Drawing(match_id=match_id, t=body.t, shapes=[x.model_dump() for x in body.shapes], visible=True,
                    duration=body.duration or DRAWING_DEFAULT_S,
                    created_at=datetime.now().isoformat(timespec="seconds"))
        s.add(d)
        s.commit()
        return _drawing(d)


@app.patch("/api/drawings/{drawing_id}")
def edit_drawing(drawing_id: int, body: DrawingIn):
    with Session(engine) as s:
        d = s.get(Drawing, drawing_id)
        if not d:
            raise HTTPException(404, "drawing not found")
        if body.shapes is not None:
            d.shapes = [x.model_dump() for x in body.shapes]
        if body.visible is not None:
            d.visible = body.visible
        if body.t is not None:
            d.t = body.t
        if body.duration is not None:
            d.duration = body.duration
        s.commit()
        return _drawing(d)


@app.delete("/api/drawings/{drawing_id}")
def delete_drawing(drawing_id: int):
    with Session(engine) as s:
        d = s.get(Drawing, drawing_id)
        if not d:
            raise HTTPException(404, "drawing not found")
        s.delete(d)
        s.commit()
        return {"deleted": drawing_id}


CALIB_SUGGEST = (0.1, 0.35, 0.65, 0.9)   # suggested frames, as shares of the video


def _calib_status(m):
    """Is this match's pitch mapped, and how well? Plus any background re-calibration job."""
    from .pitch import RELOC_COST
    run = Path(m.run_dir)
    job = json.loads((run / "calib_job.json").read_text()) if (run / "calib_job.json").exists() else None
    if job and job.get("state") == "running":
        from .process import alive
        if not alive(job.get("pid", 0)):
            job = dict(job, state="failed", step="the calibration process stopped unexpectedly")
    cam = run / "camera.parquet"
    lost = float((pd.read_parquet(cam, columns=["cost"]).cost > RELOC_COST).mean()) if cam.exists() else 1.0
    status = ("running" if job and job["state"] == "running" else "missing" if not cam.exists()
              else "poor" if lost > CALIB_POOR_SHARE else "ok")
    lm = json.loads((run / "landmarks.json").read_text()) if (run / "landmarks.json").exists() else None
    end = m.duration_min * 60
    report = json.loads((run / "calibration_report.json").read_text()) if (run / "calibration_report.json").exists() else None
    return dict(status=status, lost_share=round(lost, 3), pitch=[m.pitch_l, m.pitch_w], job=job, landmarks=lm, auto_report=report,
                suggested=[round(end * f) for f in CALIB_SUGGEST], has_video=bool(m.video and Path(m.video).exists()))


CALIB_POOR_SHARE = 0.25   # more of the video than this without a pitch mapping: ask for points


@app.get("/api/matches/{match_id}/calibration")
def calibration(match_id: int):
    with Session(engine) as s:
        return _calib_status(_match(s, match_id))


@app.get("/api/matches/{match_id}/frame")
def frame(match_id: int, t: float = Query(0, ge=0)):
    """One frame of the original video as JPEG (for marking pitch points)."""
    import cv2
    with Session(engine) as s:
        m = _match(s, match_id)
        path = m.video if m.video and Path(m.video).exists() else str(Path(m.run_dir) / "annotated.mp4")
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, "no frame at that time")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"X-Frame-Size": f"{img.shape[1]}x{img.shape[0]}"})


class CalibFrame(BaseModel):
    t: float = Field(ge=0)
    points: list[tuple[float, float, float, float]] = Field(min_length=4, max_length=40)   # pitch x, y (m), image u, v (px)


class CalibIn(BaseModel):
    pitch: tuple[float, float] | Literal["auto"]   # "auto": size and markings measured from the spots
    frames: list[CalibFrame] = Field(min_length=1, max_length=12)


@app.post("/api/matches/{match_id}/calibration")
@_serialize_match_mutation
def set_calibration(match_id: int, body: CalibIn):
    """Save the user's pitch points and re-calibrate the match in the background."""
    import cv2, subprocess, sys
    import numpy as np
    auto = body.pitch == "auto"
    L, W = (105.0, 68.0) if auto else body.pitch   # auto: spots are named on the standard diagram
    if not (45 <= L <= 120 and 25 <= W <= 90 and W < L):
        raise HTTPException(422, "pitch size must be 45-120 m long and 25-90 m wide, longer than wide")
    for k, f in enumerate(body.frames):
        p = np.float32(f.points)
        if (p[:, 0] < -5).any() or (p[:, 0] > L + 5).any() or (p[:, 1] < -5).any() or (p[:, 1] > W + 5).any():
            raise HTTPException(422, f"frame {k + 1}: a pitch point is outside the pitch")
        H, _ = cv2.findHomography(p[:, :2], p[:, 2:])
        if H is None:
            raise HTTPException(422, f"frame {k + 1}: these points don't define the pitch; spread them out, not all on one line")
        err = np.hypot(*(cv2.perspectiveTransform(p[None, :, :2], H)[0] - p[:, 2:]).T)
        if err.max() > 40:
            raise HTTPException(422, f"frame {k + 1}: point {int(err.argmax()) + 1} doesn't fit the others; check it was matched to the right spot")
    with Session(engine) as s:
        m = _match(s, match_id)
        st = _calib_status(m)
        if st["status"] == "running":
            raise HTTPException(409, "a calibration is already running for this match")
        if not st["has_video"]:
            raise HTTPException(422, "the original video file is not available")
        run = Path(m.run_dir)
    (run / "landmarks.json").write_text(json.dumps(dict(pitch="auto" if auto else f"{L:g}x{W:g}", frames=[f.model_dump() for f in body.frames]), indent=1))
    (run / "calib_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=0)))
    proc = subprocess.Popen([sys.executable, "-m", "gegen.recalibrate", str(match_id)], cwd=db.ROOT, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (run / "calib_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=proc.pid)))
    return _calib_status_by_id(match_id)


def _pitchmap_status(run):
    """Stitched-view pitch check: job state + the current fit drawn in picture pixels."""
    from . import panofit as PF
    job = json.loads((run / "pitchmap_job.json").read_text()) if (run / "pitchmap_job.json").exists() else None
    if job and job.get("state") == "running":
        from .process import alive
        if not alive(job.get("pid", 0)):
            job = dict(job, state="failed", step="the process stopped unexpectedly")
    cur = PF.current(run) if (run / "pitchmap.npz").exists() else None
    out = dict(job=job, ready=cur is not None)
    if cur is not None and not (job and job.get("state") == "running"):
        f = PF.fitter(run)
        out.update(f.drawing(cur[0]), pins=[dict(p, u=p["u"] - f.crop[0], v=p["v"] - f.crop[1]) for p in cur[1]])
    return out


def _run_of(match_id):
    with Session(engine) as s:
        m = _match(s, match_id)
        return Path(m.run_dir), bool(m.video and Path(m.video).exists())


def _start_pitchmap_job(match_id, run, what):
    import subprocess, sys
    (run / "pitchmap_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=0)))
    proc = subprocess.Popen([sys.executable, "-m", "gegen.panofit", str(match_id), what], cwd=db.ROOT, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (run / "pitchmap_job.json").write_text(json.dumps(dict(state="running", step="starting", pid=proc.pid)))


@app.get("/api/matches/{match_id}/pitchmap")
def pitchmap(match_id: int):
    return _pitchmap_status(_run_of(match_id)[0])


@app.get("/api/matches/{match_id}/pitchmap.jpg")
def pitchmap_image(match_id: int, stretch: bool = False):
    """The stitched picture; stretch=1: rows stretched as the dialog shows them (Fitter.rows: far end taller)."""
    run = _run_of(match_id)[0]
    if not (run / "pitchmap.jpg").exists():
        raise HTTPException(404, "no stitched view yet")
    from . import panofit as PF
    cur = PF.current(run) if stretch and (run / "pitchmap.npz").exists() else None
    if not cur:
        return FileResponse(run / "pitchmap.jpg", media_type="image/jpeg")
    import cv2
    import numpy as np
    ys, yd = PF.fitter(run).rows(cur[0])
    img = cv2.imread(str(run / "pitchmap.jpg"))
    h = int(round(yd[-1]))
    src_y = np.interp(np.arange(h, dtype=np.float32), yd, ys).astype(np.float32)
    mx, my = np.meshgrid(np.arange(img.shape[1], dtype=np.float32), src_y)
    ok, buf = cv2.imencode(".jpg", cv2.remap(img, mx, my, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg")



def _not_busy(run):
    st = _pitchmap_status(run)
    if st["job"] and st["job"].get("state") == "running":
        raise HTTPException(409, "the pitch check is busy for this match")
    return st


@app.post("/api/matches/{match_id}/pitchmap/build")
def pitchmap_build(match_id: int):
    """Stitch the whole match into one picture and find the pitch on it (background, minutes)."""
    run, has_video = _run_of(match_id)
    _not_busy(run)
    if not has_video:
        raise HTTPException(422, "the original video file is not available")
    if not (run / "camera.parquet").exists() or not (run / "players_tracked.parquet").exists():
        raise HTTPException(422, "this match has no camera track yet: set pitch points first")
    _start_pitchmap_job(match_id, run, "build")
    return _pitchmap_status(run)


class Pin(BaseModel):
    name: str
    u: float   # picture pixels (the stitched jpg)
    v: float


class PinsIn(BaseModel):
    pins: list[Pin] = Field(max_length=40)


class FrameViewIn(PinsIn):
    t: float = Field(ge=0)


@app.post("/api/matches/{match_id}/pitchmap/frame")
def pitchmap_frame(match_id: int, body: FrameViewIn):
    """The pitch (bent through the given, unsaved dots) and its dots drawn into the video frame at time t, so dots
    can be placed on a sharp frame instead of the stitched picture."""
    from . import panofit as PF
    run = _run_of(match_id)[0]
    cur = _not_busy(run)
    if not cur["ready"]:
        raise HTTPException(409, "no stitched view yet")
    f = PF.fitter(run)
    st, _ = PF.current(run)
    v = f.frame_view(st, [dict(name=p.name, u=p.u + f.crop[0], v=p.v + f.crop[1]) for p in body.pins], body.t)
    if v is None:
        raise HTTPException(422, "gegen lost the camera at this moment: pick another time")
    return v


class FramePointIn(BaseModel):
    t: float = Field(ge=0)
    x: float   # frame pixels
    y: float


@app.post("/api/matches/{match_id}/pitchmap/to-picture")
def pitchmap_to_picture(match_id: int, body: FramePointIn):
    """A spot in the video frame at time t -> the same spot on the stitched picture (picture pixels)."""
    from . import panofit as PF
    run = _run_of(match_id)[0]
    if not (run / "pitchmap.npz").exists():
        raise HTTPException(409, "no stitched view yet")
    uv = PF.fitter(run).frame_to_picture(body.t, [[body.x, body.y]])
    if uv is None:
        raise HTTPException(422, "gegen lost the camera at this moment: pick another time")
    return dict(u=round(float(uv[0, 0]), 2), v=round(float(uv[0, 1]), 2))


@app.post("/api/matches/{match_id}/pitchmap/save")
def pitchmap_save(match_id: int, body: PinsIn):
    """Use the shown pitch, bent through the user's dots, for this match: new cameras, players re-placed, stats
    rebuilt (background, a few minutes)."""
    from . import panofit as PF
    run, has_video = _run_of(match_id)
    if not _not_busy(run)["ready"]:
        raise HTTPException(409, "no stitched view yet")
    if not has_video:
        raise HTTPException(422, "the original video file is not available")
    names = set(PF.handles(100, 60))
    if any(p.name not in names for p in body.pins):
        raise HTTPException(422, "unknown dot")
    f = PF.fitter(run)
    (run / "pitchmap_edit.json").write_text(json.dumps(dict(pins=[dict(name=p.name, u=p.u + f.crop[0], v=p.v + f.crop[1]) for p in body.pins])))
    _start_pitchmap_job(match_id, run, "save")
    return _pitchmap_status(run)


@app.get("/api/label/ball")
def ball_labels():
    """Frames to label for the ball detector (gegen.ball_label), with gegen's guess and any saved answer."""
    from . import ball_label as BL
    items = BL.load()
    return dict(items=[dict(it, key=i) for i, it in enumerate(items)], done=sum(it["label"] is not None for it in items))


@app.get("/api/label/ball/{key}/image.jpg")
def ball_label_image(key: int):
    """Saved picture of a mined frame (gegen.ball_mine): its video may not be an imported match."""
    from . import ball_label as BL
    items = BL.load()
    if not 0 <= key < len(items) or not items[key].get("image"):
        raise HTTPException(404, "no picture for this frame")
    return FileResponse(BL.FRAMES / Path(items[key]["image"]).name, media_type="image/jpeg")


class BallLabelIn(BaseModel):
    label: list[float] | Literal["none"] | None = None   # [x, y, w, h] in video pixels, "none" = no ball visible, None = undo


@app.put("/api/label/ball/{key}")
def set_ball_label(key: int, body: BallLabelIn):
    from . import ball_label as BL
    items = BL.load()
    if not 0 <= key < len(items):
        raise HTTPException(404, "no such frame")
    if isinstance(body.label, list) and (len(body.label) != 4 or body.label[2] <= 0 or body.label[3] <= 0):
        raise HTTPException(422, "a ball box is [x, y, width, height]")
    items[key]["label"] = body.label
    BL.save(items)
    return dict(items[key], key=key)


def _frame_stem(key):
    from . import frame_label as FL
    if not key.replace("_", "").replace("-", "").isalnum() or not (FL.OUT / f"{key}.json").exists():
        raise HTTPException(404, "no such frame")
    return FL


@app.get("/api/label/frames")
def frame_labels():
    """Video frames to draw the pitch on (gegen.frame_label), oldest first."""
    from . import frame_label as FL
    its = FL.items()
    return dict(items=its, done=sum(i["status"] is not None for i in its))


@app.get("/api/label/frames/{key}")
def frame_label(key: str):
    return _frame_stem(key).item(key)


@app.get("/api/label/frames/{key}/image.jpg")
def frame_label_image(key: str):
    return FileResponse(_frame_stem(key).OUT / f"{key}.jpg", media_type="image/jpeg")


class FrameLabelIn(BaseModel):
    status: Literal["good", "skip"] | None = None   # None = undo
    H: list[list[float]] | None = None              # pitch metres -> 960x540 px, for "good"
    kp: list[list[float]] | None = None             # the 57 dots in 960x540 px (-1 = not in view), part by part
    M: dict[str, list[list[float]]] | None = None   # older labels: each part's picture move on top of H
    Mw: dict[str, list[list[float]]] | None = None  # each part's move on the ground (metres) under H (to reopen the edit)


@app.put("/api/label/frames/{key}")
def set_frame_label(key: str, body: FrameLabelIn):
    import numpy as np
    FL = _frame_stem(key)
    if body.status == "good" and (body.H is None or np.shape(body.H) != (3, 3) or not np.isfinite(body.H).all()):
        raise HTTPException(422, "a good frame needs the pitch (3x3 H)")
    if body.kp is not None and (np.shape(body.kp) != (57, 2) or not np.isfinite(body.kp).all()):
        raise HTTPException(422, "kp is 57 [x, y] points")
    FL.save_label(key, dict(status=body.status, H=body.H, kp=body.kp, M=body.M, Mw=body.Mw) if body.status else None)
    return dict(key=key, status=body.status)


def _pitch_label(name, lab):
    from . import pitchlabel as PL
    pts, user, lines = PL.shown(name, lab)
    f = PL.trusted_fit(name, lab)
    src = json.loads((PL.DIR / name / "source.json").read_text()) if (PL.DIR / name / "source.json").exists() else {}
    return dict(name=name, points=lab.get("points", {}), shown=pts, user=sorted(user), bad=bool(lab.get("bad")),
                confirmed=bool(lab.get("confirmed")), source=src.get("url") or src.get("video"),
                lines=lines, err={k: round(v, 3) for k, v in f["err_deg"].items()} if f else {})


@app.get("/api/label/pitches")
def pitch_labels():
    """Stitched pitch pictures to label (gegen.pitchlabel), with the saved points of each."""
    from . import pitchlabel as PL
    labs = PL.load()
    return dict(items=[dict(name=n, bad=bool(labs.get(n, {}).get("bad")), confirmed=bool(labs.get(n, {}).get("confirmed")))
                       for n in PL.pitches()],
                order=PL.ORDER)


@app.get("/api/label/pitches/{name}")
def pitch_label(name: str):
    from . import pitchlabel as PL
    if name not in PL.pitches():
        raise HTTPException(404, "no such pitch")
    return _pitch_label(name, PL.load().get(name, {}))


@app.get("/api/label/pitches/{name}/image.jpg")
def pitch_label_image(name: str):
    from . import pitchlabel as PL
    if name not in PL.pitches():
        raise HTTPException(404, "no such pitch")
    return FileResponse(PL.DIR / name / "pitchmap.jpg", media_type="image/jpeg")


class PitchLabelIn(BaseModel):
    points: dict[str, tuple[float, float] | None] = {}   # pitchmap.jpg px; None = not visible / not on this pitch
    bad: bool = False                                     # picture unusable (stitch broken, not a pitch)
    confirmed: bool = False                               # the user checked the whole pitch (exported for training)
    moved: list[str] | None = None                        # dots set by hand (on confirm); else worked out from the change


@app.put("/api/label/pitches/{name}")
def set_pitch_label(name: str, body: PitchLabelIn):
    from . import pitchlabel as PL
    if name not in PL.pitches():
        raise HTTPException(404, "no such pitch")
    if set(body.points) - set(PL.ORDER):
        raise HTTPException(422, "unknown pitch point")
    labs = PL.load()
    prev = labs.get(name, {})
    pts = {k: (list(v) if v else None) for k, v in body.points.items()}
    # the user's dots: the ones they had, plus any this save changes (accepted guesses only arrive with `moved`)
    mv = body.moved if body.moved is not None else [k for k in pts if k in PL.moved(prev) or pts[k] != prev.get("points", {}).get(k)]
    labs[name] = dict(points=pts, moved=sorted(set(mv) & set(pts)), bad=body.bad, confirmed=body.confirmed)
    PL.save(labs)
    return _pitch_label(name, labs[name])


def _calib_status_by_id(match_id):
    with Session(engine) as s:
        return _calib_status(_match(s, match_id))


@app.get("/api/health")
def health():
    return Response("ok")


# ---- uploads and automatic processing (gegen/process.py) ----

def _job(job_id):
    from . import process as PR
    try:
        job = PR.load(job_id)
    except ValueError:
        job = None
    if not job:
        raise HTTPException(404, "no such job")
    return job


@app.put("/api/uploads")
async def upload(request: Request, filename: str = Query(..., max_length=200), title: str | None = Query(None, max_length=120),
                 played_on: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
                 acta_url: str | None = Query(None, max_length=2048)):
    """The video is the raw request body, streamed to disk (no multipart: that would buffer in /tmp)."""
    from . import process as PR
    if acta_url:
        from .acta import ActaURLInvalid, _url
        try:
            acta_url, _ = _url(acta_url)
        except ActaURLInvalid as e:
            raise HTTPException(422, str(e)) from e
    try:
        job = PR.new_job(filename, title, played_on, acta_url)
    except ValueError as e:
        raise HTTPException(400, str(e))
    dest = db.ROOT / job["video"]
    size = 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                size += len(chunk)
    except Exception:   # the browser went away mid-upload: leave nothing half-made behind
        dest.unlink(missing_ok=True)
        PR._path(job["id"]).unlink(missing_ok=True)
        raise
    if size == 0:
        dest.unlink(missing_ok=True)
        PR._path(job["id"]).unlink(missing_ok=True)
        raise HTTPException(400, "the file was empty")
    job.update(state="queued", size=size, message="Waiting to start")
    PR.save(job)
    PR.ensure_worker()
    return job


@app.get("/api/jobs")
def jobs():
    from . import process as PR
    return PR.all_jobs()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    from . import process as PR
    job = _job(job_id)
    if job["state"] == "running":
        PR.cancel_flag(job_id).touch()   # the worker stops the current step and marks the job
    elif job["state"] in ("queued", "uploading"):
        job.update(state="cancelled", message="Cancelled")
        PR.save(job)
    return _job(job_id)


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    """Start again; finished steps are cached in the run folder, so it picks up roughly where it stopped."""
    from . import process as PR
    job = _job(job_id)
    if job["state"] not in ("failed", "cancelled"):
        raise HTTPException(409, "only a stopped job can be retried")
    for s in job["stages"]:
        s.update(state="pending", progress=0.0)
        s.pop("started", None), s.pop("finished", None)
    job.update(state="queued", progress=0.0, error=None, eta_s=None, message="Waiting to start", warnings=[], log=[])
    PR.save(job)
    PR.ensure_worker()
    return job


@app.delete("/api/jobs/{job_id}")
def dismiss_job(job_id: str):
    """Hide a finished or stopped job from the list. The video and results stay on disk."""
    from . import process as PR
    job = _job(job_id)
    if job["state"] in ("running", "queued", "uploading"):
        raise HTTPException(409, "cancel it first")
    PR._path(job_id).unlink(missing_ok=True)
    return dict(dismissed=job_id)


# ---- moving processed matches between installs (gegen/archive.py) ----

@app.get("/api/matches/{match_id}/export")
def export_match(match_id: int, video: bool = True):
    """The match as one compressed .gegen file (rows, reviews, drawings, run folder; the original video unless video=false)."""
    import re
    from uuid import uuid4
    from starlette.background import BackgroundTask
    from . import archive
    with Session(engine) as s:
        title = _match(s, match_id).title
    folder = db.ROOT / "data" / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{uuid4().hex}.gegen"
    try:
        archive.export_match(match_id, out, video=video)
    except Exception:
        out.unlink(missing_ok=True)
        raise
    name = re.sub(r'[^\w .,()-]+', "", title).strip() or f"match-{match_id}"
    return FileResponse(out, media_type="application/zip", filename=f"{name}.gegen", background=BackgroundTask(out.unlink, missing_ok=True))


@app.put("/api/matches/import")
async def import_match(request: Request):
    """A .gegen file as the raw request body (streamed to disk, as uploads are), added as a new match."""
    from uuid import uuid4
    from starlette.concurrency import run_in_threadpool
    from . import archive
    folder = db.ROOT / "data" / "imports"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{uuid4().hex}.gegen"
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        try:
            match_id = await run_in_threadpool(archive.import_match, tmp)
        except (ValueError, KeyError, TypeError, __import__("zipfile").BadZipFile, json.JSONDecodeError) as e:
            raise HTTPException(400, f"could not import this file: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    return dict(id=match_id)


dist = db.ROOT / "web" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
