"""Match history database: one row per analysed match, its teams, players (formation roles), events and shots.

Big files (videos, parquet caches) stay in the run folder; the database stores where they are.
Usage: python -m gegen.db import RUN_DIR --title "Brazil v South Korea" --light Brazil --dark "South Korea"
"""
import argparse
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import JSON, Float, ForeignKey, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

ROOT = Path(__file__).resolve().parent.parent
DB_URL = f"sqlite:///{ROOT / 'data' / 'gegen.db'}"   # swap for a postgresql:// URL when needed
engine = create_engine(DB_URL)


class Base(DeclarativeBase):
    pass


class Match(Base):
    __tablename__ = "match"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String)
    played_on: Mapped[str | None] = mapped_column(String, nullable=True)
    imported_at: Mapped[str] = mapped_column(String)
    run_dir: Mapped[str] = mapped_column(String, unique=True)
    video: Mapped[str | None] = mapped_column(String, nullable=True)   # original upload
    duration_min: Mapped[float] = mapped_column(Float)
    first_half_end_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    second_half_start_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    first_half_left_team: Mapped[int | None] = mapped_column(Integer, nullable=True)
    acta_url: Mapped[str | None] = mapped_column(String, nullable=True)
    acta_report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    pitch_l: Mapped[float] = mapped_column(Float, default=105.0)   # metres (amateur pitches are often smaller)
    pitch_w: Mapped[float] = mapped_column(Float, default=68.0)
    teams: Mapped[list["Team"]] = relationship(back_populates="match", cascade="all, delete-orphan", order_by="Team.side")
    players: Mapped[list["Player"]] = relationship(
        cascade="all, delete-orphan", order_by="Player.side, Player.role, Player.start_s"
    )
    events: Mapped[list["Event"]] = relationship(cascade="all, delete-orphan")
    shots: Mapped[list["Shot"]] = relationship(cascade="all, delete-orphan")


class Team(Base):
    __tablename__ = "team"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    side: Mapped[int] = mapped_column(Integer)          # the pipeline's team 0 / 1
    name: Mapped[str] = mapped_column(String)
    color: Mapped[str] = mapped_column(String)
    stats: Mapped[dict] = mapped_column(JSON)
    match: Mapped[Match] = relationship(back_populates="teams")


class Player(Base):
    """One player occupying a formation role during a video-time interval."""
    __tablename__ = "player"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    side: Mapped[int] = mapped_column(Integer)
    role: Mapped[int] = mapped_column(Integer)          # 10 = goalkeeper
    position: Mapped[str] = mapped_column(String)       # "left back", "centre mid", ...
    name: Mapped[str | None] = mapped_column(String, nullable=True)     # entered by the user
    number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_s: Mapped[float] = mapped_column(Float, default=0.0)
    end_s: Mapped[float] = mapped_column(Float, default=0.0)
    x: Mapped[float] = mapped_column(Float)             # average position, pitch metres
    y: Mapped[float] = mapped_column(Float)
    stats: Mapped[dict] = mapped_column(JSON)


class Event(Base):
    __tablename__ = "event"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    t: Mapped[float] = mapped_column(Float)             # seconds into the video
    kind: Mapped[str] = mapped_column(String)
    side: Mapped[int] = mapped_column(Integer)
    from_role: Mapped[int] = mapped_column(Integer)
    to_role: Mapped[int] = mapped_column(Integer)
    x0: Mapped[float | None] = mapped_column(Float, nullable=True)
    y0: Mapped[float | None] = mapped_column(Float, nullable=True)
    x1: Mapped[float | None] = mapped_column(Float, nullable=True)
    y1: Mapped[float | None] = mapped_column(Float, nullable=True)


class Shot(Base):
    __tablename__ = "shot"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id"))
    t: Mapped[float] = mapped_column(Float)
    side: Mapped[int] = mapped_column(Integer)
    role: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[str] = mapped_column(String)
    x: Mapped[float | None] = mapped_column(Float, nullable=True)
    y: Mapped[float | None] = mapped_column(Float, nullable=True)
    xg: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String, default="detector")   # "detector" or "human" (added in the web app)
    review: Mapped[str | None] = mapped_column(String, nullable=True)  # None = unreviewed, "confirmed", "rejected"
    original: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # detector's t/side/role/outcome before a person edited it


class Drawing(Base):
    """Shapes a coach drew on the tactical board at one moment of a match (pitch metres; see web/src/Draw.tsx).
    Not tied to the match row's lifetime: re-importing a match keeps its id, so its drawings stay."""
    __tablename__ = "drawing"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(Integer, index=True)
    t: Mapped[float] = mapped_column(Float)              # video seconds
    shapes: Mapped[list] = mapped_column(JSON)
    visible: Mapped[bool] = mapped_column(default=True)
    duration: Mapped[float] = mapped_column(Float, default=20.0)   # seconds it stays on the board after t
    created_at: Mapped[str] = mapped_column(String)


ON_TARGET = ("goal", "saved", "on target / unclear")
REVIEW_MATCH_S = 3.0   # a review carries over to a re-detected shot of the same team this close in time


def acta_home_side(match):
    """Resolve the official home team without assuming detection side 0 is the home team."""
    report = match.acta_report
    if not isinstance(report, dict) or {t.side for t in match.teams} != {0, 1}:
        return None
    home_team, away_team = report.get("home"), report.get("away")
    if not isinstance(home_team, dict) or not isinstance(away_team, dict):
        return None
    if not isinstance(home_team.get("name"), str) or not isinstance(away_team.get("name"), str):
        return None

    def normalized(name):
        text = unicodedata.normalize("NFD", name or "").encode("ascii", "ignore").decode("ascii").lower()
        return re.sub(r"[^a-z0-9]", "", text)

    home = normalized(home_team["name"])
    away = normalized(away_team["name"])
    if not home or not away or home == away:
        return None
    home_hits = [t.side for t in match.teams if normalized(t.name) == home]
    away_hits = [t.side for t in match.teams if normalized(t.name) == away]
    if len(home_hits) == 1 and (not away_hits or away_hits == [1 - home_hits[0]]):
        return home_hits[0]
    if not home_hits and len(away_hits) == 1:
        return 1 - away_hits[0]
    return None


def init():
    (ROOT / "data").mkdir(exist_ok=True)
    Base.metadata.create_all(engine)
    with engine.begin() as c:   # databases made by earlier versions: add the newer columns
        mcols = {r[1] for r in c.exec_driver_sql("PRAGMA table_info(match)")}
        for col, default in (("pitch_l", 105.0), ("pitch_w", 68.0)):
            if col not in mcols:
                c.exec_driver_sql(f"ALTER TABLE match ADD COLUMN {col} FLOAT DEFAULT {default}")
        if "first_half_end_s" not in mcols:
            c.exec_driver_sql("ALTER TABLE match ADD COLUMN first_half_end_s FLOAT")
            if "halftime_s" in mcols:
                c.exec_driver_sql("UPDATE match SET first_half_end_s=halftime_s WHERE halftime_s IS NOT NULL")
        if "second_half_start_s" not in mcols:
            c.exec_driver_sql("ALTER TABLE match ADD COLUMN second_half_start_s FLOAT")
            if "halftime_s" in mcols:
                c.exec_driver_sql("UPDATE match SET second_half_start_s=halftime_s WHERE halftime_s IS NOT NULL")
        if "first_half_left_team" not in mcols:
            c.exec_driver_sql("ALTER TABLE match ADD COLUMN first_half_left_team INTEGER")
        if "acta_url" not in mcols:
            c.exec_driver_sql("ALTER TABLE match ADD COLUMN acta_url VARCHAR")
        if "acta_report" not in mcols:
            c.exec_driver_sql("ALTER TABLE match ADD COLUMN acta_report JSON")
        if c.exec_driver_sql("SELECT name FROM sqlite_master WHERE name='drawing'").first():
            if "duration" not in {r[1] for r in c.exec_driver_sql("PRAGMA table_info(drawing)")}:
                c.exec_driver_sql("ALTER TABLE drawing ADD COLUMN duration FLOAT DEFAULT 20.0")
        cols = {r[1] for r in c.exec_driver_sql("PRAGMA table_info(shot)")}
        if "source" not in cols:
            c.exec_driver_sql("ALTER TABLE shot ADD COLUMN source VARCHAR DEFAULT 'detector'")
        if "review" not in cols:
            c.exec_driver_sql("ALTER TABLE shot ADD COLUMN review VARCHAR")
        if "original" not in cols:
            c.exec_driver_sql("ALTER TABLE shot ADD COLUMN original JSON")
        pcols = {r[1] for r in c.exec_driver_sql("PRAGMA table_info(player)")}
        if "start_s" not in pcols:
            c.exec_driver_sql("ALTER TABLE player ADD COLUMN start_s FLOAT NOT NULL DEFAULT 0")
        if "end_s" not in pcols:
            c.exec_driver_sql("ALTER TABLE player ADD COLUMN end_s FLOAT NOT NULL DEFAULT 0")
        if "duration_min" in mcols:
            c.exec_driver_sql(
                "UPDATE player SET end_s=COALESCE((SELECT duration_min * 60 FROM match WHERE match.id=player.match_id), 0) "
                "WHERE end_s=0"
            )


def in_play(t, first_half_end_s, second_half_start_s):
    return (first_half_end_s is None or second_half_start_s is None
            or t < first_half_end_s or t >= second_half_start_s)


def playing_rows(rows, first_half_end_s, second_half_start_s):
    if first_half_end_s is None or second_half_start_s is None:
        return rows
    return rows[(rows.t < first_half_end_s) | (rows.t >= second_half_start_s)]


def normalized_coordinates(rows, first_half_end_s, second_half_start_s, first_half_left_team, length, width, pairs):
    """Express second-half coordinates in the first half's pitch orientation."""
    if first_half_end_s is None or second_half_start_s is None or first_half_left_team is None:
        return rows
    result = rows.copy()
    second = result.t >= second_half_start_s
    for x, y in pairs:
        result.loc[second, x] = length - result.loc[second, x]
        result.loc[second, y] = width - result.loc[second, y]
    return result


def shot_xg(shot, match):
    if (match is None or match.first_half_left_team is None or match.first_half_end_s is None
            or match.second_half_start_s is None or shot.x is None or shot.y is None or shot.side not in (0, 1)):
        return shot.xg
    if shot.original and shot.original.get("t") != shot.t:
        return None
    from . import goals, pitch
    from .periods import goal_sides
    own = goal_sides(match.first_half_left_team, match.second_half_start_s, match.pitch_l)(shot.t)[shot.side]
    target = match.pitch_l if own == 0 else 0.0
    return round(float(goals.xg(shot.x, shot.y - match.pitch_w / 2 + pitch.W / 2, target)), 3)


def shot_totals(shots, side=None, role=None, start_s=None, end_s=None, first_half_end_s=None, second_half_start_s=None, match=None):
    """Shot counts from the database rows, leaving out shots a person rejected."""
    k = [x for x in shots if x.review != "rejected" and (side is None or x.side == side) and
         (role is None or x.role == role) and (start_s is None or x.t >= start_s) and
         (end_s is None or x.t < end_s) and in_play(x.t, first_half_end_s, second_half_start_s)]
    return dict(shots=len(k), shots_on_target=sum(x.outcome in ON_TARGET for x in k), goals=sum(x.outcome == "goal" for x in k),
                xg=round(sum(shot_xg(x, match) or 0 for x in k), 2))


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def player_rows(tracks):
    """Pitch-located player rows that belong to a formation role (per-frame role, as the events use)."""
    if "role_frame" in tracks:
        tracks = tracks.assign(role=tracks.role_frame)
    if "role" not in tracks or "px" not in tracks:   # pitch not mapped yet: no roles, no positions
        return tracks.iloc[:0]
    return tracks[(tracks.kind == "player") & (tracks.role >= 0) & (tracks.team >= 0) & tracks.px.notna()]


def player_stats(rows, ev, shots, side, role, dt, start_s=0.0, end_s=float("inf")):
    """Counting stats for one role occupant during a video-time interval."""
    from .maps import running
    rows = rows[(rows.t >= start_s) & (rows.t < end_s)]
    ev = ev[(ev.t >= start_s) & (ev.t < end_s)] if "t" in ev else ev.iloc[:0]
    mine = (ev.team == side) & (ev.frm_role == role)
    passes = int(((ev.kind == "pass") & mine).sum())
    lost = int(((ev.kind == "turnover") & mine).sum())
    received = int(((ev.kind == "pass") & (ev.team == side) & (ev.to_role == role)).sum())
    sh = shots[(shots.team == side) & (shots.role == role)] if "role" in shots else shots.iloc[:0]
    if "t" in sh:
        sh = sh[(sh.t >= start_s) & (sh.t < end_s)]
    km, top = running(rows)
    return dict(passes=passes, passes_attempted=passes + lost, received=received, lost=lost,
                pass_completion_pct=round(100 * passes / (passes + lost), 1) if passes + lost else None,
                touches=passes + lost + received, shots=len(sh), goals=int((sh.outcome == "goal").sum()),
                xg=round(float(sh.xg.fillna(0).sum()), 2) if "xg" in sh else None,
                distance_km=round(float(km), 2), top_speed_kmh=None if np.isnan(top) else round(float(top), 1),
                minutes_on_camera=round(rows.t.nunique() * dt / 60, 1))


def recalculate_player_stats(match, tracks=None, events=None):
    """Refresh per-appearance stats after a manual substitution changes role intervals."""
    run = Path(match.run_dir)
    if tracks is None:
        tracks = pd.read_parquet(run / "tracks.parquet", columns=[
            "frame", "t", "kind", "id", "team", "role", "role_frame", "px", "py",
        ])
    rows = playing_rows(player_rows(tracks), match.first_half_end_s, match.second_half_start_s)
    events = playing_rows(events if events is not None else pd.read_csv(run / "events.csv"),
                          match.first_half_end_s, match.second_half_start_s)
    shots = pd.DataFrame([
        dict(t=x.t, team=x.side, role=x.role, outcome=x.outcome, xg=shot_xg(x, match))
        for x in match.shots if x.review != "rejected" and in_play(x.t, match.first_half_end_s, match.second_half_start_s)
    ], columns=["t", "team", "role", "outcome", "xg"])
    times = np.sort(tracks.t.dropna().unique())
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    for player in match.players:
        mine = rows[(rows.team == player.side) & (rows.role == player.role)]
        appearance = mine[(mine.t >= player.start_s) & (mine.t < player.end_s)]
        if not appearance.empty:
            positions = normalized_coordinates(
                appearance, match.first_half_end_s, match.second_half_start_s, match.first_half_left_team,
                match.pitch_l, match.pitch_w, [("px", "py")],
            )
            player.x, player.y = float(positions.px.median()), float(positions.py.median())
        player.stats = player_stats(
            mine, events, shots, player.side, player.role, dt, player.start_s, player.end_s
        )


def import_run(run_dir, title=None, light="Team B", dark="Team A", played_on=None):
    """Add (or replace) one analysed run folder in the database. Returns the match id."""
    from .goals import own_goals
    from .maps import role_name
    run = Path(run_dir).resolve()
    stats = json.loads((run / "stats.json").read_text())
    names = stats.get("team_names") or [dark, light]
    tracks = pd.read_parquet(run / "tracks.parquet")
    ev = pd.read_csv(run / "events.csv")
    shots = pd.read_csv(run / "shots.csv") if (run / "shots.csv").stat().st_size > 1 else pd.DataFrame(columns=["t", "team", "role", "outcome", "x", "y", "xg"])
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    video = meta.get("video", "").replace("\\", "/")
    video = str((ROOT / video).resolve()) if video and (ROOT / video).exists() else None
    init()
    with Session(engine) as s:
        old = s.scalar(select(Match).where(Match.run_dir == str(run)))
        kept_segments = {}
        if old:
            for p in old.players:
                kept_segments.setdefault((p.side, p.role), []).append(
                    dict(start_s=p.start_s, end_s=p.end_s, name=p.name, number=p.number)
                )
        kept_teams = {t.side: t.name for t in old.teams} if old else {}
        first_half_end_s = old.first_half_end_s if old else None
        second_half_start_s = old.second_half_start_s if old else None
        first_half_left_team = old.first_half_left_team if old else None
        acta_url = old.acta_url if old else None
        acta_report = old.acta_report if old else None
        old_title = old.title if old else None
        human = [dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome, x=x.x, y=x.y, xg=x.xg, review=x.review)
                 for x in old.shots if x.source == "human"] if old else []
        reviewed = [dict(review=x.review, original=x.original, t=x.t, side=x.side, role=x.role, outcome=x.outcome)
                    for x in old.shots if x.source != "human" and (x.review or x.original)] if old else []
        old_id = old.id if old else None
        if old:
            s.delete(old)
            s.flush()
        m = Match(id=old_id, title=old_title or title or f"{names[0]} v {names[1]}", played_on=played_on, imported_at=datetime.now().isoformat(timespec="seconds"),
                  run_dir=str(run), video=video, duration_min=stats["duration_min"],
                  first_half_end_s=first_half_end_s, second_half_start_s=second_half_start_s,
                  first_half_left_team=first_half_left_team,
                  acta_url=acta_url, acta_report=acta_report,
                  pitch_l=float(stats.get("pitch", [105, 68])[0]), pitch_w=float(stats.get("pitch", [105, 68])[1]))
        s.add(m)
        for k in (0, 1):
            m.teams.append(Team(side=k, name=kept_teams.get(k, names[k]), color=stats["team_colors"][k],
                                stats=stats["teams"][str(k)] if str(k) in stats["teams"] else stats["teams"][k]))
        p = player_rows(tracks)
        dt = float(np.median(np.diff(np.unique(tracks.t))))   # seconds per analysed frame
        sides = own_goals(tracks) if not p.empty else (lambda when: {})
        duration_s = float(stats["duration_min"]) * 60
        for side in (0, 1):
            tp = p[p.team == side]
            if tp.empty:
                continue
            attack = 1 if sides(tp.t.median()).get(side, 0.0) == 0.0 else -1
            centre = (tp.px.median(), tp.py.median())
            for role, rows in tp.groupby("role"):
                xy = (rows.px.median(), rows.py.median())
                segments = kept_segments.get((side, int(role))) or [
                    dict(start_s=0.0, end_s=duration_s, name=None, number=None)
                ]
                for segment in sorted(segments, key=lambda x: x["start_s"]):
                    start_s = max(0.0, float(segment["start_s"]))
                    end_s = min(duration_s, float(segment["end_s"]))
                    if end_s <= start_s:
                        continue
                    m.players.append(Player(
                        side=side, role=int(role), x=float(xy[0]), y=float(xy[1]),
                        name=segment["name"], number=segment["number"], start_s=start_s, end_s=end_s,
                        position="goalkeeper" if role == 10 else role_name(centre, xy, attack),
                        stats=player_stats(rows, ev, shots, side, role, dt, start_s, end_s),
                    ))
        for r in ev.itertuples():
            m.events.append(Event(t=float(r.t), kind=r.kind, side=int(r.team), from_role=int(getattr(r, "frm_role", -1)),
                                  to_role=int(getattr(r, "to_role", -1)), x0=_num(getattr(r, "x0", None)), y0=_num(getattr(r, "y0", None)),
                                  x1=_num(getattr(r, "x1", None)), y1=_num(getattr(r, "y1", None))))
        for r in shots.itertuples():
            near = lambda xs: any(x["side"] == int(r.team) and abs(x["t"] - float(r.t)) <= REVIEW_MATCH_S for x in xs)
            if near(human) and not near([x["original"] or x for x in reviewed]):
                continue   # a shot the person added by hand, now found by the detector too: keep theirs only
            m.shots.append(Shot(t=float(r.t), side=int(r.team), role=int(r.role) if "role" in shots and not pd.isna(r.role) else -1,
                                outcome=r.outcome, x=_num(r.x), y=_num(r.y), xg=_num(getattr(r, "xg", None))))
        for r in reviewed:   # a person's verdict and edits carry over to the same shot found again
            t, side = (r["original"]["t"], r["original"]["side"]) if r["original"] else (r["t"], r["side"])
            near = [x for x in m.shots if x.side == side and abs(x.t - t) <= REVIEW_MATCH_S and x.review is None and not x.original]
            if near:
                x = min(near, key=lambda x: abs(x.t - t))
                x.review = r["review"]
                if r["original"]:   # edited: keep the person's values, remember the fresh detector values
                    x.original = dict(t=x.t, side=x.side, role=x.role, outcome=x.outcome)
                    x.t, x.side, x.role, x.outcome = r["t"], r["side"], r["role"], r["outcome"]
        m.shots += [Shot(source="human", **h) for h in human]
        recalculate_player_stats(m, tracks, ev)
        s.commit()
        return m.id


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import", help="add an analysed run folder to the match history")
    i.add_argument("run", type=Path)
    i.add_argument("--title")
    i.add_argument("--date", help="match date, e.g. 2022-12-05")
    i.add_argument("--light", default="Team B")
    i.add_argument("--dark", default="Team A")
    a = ap.parse_args()
    print("match id", import_run(a.run, a.title, a.light, a.dark, a.date))


if __name__ == "__main__":
    main()
