"""Team statistics split at user-marked half-time boundaries."""
import json
from pathlib import Path

import pandas as pd


def goal_sides(first_half_left_team, second_half_start_s, length):
    """Known first-half left goal changes hands when the second half starts."""
    def at(t):
        left = first_half_left_team if t < second_half_start_s else 1 - first_half_left_team
        return {left: 0.0, 1 - left: length}
    return at


def split_team_stats(events, touches, possession, first_half_end_s, second_half_start_s, end_t,
                     zone_stats=None, pressure_events=None):
    first = (0.0, first_half_end_s)
    second = (second_half_start_s, end_t + 1e-6)
    out = {}
    for period, bounds in (("first", (first,)), ("second", (second,)), ("full", (first, second))):
        ev = events[pd.concat([(events.t >= lo) & (events.t < hi) for lo, hi in bounds], axis=1).any(axis=1)]
        rows = []
        seconds = sum((possession.t1.clip(upper=hi) - possession.t0.clip(lower=lo)).clip(lower=0)
                      for lo, hi in bounds)
        poss = possession.assign(seconds=seconds)
        poss_s = poss.groupby("team").seconds.sum().reindex([0, 1], fill_value=0)
        total_poss = float(poss_s.sum())
        for side in (0, 1):
            passes = int(((ev.kind == "pass") & (ev.team == side)).sum())
            turnovers = int(((ev.kind == "turnover") & (ev.team == side)).sum())
            contested = int(((ev.kind == "contested") & (ev.team == side)).sum())
            rows.append(dict(
                passes=passes,
                passes_with_position=int(((ev.kind == "pass") & (ev.team == side)
                                          & ev.x0.notna() & ev.x1.notna()).sum())
                    if "x0" in ev and "x1" in ev else 0,
                turnovers=turnovers,
                contested=contested,
                touches=int(sum(s["team"] == side and any(lo <= s["t0"] < hi for lo, hi in bounds) for s in touches)),
                possession_pct=round(100 * float(poss_s[side]) / max(total_poss, 1e-9), 1),
                pass_completion_pct=round(100 * passes / max(passes + turnovers, 1), 1),
            ))
            if zone_stats and period == "full":
                zones = [zone_stats.get(part, {}).get(side, {}) for part in ("first", "second")]
                rows[-1].update({k: sum(z.get(k, 0) for z in zones) for k in set().union(*zones)})
            elif zone_stats and side in zone_stats.get(period, {}):
                rows[-1].update(zone_stats[period][side])
            if pressure_events is not None:
                rows[-1]["pressures"] = int(sum(team == side and any(lo <= t < hi for lo, hi in bounds)
                                                for t, team in pressure_events))
        out[period] = rows
    return out


def from_run(run_dir, first_half_end_s, second_half_start_s, first_half_left_team=None):
    run = Path(run_dir)
    df = pd.read_parquet(run / "tracks.parquet")
    from . import events as E
    from . import goals as G

    end_t = float(df.t.max())
    pitch = json.loads((run / "pitch.json").read_text()) if (run / "pitch.json").exists() else None
    sides = (goal_sides(first_half_left_team, second_half_start_s, pitch["L"])
             if first_half_left_team is not None and pitch else None)
    touches = E.touches(df)
    goals = G.goals(G.kickoffs(df), touches, df, sides=sides)
    touches = E.live(touches, goals, df)
    dead = E.dead_intervals(goals, df)
    possession = E.possession_by_shape(df, dead) if (run / "camera.parquet").exists() else None
    if possession is None or float((possession.t1 - possession.t0).sum()) < 0.3 * end_t:
        possession = E.possession_timeline(touches, end_t, dead)
    events = pd.read_csv(run / "events.csv")
    bounds = (("first", 0.0, first_half_end_s),
              ("second", second_half_start_s, end_t + 1e-6))
    zone_stats = {
        period: E.zone_passes(events[(events.t >= lo) & (events.t < hi)], df, sides,
                             (pitch["L"], pitch["W"]) if pitch else None,
                             pitch.get("marks") if pitch else None)
        for period, lo, hi in bounds
    }
    pressure_events = E.pressures(df, touches, optimized=True) if "px" in df and df.px.notna().any() else None
    return split_team_stats(events, touches, possession, first_half_end_s, second_half_start_s,
                            end_t, zone_stats, pressure_events)
