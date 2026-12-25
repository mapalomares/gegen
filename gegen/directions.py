"""Rebuild direction-dependent pass events from cached tracking, without re-detecting shots."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def rebuild_events(run, first_end, second_start, first_left):
    from . import events as E, goals as G, pitch as P, roles as RO
    from .periods import goal_sides

    run = Path(run)
    pitch = json.loads((run / "pitch.json").read_text())
    P.set_pitch(pitch["L"], pitch["W"], pitch.get("marks"))
    tracks = pd.read_parquet(run / "tracks.parquet")
    camera = pd.read_parquet(run / "camera.parquet")
    camera_path = run / "camera_C.npy"
    if camera_path.exists():
        camera_position = np.load(camera_path)
    elif "h0" in camera:
        camera_position = np.zeros(3)
    else:
        raise FileNotFoundError(f"camera position is missing: {camera_path}")
    sides = (goal_sides(first_left, second_start, pitch["L"])
             if first_left is not None and first_end is not None and second_start is not None else None)
    touches = E.touches(tracks)
    goals = G.goals(G.kickoffs(tracks), touches, tracks, camera_position, sides=sides)
    events = E.events(E.live(touches, goals, tracks))
    events = E.keep_in_possession(P.event_metres(events, camera, camera_position), tracks, sides=sides)
    events["frm_role"] = RO.role_at(tracks, events.frm.values, events.t.values)
    events["to_role"] = RO.role_at(tracks, events.to.values, events.t_end.fillna(events.t).values)
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("output")
    parser.add_argument("--first-end", type=float)
    parser.add_argument("--second-start", type=float)
    parser.add_argument("--first-left", type=int, choices=(0, 1))
    args = parser.parse_args()
    rebuild_events(args.run, args.first_end, args.second_start, args.first_left).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
