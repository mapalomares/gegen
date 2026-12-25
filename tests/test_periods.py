import pandas as pd

from gegen.periods import split_team_stats


events = pd.DataFrame([
    dict(t=1.0, kind="pass", team=0),
    dict(t=2.0, kind="turnover", team=0),
    dict(t=4.0, kind="contested", team=1),
    dict(t=5.0, kind="pass", team=1),
    dict(t=6.0, kind="pass", team=1),
    dict(t=7.0, kind="turnover", team=1),
])
touches = [dict(team=0, t0=0.5), dict(team=0, t0=4.9), dict(team=1, t0=6.5)]
possession = pd.DataFrame([
    dict(team=0, t0=0.0, t1=3.0),
    dict(team=1, t0=3.0, t1=8.0),
])

periods = split_team_stats(
    events,
    touches,
    possession,
    4.0,
    6.0,
    8.0,
    zone_stats={
        "first": {0: dict(final_third_entries=1, passes_into_box=0, progressive_passes=1)},
        "second": {1: dict(final_third_entries=0, passes_into_box=1, progressive_passes=0)},
    },
    pressure_events=[(2.0, 1), (5.0, 0), (6.0, 0)],
)
assert periods["first"][0] == dict(passes=1, passes_with_position=0, turnovers=1, contested=0, touches=1,
                                   possession_pct=75.0, pass_completion_pct=50.0,
                                   final_third_entries=1, passes_into_box=0, progressive_passes=1,
                                   pressures=0)
assert periods["first"][1]["contested"] == 0
assert periods["first"][1]["pressures"] == 1
assert periods["second"][0]["passes"] == 0
assert periods["second"][0]["pressures"] == 1
assert periods["second"][0]["possession_pct"] == 0.0
assert periods["second"][1] == dict(passes=1, passes_with_position=0, turnovers=1, contested=0, touches=1,
                                    possession_pct=100.0, pass_completion_pct=50.0,
                                    final_third_entries=0, passes_into_box=1, progressive_passes=0,
                                    pressures=0)
print("ok: events, touches and possession split at half-time")


def test_full_match_excludes_break_and_combines_possession_seconds():
    full = periods["full"]
    assert full[0]["passes"] == 1
    assert full[1]["passes"] == 1
    assert full[0]["possession_pct"] == full[1]["possession_pct"] == 50.0
    assert full[0]["pressures"] == 1
    assert full[1]["passes_into_box"] == 1


def test_optimized_pressure_windows_preserve_results_for_unsorted_tracking():
    from gegen.events import pressures

    tracking = pd.DataFrame([
        dict(t=1.0, frame=10, kind="player", team=0, id=1, px=0.0, py=0.0),
        dict(t=2.0, frame=20, kind="player", team=1, id=2, px=1.0, py=0.0),
        dict(t=2.0, frame=20, kind="player", team=0, id=1, px=0.0, py=0.0),
        dict(t=1.0, frame=10, kind="player", team=1, id=2, px=5.0, py=0.0),
    ])
    segs = [dict(t0=1.0, t1=2.0, team=0, id=1)]
    assert pressures(tracking, segs, optimized=True) == pressures(tracking, segs)


def test_directions_keep_forward_passes_consistent_after_sides_swap():
    from gegen.events import zone_passes
    from gegen.periods import goal_sides

    sides = goal_sides(0, 20.0, 100.0)
    assert sides(19.9) == {0: 0.0, 1: 100.0}
    assert sides(20.0) == {1: 0.0, 0: 100.0}
    passes = pd.DataFrame([
        dict(t=5.0, kind="pass", team=0, x0=60.0, x1=90.0, y1=30.0),
        dict(t=25.0, kind="pass", team=0, x0=40.0, x1=10.0, y1=30.0),
    ])
    result = zone_passes(passes, pd.DataFrame(), sides, (100.0, 60.0),
                         {"box_d": 16.5, "box_w": 40.3})
    assert result[0] == dict(final_third_entries=2, passes_into_box=2, progressive_passes=2)
