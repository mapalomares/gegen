<p align="center"><img src="web/public/favicon.svg" width="72" alt="Gegen logo"></p>
<h1 align="center">Gegen</h1>
<p align="center"><b>Free match analysis for Sunday-league football, straight from your Veo video.</b><br>
Runs on your own computer. Your footage never leaves it.</p>

<p align="center"><img src="docs/demo.gif" width="720" alt="Gegen: match video, tracking, tactical board, player heatmap and stats"></p>

Veo Go films and follows your match but gives you no analytics. Gegen takes the video you download and works out
the rest: who was where, who had the ball, every shot, and how each player played.

## What you get

- **Every player and the ball tracked**, teams split by kit, the referee recognised
- **A tactical board** that moves with the video
- **Player cards**: heatmap, passes, shots, distance and top speed
- **Team stats**: possession, passes, shots, progressive passes, ball lost, pressing
- **Match momentum and a shot list**: click any moment to jump to it in the video
- **Events**: review recorded passes, turnovers, contested touches, shots, substitutions and half-time markers in time order; filter by type or team and jump to the video. Events during the break and rejected shots are labelled and do not count in match statistics. Official acta minutes are not automatically linked to video time; possession and pressure totals are estimates rather than event lists.
- **Shot review**: confirm, fix or add shots in a click; the stats update as you go
- **RFFM match reports**: optionally enter the public acta URL when uploading a video, or load it later from the match's RFFM acta tab. Official starters, substitutes, goals and cards can then be compared with the analysis. When team names match the acta, the score displays the official home team first; otherwise detection order is used. If RFFM is unavailable, processing continues and the tab lets you retry.
- **Manual substitutions**: mark the video time and players in/out to split role-based stats by appearance
- **Half-time**: pause the video at the end of the first half and at the start of the second, and mark both above the video. The interval between them is excluded from team and player statistics, maps and reports; its video and detections remain available for review. Optionally select the team defending the goal to the camera's left in the first half: Gegen reverses ends for the second half, recalculates events and aligns aggregate maps. Spatial pass statistics show how many passes have pitch coordinates; calibrate the pitch when coverage is poor. Clearing either marker restores the full-video statistics.

| | |
|---|---|
| ![Tracking on the match video](docs/review.jpg) | ![Tactical board](docs/tactical.jpg) |
| ![Player card with heatmap](docs/player.jpg) | ![Team stats](docs/stats.jpg) |

## Quick start

**Windows:** download `gegen-setup.exe` from the [latest release](https://github.com/fattymango/gegen/releases/latest)
and run it. It installs everything Gegen needs (about 4 GB of downloads the first time), adds a Gegen shortcut to
your desktop and opens Gegen in your browser. It keeps itself up to date: each start checks for a new release.
Windows may warn that the app is unrecognised; click **More info**, then **Run anyway**. Uninstall it from
**Settings > Apps** (your analysed matches are kept unless you choose to delete them).

**From source** (Linux, Mac, or Windows for development): you need git, Python 3.12 (or [uv](https://docs.astral.sh/uv/)), and Node 20+. An NVIDIA GPU is strongly
recommended: on a CPU a full match takes hours, and automatic pitch mapping needs one.

```bash
git clone https://github.com/fattymango/gegen && cd gegen
./install.sh
.venv/bin/python -m gegen.auth
.venv/bin/python -m gegen.api
```

On Windows from source, run `powershell -ExecutionPolicy Bypass -File install.ps1`, then `.venv\Scripts\python -m gegen.api`.

The install script sets everything up the way our test matches were run: the exact package versions
(`requirements.lock`), the [football detector](https://huggingface.co/fattymango/gegen-detector), and the
pitch mapper ([PnLCalib](https://github.com/mguti97/PnLCalib) with our
[amateur pitch model](https://huggingface.co/fattymango/gegen-pitch)). That's about 1 GB of downloads.

Open http://127.0.0.1:8000 and drop a match video on the **Matches** page. Gegen processes it in the background
and shows each step with a progress bar; the match appears in your list when it's done.

## Sign-in and hosting

Before using the app, create its single account on the machine running Gegen:

```bash
.venv/bin/python -m gegen.auth
```

Enter a username and a password of at least 12 characters at the prompts. The password is not displayed or stored
in plaintext. The account file is `data/auth.json`; keep it private and out of version control. On Windows,
restrict its access using the operating system's file permissions. To replace the
account, rerun the command with `--replace`. This invalidates existing sessions. Without a configured account,
the API refuses access. Sessions expire after eight hours and are also cleared when the server restarts.

For internet access, put Gegen behind an HTTPS reverse proxy, keep its backend bound to localhost, and set
`GEGEN_PUBLIC_ORIGIN` to the exact public origin, for example `https://gegen.example.org`, before starting the API.
The proxy must preserve the `Host` header. Use a single API worker: sessions and login rate limits are held in that
process. Configure additional proxy-level request and login rate limits, upload limits, TLS and firewall rules before
publishing. The local sign-in alone is not a complete internet deployment. Never expose the backend directly.

## Filming tips

The camera matters more than anything else.

- **High up** (6 m or more if you can), on the halfway line, a few metres behind the touchline.
- **The whole pitch in view**, both goals included.
- **One spot all match.** Turning to follow play is fine (Veo's tactical mode is ideal); walking along the line,
  cuts and replays are not.

## Status

Early, and built for amateur footage. It works end to end on Sunday-league matches. Known gaps:

- Finding the pitch isn't automatic on every setup yet. When it isn't, the app asks you to match 4 spots on one
  frame (about 2 minutes).
- Player identities can swap over a long match.

What's planned is in the [roadmap](ROADMAP.md) and the [issues](https://github.com/fattymango/gegen/issues).

## Contributing

Issues and pull requests are welcome. To find something to work on, see the [roadmap](ROADMAP.md) or issues
labelled [good first issue](https://github.com/fattymango/gegen/labels/good%20first%20issue) and
[help wanted](https://github.com/fattymango/gegen/labels/help%20wanted). Read [AGENTS.md](AGENTS.md) for how things
fit together and [CONTRIBUTING.md](CONTRIBUTING.md) for how to pick an issue and the contributor agreement. Please never commit match footage.

## License

[AGPL-3.0](LICENSE). Use it, change it and host it; if you run a modified version as a service, share its source.
