"""Read and normalize the public match sheet (acta) published by RFFM."""
import json
import re
import ssl
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener

import certifi


MAX_PAGE_BYTES = 2_000_000
TIMEOUT_S = 15
HOSTS = {"rffm.es", "www.rffm.es"}
ACTA_PATH = re.compile(r"/acta-partido/(\d+)/?")


class ActaError(ValueError):
    """A supplied acta URL is invalid or RFFM did not return usable match data."""


class ActaURLInvalid(ActaError):
    """The URL is not an RFFM acta URL."""


def _url(url):
    if not isinstance(url, str) or len(url) > 2048:
        raise ActaURLInvalid("Enter an RFFM acta URL.")
    try:
        parts = urlsplit(url.strip())
        host, port = parts.hostname, parts.port
    except ValueError as e:
        raise ActaURLInvalid("Enter a valid RFFM acta URL.") from e
    match = ACTA_PATH.fullmatch(parts.path)
    if (parts.scheme != "https" or host not in HOSTS or port is not None
            or parts.username or parts.password or parts.fragment or not match):
        raise ActaURLInvalid("Use an HTTPS RFFM match report URL, such as https://www.rffm.es/acta-partido/123456.")
    return url.strip(), match.group(1)


class _RffmRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _text(value):
    if value is None:
        return None
    value = " ".join(str(value).split())
    return value or None


def _flag(value):
    return value is True or str(value) == "1"


def _score(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _items(game, key, required=False):
    value = game.get(key)
    if value is None and not required:
        return []
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ActaError(f"RFFM acta has invalid {key} data.")
    return value


def _team(game, side):
    suffix = "local" if side == "home" else "visitante"
    players = _items(game, f"jugadores_equipo_{suffix}", required=True)
    player_by_id = {}
    roster = []
    for row in players:
        player_id = _text(row.get("codjugador"))
        player = {
            "name": _text(row.get("nombre_jugador")) or "Unknown player",
            "number": _text(row.get("dorsal")),
            "starter": _flag(row.get("titular")),
            "substitute": _flag(row.get("suplente")),
            "played": _flag(row.get("participacion")),
            "captain": _flag(row.get("capitan")),
            "goalkeeper": _flag(row.get("portero")),
            "position": _text(row.get("posicion")),
        }
        roster.append(player)
        if player_id:
            player_by_id[player_id] = player

    def incident(row, kind, label):
        linked = player_by_id.get(_text(row.get("codjugador")) or "")
        return {
            "player": linked["name"] if linked else _text(row.get("nombre_jugador")) or "Unknown player",
            "number": linked["number"] if linked else None,
            "minute": _text(row.get("minuto")),
            "kind": kind,
            "label": label,
        }

    goals = []
    for row in _items(game, f"goles_equipo_{suffix}"):
        own_goal = _text(row.get("tipo_gol")) == "102"
        goals.append(incident(row, "own_goal" if own_goal else "goal", "Own goal" if own_goal else "Goal"))
    cards = []
    for row in _items(game, f"tarjetas_equipo_{suffix}"):
        code = _text(row.get("codigo_tipo_amonestacion"))
        second_yellow = _flag(row.get("segunda_amarilla"))
        if code == "100":
            label = "Second yellow (sending off)" if second_yellow else "Yellow card"
            kind = "second_yellow" if second_yellow else "yellow"
        elif code == "101":
            label, kind = "Red card", "red"
        else:
            label, kind = f"Card (code {code or 'unknown'})", "other"
        cards.append(incident(row, kind, label))

    substitutions = []
    for row in _items(game, f"sustituciones_equipo_{suffix}"):
        entering = player_by_id.get(_text(row.get("codjugador_entra")) or "")
        leaving = player_by_id.get(_text(row.get("codjugador_sale")) or "")
        substitutions.append({
            "minute": _text(row.get("minuto")),
            "player_in": entering["name"] if entering else _text(row.get("nombre_jugador_entra")),
            "player_out": leaving["name"] if leaving else _text(row.get("nombre_jugador_sale")),
        })

    return {
        "name": _text(game.get(f"equipo_{suffix}")) or f"Team {side}",
        "score": _score(game.get(f"goles_{suffix}")),
        "players": roster,
        "goals": goals,
        "cards": cards,
        "substitutions": substitutions,
    }


def parse_html(html, url):
    _, expected_id = _url(url)
    match = re.search(r'<script[^>]+id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not match:
        raise ActaError("RFFM page did not contain match data.")
    try:
        props = json.loads(match.group(1))["props"]["pageProps"]
        game = props["game"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ActaError("RFFM page did not contain usable match data.") from e
    if str(game.get("codacta")) != expected_id:
        raise ActaError("The RFFM page did not match the acta URL.")
    if not _items(game, "jugadores_equipo_local", required=True) or not _items(game, "jugadores_equipo_visitante", required=True):
        raise ActaError("RFFM acta is missing one or both team rosters.")
    return {
        "acta_id": expected_id,
        "date": _text(game.get("fecha")),
        "time": _text(game.get("hora")),
        "competition": _text(game.get("nombre_competicion")),
        "group": _text(game.get("nombre_grupo")),
        "round": _text(game.get("jornada")),
        "venue": _text(game.get("campo")),
        "home": _team(game, "home"),
        "away": _team(game, "away"),
    }


def fetch(url):
    """Fetch a public RFFM acta, accepting redirects only within RFFM."""
    canonical, _ = _url(url)
    request = Request(canonical, headers={
        "User-Agent": "Mozilla/5.0 (compatible; Gegen match report importer)",
        "Accept": "text/html",
    })
    try:
        context = ssl.create_default_context(cafile=certifi.where())
        with build_opener(_RffmRedirects(), HTTPSHandler(context=context)).open(request, timeout=TIMEOUT_S) as response:
            final_url, _ = _url(response.geturl())
            if response.status != 200:
                raise ActaError(f"RFFM returned HTTP {response.status}.")
            data = response.read(MAX_PAGE_BYTES + 1)
    except HTTPError as e:
        raise ActaError(f"RFFM returned HTTP {e.code}.") from e
    except URLError as e:
        raise ActaError(f"Could not reach RFFM: {e.reason}.") from e
    except TimeoutError as e:
        raise ActaError("RFFM request timed out.") from e
    if len(data) > MAX_PAGE_BYTES:
        raise ActaError("RFFM acta page is unexpectedly large.")
    try:
        html = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ActaError("RFFM page was not valid UTF-8.") from e
    return final_url, parse_html(html, final_url)
