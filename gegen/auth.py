"""Single-user authentication for the local web application."""
import argparse
import getpass
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import db

log = logging.getLogger(__name__)
COOKIE = "gegen_session"
SESSION_SECONDS = 8 * 60 * 60
WINDOW_SECONDS = 15 * 60
MAX_ATTEMPTS = 5


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024 * 1024)


def save_credentials(path: Path, username: str, password: str, *, replace: bool = False):
    username = username.strip()
    if not username or len(username) > 128:
        raise ValueError("Username must contain 1–128 characters.")
    if len(password) < 12 or len(password) > 256:
        raise ValueError("Password must contain 12–256 characters.")
    salt = secrets.token_bytes(16)
    record = {"username": username, "salt": salt.hex(), "hash": _password_hash(password, salt).hex()}
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if replace else os.O_EXCL)
    fd = os.open(path, flags, 0o600)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            json.dump(record, f)
    finally:
        if fd != -1:
            os.close(fd)


class Auth:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()
        self.sessions: dict[str, float] = {}
        self.attempts: dict[str, list[float]] = {}
        self.version: bytes | None = None

    def invalidate(self):
        with self.lock:
            self.sessions.clear()
            self.version = None

    def credentials(self):
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            self.invalidate()
            return None
        except OSError:
            log.exception("Cannot read Gegen authentication configuration")
            self.invalidate()
            return None
        try:
            record = json.loads(raw)
            username = record["username"]
            salt, digest = bytes.fromhex(record["salt"]), bytes.fromhex(record["hash"])
            if not isinstance(username, str) or not username or len(salt) != 16 or len(digest) != 64:
                raise ValueError("invalid credential fields")
        except (ValueError, KeyError, TypeError):
            log.error("Invalid Gegen authentication configuration at %s", self.path)
            self.invalidate()
            return None
        with self.lock:
            if self.version != raw:
                self.sessions.clear()
                self.version = raw
        return username, salt, digest

    def authenticated(self, token: str | None) -> bool:
        if not token:
            return False
        with self.lock:
            expiry = self.sessions.get(token, 0)
            if expiry <= time.monotonic():
                self.sessions.pop(token, None)
                return False
            return True

    def login(self, client: str, username: str, password: str):
        credentials = self.credentials()
        if credentials is None:
            return "unconfigured", None
        with self.lock:
            now = time.monotonic()
            self.attempts = {ip: [t for t in times if now - t < WINDOW_SECONDS]
                             for ip, times in self.attempts.items()}
            self.attempts = {ip: times for ip, times in self.attempts.items() if times}
            if len(self.attempts.get(client, [])) >= MAX_ATTEMPTS or sum(map(len, self.attempts.values())) >= 30:
                return "limited", None
            expected_user, salt, digest = credentials
            valid = secrets.compare_digest(_password_hash(password, salt), digest)
            valid &= secrets.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
            if not valid:
                self.attempts.setdefault(client, []).append(now)
                return "invalid", None
            self.attempts.pop(client, None)
            self.sessions = {key: expiry for key, expiry in self.sessions.items() if expiry > now}
            if len(self.sessions) >= 64:
                self.sessions.pop(min(self.sessions, key=self.sessions.get))
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now + SESSION_SECONDS
            return "ok", token

    def logout(self, token: str | None):
        with self.lock:
            if token:
                self.sessions.pop(token, None)


auth = Auth(db.ROOT / "data" / "auth.json")


def _origin(request: Request) -> str | None:
    configured = os.environ.get("GEGEN_PUBLIC_ORIGIN")
    if configured:
        parts = urlsplit(configured)
        if parts.scheme not in ("http", "https") or not parts.netloc or parts.path not in ("", "/") or parts.query or parts.fragment or parts.username or parts.password:
            log.error("GEGEN_PUBLIC_ORIGIN must be an origin such as https://gegen.example.org")
            return None
        return f"{parts.scheme}://{parts.netloc}"
    return f"{request.url.scheme}://{request.headers.get('host', '')}"


class Login(BaseModel):
    username: str = Field(max_length=128)
    password: str = Field(max_length=256)


def install(app):
    def reject(detail: str, status: int):
        return JSONResponse({"detail": detail}, status_code=status, headers={"Cache-Control": "no-store"})

    @app.middleware("http")
    async def protect(request: Request, call_next):
        path = request.url.path
        protected = path.startswith("/api/") or path in ("/api", "/docs", "/redoc", "/openapi.json")
        if protected:
            origin = _origin(request)
            if request.method not in ("GET", "HEAD", "OPTIONS") and (not origin or request.headers.get("origin") != origin):
                return reject("Invalid request origin.", 403)
            if path not in ("/api/auth/session", "/api/auth/login"):
                if auth.credentials() is None:
                    return reject("Authentication is not configured.", 503)
                if not auth.authenticated(request.cookies.get(COOKIE)):
                    return reject("Sign in required.", 401)
        response = await call_next(request)
        if protected:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/auth/session")
    def session(request: Request):
        configured = auth.credentials() is not None
        return {"configured": configured, "authenticated": configured and auth.authenticated(request.cookies.get(COOKIE))}

    @app.post("/api/auth/login")
    def login(body: Login, request: Request):
        result, token = auth.login(request.client.host if request.client else "unknown", body.username, body.password)
        if result == "unconfigured":
            return JSONResponse({"detail": "Authentication is not configured."}, status_code=503)
        if result == "limited":
            return JSONResponse({"detail": "Too many attempts. Try again later."}, status_code=429)
        if result == "invalid":
            return JSONResponse({"detail": "Incorrect username or password."}, status_code=401)
        response = JSONResponse({"authenticated": True})
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=(_origin(request) or "").startswith("https://"), samesite="strict", path="/")
        return response

    @app.post("/api/auth/logout")
    def logout(request: Request):
        auth.logout(request.cookies.get(COOKIE))
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict")
        return response


def main():
    parser = argparse.ArgumentParser(description="Configure the single Gegen account.")
    parser.add_argument("--replace", action="store_true", help="replace an existing account")
    args = parser.parse_args()
    username = input("Username: ")
    password = getpass.getpass("Password (at least 12 characters): ")
    if password != getpass.getpass("Confirm password: "):
        parser.error("Passwords do not match.")
    try:
        save_credentials(auth.path, username, password, replace=args.replace)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Account configured. Existing sessions have been invalidated.")


if __name__ == "__main__":
    main()
