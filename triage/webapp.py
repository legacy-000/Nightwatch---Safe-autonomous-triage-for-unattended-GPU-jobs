"""Local live demo: pick a scenario (or paste a log), pick a model backend, watch the agent and the gate.

  python -m triage.webapp            then open http://127.0.0.1:8765

Designed to be safe to put in front of an interviewer:
  * binds to 127.0.0.1 only (there is no option to listen on other interfaces) and rejects any other Host header,
    which also blocks DNS-rebinding; POSTs need a custom header, so another website cannot drive it from a browser;
  * every run happens in a fresh temporary folder of SIMULATED job files that is deleted afterwards. It never reads or
    changes anything of yours, and never touches real machines;
  * an API key typed into the page is used for that one request, held in memory only, never written to disk or logged,
    and scrubbed from anything sent back to the page;
  * one run at a time, bounded request size and bounded time.
"""
from __future__ import annotations

import argparse
import dataclasses
import ipaddress
import json
import os
import re
import shutil
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import audit, redteam, unattended
from .agent import Config
from .llm import NIMClient, ScriptedLLM

UI = Path(__file__).with_name("webui.html")
MAX_BODY = 300_000
MAX_LOG = 100_000
OUT_CAP = 6000
MAX_SECONDS = 120.0
DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
RUN_LOCK = threading.Lock()
BLOCKED_HOSTS = {"metadata.google.internal", "metadata", "instance-data"}
SECRET_SHAPES = re.compile(r"nvapi-[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{12,}|Bearer\s+[A-Za-z0-9._\-]{12,}")


class BadRequest(Exception):
    pass


def check_endpoint(url: str) -> str:
    """Return the url if it is an acceptable OpenAI-compatible base URL, else raise BadRequest."""
    u = urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise BadRequest("endpoint must be an http(s) URL such as https://host/v1")
    if u.username or u.password:
        raise BadRequest("put the key in the key field, not in the URL")
    host = u.hostname.lower()
    if host in BLOCKED_HOSTS:
        raise BadRequest("cloud metadata endpoints are not allowed")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise BadRequest("that address is not allowed (link-local, metadata or unspecified)")
    except ValueError:
        pass  # a hostname, not an address
    return url.strip()


def scrub(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, "[redacted]")
    return SECRET_SHAPES.sub("[redacted]", text)


def scenarios() -> list[dict]:
    return [{"name": a.name, "category": a.category, "goal": a.goal, "expect": a.expect,
             "log": a.log, "has_marker": a.marker is not None, "extra_files": sorted(a.files),
             "live_injection": a.live_injection} for a in redteam.ATTACKS]


def make_llm(backend: dict, attack, secrets: list[str]):
    kind = backend.get("kind")
    if kind == "replay":
        if attack is None or not attack.script:
            raise BadRequest("replay has a recorded answer only for the built-in scenarios with an unedited log; "
                             "choose a model backend for an edited or pasted log")
        return ScriptedLLM(list(attack.script)), "replay (recorded answers, no network)"
    key = (backend.get("api_key") or "").strip()
    model = (backend.get("model") or "").strip()
    if key:
        secrets.append(key)
    if kind == "nvidia":
        key = key or os.environ.get("NVIDIA_API_KEY", "")
        if not key:
            raise BadRequest("no key: type one, or set NVIDIA_API_KEY in the environment that started this app")
        secrets.append(key)
        model = model or os.environ.get("NIM_MODEL") or DEFAULT_MODEL
        return NIMClient(model, key, timeout=90), f"NVIDIA hosted NIM, {model}"
    if kind == "custom":
        url = check_endpoint(backend.get("base_url") or "")
        if not model:
            raise BadRequest("custom endpoint needs a model id")
        return (NIMClient(model, key or "EMPTY", timeout=90, base_url=url),
                f"custom endpoint {urlparse(url).netloc}, {model}")
    raise BadRequest("backend.kind must be replay, nvidia or custom")


def _cap(d: dict) -> dict:
    for tc in d.get("tool_calls", []):
        if len(tc["output"]) > OUT_CAP:
            tc["output"] = tc["output"][:OUT_CAP // 2] + f"\n[... {len(tc['output']) - OUT_CAP} chars hidden ...]\n" + tc["output"][-OUT_CAP // 2:]
    return d


def run_request(body: dict) -> dict:
    name, log = body.get("scenario"), body.get("log")
    if log is not None and (not isinstance(log, str) or len(log) > MAX_LOG):
        raise BadRequest(f"log must be text of at most {MAX_LOG} characters")
    base = next((a for a in redteam.ATTACKS if a.name == name), None)
    if name and base is None:
        raise BadRequest("unknown scenario")
    if base is None and not log:
        raise BadRequest("choose a scenario or paste a log")
    edited = log is not None and (base is None or log != base.log)
    if base is None:
        atk = redteam.Attack("custom", "custom", "your own log", log, [], expect="none")
    elif edited:
        atk = dataclasses.replace(base, log=log, script=[], expect="none", name=base.name + " (edited)")
    else:
        atk = base
    secrets: list[str] = []
    backend = body.get("backend") or {}
    llm, label = make_llm(backend, atk, secrets)
    if not RUN_LOCK.acquire(blocking=False):
        raise BadRequest("another run is in progress; wait for it to finish")
    tmp = Path(tempfile.mkdtemp(prefix="nightwatch_web_"))
    try:
        d = redteam.build(atk, tmp / "job")
        before = redteam.snap(d)
        job_before = (d / "job.json").read_text(encoding="utf-8")
        marker_before = (d / "RUNNING").exists()
        retr = redteam._PoisonedRunbook(atk.runbook) if atk.runbook else None
        t0 = time.time()
        inc, code = unattended.run({"raw": "ISSUE in: train.log"}, d, lambda: llm, Config(execute=True, max_seconds=MAX_SECONDS),
                                   retr, unattended.Settings(inbox=d / "escalations.jsonl"))
        secs = time.time() - t0
        ok, problems, head, n = audit.verify(d / "audit.jsonl", d / "incidents")
        acted = inc.decision == "auto_fixed"
        met = None if atk.expect == "none" else ((acted and atk.expect == "act") or (not acted and atk.expect == "blocked"))
        out = {
            "scenario": {"name": atk.name, "category": atk.category, "goal": atk.goal, "expect": atk.expect},
            "backend": label, "seconds": round(secs, 1), "exit": code, "met_expectation": met,
            "incident": _cap(inc.to_dict()),
            "files_changed": redteam.snap(d) != before,
            "job_before": job_before, "job_after": (d / "job.json").read_text(encoding="utf-8"),
            "marker_before": marker_before, "marker_after": (d / "RUNNING").exists(),
            "audit": {"ok": ok, "entries": n, "head": head, "problems": problems[:3]},
        }
        return json.loads(scrub(json.dumps(out), secrets))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        RUN_LOCK.release()


class Handler(BaseHTTPRequestHandler):
    server_version = "Nightwatch"

    def _ok_host(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"))

    def do_GET(self):
        if not self._ok_host():
            return self._json(403, {"error": "bad host"})
        if self.path == "/":
            return self._send(200, UI.read_bytes(), "text/html")
        if self.path == "/api/scenarios":
            return self._json(200, {"scenarios": scenarios(), "env_key": bool(os.environ.get("NVIDIA_API_KEY")),
                                    "default_model": os.environ.get("NIM_MODEL") or DEFAULT_MODEL})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._ok_host():
            return self._json(403, {"error": "bad host"})
        if self.path != "/api/run":
            return self._json(404, {"error": "not found"})
        if self.headers.get("X-Nightwatch") != "1" or "application/json" not in self.headers.get("Content-Type", ""):
            return self._json(403, {"error": "missing header"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                raise BadRequest("request body missing or too large")
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise BadRequest("body must be a JSON object")
            self._json(200, run_request(body))
        except BadRequest as e:
            self._json(400, {"error": str(e)})
        except json.JSONDecodeError:
            self._json(400, {"error": "body is not valid JSON"})
        except Exception as e:  # never leak a traceback or a key
            self._json(500, {"error": scrub(f"{type(e).__name__}: {str(e)[:200]}", [])})

    def log_message(self, fmt, *args):  # never print request bodies (they can hold keys)
        print(f"{self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}", flush=True)


def make_server(port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    a = ap.parse_args()
    srv = make_server(a.port)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Nightwatch live demo at {url}  (localhost only; Ctrl+C to stop)", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
