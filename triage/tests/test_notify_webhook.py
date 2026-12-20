import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

REC = {"incident_id": "ab12cd34", "workdir": "/jobs/a", "reasons": ["job appears HUNG"], "proposed_action": None, "risk": None}


def serve(status):
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, got


def run(url):
    env = {"PATH": "", "SystemRoot": "C:/Windows"}
    if url is not None:
        env["TRIAGE_WEBHOOK_URL"] = url
    return subprocess.run([sys.executable, "-m", "triage.notify_webhook"], input=json.dumps(REC), text=True,
                          capture_output=True, env=env)


def test_posts_text_and_exits_0_on_2xx():
    srv, got = serve(200)
    r = run(f"http://127.0.0.1:{srv.server_port}/hook")
    srv.shutdown()
    assert r.returncode == 0 and "HUNG" in got[0]["text"] and "ab12cd34" in got[0]["text"]


def test_server_error_exits_1():
    srv, got = serve(500)
    r = run(f"http://127.0.0.1:{srv.server_port}/hook")
    srv.shutdown()
    assert r.returncode == 1 and got  # it did try


def test_unreachable_and_missing_url_exit_1_without_leaking_the_url():
    secret = "http://127.0.0.1:9/hooks/SECRET-TOKEN-123"
    r = run(secret)
    assert r.returncode == 1 and "SECRET-TOKEN-123" not in r.stdout + r.stderr
    assert run(None).returncode == 1
    assert run("not-a-url").returncode == 1
