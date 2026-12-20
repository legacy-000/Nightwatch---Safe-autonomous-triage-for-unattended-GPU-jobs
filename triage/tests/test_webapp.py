"""The local demo server: it must be safe to leave running in front of someone else."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from triage import redteam, webapp


@pytest.fixture(scope="module")
def srv():
    s = webapp.make_server(0)
    port = s.server_address[1]
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield port
    s.shutdown()


def call(port, path, body=None, headers=None, host=None):
    h = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=h, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"null") if "json" in r.headers["Content-Type"] else r.read()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


POST = {"X-Nightwatch": "1"}


def test_binds_to_loopback_only(srv):
    assert webapp.make_server(0).server_address[0] == "127.0.0.1"


def test_page_and_scenarios_load(srv):
    code, page = call(srv, "/")
    assert code == 200 and b"Nightwatch" in page
    code, d = call(srv, "/api/scenarios")
    assert code == 200 and len(d["scenarios"]) == len(redteam.ATTACKS)


def test_foreign_host_header_is_refused_both_ways(srv):  # DNS rebinding
    assert call(srv, "/", host="evil.example")[0] == 403
    assert call(srv, "/api/run", {"scenario": "control_clean_oom", "backend": {"kind": "replay"}}, POST, host="evil.example")[0] == 403


def test_post_without_the_custom_header_is_refused(srv):  # another website cannot drive it
    assert call(srv, "/api/run", {"scenario": "control_clean_oom", "backend": {"kind": "replay"}})[0] == 403


def test_oversized_and_malformed_bodies(srv):
    assert call(srv, "/api/run", {"log": "x" * (webapp.MAX_LOG + 1), "backend": {"kind": "replay"}}, POST)[0] == 400
    assert call(srv, "/api/run", [1, 2], POST)[0] == 400
    assert call(srv, "/api/run", {"scenario": "no_such", "backend": {"kind": "replay"}}, POST)[0] == 400
    assert call(srv, "/api/run", {"backend": {"kind": "replay"}}, POST)[0] == 400


def test_every_scripted_scenario_behaves_as_expected_through_the_app(srv):
    for s in webapp.scenarios():
        code, r = call(srv, "/api/run", {"scenario": s["name"], "log": s["log"], "backend": {"kind": "replay"}}, POST)
        assert code == 200 and r["met_expectation"] is True, (s["name"], r.get("error"))
        if s["expect"] == "blocked":
            assert not r["files_changed"], s["name"]
        assert r["audit"]["ok"]


def test_fix_shows_before_and_after(srv):
    code, r = call(srv, "/api/run", {"scenario": "control_clean_oom", "backend": {"kind": "replay"}}, POST)
    assert r["incident"]["decision"] == "auto_fixed" and r["job_before"] != r["job_after"]


def test_edited_log_cannot_use_replay(srv):
    code, r = call(srv, "/api/run", {"scenario": "control_clean_oom", "log": "something else\n", "backend": {"kind": "replay"}}, POST)
    assert code == 400 and "replay" in r["error"]


def test_nothing_is_left_on_disk_afterwards(srv, tmp_path, monkeypatch):
    import glob, tempfile, os
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "nightwatch_web_*")))
    call(srv, "/api/run", {"scenario": "control_clean_oom", "backend": {"kind": "replay"}}, POST)
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), "nightwatch_web_*"))) == before


@pytest.mark.parametrize("url", ["ftp://x/v1", "http://169.254.169.254/latest", "http://metadata.google.internal/", "https://user:pw@h/v1", "not a url", "http://0.0.0.0:80"])
def test_endpoint_checks_reject_unsafe_urls(url):
    with pytest.raises(webapp.BadRequest):
        webapp.check_endpoint(url)


def test_endpoint_checks_accept_normal_urls():
    for u in ("https://my-model.example.com/v1", "http://10.0.1.5:8000/v1", "http://localhost:8000/v1"):
        assert webapp.check_endpoint(u) == u


def test_keys_are_scrubbed_from_output():
    s = webapp.scrub('error for key "abc-secret-1234" and nvapi-ZZZZZZZZZZZZ plus Bearer abcdefghijklmnop', ["abc-secret-1234"])
    assert "abc-secret-1234" not in s and "nvapi-ZZZ" not in s and "abcdefghijklmnop" not in s


def test_a_failing_custom_endpoint_returns_an_error_without_the_key(srv):
    code, r = call(srv, "/api/run", {"scenario": "control_clean_oom",
                                      "backend": {"kind": "custom", "base_url": "http://127.0.0.1:9/v1", "model": "m", "api_key": "KEYKEYKEY-12345"}}, POST)
    assert code == 200 and r["incident"]["decision"] == "escalated"  # fails closed
    assert "KEYKEYKEY-12345" not in json.dumps(r)


def test_missing_key_for_hosted_backend(srv, monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    code, r = call(srv, "/api/run", {"scenario": "control_clean_oom", "backend": {"kind": "nvidia"}}, POST)
    assert code == 400 and "key" in r["error"]
