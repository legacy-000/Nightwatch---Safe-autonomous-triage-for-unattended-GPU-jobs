"""Cloud reporter with a fake runner: no AWS account is touched."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from triage import cloud
from triage.cloud import CloudConfig, scan

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def inst(iid, hours_ago, itype="g5.xlarge", tags=None):
    return {"InstanceId": iid, "InstanceType": itype,
            "LaunchTime": (NOW - timedelta(hours=hours_ago)).isoformat().replace("+00:00", "Z"),
            "Tags": [{"Key": k, "Value": v} for k, v in (tags or {}).items()]}


def fake(instances, cpu=1.0, net=1e6, fail=None):
    calls = []

    def runner(args):
        calls.append(args[:2])
        if fail:
            raise RuntimeError(fail)
        if args[1] == "describe-instances":
            return {"Reservations": [{"Instances": instances}]}
        name = args[args.index("--metric-name") + 1]
        if name == "CPUUtilization":
            return {"Datapoints": [{"Maximum": cpu}] if cpu is not None else []}
        return {"Datapoints": [{"Sum": net}]}
    runner.calls = calls
    return runner


OWNED = {"Owner": "me"}


def test_busy_instance_is_not_reported():
    assert scan(CloudConfig(), NOW, fake([inst("i-1", 100, tags=OWNED)], cpu=80.0)) == []


def test_idle_old_owned_instance_is_stale_with_cost_from_rates_only():
    r = fake([inst("i-1", 100, tags={**OWNED, "Name": "gpu-box"})])
    (f,) = scan(CloudConfig(rates={"g5.xlarge": 1.0}), NOW, r)
    assert f.kind == "stale" and "gpu-box" in f.message and "~$100 so far" in f.message and "Nothing was stopped" in f.message
    (g,) = scan(CloudConfig(), NOW, r)  # no rates file: unknown, never a guessed price
    assert "cost unknown" in g.message and "$" not in g.message.split("cost unknown")[0].split(";")[-1]


def test_untagged_instance_is_orphan_even_when_young_and_skips_cpu_checks():
    r = fake([inst("i-2", 2)])
    (f,) = scan(CloudConfig(), NOW, r)
    assert f.kind == "orphaned"
    assert all(c == ["ec2", "describe-instances"] for c in r.calls)  # too young to bother CloudWatch


def test_keep_tag_silences_everything():
    assert scan(CloudConfig(), NOW, fake([inst("i-3", 500, tags={"triage:keep": "true"})])) == []


def test_no_datapoints_is_unknown_not_stale():
    assert scan(CloudConfig(), NOW, fake([inst("i-4", 100, tags=OWNED)], cpu=None)) == []


def test_busy_network_alone_prevents_stale():
    assert scan(CloudConfig(), NOW, fake([inst("i-5", 100, tags=OWNED)], net=5e9)) == []


def test_cannot_look_is_reported_not_swallowed():
    (f,) = scan(CloudConfig(), NOW, fake([], fail="ExpiredToken"))
    assert f.kind == "cloud_unreachable" and "not the same as nothing wrong" in f.message


def test_one_bad_instance_does_not_hide_the_others():
    bad = {"InstanceId": "i-bad", "InstanceType": "g5.xlarge", "LaunchTime": "garbage"}
    out = scan(CloudConfig(), NOW, fake([bad, inst("i-6", 100)]))
    assert any("i-6" in f.message for f in out)


def test_only_two_read_only_calls_are_ever_made_and_others_are_refused():
    r = fake([inst("i-7", 100, tags=OWNED), inst("i-8", 3)])
    scan(CloudConfig(regions=["us-east-1", "eu-west-1"]), NOW, r)
    assert set(map(tuple, r.calls)) <= cloud.ALLOWED
    for bad in (["ec2", "stop-instances"], ["ec2", "terminate-instances"], ["iam", "create-access-key"], []):
        with pytest.raises(PermissionError):
            cloud.aws_runner(bad)
        with pytest.raises(PermissionError):
            cloud._checked(lambda a: {})(bad)


def test_due_reports_once_then_again_after_repeat_window_and_forgets_gone_instances(tmp_path):
    p = tmp_path / "st.json"
    f = cloud.Finding("stale", "i-1:x", "m")
    assert cloud.due([f], p, 0, 86400) == [f]
    assert cloud.due([f], p, 3600, 86400) == []                 # same day: silent
    assert cloud.due([f], p, 90000, 86400) == [f]               # a day later and still flagged: remind
    cloud.due([], p, 100000, 86400)
    assert json.loads(p.read_text()) == {}                      # instance gone: no stale state kept


def test_rates_file_ignores_junk(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"g5.xlarge": 1.006, "bad": "x", "flag": True}))
    assert cloud.load_rates(str(p)) == {"g5.xlarge": 1.006} and cloud.load_rates(None) == {}
