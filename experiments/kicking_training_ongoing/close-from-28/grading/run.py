"""Grade the frozen actor with the upstream CLI and replay the same physics for kick and balance diagnostics."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

GRADING = Path(__file__).resolve().parent
ROOT = GRADING.parent
PARENT_SHA = "81ea414008e075fc1f38de693defa4a3b351a7ff21e39bfae313288bc77d6c4f"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def verify(path, sha, policy):
    report = read(path)
    identity = report["checkpoint"]
    assert identity["checkpoint_sha256"] == sha
    assert identity.get("policy_entry") == policy
    assert report["mode"] == "self_assessment" and report["protocol"] == "q1-course-evaluation-v3"
    if policy:
        assert identity["policy_source_sha256"] == read(ROOT / "candidate/selection.json")["module_sha256"]
        assert digest(Path(identity["policy_source_path"])) == identity["policy_source_sha256"]
    rows = report["episodes"]
    assert [r["seed"] for r in rows] == list(range(20261103, 20261143))
    assert all(r.get("status") != "invalid" and r["checkpoint"] == identity for r in rows)
    goals = sum(r["verified_success"] for r in rows)
    assert report["overall"]["successes"] == goals
    score = 10 * goals / 40 + 5 * sum(r["progress"] for r in rows) / 40
    assert abs(report["task_score_out_of_15"] - score) < 1e-12
    with path.with_suffix(".csv").open(newline="") as stream:
        for row, expected in zip(csv.DictReader(stream), rows, strict=True):
            assert set(row) == set(expected)
            for k, v in expected.items():
                if isinstance(v, (list, dict)):
                    assert json.loads(row[k]) == v, (k, row["seed"])
                else:
                    assert row[k] == ("" if v is None else str(v)), (k, row["seed"])
    return report


def audit(report, ck, policy, out):
    import torch
    from course_evaluation.custom_policy import load_custom_policy
    from expert.control import BoundedSoccerPlayer
    from q1_soccer.play import StudentPlayback
    sys.path.insert(0, str(ROOT))
    from study import run_episode, stats

    torch.set_num_threads(2)
    ctrl = None
    if policy:
        sys.path.insert(0, str(ck.parent))
        ctrl = load_custom_policy(policy, ck, "cpu")
        p = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())
        def bridge(o, h):
            inputs = {"observation": o[0].detach().cpu().numpy().copy(),
                      "history": h[0].detach().cpu().numpy().copy()}
            return torch.as_tensor(ctrl.act(inputs), dtype=torch.float32).unsqueeze(0)
        p.policy = bridge
    else:
        p = StudentPlayback(ck, reset_mode="default").player
    cache = out / "replay"
    cache.mkdir(exist_ok=True)
    identity = report["checkpoint"]
    cached = []
    for expected in report["episodes"]:
        seed = expected["seed"]
        path = cache / f"{seed}.json"
        if not path.exists():
            conditions = expected["initial_conditions"]
            start = dict(seed=seed, case_id=expected["case_id"],
                         position_offset_xy_m=conditions["position_offset_xy_m"],
                         yaw_offset_deg=conditions["yaw_offset_deg"])
            row = run_episode(p, ctrl, expected["episode"] % 24, start)
            row.update(checkpoint=identity, episode=expected["episode"])
            actual = json.loads(json.dumps(row))
            for key, value in expected.items():
                assert actual[key] == value, (seed, key, value, actual[key])
            write(path, actual)
        row = read(path)
        assert all(row[k] == v for k, v in expected.items())
        cached.append(row)
    groups = {
        name: stats([r for r in cached if r["layout"] in indices])
        for name, indices in (("all", set(range(24))), ("target", {4, 5}), ("next", {10, 11}))
    }
    write(out / "diagnostics.json", dict(checkpoint=identity, groups=groups,
                                         replayed_episodes=len(cached), matched_all_official_fields=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("parent", "challenger"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--policy", help="Instructor-compatible module:factory, for a custom actor.")
    p.add_argument("--replay", action="store_true", help="Measure first kicks and post-goal balance.")
    opt = p.parse_args()
    ck = (opt.checkpoint or ROOT / ("protected/actor.pt" if opt.tag == "parent" else "candidate/actor.pt")).resolve()
    sha = digest(ck)
    assert sha == (PARENT_SHA if opt.tag == "parent" else read(ROOT / "candidate/selection.json")["sha256"])
    out = GRADING / opt.tag
    out.mkdir(exist_ok=True)
    final = out / "kicking.json"
    if not final.exists():
        with TemporaryDirectory(dir=out) as temp:
            dst = Path(temp) / final.name
            cmd = [sys.executable, "-m", "course_evaluation", "--task", "kicking",
                   "--checkpoint", str(ck), "--episodes", "40", "--output", str(dst)]
            if opt.policy:
                cmd += ["--policy", opt.policy]
            subprocess.run(cmd, check=True, cwd=ck.parent if opt.policy else ROOT)
            verify(dst, sha, opt.policy)
            dst.with_suffix(".csv").replace(final.with_suffix(".csv"))
            dst.replace(final)
    report = verify(final, sha, opt.policy)
    print(f"{report['overall']['successes']}/40, {report['task_score_out_of_15']}/15", flush=True)
    if opt.replay:
        audit(report, ck, opt.policy, out)


if __name__ == "__main__":
    main()
