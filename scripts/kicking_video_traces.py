"""Replay a recorded kicking panel and save the native poses for a milestone film."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch


def initialize(kind, checkpoint):
    global player
    torch.set_num_threads(2 if kind == "assessment" else 1)
    if kind == "assessment":
        from q1_soccer.play import StudentPlayback
        player = StudentPlayback(checkpoint, reset_mode="default").player
    else:
        import yaml
        from expert.control import BoundedSoccerPlayer
        from expert.runtime import ROOT
        from q1_soccer.models import RuntimePolicy, VisionPolicy
        policy = VisionPolicy(yaml.safe_load((ROOT / "configs/Q1.yaml").read_text()))
        policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["actor"])
        player = BoundedSoccerPlayer(seed=0, reset_mode="default", training_spawns=False,
                                     policy=RuntimePolicy(policy))


def assessment_trace(index, plan):
    from course_evaluation.runner import _kicking_episode
    from evaluate_q1 import fixed_cases
    # Read the poses around the original grader's step. The observer only copies qpos.
    original = player.step
    steps, poses = [], []
    stride = round(.1 / player.model.opt.timestep)

    def capture():
        step = player.physics_steps
        if not steps or steps[-1] != step:
            steps.append(step)
            poses.append(player.data.qpos.copy())

    def step(*args, **kwargs):
        if not steps:
            capture()
        cause = original(*args, **kwargs)
        if player.physics_steps % stride == 0:
            capture()
        return cause

    player.step = step
    try:
        cases = fixed_cases()
        row = _kicking_episode(player, cases[index % len(cases)], plan, duration_s=60.0)
        capture()
    finally:
        player.step = original
    return row, np.array(steps) * player.model.opt.timestep, np.stack(poses)


def verification_trace(seed):
    from q1_soccer.rollout import _episode, PERTURBED_RESET_PROTOCOL
    arrays, row = _episode((seed, None, True, False, PERTURBED_RESET_PROTOCOL), player=player)
    stride = round(.1 / row["control_dt"])
    indices = np.unique(np.r_[np.arange(0, len(arrays["qpos"]), stride), len(arrays["qpos"]) - 1])
    return row, arrays["time"][indices] - arrays["time"][0], arrays["qpos"][indices]


def record(task):
    kind, index, expected, plan, folder = task
    seed = expected["seed"]
    path = folder / f"{kind}-{seed}.npz"
    fields = (["initial_conditions", "seed", "steps", "terminal_cause", "goal", "fall", "timeout",
               "verified_success", "effective_kick", "progress", "first_touch_s", "post_touch_progress_m"]
              if kind == "assessment" else
              ["initial_conditions", "initial_robot_xy_m", "initial_ball_xy_m", "position_offset_xy_m",
               "yaw_offset_deg", "seed", "steps", "termination", "contact", "stable_kick",
               "verified_success", "effective_kick", "first_touch_s", "reset_protocol"])
    wanted = {key: expected[key] for key in fields}
    signature = hashlib.sha256(json.dumps(wanted, sort_keys=True).encode()).hexdigest()
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() == signature and len(saved["qpos"]) == len(saved["time"]):
                return
    if kind == "assessment":
        row, times, poses = assessment_trace(index, plan)
    else:
        row, times, poses = verification_trace(seed)
    for key, target in wanted.items():
        actual = json.loads(json.dumps(row[key]))
        if isinstance(target, float):
            match = np.isclose(actual, target, rtol=0, atol=1e-8)
        else:
            match = actual == target
        if not match:
            raise ValueError(f"{kind} seed {seed}: {key} was {actual!r}, expected {target!r}")
    if len(times) < 2 or times[0] != 0 or not np.all(np.diff(times) > 0) or not np.isfinite(poses).all():
        raise ValueError(f"Invalid pose sequence for {kind} seed {seed}")
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, time=times, qpos=poses, signature=signature)
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("verification", "assessment"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("assessment", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.kind == "assessment":
        from course_evaluation.protocol import evaluation_plan
        expected = json.loads(args.assessment.read_text())["episodes"]
        plans = evaluation_plan(task="kicking", episodes=40)
        if [r["seed"] for r in expected] != [r["seed"] for r in plans]:
            raise ValueError("The assessment rows differ from the official plan")
    else:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        expected = saved["validation"]
        if len(expected) != 22 or [r["seed"] for r in expected] != saved["actor_validation_panel"]["seeds"]:
            raise ValueError("The frozen checkpoint does not contain the fixed 22-case panel")
        plans = [None] * 22
    tasks = [(args.kind, i, r, plans[i], args.folder) for i, r in enumerate(expected)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize, initargs=(args.kind, args.checkpoint)) as pool:
        for _ in pool.map(record, tasks):
            pass
    print(f"Verified {len(tasks)} {args.kind} episodes", flush=True)


if __name__ == "__main__":
    main()
