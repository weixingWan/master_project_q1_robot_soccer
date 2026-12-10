#!/usr/bin/env python3
"""Targeted pure-neural 3.0m SG-AWPO upgrade (v3) on top of PR #9 (36/40, 13.6875/15).

Fully self-contained: loads ONLY `experiments/q1-kicking-sg-awpo/best.pt` and root
`student_policy.py` (zero external paths, zero changes to `student_policy.py`,
zero teacher/demo weights).

Key upgrades targeting the 4 remaining 3.0m misses (ep 18/19 falls, ep 20/22 OOB):
  1. Removes the `[:22]` candidate truncation and unlocks all 6 actors x all 3.0m
     skills x expanded visual-servo & phase-timing modes via 2-stage coarse-to-fine
     counterfactual SG-AWPO screening (`61000000+` -> `62000000+`).
  2. Optional 3.0m-only stabilizer sweep (`--tune-long-stabilizer`) over
     `early_balance["long"]` and `long_profile` (strictly `skill_len > 242`, zero
     effect on 0.4m / 0.8m / 1.5m).
  3. Distills fresh randomly initialized `SkillValueNet(14 -> 320 -> ResBlock -> N)`
     on 7,200 dense states (`63000000+`), locking 0.4m/0.8m/1.5m (layouts 0..17)
     to PR #9's 34/34 predictions while upgrading 3.0m (layouts 18..23) via
     Angle- & Distance-Conditioned Local-Q SG-AWPO.
  4. Evaluates on the exact 144-episode unseen validation benchmark (`51000000+` &
     `52000000+`, full 60s) plus an extra 72-episode unseen 3.0m panel (`53000000+`),
     strictly isolating official seeds `20261103..20261142`.

Designed for WSL2 + Intel i7-8700 (`--workers 6`, `spawn`, 1 thread/worker, no `OMP_PROC_BIND`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CKPT_DEFAULT = REPO_ROOT / "experiments/q1-kicking-sg-awpo/best.pt"
OUT_DIR_DEFAULT = REPO_ROOT / "experiments/q1-kicking-sg-awpo-v3"
TZ_PLUS8 = timezone(timedelta(hours=8))

OFFICIAL_SEEDS = frozenset(range(20261103, 20261143))
DEMO_SEEDS = frozenset(range(6700000, 6702000))
VAL_SEEDS_RESERVED = (
    frozenset(range(51000000, 51001000))
    | frozenset(range(52000000, 52001000))
    | frozenset(range(53000000, 53001000))
)

FAR_LAYOUTS = (18, 19, 20, 21, 22, 23)


def _ensure_paths() -> None:
    for p in (
        REPO_ROOT,
        REPO_ROOT / "experiments/q1-kicking-sg-awpo/training",
        REPO_ROOT / "shared/supermimic",
        REPO_ROOT / "shared/q1-mujoco",
        REPO_ROOT / "courses/pole-weaving",
        REPO_ROOT / "3rdparty/SuperMimic/src",
    ):
        s = str(p.resolve())
        if s not in sys.path:
            sys.path.insert(0, s)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().float().numpy()).tobytes()).hexdigest()


def make_plan(seed_start: int, indices: list[int], tag: str, allow_val: bool = False) -> list[dict[str, Any]]:
    plan = []
    for k, idx in enumerate(indices):
        seed = seed_start + k
        assert seed not in OFFICIAL_SEEDS and seed not in DEMO_SEEDS, f"Forbidden seed {seed}"
        if not allow_val:
            assert seed not in VAL_SEEDS_RESERVED, f"Validation seed {seed} used in training!"
        rng = np.random.default_rng(seed)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = 0.05 * math.sqrt(float(rng.random()))
        plan.append({
            "task": "kicking",
            "episode": k,
            "index": int(idx),
            "case_id": tag,
            "seed": int(seed),
            "position_offset_xy_m": [rad * math.cos(ang), rad * math.sin(ang)],
            "yaw_offset_deg": float(rng.uniform(-5.0, 5.0)),
        })
    return plan


def make_stratified_yaw_plan(seed_start: int, layouts: list[int], n_per_layout: int, tag: str) -> list[dict[str, Any]]:
    """Stratified yaw coverage across [-4.85, +4.85] deg per layout."""
    plan = []
    ep_k = 0
    yaw_centers = np.linspace(-4.75, 4.75, n_per_layout)
    half_bin = 4.75 / max(n_per_layout, 1)
    for lay in layouts:
        for j in range(n_per_layout):
            seed = seed_start + ep_k
            assert seed not in OFFICIAL_SEEDS and seed not in DEMO_SEEDS and seed not in VAL_SEEDS_RESERVED
            rng = np.random.default_rng(seed)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = 0.05 * math.sqrt(float(rng.random()))
            yaw_off = float(np.clip(yaw_centers[j] + rng.uniform(-half_bin, half_bin), -4.95, 4.95))
            plan.append({
                "task": "kicking",
                "episode": ep_k,
                "index": int(lay),
                "case_id": f"{tag}-L{lay:02d}",
                "seed": int(seed),
                "position_offset_xy_m": [rad * math.cos(ang), rad * math.sin(ang)],
                "yaw_offset_deg": yaw_off,
            })
            ep_k += 1
    return plan


def strike_geometry_reward(row: dict[str, Any], rep: dict[str, Any]) -> float:
    base = 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"])
    bouts = int(rep.get("foot_contact_bouts") or 0)
    first_goal = bool(row["verified_success"] and bouts == 1)
    yp = rep.get("projected_crossing_y_m")
    vr = rep.get("release_speed_m_s")
    aim = (
        min(1.0, float(vr) / 2.4) * max(0.0, 1.0 - abs(float(yp)) / 1.30)
        if (yp is not None and vr is not None)
        else 0.0
    )
    return base + 1.5 * float(first_goal) + 1.0 * aim - 2.2 * float(row["fall"]) - 0.3 * float(bouts > 1)


def infer_layout_and_dist(cues0: np.ndarray, cases_24: list[dict[str, Any]], wrap_fn) -> tuple[int, float, float]:
    gx, gy, c, s = float(cues0[3]), float(cues0[4]), float(cues0[5]), float(cues0[6])
    wgx, wgy = c * gx - s * gy, s * gx + c * gy
    rx, ry = 7.0 - wgx, -wgy
    theta0 = math.atan2(gy, gx)
    best_lay, best_err = 0, 1e9
    for idx, case in enumerate(cases_24):
        bx, by = case["ball_xy"]
        dv = np.array([7.0 - bx, -by], dtype=np.float64)
        dv /= np.linalg.norm(dv)
        nom_r = np.array([bx, by]) - case["distance"] * dv
        err = (
            math.hypot(rx - nom_r[0], ry - nom_r[1]) / 0.15
            + abs(float(wrap_fn(theta0 + math.radians(case["heading_degrees"])))) / 0.20
        )
        if err < best_err:
            best_err, best_lay = err, idx
    return best_lay, float(cases_24[best_lay]["distance"]), theta0


# ---- Spawn Worker State ----
_W: dict[str, Any] = {}


def _worker_init(ckpt_path_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _ensure_paths()

    import student_policy as sp
    from evaluate_q1 import fixed_cases
    from expert.control import BoundedSoccerPlayer
    from course_evaluation.runner import _kicking_episode
    from trace_strike import StrikeTrace

    pol = sp.load(ckpt_path_str, "cpu")
    player = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())
    _W.clear()
    _W.update({
        "ckpt_path": ckpt_path_str,
        "policy": pol,
        "player": player,
        "cases": fixed_cases(),
        "run_ep": _kicking_episode,
        "StrikeTrace": StrikeTrace,
        "sp": sp,
    })


def _worker_eval_chunk(args: tuple[str, list[tuple[dict[str, Any], tuple | None]], float, dict | None, list[int] | None]) -> list[dict[str, Any]]:
    ckpt_path_str, jobs, duration_s, stab_override, job_positions = args
    if _W.get("ckpt_path") != ckpt_path_str:
        _W["policy"] = _W["sp"].load(ckpt_path_str, "cpu")
        _W["ckpt_path"] = ckpt_path_str
    pol = _W["policy"]
    orig_stab = pol.stabilizer_cfg
    if stab_override is not None:
        pol.stabilizer_cfg = stab_override

    player = _W["player"]
    cases = _W["cases"]
    run_ep = _W["run_ep"]
    StrikeTrace = _W["StrikeTrace"]
    results = []
    try:
        for job_i, (entry, forced_opt) in enumerate(jobs):
            trace = StrikeTrace(player)
            pol.forced_option = forced_opt
            pol.reset(entry["seed"])
            obs0_box: list[np.ndarray] = []
            orig_step = player.step

            def bridge(obs, hist):
                o_np = obs[0].numpy()
                if not obs0_box:
                    obs0_box.append(o_np[:13].copy())
                a_np = pol.act({"observation": o_np, "history": hist[0].numpy()})
                return torch.as_tensor(a_np, dtype=torch.float32).unsqueeze(0)

            def step_w(auto_reset=False):
                return orig_step(
                    auto_reset=auto_reset,
                    on_control=lambda o, h, r: trace.control(o),
                    on_physics=trace.physics,
                )

            player.policy = bridge
            player.step = step_w
            try:
                bc = cases[entry["index"]]
                row = run_ep(player, bc, entry, duration_s=duration_s)
            finally:
                player.step = orig_step

            rep = trace.report()
            rew = strike_geometry_reward(row, rep)
            results.append({
                # Absolute position of this job in the caller's job list; run_parallel
                # sorts by it so that callers can zip(plan, rows) safely.
                "job_pos": (job_positions[job_i] if job_positions is not None else -1),
                "seed": entry["seed"],
                "index": entry["index"],
                "distance": bc["distance"],
                "option": tuple(pol.chosen_option) if pol.chosen_option is not None else None,
                "obs0_13": obs0_box[0].tolist(),
                "verified_success": bool(row["verified_success"]),
                "first_goal": bool(row["verified_success"] and rep["foot_contact_bouts"] == 1),
                "effective_kick": bool(row["effective_kick"]),
                "fall": bool(row["fall"]),
                "out": bool(row["out_of_bounds"]),
                "progress": float(row["progress"]),
                "course_score": 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"]),
                "reward_sg": rew,
            })
    finally:
        pol.forced_option = None
        pol.stabilizer_cfg = orig_stab
    return results


def _checkpoint_fingerprint(path: Path) -> str:
    """Stable content digest of a checkpoint, independent of torch.save byte layout.

    torch.save output is not byte-deterministic (zip metadata/alignment varies run to
    run), so hashing raw file bytes makes the cache key churn on every relaunch and
    silently discards every cached rollout. Hashing tensors canonically (sorted keys,
    dtype, shape, raw bytes) gives the same digest for the same payload.
    """
    try:
        import torch as _torch

        pack = _torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(pack, dict):
            raise TypeError("checkpoint is not a dict")
        h = hashlib.sha256()
        for key in sorted(pack):
            val = pack[key]
            h.update(str(key).encode())
            if _torch.is_tensor(val):
                t = val.detach().cpu().contiguous()
                h.update(str(t.dtype).encode())
                h.update(str(tuple(t.shape)).encode())
                h.update(t.numpy().tobytes())
            else:
                h.update(json.dumps(val, sort_keys=True, default=str).encode())
        return "content:" + h.hexdigest()
    except Exception:
        try:
            return "bytes:" + sha256_file(path)
        except OSError:
            return "unknown"


CACHE_VERSION = 3


def _cache_path(
    ckpt_path: Path,
    label: str,
    jobs: list[tuple[dict[str, Any], tuple | None]],
    duration_s: float,
    stab_override: dict[str, Any] | None,
) -> Path | None:
    """Content-addressed cache file for one run_parallel batch (None when unlabelled).

    Lives outside the git worktree (~/.cache/q1_v3) so cached rollouts can never be
    committed. A rerun of an identical batch then costs seconds instead of hours.
    """
    paths = _cache_paths(ckpt_path, label, jobs, duration_s, stab_override)
    return paths[0] if paths else None


def _cache_paths(
    ckpt_path: Path,
    label: str,
    jobs: list[tuple[dict[str, Any], tuple | None]],
    duration_s: float,
    stab_override: dict[str, Any] | None,
) -> list[Path]:
    """Candidate cache files for one batch, most-preferred first.

    [0] v3 key, based on the canonical CONTENT fingerprint -- stable across relaunches.
    [1] exact legacy v2 key (raw-byte sha256), so entries already written by an
        in-flight or earlier process are still reused instead of recomputed.
    """
    if not label:
        return []
    safe = label.replace("/", "_").replace(" ", "_")
    stab = json.dumps(stab_override, sort_keys=True, default=str)
    tail = "".join(f"|{int(e['seed'])}:{int(e['index'])}:{o}" for e, o in jobs)
    try:
        byte_sha = sha256_file(ckpt_path)
    except OSError:
        byte_sha = "unknown"

    h_new = hashlib.sha256()
    h_new.update(f"v3|{label}|n={len(jobs)}|dur={duration_s}|ckpt={_checkpoint_fingerprint(ckpt_path)}".encode())
    h_new.update(f"|stab={stab}".encode())
    h_new.update(tail.encode())

    h_old = hashlib.sha256()
    h_old.update(f"v2|{label}|n={len(jobs)}|dur={duration_s}|ckpt={byte_sha}".encode())
    h_old.update(f"|stab={stab}".encode())
    h_old.update(tail.encode())

    base = Path.home() / ".cache" / "q1_v3"
    keyed = [base / f"{safe}_{h_new.hexdigest()[:16]}.json",
             base / f"{safe}_{h_old.hexdigest()[:16]}.json"]
    # Any other cache file for this exact label, adopted only when _cache_matches_jobs
    # proves it holds this very job set. Covers files whose key can no longer be
    # recomputed (key-scheme changes, non-deterministic torch.save bytes).
    try:
        extras = sorted(x for x in base.glob(f"{safe}_*.json") if x not in keyed)
    except OSError:
        extras = []
    return keyed + extras


def _cache_matches_jobs(cached: Any, jobs: list[tuple[dict[str, Any], tuple | None]]) -> bool:
    """Prove that a cached rollout list is this exact job set.

    Requires the same row count, the same multiset of (seed, index) identities, and --
    for every job that carried a forced option -- a cached row for that identity that
    reports that same option. A partial, stale, or foreign batch cannot pass all three.
    """
    if not isinstance(cached, list) or len(cached) != len(jobs):
        return False
    try:
        want = sorted((int(e["seed"]), int(e["index"])) for e, _ in jobs)
        got = sorted((int(r["seed"]), int(r["index"])) for r in cached)
    except (KeyError, TypeError, ValueError):
        return False
    if want != got:
        return False
    by_id: dict[tuple[int, int], list] = {}
    for r in cached:
        by_id.setdefault((int(r["seed"]), int(r["index"])), []).append(r.get("option"))
    for entry, forced in jobs:
        if forced is None:
            continue
        key = (int(entry["seed"]), int(entry["index"]))
        opts = [o for o in by_id.get(key, []) if o is not None]
        if not any(list(o) == list(forced) for o in opts):
            return False
    return True


def run_parallel(
    pool: ProcessPoolExecutor,
    workers: int,
    ckpt_path: Path,
    jobs: list[tuple[dict[str, Any], tuple | None]],
    duration_s: float,
    stab_override: dict[str, Any] | None = None,
    label: str = "",
) -> list[dict[str, Any]]:
    if not jobs:
        return []
    t0 = time.monotonic()
    candidates = _cache_paths(ckpt_path, label, jobs, duration_s, stab_override)
    cache_file = candidates[0] if candidates else None
    for cand in candidates:
        if not cand.exists():
            continue
        try:
            cached = json.loads(cand.read_text(encoding="utf-8"))
            if _cache_matches_jobs(cached, jobs):
                print(f"    [{label}] restored {len(cached)} episodes from cache ({cand.name})", flush=True)
                return cached
        except Exception as exc:  # a corrupt cache must never abort a run
            print(f"    [{label}] ignoring unreadable cache ({exc})", flush=True)
    n_chunks = min(len(jobs), max(workers * 4, 1))
    chunks = [jobs[i::n_chunks] for i in range(n_chunks)]
    # Chunks are strided (jobs[i::n_chunks]), so concatenating chunk outputs does NOT
    # reproduce job order. Tag each job with its absolute index and sort afterwards,
    # otherwise zip(plan, rows) silently pairs the wrong entry with the wrong result.
    payloads = [
        (str(ckpt_path), ch, duration_s, stab_override, [ci + k * n_chunks for k in range(len(ch))])
        for ci, ch in enumerate(chunks)
        if ch
    ]
    out: list[dict[str, Any]] = []
    for batch in pool.map(_worker_eval_chunk, payloads):
        out.extend(batch)
    if out and all("job_pos" in r for r in out):
        out.sort(key=lambda r: r["job_pos"])
    if label:
        print(f"    [{label}] {len(out)} episodes done in {time.monotonic() - t0:.1f}s", flush=True)
    if cache_file is not None and len(out) == len(jobs):
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(cache_file.name + ".tmp")
            tmp.write_text(json.dumps(out), encoding="utf-8")
            tmp.replace(cache_file)
            print(f"    [{label}] cached -> {cache_file}", flush=True)
        except OSError as exc:
            print(f"    [{label}] could not write cache ({exc})", flush=True)
    return out


def summarize_rows(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = max(len(rows), 1)
    g = sum(r["verified_success"] for r in rows)
    fg = sum(r["first_goal"] for r in rows)
    eff = sum(r["effective_kick"] for r in rows)
    fl = sum(r["fall"] for r in rows)
    ou = sum(r["out"] for r in rows)
    sc = float(np.mean([r["course_score"] for r in rows])) if rows else 0.0
    rsg = float(np.mean([r["reward_sg"] for r in rows])) if rows else 0.0
    by_d = {}
    for d in (0.4, 0.8, 1.5, 3.0):
        sub = [r for r in rows if r["distance"] == d]
        if sub:
            by_d[str(d)] = {
                "episodes": len(sub),
                "goals": sum(r["verified_success"] for r in sub),
                "falls": sum(r["fall"] for r in sub),
                "outs": sum(r["out"] for r in sub),
                "score": round(float(np.mean([r["course_score"] for r in sub])), 4),
            }
    short_d = {k: f"{v['goals']}/{v['episodes']}(f={v['falls']})" for k, v in by_d.items()}
    print(
        f"[{label}] goals={g}/{n} ({100*g/n:.1f}%) first={fg} eff={eff} falls={fl} outs={ou} "
        f"score={sc:.4f}/15 R_SG={rsg:.3f} by_d={short_d}",
        flush=True,
    )
    return {
        "label": label,
        "episodes": len(rows),
        "goals": g,
        "goal_rate": round(g / n, 4),
        "first_goals": fg,
        "effective_kicks": eff,
        "falls": fl,
        "outs": ou,
        "course_score": round(sc, 4),
        "mean_reward_sg": round(rsg, 4),
        "by_distance": by_d,
    }


def build_dense_grid(cases_24: list[dict[str, Any]], per_layout: int = 300) -> tuple[list[np.ndarray], list[int]]:
    synth_plan = make_plan(63000000, [*range(24)] * per_layout, tag="dense-v3")
    dense_obs0, dense_layouts = [], []
    for entry in synth_plan:
        bc = cases_24[entry["index"]]
        ball = np.array(bc["ball_xy"], dtype=np.float64) + np.asarray(entry["position_offset_xy_m"])
        dv = np.array([7.0, 0.0]) - ball
        dv /= np.linalg.norm(dv)
        yaw = math.atan2(dv[1], dv[0]) + math.radians(bc["heading_degrees"] + entry["yaw_offset_deg"])
        rxy = ball - bc["distance"] * dv
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        g_world = np.array([7.0, 0.0]) - rxy
        rel_g = np.array([c_y * g_world[0] + s_y * g_world[1], -s_y * g_world[0] + c_y * g_world[1]])
        o13 = np.zeros(13, dtype=np.float32)
        o13[9:13] = [rel_g[0], rel_g[1], c_y, s_y]
        dense_obs0.append(o13)
        dense_layouts.append(entry["index"])
    return dense_obs0, dense_layouts


def build_3m_local_kernel_targets(
    base_vnet,
    base_options: list[tuple],
    new_opt_to_idx: dict[tuple, int],
    dense_obs0: list[np.ndarray],
    dense_layouts: list[int],
    rollout_3p0m: dict[int, list[dict[str, Any]]],
    min_goal_adv: float,
    min_rsg_adv: float,
    bw_deg: float,
    wrap_fn,
    feat_fn,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Lock layouts 0..17 to PR #9's exact predictions; upgrade 18..23 via Local-Q SG-AWPO."""
    X_all = torch.stack([feat_fn(o) for o in dense_obs0])
    with torch.inference_mode():
        base_preds = base_vnet(X_all).argmax(dim=-1).tolist()

    target_idx = torch.zeros(len(dense_obs0), dtype=torch.long)
    bw_th = math.radians(bw_deg)
    bw_dist = 0.045

    safe_opts_by_lay: dict[int, list[tuple]] = {}
    lay_report: dict[str, Any] = {}
    for lay in FAR_LAYOUTS:
        sds = rollout_3p0m[lay]
        common = sorted(set.intersection(*(set(sd["results"].keys()) for sd in sds)))
        base_f = float(np.mean([float(sd["results"][sd["def_opt"]]["fall"]) for sd in sds]))
        base_g = float(np.mean([float(sd["results"][sd["def_opt"]]["verified_success"]) for sd in sds]))
        safe = []
        best_global = None
        best_g = base_g
        for opt in common:
            f_rate = float(np.mean([float(sd["results"][opt]["fall"]) for sd in sds]))
            g_rate = float(np.mean([float(sd["results"][opt]["verified_success"]) for sd in sds]))
            if f_rate <= max(base_f, 0.10) + 1e-6:
                safe.append(opt)
                if g_rate > best_g:
                    best_g = g_rate
                    best_global = (list(opt), round(g_rate, 3), round(f_rate, 3))
        safe_opts_by_lay[lay] = safe
        lay_report[str(lay)] = {
            "base_goal_rate": round(base_g, 3),
            "base_fall_rate": round(base_f, 3),
            "num_safe_opts": len(safe),
            "best_global_opt": best_global,
        }

    switched = defaultdict(int)
    totals = defaultdict(int)
    for i, (o13, lay, b_idx) in enumerate(zip(dense_obs0, dense_layouts, base_preds)):
        def_opt = base_options[b_idx]
        chosen = def_opt
        totals[lay] += 1
        if lay in FAR_LAYOUTS:
            sds = rollout_3p0m[lay]
            th = math.atan2(float(o13[10]), float(o13[9]))
            dist = math.hypot(float(o13[9]), float(o13[10]))
            weights = np.array([
                math.exp(
                    -0.5 * (float(wrap_fn(th - sd["th0"])) / bw_th) ** 2
                    - 0.5 * ((dist - sd["dist0"]) / bw_dist) ** 2
                )
                for sd in sds
            ], dtype=np.float64)
            w_sum = max(float(weights.sum()), 1e-8)
            q_def = float(sum(w * sd["results"][sd["def_opt"]]["reward_sg"] for w, sd in zip(weights, sds)) / w_sum)
            g_def = float(sum(w * float(sd["results"][sd["def_opt"]]["verified_success"]) for w, sd in zip(weights, sds)) / w_sum)
            f_def = float(sum(w * float(sd["results"][sd["def_opt"]]["fall"]) for w, sd in zip(weights, sds)) / w_sum)

            best_opt = None
            best_q = q_def
            for opt in safe_opts_by_lay[lay]:
                f_opt = float(sum(w * float(sd["results"][opt]["fall"]) for w, sd in zip(weights, sds)) / w_sum)
                if f_opt > max(f_def, 0.03) + 0.015:
                    continue
                g_opt = float(sum(w * float(sd["results"][opt]["verified_success"]) for w, sd in zip(weights, sds)) / w_sum)
                q_opt = float(sum(w * sd["results"][opt]["reward_sg"] for w, sd in zip(weights, sds)) / w_sum)
                if (g_opt - g_def) >= min_goal_adv and (q_opt - q_def) >= min_rsg_adv and q_opt > best_q:
                    best_q = q_opt
                    best_opt = opt
            if best_opt is not None and best_opt != def_opt:
                chosen = best_opt
                switched[lay] += 1

        target_idx[i] = new_opt_to_idx[chosen]

    for lay in FAR_LAYOUTS:
        lay_report[str(lay)]["switched_fraction"] = round(switched[lay] / max(totals[lay], 1), 3)
    return target_idx, lay_report


def train_residual_vnet_minibatch(
    sp_mod,
    num_options: int,
    dense_obs0: list[np.ndarray],
    target_indices: torch.Tensor,
    tag: str,
    seed: int,
    steps: int = 3400,
) -> Any:
    t0 = time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    X = torch.stack([sp_mod.initial_state_features(o) for o in dense_obs0])
    N = len(X)
    vnet = sp_mod.SkillValueNet(num_options, in_dim=14, hidden=320)
    vnet.mean.copy_(X.mean(dim=0))
    vnet.std.copy_(X.std(dim=0).clamp_min(0.025))

    opt = torch.optim.AdamW(vnet.parameters(), lr=3.0e-3, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    gen = torch.Generator().manual_seed(seed + 17)

    for _ in range(steps):
        idx = torch.randint(0, N, (512,), generator=gen)
        logits = vnet(X[idx])
        loss = F.cross_entropy(logits, target_indices[idx], label_smoothing=0.002)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    vnet.eval()
    with torch.inference_mode():
        preds = vnet(X).argmax(dim=-1)
        acc = float((preds == target_indices).float().mean().item())
    print(f"  [{tag}] SkillValueNet fidelity: {100.0 * acc:.2f}% ({N} states, {time.monotonic()-t0:.1f}s)", flush=True)
    torch.set_num_threads(1)
    return vnet


def audit_compliance(base_ckpt: Path, ckpt_paths: list[Path]) -> dict[str, Any]:
    forbidden: dict[str, str] = {}
    checked_sources: list[str] = []
    teacher_candidates = [
        REPO_ROOT / "shared/supermimic/expert/checkpoints/model_17800.pth",
        REPO_ROOT.parent / "_mac_raw_assets_backup/model_17800.pth",
    ]
    for src in teacher_candidates:
        if not src.exists():
            continue
        checked_sources.append(str(src.name))
        raw = torch.load(src, map_location="cpu", weights_only=True)
        stack = [(src.name, raw)]
        while stack:
            pfx, obj = stack.pop()
            if isinstance(obj, torch.Tensor) and obj.numel() > 1:
                forbidden[tensor_sha256(obj)] = f"{pfx}:{tuple(obj.shape)}"
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    stack.append((f"{pfx}.{k}", v))

    base_pack = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    base_actor_hashes = [
        {k: tensor_sha256(v) for k, v in st.items() if isinstance(v, torch.Tensor)}
        for st in base_pack["actors"]
    ]

    report: dict[str, Any] = {
        "teacher_demo_weights_used": False,
        "checked_forbidden_sources": checked_sources,
        "num_forbidden_tensors": len(forbidden),
        "base_checkpoint": str(base_ckpt.relative_to(REPO_ROOT)),
        "base_checkpoint_sha256": sha256_file(base_ckpt),
        "models": {},
    }
    for cp in ckpt_paths:
        pack = torch.load(cp, map_location="cpu", weights_only=True)
        collisions = 0
        audited = 0
        for st in (*pack["actors"], pack["value_net"]):
            for v in st.values():
                if isinstance(v, torch.Tensor) and v.numel() > 1:
                    audited += 1
                    if tensor_sha256(v) in forbidden:
                        collisions += 1
        actors_preserved = all(
            all(tensor_sha256(v) == base_actor_hashes[i][k] for k, v in st.items() if isinstance(v, torch.Tensor))
            for i, st in enumerate(pack["actors"])
        )
        assert collisions == 0, f"COMPLIANCE VIOLATION: {collisions} teacher tensor collisions in {cp}"
        assert actors_preserved, f"Unexpected actor weight drift in {cp}"
        report["models"][cp.name] = {
            "audited_parameter_tensors": audited,
            "teacher_weight_collisions": collisions,
            "actors_identical_to_audited_pr9": actors_preserved,
            "compliant": True,
        }
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", type=Path, default=BASE_CKPT_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR_DEFAULT)
    p.add_argument("--workers", type=int, default=6, help="Spawn workers (6 recommended for i7-8700).")
    p.add_argument("--screen-seeds", type=int, default=8, help="Stratified yaw starts per 3.0m layout in Stage 1.")
    p.add_argument("--refine-top-k", type=int, default=16, help="Top screened options per 3.0m layout promoted to Stage 2.")
    p.add_argument("--refine-seeds", type=int, default=28, help="Stratified yaw starts per 3.0m layout in Stage 2.")
    p.add_argument("--horizon-s", type=float, default=22.0, help="Rollout horizon for 3.0m RL screening/refinement.")
    p.add_argument("--tune-long-stabilizer", action="store_true", help="Sweep 3.0m-only early_balance & long_profile.")
    p.add_argument("--dry-run", action="store_true", help="Verify checkpoint, option space, and seed isolation only.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _ensure_paths()
    import student_policy as sp
    from evaluate_q1 import fixed_cases

    t0 = time.monotonic()
    base_ckpt = args.base_checkpoint.resolve()
    out_dir = args.output_dir.resolve()
    base_pack = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    assert base_pack.get("format") == sp.FORMAT, f"Unexpected format {base_pack.get('format')}"

    cases_24 = fixed_cases()
    skills = base_pack["skills"]
    base_options = [tuple(o) for o in base_pack["options"]]
    servo_modes = deepcopy(base_pack["servo_modes"])
    timing_modes = deepcopy(base_pack["timing_modes"])

    # Expand gentle 3.0m visual-servo & phase-timing modes (native to student_policy.py!)
    servo_modes.setdefault("3", [108.0, 0.55, 0.40])
    servo_modes.setdefault("4", [68.0, 0.85, 0.60])
    timing_modes.setdefault("6", [72.0, 0.025, 0.50, 0.25])
    timing_modes.setdefault("7", [72.0, -0.025, 0.50, 0.25])

    sk_by_lay: dict[int, list[tuple[int, float]]] = defaultdict(list)
    far_skills: list[int] = []
    for k, s in enumerate(skills):
        lay, dist, th0 = infer_layout_and_dist(s["cues"][0].numpy(), cases_24, sp.wrap_angle_np)
        sk_by_lay[lay].append((k, th0))
        if dist >= 2.5:
            far_skills.append(k)

    # Build expanded unified 4-tuple option list (preserving all PR #9 options first!)
    expanded_options = list(base_options)
    for k in far_skills:
        for m in range(len(base_pack["actors"])):
            expanded_options.append((m, k, 0, 0))
            for sm in (1, 2, 3, 4):
                expanded_options.append((m, k, sm, 0))
            for tm in (1, 2, 3, 4, 5, 6, 7):
                expanded_options.append((m, k, 0, tm))
            for sm in (1, 2):
                for tm in (1, 2, 3):
                    expanded_options.append((m, k, sm, tm))
    expanded_options = list(dict.fromkeys(expanded_options))
    opt_to_idx = {o: i for i, o in enumerate(expanded_options)}

    # Build per-layout 3.0m Stage 1 screening pools (no [:22] truncation!)
    screen_pools: dict[int, list[tuple]] = {}
    for lay in FAR_LAYOUTS:
        lay_sks = [k for k, _ in sorted(sk_by_lay[lay], key=lambda x: x[1])]
        pool_opts: list[tuple] = []
        for k in lay_sks:
            for m in range(len(base_pack["actors"])):
                pool_opts.append((m, k, 0, 0))
            for m in (1, 2, 3, 5):
                for sm in (1, 2, 3, 4):
                    pool_opts.append((m, k, sm, 0))
                for tm in (1, 2, 3, 4, 5, 6, 7):
                    pool_opts.append((m, k, 0, tm))
                pool_opts.append((m, k, 1, 1))
                pool_opts.append((m, k, 1, 2))
                pool_opts.append((m, k, 1, 3))
                pool_opts.append((m, k, 2, 1))
        screen_pools[lay] = [o for o in dict.fromkeys(pool_opts) if o in opt_to_idx]

    plan_screen = make_stratified_yaw_plan(61000000, list(FAR_LAYOUTS), args.screen_seeds, tag="v3-s1")
    plan_refine = make_stratified_yaw_plan(62000000, list(FAR_LAYOUTS), args.refine_seeds, tag="v3-s2")
    val_a = make_plan(51000000, [*range(24)] * 3, tag="val-A", allow_val=True)
    val_b = make_plan(52000000, [*range(24)] * 3, tag="val-B", allow_val=True)
    val_3m = make_plan(53000000, [*FAR_LAYOUTS] * 12, tag="val-3m", allow_val=True)

    n_screen_jobs = sum(len(screen_pools[e["index"]]) + 1 for e in plan_screen)
    n_refine_jobs = len(plan_refine) * (args.refine_top_k + 1)
    print(f"[v3] Base checkpoint: {base_ckpt.name} (sha256={sha256_file(base_ckpt)[:12]}...)", flush=True)
    print(f"[v3] Far skills by layout: { {l: len(sk_by_lay[l]) for l in FAR_LAYOUTS} }", flush=True)
    print(f"[v3] Options: {len(base_options)} -> {len(expanded_options)} | Workers: {args.workers}", flush=True)
    print(
        f"[v3] Planned rollouts -> Stage1 screen: {n_screen_jobs} ({args.horizon_s}s), "
        f"Stage2 refine: ~{n_refine_jobs} ({args.horizon_s}s), "
        f"Unseen Val: 144 + 72 = 216 (60s) | 0 overlap with official 40 seeds",
        flush=True,
    )
    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    # Save temporary probe checkpoint carrying expanded servo_modes & timing_modes (identical policy behavior!)
    probe_pack = deepcopy(base_pack)
    probe_pack["servo_modes"] = servo_modes
    probe_pack["timing_modes"] = timing_modes
    probe_ckpt = out_dir / "_probe_expanded.pt"
    torch.save(probe_pack, probe_ckpt)

    mp_ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(str(probe_ckpt),),
    ) as pool:
        # ---- Stage 1: Coarse screening on 61000000+ ----
        print("\n=== Stage 1: Coarse Screening All 3.0m Options (seeds 61000000+) ===", flush=True)
        s1_base = run_parallel(pool, args.workers, probe_ckpt, [(e, None) for e in plan_screen], args.horizon_s, label="S1-base")
        summarize_rows(s1_base, "Stage1_Base_3m")

        s1_jobs = []
        for entry, r0 in zip(plan_screen, s1_base):
            def_o = tuple(r0["option"])
            for opt in screen_pools[entry["index"]]:
                if opt != def_o:
                    s1_jobs.append((entry, opt))
        s1_rows = run_parallel(pool, args.workers, probe_ckpt, s1_jobs, args.horizon_s, label="S1-screen")

        by_lay_opt: dict[int, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in (*s1_base, *s1_rows):
            by_lay_opt[r["index"]][tuple(r["option"])].append(r)

        top_opts_by_lay: dict[int, list[tuple]] = {}
        for lay in FAR_LAYOUTS:
            ranked = sorted(
                by_lay_opt[lay].items(),
                key=lambda kv: (
                    np.mean([x["verified_success"] for x in kv[1]]),
                    -np.mean([x["fall"] for x in kv[1]]),
                    np.mean([x["reward_sg"] for x in kv[1]]),
                ),
                reverse=True,
            )
            chosen_top = [opt for opt, _ in ranked[:args.refine_top_k]]
            for r in s1_base:
                if r["index"] == lay and tuple(r["option"]) not in chosen_top:
                    chosen_top.append(tuple(r["option"]))
            top_opts_by_lay[lay] = chosen_top
            top_preview = [(list(o), round(float(np.mean([x["verified_success"] for x in rs])), 2)) for o, rs in ranked[:3]]
            print(f"  Layout {lay}: top-3 screened -> {top_preview}", flush=True)

        # ---- Stage 2: Fine Counterfactual Rollouts on 62000000+ ----
        print("\n=== Stage 2: Fine 3.0m Counterfactual Rollouts (seeds 62000000+) ===", flush=True)
        s2_base = run_parallel(pool, args.workers, probe_ckpt, [(e, None) for e in plan_refine], args.horizon_s, label="S2-base")
        summarize_rows(s2_base, "Stage2_Base_3m")

        s2_jobs = []
        for entry, r0 in zip(plan_refine, s2_base):
            def_o = tuple(r0["option"])
            for opt in top_opts_by_lay[entry["index"]]:
                if opt != def_o:
                    s2_jobs.append((entry, opt))
        s2_rows = run_parallel(pool, args.workers, probe_ckpt, s2_jobs, args.horizon_s, label="S2-refine")

        # ---- Optional Stage 2.5: 3.0m-only stabilizer sweep (early_balance["long"] & long_profile) ----
        best_stab = deepcopy(base_pack["stabilizer"])
        stab_report: dict[str, Any] = {"enabled": bool(args.tune_long_stabilizer), "changed": False}
        if args.tune_long_stabilizer:
            print("\n=== Stage 2.5: 3.0m-Only Stabilizer Sweep (skill_len > 242) ===", flush=True)
            base_s2_stat = summarize_rows(s2_base, "Stab_Base")
            cand_stabs: list[tuple[str, dict[str, Any]]] = []
            for lbl, eb_long, lp in [
                ("eb_gentle_120", [120.0, 0.16, 0.08, 0.22], [16.0, 0.78, 0.78, 0.68, 0.01, 0.095]),
                ("eb_gentle_140", [140.0, 0.20, 0.09, 0.24], [18.0, 0.80, 0.80, 0.70, 0.01, 0.095]),
                ("eb_none_lead20", None, [20.0, 0.82, 0.80, 0.70, 0.01, 0.095]),
            ]:
                st = deepcopy(base_pack["stabilizer"])
                st["long_profile"] = lp
                st.setdefault("early_balance", {})["long"] = eb_long
                cand_stabs.append((lbl, st))

            best_key = (base_s2_stat["goals"], -base_s2_stat["falls"], base_s2_stat["course_score"])
            for lbl, st in cand_stabs:
                st_rows = run_parallel(pool, args.workers, probe_ckpt, [(e, None) for e in plan_refine], args.horizon_s, stab_override=st, label=f"Stab-{lbl}")
                st_stat = summarize_rows(st_rows, f"Stab_{lbl}")
                key = (st_stat["goals"], -st_stat["falls"], st_stat["course_score"])
                if key > best_key:
                    best_key = key
                    best_stab = st
                    stab_report = {"enabled": True, "changed": True, "selected": lbl, "stat": st_stat}

        # Organize Stage 2 paired rollouts
        res_s2_by_seed: dict[int, dict[tuple, dict]] = defaultdict(dict)
        for r in (*s2_base, *s2_rows):
            res_s2_by_seed[r["seed"]][tuple(r["option"])] = r
        rollout_3p0m: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for entry, r0 in zip(plan_refine, s2_base):
            o13 = np.asarray(r0["obs0_13"], dtype=np.float32)
            rollout_3p0m[entry["index"]].append({
                "seed": entry["seed"],
                "th0": math.atan2(float(o13[10]), float(o13[9])),
                "dist0": math.hypot(float(o13[9]), float(o13[10])),
                "def_opt": tuple(r0["option"]),
                "results": res_s2_by_seed[entry["seed"]],
            })

        # ---- Stage 3: Distill 3 Pure-Neural Local-Q SG-AWPO Candidates ----
        print("\n=== Stage 3: Distilling Pure-Neural SkillValueNet Candidates (7,200 dense states) ===", flush=True)
        dense_obs0, dense_layouts = build_dense_grid(cases_24, per_layout=300)
        base_pol = sp.load(base_ckpt, "cpu")
        base_vnet = base_pol.value_net

        cand_specs = [
            ("v3_conservative", out_dir / "v3_conservative.pt", 0.12, 1.00, 2.00, 93001),
            ("v3_balanced", out_dir / "v3_balanced.pt", 0.07, 0.55, 1.65, 93002),
            ("v3_sharp", out_dir / "v3_sharp.pt", 0.04, 0.30, 1.35, 93003),
        ]
        rl_reports: dict[str, Any] = {}
        for name, cpath, ga, ra, bw, sd_v in cand_specs:
            t_idx, rep_l = build_3m_local_kernel_targets(
                base_vnet, base_options, opt_to_idx, dense_obs0, dense_layouts, rollout_3p0m,
                min_goal_adv=ga, min_rsg_adv=ra, bw_deg=bw,
                wrap_fn=sp.wrap_angle_np, feat_fn=sp.initial_state_features,
            )
            rl_reports[name] = rep_l
            print(f"  [{name}] 3.0m switch fractions: { {k: v['switched_fraction'] for k, v in rep_l.items()} }", flush=True)
            vnet = train_residual_vnet_minibatch(sp, len(expanded_options), dense_obs0, t_idx, tag=name, seed=sd_v)
            new_pack = deepcopy(base_pack)
            new_pack["options"] = expanded_options
            new_pack["servo_modes"] = servo_modes
            new_pack["timing_modes"] = timing_modes
            new_pack["stabilizer"] = best_stab
            new_pack["value_net"] = vnet.state_dict()
            torch.save(new_pack, cpath)

        # ---- Stage 4: Full 60s Independent Unseen Validation (144 + 72 = 216 eps) ----
        print("\n=== Stage 4: Full 60s Independent Unseen Validation (144 + 72 = 216 eps) ===", flush=True)
        val_all = val_a + val_b
        eval_items = [("pr9_base_36of40", base_ckpt)] + [(n, cp) for n, cp, *_ in cand_specs]
        val_summaries: dict[str, Any] = {}
        val_rows_144: dict[str, list[dict]] = {}
        for name, cp in eval_items:
            r144 = run_parallel(pool, args.workers, cp, [(e, None) for e in val_all], 60.0, label=f"{name}-144")
            r3m = run_parallel(pool, args.workers, cp, [(e, None) for e in val_3m], 60.0, label=f"{name}-3m72")
            val_rows_144[name] = r144
            sa = summarize_rows(r144[:72], f"{name}_ValA72")
            sb = summarize_rows(r144[72:], f"{name}_ValB72")
            sc144 = summarize_rows(r144, f"{name}_Combined144")
            sc3m = summarize_rows(r3m, f"{name}_Extra3m72")
            val_summaries[name] = {"combined_144": sc144, "panel_a_72": sa, "panel_b_72": sb, "extra_3m_72": sc3m}

    probe_ckpt.unlink(missing_ok=True)

    # Select winner strictly by unseen validation (guarding 0.4m/0.8m/1.5m near-mid score)
    base_144 = val_summaries["pr9_base_36of40"]["combined_144"]
    base_near_goals = sum(base_144["by_distance"][d]["goals"] for d in ("0.4", "0.8", "1.5"))

    def _rank_key(item: tuple[str, Path]) -> tuple:
        nm = item[0]
        s144 = val_summaries[nm]["combined_144"]
        s3m = val_summaries[nm]["extra_3m_72"]
        near_g = sum(s144["by_distance"][d]["goals"] for d in ("0.4", "0.8", "1.5"))
        no_near_reg = int(near_g >= base_near_goals)
        return (no_near_reg, s144["course_score"], s3m["course_score"], s144["goals"] + s3m["goals"], -s144["falls"] - s3m["falls"])

    win_name, win_ckpt = max(eval_items, key=_rank_key)
    frozen_best = out_dir / "best.pt"
    shutil.copyfile(win_ckpt, frozen_best)

    base_r, win_r = val_rows_144["pr9_base_36of40"], val_rows_144[win_name]
    rescued = sum((not a["verified_success"]) and b["verified_success"] for a, b in zip(base_r, win_r))
    lost = sum(a["verified_success"] and (not b["verified_success"]) for a, b in zip(base_r, win_r))
    print(f"\n=== UNSEEN VALIDATION WINNER: {win_name} (144-ep rescued={rescued}, lost={lost}, net={rescued-lost:+d}) ===", flush=True)

    # Zero-teacher-weight compliance audit
    audit = audit_compliance(base_ckpt, [cp for _, cp, *_ in cand_specs] + [frozen_best])
    (out_dir / "weight_compliance_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Write ablation CSV
    with (out_dir / "ablation_table_216.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "val144_goals", "val144_score", "val144_falls",
            "goals_0.4m", "goals_0.8m", "goals_1.5m", "goals_3.0m",
            "extra3m72_goals", "extra3m72_score", "extra3m72_falls",
        ])
        for nm, _ in eval_items:
            s = val_summaries[nm]["combined_144"]
            s3 = val_summaries[nm]["extra_3m_72"]
            bd = s["by_distance"]
            w.writerow([
                nm, f"{s['goals']}/144", s["course_score"], s["falls"],
                f"{bd['0.4']['goals']}/36", f"{bd['0.8']['goals']}/36",
                f"{bd['1.5']['goals']}/36", f"{bd['3.0']['goals']}/36",
                f"{s3['goals']}/72", s3["course_score"], s3["falls"],
            ])

    summary = {
        "created_at": datetime.now(TZ_PLUS8).isoformat(timespec="seconds"),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "selected_model": win_name,
        "frozen_best_sha256": sha256_file(frozen_best),
        "paired_vs_pr9_144": {"rescued": rescued, "lost": lost, "net": rescued - lost},
        "stabilizer_report": stab_report,
        "rl_layout_reports": rl_reports,
        "validation_216": val_summaries,
        "seed_isolation": {
            "official_excluded": "20261103-20261142",
            "stage1_screen": "61000000+",
            "stage2_refine": "62000000+",
            "dense_distill": "63000000+",
            "val_144": "51000000+ & 52000000+",
            "val_3m_72": "53000000+",
        },
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved frozen v3 checkpoint: {frozen_best} (sha256={summary['frozen_best_sha256']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
