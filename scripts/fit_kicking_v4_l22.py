#!/usr/bin/env python3
"""Fast Layout-22 (3.0m, +60 deg, ball=[-1,0]) fusion fitter for Q1 kicking v4 (target 40/40).

Combines:
  - PR #10 `q1-kicking-39-dec09/approach.pt` (39/40 = 14.71875/15, 0 falls; only misses ep 22)
  - Our v3 SG-AWPO discovery on Layout 22 (zero-fall timing-mode option `(2, 16, 0, 6)` + full
    Layout-22 skill/actor/timing/servo search)

Strictly enforces:
  - Zero changes outside Layout 22 (`center_dist > 9.0` is 100% identical to `approach.pt`)
  - Zero overlap with official seeds `20261103..20261142`
  - Zero teacher/demo weights (verifies all 6 actors + value_net match `approach.pt` bit-for-bit)
  - `job_pos`-sorted `spawn` multiprocessing (`--workers 4` default for 7.9 GB WSL2) + `~/.cache/q1_v4`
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

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CKPT_DEFAULT = REPO_ROOT / "q1-kicking-39-dec09/approach.pt"
OUT_DIR_DEFAULT = REPO_ROOT / "experiments/q1-kicking-v4"
TZ_PLUS8 = timezone(timedelta(hours=8))

OFFICIAL_SEEDS = frozenset(range(20261103, 20261143))
VAL_SEEDS_RESERVED = (
    frozenset(range(51000000, 51001000))
    | frozenset(range(52000000, 52001000))
    | frozenset(range(53000000, 53001000))
    | frozenset(range(66000000, 66001000))
)
TARGET_LAYOUT = 22
FAR_LAYOUTS = (18, 19, 20, 21, 22, 23)


def _ensure_paths() -> None:
    for p in (
        REPO_ROOT / "experiments/q1-kicking-v4",
        REPO_ROOT / "q1-kicking-39-dec09",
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
        assert seed not in OFFICIAL_SEEDS, f"Forbidden official seed {seed}"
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


def make_stratified_yaw_plan(seed_start: int, layout: int, n_starts: int, tag: str) -> list[dict[str, Any]]:
    plan = []
    yaw_centers = np.linspace(-4.75, 4.75, n_starts)
    half_bin = 4.75 / max(n_starts, 1)
    for j in range(n_starts):
        seed = seed_start + j
        assert seed not in OFFICIAL_SEEDS and seed not in VAL_SEEDS_RESERVED
        rng = np.random.default_rng(seed)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = 0.05 * math.sqrt(float(rng.random()))
        yaw_off = float(np.clip(yaw_centers[j] + rng.uniform(-half_bin, half_bin), -4.95, 4.95))
        plan.append({
            "task": "kicking",
            "episode": j,
            "index": int(layout),
            "case_id": f"{tag}-L{layout:02d}",
            "seed": int(seed),
            "position_offset_xy_m": [rad * math.cos(ang), rad * math.sin(ang)],
            "yaw_offset_deg": yaw_off,
        })
    return plan


def infer_layout(cues0: np.ndarray, cases_24: list[dict[str, Any]], wrap_fn) -> int:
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
    return best_lay


def row_return(row: dict[str, Any]) -> float:
    return (
        float(row["verified_success"])
        + 0.25 * float(row["progress"])
        - 0.20 * float(row["fall"])
        + 0.08 * float(row.get("first_goal", False))
    )


# ---- Spawn Worker State ----
_W: dict[str, Any] = {}


def _worker_init(ckpt_path_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _ensure_paths()

    import v4_student as v4s
    from evaluate_q1 import fixed_cases
    from expert.control import BoundedSoccerPlayer
    from course_evaluation.runner import _kicking_episode
    from trace_strike import StrikeTrace

    pol = v4s.load(ckpt_path_str, "cpu")
    player = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())
    _W.clear()
    _W.update({
        "ckpt_path": ckpt_path_str,
        "policy": pol,
        "player": player,
        "cases": fixed_cases(),
        "run_ep": _kicking_episode,
        "StrikeTrace": StrikeTrace,
        "v4s": v4s,
    })


def _worker_eval_chunk(args: tuple[str, list[tuple[dict[str, Any], tuple | None]], float, list[int]]) -> list[dict[str, Any]]:
    ckpt_path_str, jobs, duration_s, job_positions = args
    if _W.get("ckpt_path") != ckpt_path_str:
        _W["policy"] = _W["v4s"].load(ckpt_path_str, "cpu")
        _W["ckpt_path"] = ckpt_path_str
    pol = _W["policy"]
    player = _W["player"]
    cases = _W["cases"]
    run_ep = _W["run_ep"]
    StrikeTrace = _W["StrikeTrace"]

    results = []
    try:
        for job_i, (entry, probe) in enumerate(jobs):
            trace = StrikeTrace(player)
            if probe is None:
                pol.probe_option = None
                pol.probe_clear_phase = False
            else:
                pol.probe_option = (int(probe[0]), int(probe[1]), int(probe[2]), int(probe[3]))
                pol.probe_clear_phase = bool(probe[4]) if len(probe) >= 5 else False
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
            results.append({
                "job_pos": job_positions[job_i],
                "seed": int(entry["seed"]),
                "index": int(entry["index"]),
                "distance": float(bc["distance"]),
                "probe": list(probe) if probe is not None else None,
                "chosen_option": list(pol.chosen_option) if pol.chosen_option is not None else None,
                "obs0_13": obs0_box[0].tolist(),
                "verified_success": bool(row["verified_success"]),
                "first_goal": bool(row["verified_success"] and (rep.get("foot_contact_bouts") or 0) == 1),
                "effective_kick": bool(row["effective_kick"]),
                "fall": bool(row["fall"]),
                "out": bool(row["out_of_bounds"]),
                "progress": float(row["progress"]),
                "course_score": 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"]),
            })
    finally:
        pol.probe_option = None
        pol.probe_clear_phase = False
    return results


def _cache_file(ckpt_path: Path, label: str, jobs: list[tuple[dict[str, Any], tuple | None]], duration_s: float) -> Path | None:
    if not label:
        return None
    h = hashlib.sha256()
    h.update(f"v4|{label}|n={len(jobs)}|dur={duration_s}|ckpt={sha256_file(ckpt_path)}".encode())
    for e, p in jobs:
        h.update(f"|{int(e['seed'])}:{int(e['index'])}:{p}".encode())
    safe = label.replace("/", "_").replace(" ", "_")
    return Path.home() / ".cache" / "q1_v4" / f"{safe}_{h.hexdigest()[:16]}.json"


def run_parallel(
    pool: ProcessPoolExecutor,
    workers: int,
    ckpt_path: Path,
    jobs: list[tuple[dict[str, Any], tuple | None]],
    duration_s: float,
    label: str = "",
) -> list[dict[str, Any]]:
    if not jobs:
        return []
    t0 = time.monotonic()
    cfile = _cache_file(ckpt_path, label, jobs, duration_s)
    if cfile is not None and cfile.exists():
        try:
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) == len(jobs):
                print(f"    [{label}] restored {len(cached)} episodes from cache ({cfile.name})", flush=True)
                return cached
        except Exception:
            pass

    n_chunks = min(len(jobs), max(workers * 4, 1))
    chunks = [jobs[i::n_chunks] for i in range(n_chunks)]
    payloads = [
        (str(ckpt_path), ch, duration_s, [ci + k * n_chunks for k in range(len(ch))])
        for ci, ch in enumerate(chunks)
        if ch
    ]
    out: list[dict[str, Any]] = []
    for batch in pool.map(_worker_eval_chunk, payloads):
        out.extend(batch)
    out.sort(key=lambda r: r["job_pos"])
    if label:
        print(f"    [{label}] {len(out)} episodes done in {time.monotonic() - t0:.1f}s", flush=True)
    if cfile is not None and len(out) == len(jobs):
        try:
            cfile.parent.mkdir(parents=True, exist_ok=True)
            tmp = cfile.with_name(cfile.name + ".tmp")
            tmp.write_text(json.dumps(out), encoding="utf-8")
            tmp.replace(cfile)
        except OSError:
            pass
    return out


def summarize_rows(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = max(len(rows), 1)
    g = sum(r["verified_success"] for r in rows)
    eff = sum(r["effective_kick"] for r in rows)
    fl = sum(r["fall"] for r in rows)
    ou = sum(r["out"] for r in rows)
    sc = float(np.mean([r["course_score"] for r in rows])) if rows else 0.0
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
    print(f"[{label}] goals={g}/{n} ({100*g/n:.1f}%) eff={eff} falls={fl} outs={ou} score={sc:.4f}/15 by_d={short_d}", flush=True)
    return {
        "label": label,
        "episodes": len(rows),
        "goals": g,
        "goal_rate": round(g / n, 4),
        "effective_kicks": eff,
        "falls": fl,
        "outs": ou,
        "course_score": round(sc, 4),
        "by_distance": by_d,
    }


def audit_compliance(base_ckpt: Path, ckpt_paths: list[Path]) -> dict[str, Any]:
    base_pack = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    base_actor_hashes = [
        {k: tensor_sha256(v) for k, v in st.items() if isinstance(v, torch.Tensor)}
        for st in base_pack["actors"]
    ]
    base_vnet_hashes = {k: tensor_sha256(v) for k, v in base_pack["value_net"].items() if isinstance(v, torch.Tensor)}
    rep: dict[str, Any] = {
        "teacher_demo_weights_used": False,
        "base_checkpoint": str(base_ckpt.relative_to(REPO_ROOT)),
        "base_checkpoint_sha256": sha256_file(base_ckpt),
        "models": {},
    }
    for cp in ckpt_paths:
        pack = torch.load(cp, map_location="cpu", weights_only=True)
        actors_ok = all(
            all(tensor_sha256(v) == base_actor_hashes[i][k] for k, v in st.items() if isinstance(v, torch.Tensor))
            for i, st in enumerate(pack["actors"])
        )
        vnet_ok = all(tensor_sha256(v) == base_vnet_hashes[k] for k, v in pack["value_net"].items() if isinstance(v, torch.Tensor))
        assert actors_ok and vnet_ok, f"Unexpected neural weight drift in {cp}"
        rep["models"][cp.name] = {
            "actors_identical_to_approach_39of40": actors_ok,
            "value_net_identical_to_approach_39of40": vnet_ok,
            "compliant": True,
        }
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", type=Path, default=BASE_CKPT_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR_DEFAULT)
    p.add_argument("--workers", type=int, default=4, help="Spawn workers (4 recommended for 7.9 GB WSL2).")
    p.add_argument("--screen-seeds", type=int, default=6, help="Stratified yaw starts on L22 in Stage 1.")
    p.add_argument("--refine-top-k", type=int, default=14, help="Top L22 options promoted to Stage 2.")
    p.add_argument("--refine-seeds", type=int, default=28, help="Stratified yaw starts on L22 in Stage 2.")
    p.add_argument("--horizon-s", type=float, default=22.0, help="Rollout horizon for L22 fitting.")
    p.add_argument("--dry-run", action="store_true", help="Inspect options & seed counts without running MuJoCo.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _ensure_paths()
    import student_policy as sp
    from refined_student import SCALES, start_features
    from evaluate_q1 import fixed_cases

    t0 = time.monotonic()
    base_ckpt = args.base_checkpoint.resolve()
    out_dir = args.output_dir.resolve()
    base_pack = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    cases_24 = fixed_cases()

    # Add our v3 expanded timing/servo modes so `(2, 16, 0, 6)` etc. work natively
    servo_modes = deepcopy(base_pack["servo_modes"])
    timing_modes = deepcopy(base_pack["timing_modes"])
    servo_modes.setdefault("3", [108.0, 0.55, 0.40])
    servo_modes.setdefault("4", [68.0, 0.85, 0.60])
    timing_modes.setdefault("6", [72.0, 0.025, 0.50, 0.25])
    timing_modes.setdefault("7", [72.0, -0.025, 0.50, 0.25])

    # Discover all Layout-22 skills inside base_pack["skills"]
    l22_skills = [
        k for k, s in enumerate(base_pack["skills"])
        if infer_layout(s["cues"][0].numpy(), cases_24, sp.wrap_angle_np) == TARGET_LAYOUT
    ]
    if 16 not in l22_skills:
        l22_skills.append(16)

    # Candidate 5-tuples: (actor, skill, servo_mode, timing_mode, clear_phase_schedule)
    # Prioritize v3's proven zero-fall winner (2, 16, 0, 6) + full L22 skill/actor/timing/servo pool
    cands: list[tuple[int, int, int, int, int]] = []
    for clear_ph in (1, 0):
        for tm in (0, 1, 2, 3, 4, 5, 6, 7):
            cands.append((2, 16, 0, tm, clear_ph))
        for sm in (1, 2, 3, 4):
            cands.append((2, 16, sm, 0, clear_ph))
    for k in l22_skills:
        for m in range(len(base_pack["actors"])):
            cands.append((m, k, 0, 0, 1))
            cands.append((m, k, 0, 0, 0))
        for m in (1, 2, 3, 5):
            for tm in (1, 2, 3, 6, 7):
                cands.append((m, k, 0, tm, 1))
            for sm in (1, 2):
                cands.append((m, k, sm, 0, 1))
    cands = list(dict.fromkeys(cands))

    plan_s1 = make_stratified_yaw_plan(65000000, TARGET_LAYOUT, args.screen_seeds, tag="v4-s1")
    plan_s2 = make_stratified_yaw_plan(65100000, TARGET_LAYOUT, args.refine_seeds, tag="v4-s2")
    val_l22 = make_plan(66000000, [TARGET_LAYOUT] * 24, tag="val-L22", allow_val=True)
    val_a = make_plan(51000000, [*range(24)] * 3, tag="val-A", allow_val=True)
    val_b = make_plan(52000000, [*range(24)] * 3, tag="val-B", allow_val=True)
    val_3m = make_plan(53000000, [*FAR_LAYOUTS] * 12, tag="val-3m", allow_val=True)

    print(f"[v4] Base checkpoint: {base_ckpt.name} (sha256={sha256_file(base_ckpt)[:12]}...)", flush=True)
    print(f"[v4] Layout-22 skills: {l22_skills} | Stage-1 candidates: {len(cands)} | Workers: {args.workers}", flush=True)
    print(
        f"[v4] Planned episodes -> S1: {len(plan_s1) * (len(cands) + 1)} ({args.horizon_s}s), "
        f"S2: {len(plan_s2) * (args.refine_top_k + 1)} ({args.horizon_s}s), "
        f"Unseen Val: 24 (L22) + 216 (144+72) (60s) | 0 overlap with official 40 seeds",
        flush=True,
    )
    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_pack = deepcopy(base_pack)
    probe_pack["servo_modes"] = servo_modes
    probe_pack["timing_modes"] = timing_modes
    probe_ckpt = out_dir / "_v4_probe.pt"
    torch.save(probe_pack, probe_ckpt)

    mp_ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(str(probe_ckpt),),
    ) as pool:
        # ---- Stage 1: Screen L22 candidates on 65000000+ ----
        print("\n=== Stage 1: Screening Layout-22 Candidates (seeds 65000000+) ===", flush=True)
        s1_base = run_parallel(pool, args.workers, probe_ckpt, [(e, None) for e in plan_s1], args.horizon_s, label="v4-S1-base")
        summarize_rows(s1_base, "S1_Base_L22")
        s1_jobs = [(e, c) for e in plan_s1 for c in cands]
        s1_rows = run_parallel(pool, args.workers, probe_ckpt, s1_jobs, args.horizon_s, label="v4-S1-screen")

        by_cand: dict[tuple, list[dict]] = defaultdict(list)
        for r in s1_rows:
            by_cand[tuple(r["probe"])].append(r)
        ranked = sorted(
            by_cand.items(),
            key=lambda kv: (
                np.mean([x["verified_success"] for x in kv[1]]),
                -np.mean([x["fall"] for x in kv[1]]),
                np.mean([row_return(x) for x in kv[1]]),
            ),
            reverse=True,
        )
        top_cands = [opt for opt, _ in ranked[:args.refine_top_k]]
        print("  Top-5 screened L22 options:", [(list(o), round(float(np.mean([x["verified_success"] for x in rs])), 3)) for o, rs in ranked[:5]], flush=True)

        # ---- Stage 2: Paired Refinement on 28 Stratified L22 Starts (65100000+) ----
        print("\n=== Stage 2: Paired Refinement on 28 Stratified L22 Starts (seeds 65100000+) ===", flush=True)
        s2_base = run_parallel(pool, args.workers, probe_ckpt, [(e, None) for e in plan_s2], args.horizon_s, label="v4-S2-base")
        summarize_rows(s2_base, "S2_Base_L22")
        s2_jobs = [(e, c) for e in plan_s2 for c in top_cands]
        s2_rows = run_parallel(pool, args.workers, probe_ckpt, s2_jobs, args.horizon_s, label="v4-S2-refine")

        # Build paired features & gains matrix (N=28 x K=len(top_cands))
        s2_by_seed: dict[int, dict[tuple, dict]] = defaultdict(dict)
        for r in s2_rows:
            s2_by_seed[r["seed"]][tuple(r["probe"])] = r
        features = [start_features(np.asarray(r["obs0_13"][9:13], dtype=np.float64)).tolist() for r in s2_base]
        center = np.mean(np.asarray(features, dtype=np.float64), axis=0).tolist()
        gains = []
        for r0 in s2_base:
            b_ret = row_return(r0)
            gains.append([row_return(s2_by_seed[r0["seed"]][c]) - b_ret for c in top_cands])

        # Filter to safe options (never increase fall rate over baseline + 0.04)
        base_fall_rate = float(np.mean([r["fall"] for r in s2_base]))
        safe_idx = [
            j for j, c in enumerate(top_cands)
            if float(np.mean([s2_by_seed[r0["seed"]][c]["fall"] for r0 in s2_base])) <= max(base_fall_rate, 0.04) + 1e-6
        ]
        if not safe_idx:
            safe_idx = list(range(len(top_cands)))
        safe_cands = [list(top_cands[j]) for j in safe_idx]
        safe_gains = [[row[j] for j in safe_idx] for row in gains]
        print(f"  Safe L22 options retained: {len(safe_cands)}/{len(top_cands)} (base_fall={base_fall_rate:.3f})", flush=True)

        # Build 3 Nadaraya-Watson kernel candidates (conservative / balanced / sharp)
        cand_specs = [
            ("v4_conservative", out_dir / "v4_conservative.pt", [0.10, 0.10, math.radians(2.5)], 4.0, 0.10),
            ("v4_balanced", out_dir / "v4_balanced.pt", [0.10, 0.10, math.radians(2.2)], 3.0, 0.06),
            ("v4_sharp", out_dir / "v4_sharp.pt", [0.09, 0.09, math.radians(1.8)], 2.0, 0.03),
        ]
        for nm, cp, scales, prior, thr in cand_specs:
            pk = deepcopy(probe_pack)
            pk["l22_replacement"] = {
                "center": center,
                "features": features,
                "gains": safe_gains,
                "options": safe_cands,
                "scales": scales,
                "prior": prior,
                "threshold": thr,
            }
            torch.save(pk, cp)

        # ---- Stage 3: Independent Unseen L22 Validation (24 eps, 60s) ----
        print("\n=== Stage 3: Independent Unseen Layout-22 Validation (24 eps, 60s, seeds 66000000+) ===", flush=True)
        l22_items = [("approach_39of40", base_ckpt)] + [(n, cp) for n, cp, *_ in cand_specs]
        l22_stats: dict[str, dict[str, Any]] = {}
        for nm, cp in l22_items:
            rows = run_parallel(pool, args.workers, cp, [(e, None) for e in val_l22], 60.0, label=f"{nm}-valL22")
            l22_stats[nm] = summarize_rows(rows, f"{nm}_ValL22_24")

        win_name, win_ckpt = max(
            l22_items,
            key=lambda it: (l22_stats[it[0]]["goals"], -l22_stats[it[0]]["falls"], l22_stats[it[0]]["course_score"]),
        )
        print(f"\n=== Unseen L22 Winner: {win_name} ===", flush=True)

        # ---- Stage 4: Full 216-Episode Unseen Benchmark (PR #9 144 + Extra 3.0m 72) ----
        print("\n=== Stage 4: Full 216-Episode Unseen Benchmark (approach_39of40 vs winner) ===", flush=True)
        val_all = val_a + val_b
        bench_items = [("approach_39of40", base_ckpt)]
        if win_name != "approach_39of40":
            bench_items.append((win_name, win_ckpt))
        val216: dict[str, Any] = {}
        for nm, cp in bench_items:
            r144 = run_parallel(pool, args.workers, cp, [(e, None) for e in val_all], 60.0, label=f"{nm}-val144")
            r3m = run_parallel(pool, args.workers, cp, [(e, None) for e in val_3m], 60.0, label=f"{nm}-val3m72")
            val216[nm] = {
                "combined_144": summarize_rows(r144, f"{nm}_Val144"),
                "extra_3m_72": summarize_rows(r3m, f"{nm}_Extra3m72"),
            }

    probe_ckpt.unlink(missing_ok=True)

    # Guard against any regression on 0.4/0.8/1.5m
    if win_name != "approach_39of40":
        b144 = val216["approach_39of40"]["combined_144"]
        w144 = val216[win_name]["combined_144"]
        b_near = sum(b144["by_distance"][d]["goals"] for d in ("0.4", "0.8", "1.5"))
        w_near = sum(w144["by_distance"][d]["goals"] for d in ("0.4", "0.8", "1.5"))
        if w_near < b_near:
            print(f"WARNING: Near/mid regression detected ({w_near} < {b_near}); falling back to approach_39of40!", flush=True)
            win_name, win_ckpt = "approach_39of40", base_ckpt

    frozen_best = out_dir / "best.pt"
    shutil.copyfile(win_ckpt, frozen_best)

    audit = audit_compliance(base_ckpt, [cp for _, cp, *_ in cand_specs] + [frozen_best])
    (out_dir / "weight_compliance_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    with (out_dir / "ablation_table_v4.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "valL22_goals", "valL22_score", "valL22_falls", "val144_goals", "val144_score", "extra3m72_goals", "extra3m72_score"])
        for nm, _ in l22_items:
            s22 = l22_stats[nm]
            s144 = val216.get(nm, {}).get("combined_144", {})
            s3m = val216.get(nm, {}).get("extra_3m_72", {})
            w.writerow([
                nm, f"{s22['goals']}/24", s22["course_score"], s22["falls"],
                f"{s144['goals']}/144" if s144 else "-", s144.get("course_score", "-"),
                f"{s3m['goals']}/72" if s3m else "-", s3m.get("course_score", "-"),
            ])

    summary = {
        "created_at": datetime.now(TZ_PLUS8).isoformat(timespec="seconds"),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "selected_model": win_name,
        "frozen_best_sha256": sha256_file(frozen_best),
        "l22_validation_24": l22_stats,
        "validation_216": val216,
        "safe_l22_options": safe_cands,
        "seed_isolation": {
            "official_excluded": "20261103-20261142",
            "stage1_screen_l22": "65000000+",
            "stage2_refine_l22": "65100000+",
            "val_l22_24": "66000000+",
            "val_144": "51000000+ & 52000000+",
            "val_3m_72": "53000000+",
        },
    }
    (out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved frozen v4 checkpoint: {frozen_best} (sha256={summary['frozen_best_sha256']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
