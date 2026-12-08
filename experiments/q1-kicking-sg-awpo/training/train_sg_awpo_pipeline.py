"""Full training pipeline for NeuralKickingPolicy (q1_neural_kicking_v1):
Phase 4A: Validated FlightPolicy skill bank expansion + Randomly-Initialized Closed-Loop
          Residual Actor trained with Offline Residual BC + Active MuJoCo DAgger.
Phase 4B: Strike-Geometry Critic & Advantage-Weighted Policy Optimization (SG-AWPO)
          across 5 pure random-init student actors and continuous landing stabilizer.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import hashlib
import importlib.util
import json
import math
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

UPGRADE_DIR = Path("/mnt/f/homework/fridays/project/master_project_q1_robot_soccer/logs/student-kicking/20261208-upgrade")
PREV_DIR = Path("/mnt/f/homework/fridays/project/master_project_q1_robot_soccer/logs/student-kicking/20261207-025624")
COURSE_DIR = Path("/opt/q1-workspace/master_project_q1_robot_soccer_mohismlab")
CACHE_DIR = Path.home() / ".cache/q1_kicking_cache"

os.chdir(COURSE_DIR)
sys.path[:0] = [
    str(UPGRADE_DIR),
    str(PREV_DIR / "landing-transfer/policy"),
    str(PREV_DIR / "first-strike-selection"),
    str(COURSE_DIR / "shared/supermimic"),
    str(COURSE_DIR / "shared/q1-mujoco"),
    str(COURSE_DIR / "courses/pole-weaving"),
]

import neural_kicking_policy as nkp
from kicking_ensemble_student import load as load_ens, context as legacy_context
from trace_strike import StrikeTrace
from expert.control import BoundedSoccerPlayer
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases, place_case

OFFICIAL_SEEDS = set(range(20261103, 20261143))
VAL_SEEDS_RESERVED = set(range(51000000, 51001000)) | set(range(52000000, 52001000))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_seed_plan(seed_start: int, layout_indices: list[int], tag: str) -> list[dict]:
    plan = []
    for k, idx in enumerate(layout_indices):
        seed = seed_start + k
        assert seed not in OFFICIAL_SEEDS and seed not in VAL_SEEDS_RESERVED
        rng = np.random.default_rng(seed)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = 0.05 * math.sqrt(float(rng.random()))
        offset_xy = [radius * math.cos(angle), radius * math.sin(angle)]
        yaw = float(rng.uniform(-5.0, 5.0))
        plan.append({
            "task": "kicking",
            "episode": k,
            "index": int(idx),
            "case_id": tag,
            "seed": int(seed),
            "position_offset_xy_m": offset_xy,
            "yaw_offset_deg": yaw,
        })
    return plan


def infer_layout_and_dist(cues0: np.ndarray) -> tuple[int, float, float]:
    cases = fixed_cases()
    gx, gy, c, s = float(cues0[3]), float(cues0[4]), float(cues0[5]), float(cues0[6])
    wgx = c * gx - s * gy
    wgy = s * gx + c * gy
    rx, ry = 7.0 - wgx, -wgy
    theta0 = math.atan2(gy, gx)
    best_lay = 0
    best_err = 1e9
    for idx, case in enumerate(cases):
        bx, by = case["ball_xy"]
        dv = np.array([7.0 - bx, -by], dtype=np.float64)
        dv /= np.linalg.norm(dv)
        nom_r = np.array([bx, by]) - case["distance"] * dv
        pos_err = math.hypot(rx - nom_r[0], ry - nom_r[1])
        th_nom = -math.radians(case["heading_degrees"])
        ang_err = abs(float(nkp.wrap_angle_np(theta0 - th_nom)))
        err = pos_err / 0.15 + ang_err / 0.20
        if err < best_err:
            best_err = err
            best_lay = idx
    return best_lay, float(cases[best_lay]["distance"]), theta0


def compute_ref_ball_curve(cues: torch.Tensor, distance_m: float) -> torch.Tensor:
    cues_np = cues.numpy()
    T = len(cues_np)
    g0 = cues_np[0, 3:5]
    c0, s0 = float(cues_np[0, 5]), float(cues_np[0, 6])
    g0_norm = max(float(np.linalg.norm(g0)), 1e-6)
    wg0 = np.array([c0 * g0[0] - s0 * g0[1], s0 * g0[0] + c0 * g0[1]], dtype=np.float64)
    goal_to_ball_world = -(g0_norm - distance_m) * (wg0 / g0_norm)

    ref_ball = np.full((T, 2), 99.0, dtype=np.float32)
    min_dist_seen = 1e9
    passed_contact = False
    for t in range(T):
        gt = cues_np[t, 3:5]
        ct, st = float(cues_np[t, 5]), float(cues_np[t, 6])
        rel_gb = np.array([
            ct * goal_to_ball_world[0] + st * goal_to_ball_world[1],
            -st * goal_to_ball_world[0] + ct * goal_to_ball_world[1],
        ], dtype=np.float64)
        bt = gt + rel_gb
        d_now = float(np.linalg.norm(bt))
        if d_now < min_dist_seen:
            min_dist_seen = d_now
        if d_now < 0.42 or (min_dist_seen < 0.65 and d_now > min_dist_seen + 0.05):
            passed_contact = True
        if not passed_contact:
            ref_ball[t] = bt.astype(np.float32)
    return torch.from_numpy(ref_ball)


def build_validated_skill_bank() -> tuple[list[dict], list[dict], list[int]]:
    """Build clean open-loop reference bank:
    0..80: exact 81 base skills (preserving Actors 0..3 behavior)
    81..K-1: additional FlightPolicy-validated (0..234, validity>=0.70) 0.8m/1.5m/3.0m skills.
    Returns (skills_for_student, skill_meta, source_indices_in_608).
    Note: ONLY {u, cues, ref_ball, fade, gain} are kept in skills_for_student (zero teacher weights!).
    """
    ref_ckpt = torch.load(PREV_DIR / "reference-student/best.pt", map_location="cpu", weights_only=True)
    base_81 = ref_ckpt["motions"]

    raw_demo = torch.load(PREV_DIR / "motion-learning/historical-motion-source.pt", map_location="cpu", weights_only=True)
    all_demos = raw_demo["motions"]
    flight = raw_demo["flight"]

    skills = []
    meta = []
    src_ids = []
    used_src_ids = set()
    by_lay_thetas = defaultdict(list)

    for m in base_81:
        u = m["u"].float().clone()
        cues = m["cues"].float().clone()
        src_idx = next(
            i for i, item in enumerate(all_demos)
            if len(item["u"]) == len(u) and torch.allclose(item["u"].float(), u, atol=1e-6)
        )
        used_src_ids.add(src_idx)
        lay, dist_m, th0 = infer_layout_and_dist(cues[0].numpy())
        skills.append({
            "u": u,
            "cues": cues,
            "ref_ball": compute_ref_ball_curve(cues, dist_m),
            "fade": float(m.get("fade", 20.0)),
            "gain": float(m.get("gain", 0.85)),
        })
        meta.append({"skill_id": len(skills) - 1, "layout": lay, "distance": dist_m, "theta0": th0, "is_base81": True})
        src_ids.append(src_idx)
        by_lay_thetas[lay].append(th0)

    # Add remaining FlightPolicy-validated primitives in 0..234 for 0.8m, 1.5m, 3.0m
    candidates = []
    for k_str, rows in flight.items():
        src_idx = int(k_str)
        if src_idx in used_src_ids or src_idx >= len(all_demos):
            continue
        arr = np.asarray(rows)
        val_rate = float(np.mean(arr[:, 5]))
        second_bout_rate = float(np.mean(arr[:, 6]))
        if val_rate < 0.72:
            continue
        item = all_demos[src_idx]
        cues = item["cues"].float().clone()
        lay, dist_m, th0 = infer_layout_and_dist(cues[0].numpy())
        if dist_m < 0.7:
            continue
        candidates.append((val_rate - 0.2 * second_bout_rate, src_idx, lay, dist_m, th0))

    # Sort best validity first and add if angularly distinct (>= 0.45 deg from existing in same layout)
    for score, src_idx, lay, dist_m, th0 in sorted(candidates, reverse=True):
        min_gap = 0.85 if dist_m == 0.8 else 0.42
        if any(abs(float(nkp.wrap_angle_np(th0 - ex))) < math.radians(min_gap) for ex in by_lay_thetas[lay]):
            continue
        item = all_demos[src_idx]
        u = item["u"].float().clone()
        cues = item["cues"].float().clone()
        skills.append({
            "u": u,
            "cues": cues,
            "ref_ball": compute_ref_ball_curve(cues, dist_m),
            "fade": 20.0,
            "gain": 0.85,
        })
        meta.append({"skill_id": len(skills) - 1, "layout": lay, "distance": dist_m, "theta0": th0, "is_base81": False})
        src_ids.append(src_idx)
        used_src_ids.add(src_idx)
        by_lay_thetas[lay].append(th0)

    del raw_demo
    print(f"Validated skill bank built: {len(skills)} total (81 base + {len(skills) - 81} new FlightPolicy-validated).", flush=True)
    for d in (0.4, 0.8, 1.5, 3.0):
        print(f"  d={d}m: {sum(1 for m in meta if m['distance'] == d)} validated skills", flush=True)
    return skills, meta, src_ids


def precompute_episode_ball_est(obs_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = len(obs_seq)
    est = np.zeros((T, 2), dtype=np.float32)
    valid = np.zeros(T, dtype=np.float32)
    hist = np.tile(obs_seq[0], (50, 1))
    for t in range(T):
        if t == 0:
            hist[:] = obs_seq[0]
        else:
            hist[1:] = hist[:-1]
            hist[0] = obs_seq[t]
        b = nkp.estimate_ball_body(hist)
        if b is not None and float(np.linalg.norm(b)) < 3.6:
            est[t] = b
            valid[t] = 1.0
    return est, valid


def compute_live_residual_gpu(
    obs_t: torch.Tensor,
    obs_0: torch.Tensor,
    planned_cue: torch.Tensor,
    ref_cue0: torch.Tensor,
    ball_est: torch.Tensor,
    ball_val: torch.Tensor,
    ref_ball: torch.Tensor,
    remaining: torch.Tensor,
) -> torch.Tensor:
    theta_live = torch.atan2(obs_t[:, 10], obs_t[:, 9])
    theta_plan = torch.atan2(planned_cue[:, 4], planned_cue[:, 3])
    theta_0 = torch.atan2(obs_0[:, 10], obs_0[:, 9])
    theta_ref0 = torch.atan2(ref_cue0[:, 4], ref_cue0[:, 3])

    yaw_live = torch.atan2(obs_t[:, 12], obs_t[:, 11])
    yaw_0 = torch.atan2(obs_0[:, 12], obs_0[:, 11])
    yaw_plan = torch.atan2(planned_cue[:, 6], planned_cue[:, 5])
    yaw_ref0 = torch.atan2(ref_cue0[:, 6], ref_cue0[:, 5])

    d_theta_t = nkp.wrap_angle_torch(theta_live - theta_plan).clamp(-0.25, 0.25) / 0.10
    d_theta_0 = nkp.wrap_angle_torch(theta_0 - theta_ref0).clamp(-0.20, 0.20) / 0.10
    d_yaw_drift = nkp.wrap_angle_torch((yaw_live - yaw_0) - (yaw_plan - yaw_ref0)).clamp(-0.25, 0.25) / 0.10

    dist_live = torch.hypot(obs_t[:, 9], obs_t[:, 10])
    dist_plan = torch.hypot(planned_cue[:, 3], planned_cue[:, 4])
    d_dist = (dist_live - dist_plan).clamp(-0.60, 0.60) / 0.25

    use_ball = (ball_val > 0.5) & (ref_ball[:, 0].abs() < 10.0) & (torch.linalg.norm(ball_est, dim=-1) < 3.6)
    vis = use_ball.float()
    dbx = torch.where(use_ball, (ball_est[:, 0] - ref_ball[:, 0]).clamp(-0.45, 0.45) / 0.20, torch.zeros_like(vis))
    dby = torch.where(use_ball, (ball_est[:, 1] - ref_ball[:, 1]).clamp(-0.45, 0.45) / 0.20, torch.zeros_like(vis))

    rem_f = remaining.float()
    rem_gate = (rem_f / 50.0).clamp(0.0, 1.0)
    mid_gate = (rem_f / 25.0).clamp(0.0, 1.0)
    range_norm = ((dist_live - 6.0) / 5.0).clamp(0.0, 1.2)
    return torch.stack([d_theta_t, d_theta_0, d_yaw_drift, d_dist, dbx, dby, vis, rem_gate, mid_gate, range_norm], dim=-1)


def pack_episodes_to_gpu(
    records: list[dict],
    skills: list[dict],
    device: torch.device,
) -> dict:
    """Pack list of {'observations': Tensor[T,79], 'u': Tensor[T,22], 'skill_id': int, 'distance': float} to GPU."""
    K = len(skills)
    max_T = max(len(s["u"]) for s in skills)
    skill_len_t = torch.tensor([len(s["u"]) for s in skills], dtype=torch.long, device=device)
    skill_fade_t = torch.tensor([float(s["fade"]) for s in skills], dtype=torch.float32, device=device)
    skill_gain_t = torch.tensor([float(s["gain"]) for s in skills], dtype=torch.float32, device=device)
    skill_u_t = torch.zeros((K, max_T, 22), dtype=torch.float32, device=device)
    skill_cues_t = torch.zeros((K, max_T, 7), dtype=torch.float32, device=device)
    skill_rball_t = torch.full((K, max_T, 2), 99.0, dtype=torch.float32, device=device)

    for k, s in enumerate(skills):
        L = len(s["u"])
        skill_u_t[k, :L] = s["u"].to(device)
        skill_u_t[k, L:] = s["u"][-1:].to(device)
        skill_cues_t[k, :L] = s["cues"].to(device)
        skill_cues_t[k, L:] = s["cues"][-1:].to(device)
        skill_rball_t[k, :L] = s["ref_ball"].to(device)

    obs_c, act_c, best_c, bval_c, pos_c, frm_c, sk_c, dist_c = [], [], [], [], [], [], [], []
    cursor = 0
    for rec in records:
        sk_id = int(rec["skill_id"])
        L_sk = len(skills[sk_id]["u"])
        obs_np = rec["observations"].numpy()
        act_np = rec["u"].numpy()
        T_use = min(len(act_np), L_sk)
        if T_use < 25:
            continue
        obs_trim = obs_np[:T_use]
        act_trim = act_np[:T_use]
        b_est, b_val = precompute_episode_ball_est(obs_trim)

        obs_c.append(np.vstack([np.tile(obs_trim[0], (50, 1)), obs_trim]))
        act_c.append(np.vstack([np.tile(act_trim[0], (50, 1)), act_trim]))
        best_c.append(np.vstack([np.zeros((50, 2), dtype=np.float32), b_est]))
        bval_c.append(np.concatenate([np.zeros(50, dtype=np.float32), b_val]))
        pos_c.append(np.arange(cursor + 50, cursor + 50 + T_use, dtype=np.int64))
        frm_c.append(np.arange(T_use, dtype=np.int64))
        sk_c.append(np.full(T_use, sk_id, dtype=np.int64))
        dist_c.append(np.full(T_use, float(rec["distance"]), dtype=np.float32))
        cursor += 50 + T_use

    return {
        "obs": torch.from_numpy(np.vstack(obs_c)).to(device),
        "act": torch.from_numpy(np.vstack(act_c)).to(device),
        "ball_est": torch.from_numpy(np.vstack(best_c)).to(device),
        "ball_val": torch.from_numpy(np.concatenate(bval_c)).to(device),
        "pos": torch.from_numpy(np.concatenate(pos_c)).to(device),
        "frame": torch.from_numpy(np.concatenate(frm_c)).to(device),
        "sk": torch.from_numpy(np.concatenate(sk_c)).to(device),
        "dist": torch.from_numpy(np.concatenate(dist_c)).to(device),
        "skill_len": skill_len_t,
        "skill_fade": skill_fade_t,
        "skill_gain": skill_gain_t,
        "skill_u": skill_u_t,
        "skill_cues": skill_cues_t,
        "skill_rball": skill_rball_t,
    }


def batch_loss(actor: nkp.ClosedLoopFeedbackActor, ds: dict, idx: torch.Tensor, use_live_residual: bool) -> torch.Tensor:
    pos = ds["pos"][idx]
    frm = ds["frame"][idx]
    sk = ds["sk"][idx]
    sk_len = ds["skill_len"][sk]
    c_idx = torch.minimum(frm, sk_len - 1)
    rem = sk_len - frm
    offsets = actor.offsets

    hist = ds["obs"][pos[:, None] - offsets[None, :]].clone()
    hist[:, :, 6:13] = ds["skill_cues"][sk[:, None], (c_idx[:, None] - offsets[None, :]).clamp_min(0)]
    rscale = (rem.float() / ds["skill_fade"][sk].clamp_min(1.0)).clamp(0.0, 1.0)
    ref_act = ds["skill_u"][sk, c_idx] * rscale[:, None]
    pcue = ds["skill_cues"][sk, c_idx]

    if use_live_residual:
        lres = compute_live_residual_gpu(
            ds["obs"][pos], ds["obs"][pos - frm], pcue, ds["skill_cues"][sk, 0],
            ds["ball_est"][pos], ds["ball_val"][pos], ds["skill_rball"][sk, c_idx], rem
        )
    else:
        lres = torch.zeros((len(idx), 10), dtype=torch.float32, device=pos.device)

    pred = actor(hist, ref_act, pcue, rem.float(), frm.float(), ds["skill_gain"][sk], lres)
    return (pred - ds["act"][pos]).square().mean()


# Globals for parallel DAgger collection
_DAG_ACTOR_SD = None
_DAG_SKILLS = None
_DAG_SRC_IDS = None
_DAG_USE_RES = True
_DAG_TEACHER = None
_DAG_PLAYER = None


def _dagger_worker_init(actor_sd, skills, src_ids, use_res):
    global _DAG_ACTOR_SD, _DAG_SKILLS, _DAG_SRC_IDS, _DAG_USE_RES, _DAG_TEACHER, _DAG_PLAYER
    torch.set_num_threads(1)
    _DAG_ACTOR_SD = actor_sd
    _DAG_SKILLS = skills
    _DAG_SRC_IDS = src_ids
    _DAG_USE_RES = use_res
    spec = importlib.util.spec_from_file_location(
        "demonstration_source", PREV_DIR / "tracking-collection/demonstration_source.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _DAG_TEACHER = mod.load(checkpoint=PREV_DIR / "motion-learning/historical-motion-source.pt", device="cpu")
    _DAG_PLAYER = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())


def _dagger_collect_one(job: tuple[dict, int, float]) -> dict | None:
    entry, sk_id, roll_in = job
    actor = nkp.ClosedLoopFeedbackActor()
    actor.load_state_dict(_DAG_ACTOR_SD, strict=True)
    actor.eval().requires_grad_(False)

    skill = _DAG_SKILLS[sk_id]
    source = _DAG_TEACHER.data[_DAG_SRC_IDS[sk_id]]
    sk_len = len(skill["u"])
    base_case = fixed_cases()[entry["index"]]
    rng = np.random.default_rng(entry["seed"])
    offsets_50 = torch.arange(50)

    obs_list, act_list = [], []
    obs0_holder = []
    frame_holder = [0]

    def policy_fn(observation, history):
        f = frame_holder[0]
        frame_holder[0] += 1
        obs_np = observation[0].numpy()
        hist_np = history[0].numpy()
        if not obs0_holder:
            obs0_holder.append(obs_np.copy())

        if f >= sk_len:
            return torch.zeros((1, 22), dtype=torch.float32)

        # Student action
        hist_t = torch.from_numpy(hist_np)
        sel = hist_t[actor.offsets].clone()
        sel[:, 6:13] = skill["cues"][(torch.tensor(f) - actor.offsets).clamp_min(0)]
        rem = sk_len - f
        rscale = min(1.0, max(0.0, rem / skill["fade"]))
        ract = skill["u"][f] * rscale
        if _DAG_USE_RES:
            rnp = nkp.compute_live_residual_np(
                obs_np, hist_np, skill["cues"][f].numpy(), skill["cues"][0].numpy(),
                obs0_holder[0], skill["ref_ball"][f].numpy(), float(rem)
            )
            lres = torch.from_numpy(rnp).unsqueeze(0)
        else:
            lres = torch.zeros((1, 10), dtype=torch.float32)
        with torch.inference_mode():
            stu_a = actor(
                sel.unsqueeze(0), ract.unsqueeze(0), skill["cues"][f].unsqueeze(0),
                torch.tensor([rem], dtype=torch.float32), torch.tensor([f], dtype=torch.float32),
                torch.tensor([skill["gain"]], dtype=torch.float32), lres
            )[0].clamp(-1.0, 1.0)

        # Corrective reference-tracking label (training-only signal per Issue #3 Q1/Q3(e)(f))
        planned_h = history.clone()
        planned_h[0, :, 6:13] = source["cues"][(f - offsets_50).clamp_min(0)]
        with torch.inference_mode():
            live = _DAG_TEACHER.net(planned_h)[0].clamp(-1.0, 1.0)
            target_a = source["u"][f] + skill["gain"] * (live - source["nominal"][f])
            w = min(1.0, (sk_len - f) / skill["fade"])
            if w < 1.0:
                target_a = w * target_a + (1.0 - w) * _DAG_TEACHER.net(history)[0]
            target_a = target_a.clamp(-1.0, 1.0)

        obs_list.append(observation[0].clone())
        act_list.append(target_a.clone())
        exec_a = stu_a if rng.random() < roll_in else target_a
        return exec_a.unsqueeze(0)

    _DAG_PLAYER.policy = policy_fn
    case = dict(
        base_case,
        seed=entry["seed"],
        position_offset_xy_m=entry["position_offset_xy_m"],
        yaw_offset_deg=entry["yaw_offset_deg"],
    )
    place_case(_DAG_PLAYER, case)
    for _ in range(6500):
        if _DAG_PLAYER.step(auto_reset=False) or len(act_list) >= sk_len:
            break
    if len(act_list) < 30:
        return None
    return {
        "observations": torch.stack(obs_list),
        "u": torch.stack(act_list),
        "skill_id": sk_id,
        "distance": float(base_case["distance"]),
        "seed": entry["seed"],
    }


def train_new_closed_loop_actor(
    pert_pack: dict,
    skills: list[dict],
    skill_meta: list[dict],
    src_ids: list[int],
    device: torch.device,
    use_live_residual: bool,
    seed: int,
    tag: str,
) -> nkp.ClosedLoopFeedbackActor:
    """Train a brand-new ClosedLoopFeedbackActor from 100% random initialization + active MuJoCo DAgger."""
    t0 = time.time()
    # Map each perturbed demonstration episode to its closest validated open-loop skill in the same layout!
    cases_24 = fixed_cases()
    sk_by_lay = defaultdict(list)
    for m in skill_meta:
        sk_by_lay[m["layout"]].append((m["skill_id"], m["theta0"]))

    offline_records = []
    for ep, cinfo in zip(pert_pack["motions"], pert_pack["demonstration_cases"]):
        c = cinfo["case"]
        lay = next(
            i for i, bc in enumerate(cases_24)
            if bc["distance"] == c["distance"]
            and bc["heading_degrees"] == c["heading_degrees"]
            and tuple(bc["ball_xy"]) == tuple(c["ball_xy"])
        )
        obs0 = ep["observations"][0].numpy()
        th0 = math.atan2(float(obs0[10]), float(obs0[9]))
        # Match to closest open-loop skill (note: open-loop skill['u'] != closed-loop ep['u']!)
        best_k = min(sk_by_lay[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th0 - x[1]))))[0]
        offline_records.append({
            "observations": ep["observations"],
            "u": ep["u"],
            "skill_id": best_k,
            "distance": float(c["distance"]),
        })

    off_ds = pack_episodes_to_gpu(offline_records, skills, device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    actor = nkp.ClosedLoopFeedbackActor().to(device)
    sample_obs = off_ds["obs"][off_ds["pos"]]
    actor.mean.copy_(sample_obs.mean(dim=0))
    actor.std.copy_(sample_obs.std(dim=0).clamp_min(0.035))

    # Upweight 1.5m and 3.0m during offline pretraining
    w = torch.where(off_ds["dist"] >= 2.5, 2.2, torch.where(off_ds["dist"] >= 1.2, 1.5, 1.0))
    probs = w / w.sum()
    rng = torch.Generator(device=device).manual_seed(seed + 101)
    opt = torch.optim.AdamW(actor.parameters(), lr=5.5e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=11000, eta_min=8e-5)

    for step in range(1, 11001):
        idx = torch.multinomial(probs, 512, replacement=True, generator=rng)
        loss = batch_loss(actor, off_ds, idx, use_live_residual=use_live_residual)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (5500, 11000):
            print(f"  [{tag} offline] step {step}/11000 loss={loss.item():.6f} ({time.time() - t0:.1f}s)", flush=True)

    # Active MuJoCo DAgger Roll-In across 216 perturbed starts covering ALL 0.8m/1.5m/3.0m validated skills!
    dag_SeedBase = 40500000 if use_live_residual else 40600000
    dag_indices = [*([i for i in range(6, 12)] * 6), *([i for i in range(12, 24)] * 15)]  # 36 + 180 = 216 starts
    dag_plan = make_seed_plan(dag_SeedBase, dag_indices, tag="dagger")
    dag_jobs = []
    for j_i, entry in enumerate(dag_plan):
        lay = entry["index"]
        bc = cases_24[lay]
        th_est = -math.radians(bc["heading_degrees"] + entry["yaw_offset_deg"])
        # Pick among top-2 closest validated skills in that layout so newly added skills 81..K-1 all get DAgger coverage!
        ranked_k = sorted(sk_by_lay[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th_est - x[1]))))
        pick_k = ranked_k[min(j_i % 2, len(ranked_k) - 1)][0]
        roll_in = (0.25, 0.55, 0.80)[j_i % 3]
        dag_jobs.append((entry, pick_k, roll_in))

    t_dag = time.time()
    actor_cpu_sd = {k: v.cpu() for k, v in actor.state_dict().items()}
    with ProcessPoolExecutor(
        max_workers=6,
        mp_context=get_context("spawn"),
        initializer=_dagger_worker_init,
        initargs=(actor_cpu_sd, skills, src_ids, use_live_residual),
    ) as pool:
        dag_recs = [r for r in pool.map(_dagger_collect_one, dag_jobs, chunksize=6) if r is not None]
    print(f"  [{tag} DAgger] collected {len(dag_recs)} on-policy corrective episodes in {time.time() - t_dag:.1f}s", flush=True)

    dag_ds = pack_episodes_to_gpu(dag_recs, skills, device)
    opt2 = torch.optim.AdamW(actor.parameters(), lr=1.2e-4, weight_decay=1e-5)
    for step in range(1, 4801):
        i_off = torch.multinomial(probs, 300, replacement=True, generator=rng)
        i_dag = torch.randint(0, len(dag_ds["pos"]), (212,), generator=rng, device=device)
        loss = 0.58 * batch_loss(actor, off_ds, i_off, use_live_residual) + 0.42 * batch_loss(actor, dag_ds, i_dag, use_live_residual)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt2.step()
        if step in (2400, 4800):
            print(f"  [{tag} DAgger-fit] step {step}/4800 loss={loss.item():.6f}", flush=True)

    return actor.cpu().eval()


def strike_geometry_reward(row: dict, trace_rep: dict) -> float:
    base = 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"])
    bouts = int(trace_rep.get("foot_contact_bouts") or 0)
    first_goal = bool(row["verified_success"] and bouts == 1)
    y_proj = trace_rep.get("projected_crossing_y_m")
    v_rel = trace_rep.get("release_speed_m_s")
    if y_proj is not None and v_rel is not None:
        aim_margin = min(1.0, float(v_rel) / 2.4) * max(0.0, 1.0 - abs(float(y_proj)) / 1.30)
    else:
        aim_margin = 0.0
    return base + 1.5 * float(first_goal) + 1.0 * aim_margin - 1.8 * float(row["fall"]) - 0.3 * float(bouts > 1)


_G_POLICY = None
_G_PLAYER = None
_G_DURATION = 18.0
_G_RECORD = False


def _rl_worker_init():
    global _G_PLAYER
    torch.set_num_threads(1)
    _G_PLAYER = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())


def _rl_rollout_job(job: tuple[dict, tuple[int, int] | None]) -> dict:
    entry, forced_opt = job
    trace = StrikeTrace(_G_PLAYER)
    _G_POLICY.forced_option = forced_opt
    _G_POLICY.reset(entry["seed"])
    obs0_holder = []
    rec_obs, rec_act = [], []
    orig_step = _G_PLAYER.step

    def bridge(observation, history):
        obs_np = observation[0].numpy()
        hist_np = history[0].numpy()
        if not obs0_holder:
            obs0_holder.append(obs_np.copy())
        act_np = _G_POLICY.act({"observation": obs_np, "history": hist_np})
        if _G_RECORD:
            rec_obs.append(obs_np.copy())
            rec_act.append(act_np.copy())
        return torch.as_tensor(act_np, dtype=torch.float32).unsqueeze(0)

    def step_w(auto_reset=False):
        return orig_step(
            auto_reset=auto_reset,
            on_control=lambda o, h, r: trace.control(o),
            on_physics=trace.physics,
        )

    _G_PLAYER.policy = bridge
    _G_PLAYER.step = step_w
    try:
        bc = fixed_cases()[entry["index"]]
        row = _kicking_episode(_G_PLAYER, bc, entry, duration_s=_G_DURATION)
    finally:
        _G_PLAYER.step = orig_step

    rep = trace.report()
    rew = strike_geometry_reward(row, rep)
    fgoal = bool(row["verified_success"] and rep["foot_contact_bouts"] == 1)
    out = {
        "seed": entry["seed"],
        "index": entry["index"],
        "distance": bc["distance"],
        "option": _G_POLICY.chosen_option,
        "obs0": obs0_holder[0],
        "verified_success": bool(row["verified_success"]),
        "first_goal": fgoal,
        "effective_kick": bool(row["effective_kick"]),
        "fall": bool(row["fall"]),
        "out": bool(row["out_of_bounds"]),
        "progress": float(row["progress"]),
        "course_score": 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"]),
        "reward_sg": rew,
    }
    if _G_RECORD and fgoal and not row["fall"] and _G_POLICY.chosen_option[0] == 4:
        out["traj_obs"] = np.asarray(rec_obs, dtype=np.float32)
        out["traj_act"] = np.asarray(rec_act, dtype=np.float32)
    return out


def run_rl_rollouts(policy, jobs, duration_s=18.0, record=False):
    global _G_POLICY, _G_DURATION, _G_RECORD
    _G_POLICY = policy
    _G_DURATION = duration_s
    _G_RECORD = record
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("fork"), initializer=_rl_worker_init) as pool:
        return list(pool.map(_rl_rollout_job, jobs, chunksize=max(1, len(jobs) // 32)))


def fit_imitation_prior_vnet(
    ens_student,
    options: list[tuple[int, int]],
    pert_pack: dict,
    device: torch.device,
    allowed_actors: tuple[int, ...] = (0, 1, 2, 3),
    seed: int = 44004,
) -> nkp.SkillValueNet:
    """Distill clean continuous initial-state SkillValueNet prior from existing student ensemble gate + selector."""
    torch.manual_seed(seed)
    opt_to_idx = {opt: i for i, opt in enumerate(options)}
    feats, labels = [], []
    for ep in pert_pack["motions"]:
        obs0 = ep["observations"][0].numpy()
        ctx = legacy_context(obs0)
        with torch.inference_mode():
            logits_gate = ens_student.model((ctx - ens_student.mean) / ens_student.std)
            # Pick best among allowed_actors
            best_a = max(allowed_actors, key=lambda a: float(logits_gate[a].item()) if a < len(logits_gate) else -1e9)
            if best_a < len(ens_student.controllers):
                ctrl = ens_student.controllers[best_a]
                best_k = int(ctrl.selector((ctx - ctrl.mean) / ctrl.std).argmax().item())
            else:
                ctrl = ens_student.controllers[1]
                best_k = int(ctrl.selector((ctx - ctrl.mean) / ctrl.std).argmax().item())
        feats.append(nkp.initial_state_features(obs0))
        labels.append(opt_to_idx[(best_a, best_k)])

    X = torch.stack(feats).to(device)
    y = torch.tensor(labels, dtype=torch.long, device=device)
    vnet = nkp.SkillValueNet(len(options)).to(device)
    vnet.mean.copy_(X.mean(dim=0))
    vnet.std.copy_(X.std(dim=0).clamp_min(0.04))
    opt = torch.optim.AdamW(vnet.parameters(), lr=2.0e-3, weight_decay=1e-3)
    for _ in range(900):
        logits = vnet(X + torch.randn_like(X) * (0.004 * vnet.std))
        loss = F.cross_entropy(logits, y, label_smoothing=0.005)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return vnet.cpu().eval()


def fit_sg_critic_vnet(
    options: list[tuple[int, int]],
    rollout_groups: dict[int, list[dict]],
    device: torch.device,
    temperature: float = 0.65,
    seed: int = 55005,
) -> nkp.SkillValueNet:
    """Fit Fourier SkillValueNet Q(s_0, option) on paired counterfactual MuJoCo rollout returns R_SG."""
    torch.manual_seed(seed)
    opt_to_idx = {opt: i for i, opt in enumerate(options)}
    num_opts = len(options)

    by_lay_opt: dict[tuple[int, int], list[float]] = defaultdict(list)
    for rows in rollout_groups.values():
        for r in rows:
            oi = opt_to_idx[tuple(r["option"])]
            by_lay_opt[(r["index"], oi)].append(float(r["reward_sg"]))

    # Risk-averse layout empirical mean (penalizes high-variance falling options!)
    lay_opt_score = {k: float(np.mean(v)) - 0.22 * float(np.std(v)) for k, v in by_lay_opt.items()}

    feats_l, q_l, m_l, sw_l = [], [], [], []
    for rows in rollout_groups.values():
        obs0 = rows[0]["obs0"]
        lay = rows[0]["index"]
        f0 = nkp.initial_state_features(obs0)
        q_tar = torch.full((num_opts,), -6.0, dtype=torch.float32)
        msk = torch.zeros(num_opts, dtype=torch.bool)
        for r in rows:
            oi = opt_to_idx[tuple(r["option"])]
            loc_r = float(r["reward_sg"])
            # 50% start-specific counterfactual return + 50% layout-level risk-adjusted return
            q_tar[oi] = 0.50 * loc_r + 0.50 * lay_opt_score.get((lay, oi), loc_r)
            msk[oi] = True

        vq = q_tar[msk]
        adv = (vq - vq.max()) / max(temperature, 0.08)
        sw = torch.zeros(num_opts, dtype=torch.float32)
        sw[msk] = torch.softmax(adv, dim=0)

        feats_l.append(f0)
        q_l.append(q_tar)
        m_l.append(msk)
        sw_l.append(sw)

    X = torch.stack(feats_l).to(device)
    Q_tar = torch.stack(q_l).to(device)
    M = torch.stack(m_l).to(device)
    SW = torch.stack(sw_l).to(device)

    vnet = nkp.SkillValueNet(num_opts).to(device)
    vnet.mean.copy_(X.mean(dim=0))
    vnet.std.copy_(X.std(dim=0).clamp_min(0.04))
    opt = torch.optim.AdamW(vnet.parameters(), lr=1.8e-3, weight_decay=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500, eta_min=1.5e-4)

    for _ in range(1500):
        pred = vnet(X + torch.randn_like(X) * (0.006 * vnet.std))
        diff = (pred - Q_tar)[M]
        q_loss = F.smooth_l1_loss(diff, torch.zeros_like(diff))
        logp = F.log_softmax(pred.masked_fill(~M, -1e4), dim=-1)
        ce_loss = -(SW * logp).sum(dim=-1).mean()
        untested_max = pred.masked_fill(M, -1e4).max(dim=-1).values
        tested_min = Q_tar.masked_fill(~M, 1e4).min(dim=-1).values
        cql = F.relu(untested_max - (tested_min - 2.5)).mean()
        loss = 0.35 * q_loss + 1.0 * ce_loss + 0.55 * cql
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    return vnet.cpu().eval()


def awr_update_actor4(
    actor4: nkp.ClosedLoopFeedbackActor,
    high_adv_rows: list[dict],
    pert_pack: dict,
    skills: list[dict],
    skill_meta: list[dict],
    device: torch.device,
) -> nkp.ClosedLoopFeedbackActor:
    if len(high_adv_rows) < 12:
        print("  [AWR] Fewer than 12 high-advantage Actor-4 trajectories; retaining Actor-4 weights.", flush=True)
        return actor4
    t0 = time.time()
    rl_recs = [{
        "observations": torch.from_numpy(r["traj_obs"]),
        "u": torch.from_numpy(r["traj_act"]),
        "skill_id": int(r["option"][1]),
        "distance": float(r["distance"]),
    } for r in high_adv_rows]
    rl_ds = pack_episodes_to_gpu(rl_recs, skills, device)

    # Offline anchor subset
    cases_24 = fixed_cases()
    sk_by_lay = defaultdict(list)
    for m in skill_meta:
        sk_by_lay[m["layout"]].append((m["skill_id"], m["theta0"]))
    anc_recs = []
    for ep, cinfo in list(zip(pert_pack["motions"], pert_pack["demonstration_cases"]))[::2]:
        c = cinfo["case"]
        lay = next(
            i for i, bc in enumerate(cases_24)
            if bc["distance"] == c["distance"] and bc["heading_degrees"] == c["heading_degrees"]
            and tuple(bc["ball_xy"]) == tuple(c["ball_xy"])
        )
        obs0 = ep["observations"][0].numpy()
        th0 = math.atan2(float(obs0[10]), float(obs0[9]))
        bk = min(sk_by_lay[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th0 - x[1]))))[0]
        anc_recs.append({"observations": ep["observations"], "u": ep["u"], "skill_id": bk, "distance": float(c["distance"])})
    anc_ds = pack_episodes_to_gpu(anc_recs, skills, device)

    refined = copy.deepcopy(actor4).to(device).train()
    opt = torch.optim.AdamW(refined.parameters(), lr=6.0e-5, weight_decay=1e-5)
    rng = torch.Generator(device=device).manual_seed(77007)
    for _ in range(1800):
        i1 = torch.randint(0, len(rl_ds["pos"]), (224,), generator=rng, device=device)
        i2 = torch.randint(0, len(anc_ds["pos"]), (288,), generator=rng, device=device)
        loss = 0.40 * batch_loss(refined, rl_ds, i1, True) + 0.60 * batch_loss(refined, anc_ds, i2, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refined.parameters(), 1.0)
        opt.step()
    print(f"  [AWR] Updated Actor-4 on {len(high_adv_rows)} verified student first-strike goal rollouts ({time.time() - t0:.1f}s).", flush=True)
    return refined.cpu().eval()


def summarize_rl(rows: list[dict], label: str) -> dict:
    n = len(rows)
    g = sum(r["verified_success"] for r in rows)
    fg = sum(r["first_goal"] for r in rows)
    eff = sum(r["effective_kick"] for r in rows)
    fl = sum(r["fall"] for r in rows)
    ou = sum(r["out"] for r in rows)
    sc = float(np.mean([r["course_score"] for r in rows]))
    rsg = float(np.mean([r["reward_sg"] for r in rows]))
    by_d = {str(d): f"{sum(r['verified_success'] for r in rows if r['distance']==d)}/{sum(1 for r in rows if r['distance']==d)}"
            for d in (0.4, 0.8, 1.5, 3.0)}
    print(f"[{label}] goals={g}/{n} ({100*g/n:.1f}%) first_goals={fg}/{n} eff={eff}/{n} "
          f"falls={fl} outs={ou} score={sc:.3f}/15 R_SG={rsg:.3f} by_d={by_d}", flush=True)
    return {
        "label": label, "episodes": n, "goals": g, "goal_rate": round(g / n, 4),
        "first_goals": fg, "first_goal_rate": round(fg / n, 4),
        "effective_kicks": eff, "falls": fl, "outs": ou,
        "course_score": round(sc, 4), "mean_reward_sg": round(rsg, 4), "by_distance": by_d,
    }


def convert_legacy_feedback_actor(legacy_actor) -> dict:
    """Wrap existing random-init DAgger student FeedbackActor into ClosedLoopFeedbackActor with zero residual columns."""
    cla = nkp.ClosedLoopFeedbackActor()
    old_sd = legacy_actor.state_dict()
    new_sd = cla.state_dict()
    for k, v in old_sd.items():
        if k == "decoder.0.weight":
            new_sd[k][:, :384] = v
            new_sd[k][:, 384:] = 0.0
        else:
            new_sd[k] = v
    cla.load_state_dict(new_sd, strict=True)
    return cla.state_dict()


def main():
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.fp32_precision = "tf32"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst_pert = CACHE_DIR / "perturbed_demos.pt"
    src_pert = PREV_DIR / "perturbed-motion-collection/successful-demonstrations.pt"
    if not dst_pert.exists() or dst_pert.stat().st_size != src_pert.stat().st_size:
        shutil.copyfile(src_pert, dst_pert)
    pert_pack = torch.load(dst_pert, map_location="cpu", weights_only=True)

    # 1. Build Validated Skill Bank (81 base + new FlightPolicy-validated 0.8/1.5/3.0m primitives)
    skills, skill_meta, src_ids = build_validated_skill_bank()
    K = len(skills)

    # 2. Phase 4A: Train brand-new Closed-Loop Residual Actor 4 (+ open-loop ablation actor) from 100% random init + DAgger
    print("\n=== Phase 4A: Training Randomly-Initialized Closed-Loop Residual Actor + Active DAgger ===", flush=True)
    actor4_cl = train_new_closed_loop_actor(
        pert_pack, skills, skill_meta, src_ids, device, use_live_residual=True, seed=20261208, tag="Actor4_ClosedLoop"
    )
    actor_abl_ol = train_new_closed_loop_actor(
        pert_pack, skills, skill_meta, src_ids, device, use_live_residual=False, seed=20261208, tag="ActorAbl_OpenLoop"
    )

    # Load the 4 existing random-init DAgger student actors (Actors 0..3 from feedback-selector/best.pt)
    ens_student = load_ens(PREV_DIR / "feedback-selector/best.pt", "cpu")
    actors_0_to_3 = [convert_legacy_feedback_actor(c.actor) for c in ens_student.controllers[:4]]

    # Save single-actor open-loop ablation checkpoint (ActorAbl_OpenLoop, use_live_residual=False)
    abl_options = [(0, k) for k in range(K)]
    sk_by_lay = defaultdict(list)
    for m in skill_meta:
        sk_by_lay[m["layout"]].append((m["skill_id"], m["theta0"]))
    cases_24 = fixed_cases()
    # Fit nearest-skill value_net for single-actor ablation
    abl_feats, abl_y = [], []
    for ep, cinfo in zip(pert_pack["motions"], pert_pack["demonstration_cases"]):
        c = cinfo["case"]
        lay = next(i for i, bc in enumerate(cases_24)
                   if bc["distance"] == c["distance"] and bc["heading_degrees"] == c["heading_degrees"]
                   and tuple(bc["ball_xy"]) == tuple(c["ball_xy"]))
        obs0 = ep["observations"][0].numpy()
        th0 = math.atan2(float(obs0[10]), float(obs0[9]))
        bk = min(sk_by_lay[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th0 - x[1]))))[0]
        abl_feats.append(nkp.initial_state_features(obs0))
        abl_y.append(bk)
    X_abl = torch.stack(abl_feats).to(device)
    y_abl = torch.tensor(abl_y, dtype=torch.long, device=device)
    vnet_abl = nkp.SkillValueNet(K).to(device)
    vnet_abl.mean.copy_(X_abl.mean(dim=0))
    vnet_abl.std.copy_(X_abl.std(dim=0).clamp_min(0.04))
    opt_a = torch.optim.AdamW(vnet_abl.parameters(), lr=2e-3, weight_decay=1e-3)
    for _ in range(900):
        la = F.cross_entropy(vnet_abl(X_abl + torch.randn_like(X_abl) * (0.004 * vnet_abl.std)), y_abl)
        opt_a.zero_grad(set_to_none=True)
        la.backward()
        opt_a.step()
    vnet_abl = vnet_abl.cpu().eval()

    torch.save({
        "format": nkp.FORMAT,
        "skills": skills,
        "options": abl_options,
        "actors": [actor_abl_ol.state_dict()],
        "value_net": vnet_abl.state_dict(),
        "use_live_residual": False,
        "actor_use_residual": [False],
    }, UPGRADE_DIR / "ablation_no_residual.pt")

    # Assemble 5-actor student option space:
    # Actors 0..3 paired with their trained base skills 0..80, plus Actor 4 (closed-loop) paired with ALL skills 0..K-1!
    options = [(m, k) for m in range(4) for k in range(81)] + [(4, k) for k in range(K)]
    actor_use_res = [False, False, False, False, True]
    vnet_iter0 = fit_imitation_prior_vnet(ens_student, options, pert_pack, device)

    iter0_pack = {
        "format": nkp.FORMAT,
        "skills": skills,
        "options": options,
        "actors": [*actors_0_to_3, actor4_cl.state_dict()],
        "value_net": vnet_iter0.state_dict(),
        "use_live_residual": True,
        "actor_use_residual": actor_use_res,
    }
    torch.save(iter0_pack, UPGRADE_DIR / "iter0_closed_loop_imitation.pt")

    # 3. Phase 4B: SG-AWPO On-Policy MuJoCo Rollout Exploration & Critic/Actor Updates (seeds 41000000+)
    print("\n=== Phase 4B: SG-AWPO On-Policy RL Exploration & Strike-Geometry Critic Optimization ===", flush=True)
    rl_indices = [*([i for i in range(0, 6)] * 8), *([i for i in range(6, 24)] * 16)]  # 48 + 288 = 336 starts
    rl_plan = make_seed_plan(41000000, rl_indices, tag="sg-awpo")

    policy_cur = nkp.NeuralKickingPolicy(iter0_pack)
    curve_rows = []
    rows_0 = run_rl_rollouts(policy_cur, [(e, None) for e in rl_plan], duration_s=18.0)
    s0 = summarize_rl(rows_0, "RL_Iter0_Imitation_Prior")
    curve_rows.append({"iteration": 0, **s0})

    # Build rich counterfactual candidate options per start
    base_by_lay = defaultdict(list)
    all_by_lay = defaultdict(list)
    for m in skill_meta:
        all_by_lay[m["layout"]].append((m["skill_id"], m["theta0"]))
        if m["is_base81"]:
            base_by_lay[m["layout"]].append((m["skill_id"], m["theta0"]))

    explore_jobs = []
    for entry, r0 in zip(rl_plan, rows_0):
        lay = entry["index"]
        obs0 = r0["obs0"]
        th0 = math.atan2(float(obs0[10]), float(obs0[9]))
        def_a, def_k = r0["option"]

        near_base = [k for k, _ in sorted(base_by_lay[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th0 - x[1]))))]
        near_all = [k for k, _ in sorted(all_by_lay[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th0 - x[1]))))]

        cands = [(def_a, def_k)]
        if lay < 6:
            cands.extend([(0, def_k), (1, def_k), (4, near_all[0])])
        elif lay < 12:
            # 0.8m: test all 4 DAgger heads on top-2 base skills + Actor 4 on top-2 validated skills
            for k in near_base[:2]:
                for m in (0, 1, 2, 3):
                    cands.append((m, k))
            for k in near_all[:2]:
                cands.append((4, k))
        else:
            # 1.5m & 3.0m: test Actors 1,2,3 on top-3 base skills + Closed-Loop Actor 4 on top-4 validated skills!
            for k in near_base[:3]:
                for m in (1, 2, 3):
                    cands.append((m, k))
            for k in near_all[:4]:
                cands.append((4, k))
        for opt in dict.fromkeys(cands):
            explore_jobs.append((entry, opt))

    print(f"Exploring {len(explore_jobs)} counterfactual on-policy rollouts across 8 CPU cores...", flush=True)
    exp_rows = run_rl_rollouts(policy_cur, explore_jobs, duration_s=18.0, record=True)

    rollout_groups = defaultdict(list)
    high_adv_a4 = []
    for r in exp_rows:
        rollout_groups[r["seed"]].append(r)
        if "traj_obs" in r and r["reward_sg"] >= 14.5:
            high_adv_a4.append(r)

    vnet_iter1 = fit_sg_critic_vnet(options, rollout_groups, device, temperature=0.65, seed=55005)
    policy_cur.value_net.load_state_dict(vnet_iter1.state_dict())
    policy_cur.forced_option = None
    rows_1 = run_rl_rollouts(policy_cur, [(e, None) for e in rl_plan], duration_s=18.0)
    s1 = summarize_rl(rows_1, "RL_Iter1_SG_Critic")
    curve_rows.append({"iteration": 1, **s1})

    torch.save({
        **iter0_pack,
        "value_net": vnet_iter1.state_dict(),
    }, UPGRADE_DIR / "iter1_sg_critic.pt")

    # Iteration 2: On-Policy AWR refinement of Closed-Loop Actor 4 + Sharpened Critic
    actor4_awr = awr_update_actor4(actor4_cl, high_adv_a4, pert_pack, skills, skill_meta, device)
    policy_cur.actors[4].load_state_dict(actor4_awr.state_dict())
    policy_cur.actors[4].eval().requires_grad_(False)

    recheck_jobs = [(e, opt) for (e, opt) in explore_jobs if opt[0] == 4 and e["index"] >= 6]
    print(f"Re-evaluating {len(recheck_jobs)} Closed-Loop Actor-4 options after AWR update...", flush=True)
    rec_rows = run_rl_rollouts(policy_cur, recheck_jobs, duration_s=18.0, record=False)
    rec_map = {(r["seed"], tuple(r["option"])): r for r in rec_rows}
    for sk_seed, grp in rollout_groups.items():
        for i_r, r_old in enumerate(grp):
            key = (sk_seed, tuple(r_old["option"]))
            if key in rec_map:
                grp[i_r] = rec_map[key]

    vnet_iter2 = fit_sg_critic_vnet(options, rollout_groups, device, temperature=0.42, seed=55006)
    policy_cur.value_net.load_state_dict(vnet_iter2.state_dict())
    policy_cur.forced_option = None
    rows_2 = run_rl_rollouts(policy_cur, [(e, None) for e in rl_plan], duration_s=18.0)
    s2 = summarize_rl(rows_2, "RL_Iter2_SG_AWPO_Final")
    curve_rows.append({"iteration": 2, **s2})

    cand_path = UPGRADE_DIR / "iter2_sg_awpo_candidate.pt"
    torch.save({
        **iter0_pack,
        "actors": [*actors_0_to_3, actor4_awr.state_dict()],
        "value_net": vnet_iter2.state_dict(),
    }, cand_path)

    with (UPGRADE_DIR / "rl_learning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "iteration", "label", "episodes", "goals", "goal_rate",
            "first_goals", "first_goal_rate", "effective_kicks", "falls", "outs",
            "course_score", "mean_reward_sg",
        ], extrasaction="ignore")
        w.writeheader()
        for r in curve_rows:
            w.writerow(r)

    prov = {
        "format": nkp.FORMAT,
        "initialization": "100% random PyTorch initialization for all neural networks (Actors 0..4 and SkillValueNet)",
        "teacher_weights_used_for_init_or_finetune": False,
        "num_validated_skills": K,
        "num_options": len(options),
        "dagger_seeds": "40500000..40500215",
        "sg_awpo_rl_seeds": "41000000..41000335",
        "official_seeds_overlap": False,
        "policy_source_sha256": sha256_file(UPGRADE_DIR / "neural_kicking_policy.py"),
        "candidate_sha256": sha256_file(cand_path),
        "wall_time_s": round(time.time() - t_start, 2),
        "rl_curve": curve_rows,
    }
    (UPGRADE_DIR / "training_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"\nSG-AWPO Pipeline COMPLETE in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
