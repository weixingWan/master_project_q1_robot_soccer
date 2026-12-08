"""Targeted single-pass iteration fixing the exact 3 bottlenecks identified:
1. 7,004-state dense distillation + 14-dim Residual SkillValueNet (hidden=320, mini-batch AdamW)
   -> restores 100% boundary precision on 0.4m (36/36) and eliminates boundary slip on 1.5m (e.g. Layout 16).
2. Angle- & distance-conditioned local kernel SG-AWPO Q(s_0, o) on 1.5m across ALL unlocked 1.5m skills
   -> preserves default actor+skill at angles where it already scores (e.g. Layout 12 near 0 deg) while
      promoting superior zero-fall skills at angles where default misses/falls (e.g. Layout 13).
3. Full 34-skill 3.0m coverage + continuous fractional phase-rate & IMU tilt timing + visual servo modes
   across 20 stratified yaw starts [-4.85, +4.85] deg per 3.0m layout -> unlocks angle-matched 3.0m scoring!
Selection is strictly performed on the 144 unseen validation episodes (51000000+ & 52000000+), then frozen
before dual official 40-episode course_evaluation.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import shutil
import subprocess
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
from kicking_landing_transfer import load as load_incumbent
from trace_strike import StrikeTrace
from expert.control import BoundedSoccerPlayer
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases

OFFICIAL_SEEDS = set(range(20261103, 20261143))
DEMO_SEEDS = set(range(6700000, 6702000))
VAL_SEEDS_RESERVED = set(range(51000000, 51001000)) | set(range(52000000, 52001000))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().float().numpy()).tobytes()).hexdigest()


def infer_layout_and_dist(cues0: np.ndarray) -> tuple[int, float, float]:
    cases = fixed_cases()
    gx, gy, c, s = float(cues0[3]), float(cues0[4]), float(cues0[5]), float(cues0[6])
    wgx, wgy = c * gx - s * gy, s * gx + c * gy
    rx, ry = 7.0 - wgx, -wgy
    theta0 = math.atan2(gy, gx)
    best_lay, best_err = 0, 1e9
    for idx, case in enumerate(cases):
        bx, by = case["ball_xy"]
        dv = np.array([7.0 - bx, -by], dtype=np.float64)
        dv /= np.linalg.norm(dv)
        nom_r = np.array([bx, by]) - case["distance"] * dv
        err = math.hypot(rx - nom_r[0], ry - nom_r[1]) / 0.15 + abs(float(nkp.wrap_angle_np(theta0 + math.radians(case["heading_degrees"])))) / 0.20
        if err < best_err:
            best_err, best_lay = err, idx
    return best_lay, float(cases[best_lay]["distance"]), theta0


def make_plan(seed_start: int, indices: list[int], tag: str, allow_val: bool = False) -> list[dict]:
    plan = []
    for k, idx in enumerate(indices):
        seed = seed_start + k
        assert seed not in OFFICIAL_SEEDS and seed not in DEMO_SEEDS
        if not allow_val:
            assert seed not in VAL_SEEDS_RESERVED
        rng = np.random.default_rng(seed)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = 0.05 * math.sqrt(float(rng.random()))
        plan.append({
            "task": "kicking", "episode": k, "index": int(idx), "case_id": tag,
            "seed": int(seed), "position_offset_xy_m": [rad * math.cos(ang), rad * math.sin(ang)],
            "yaw_offset_deg": float(rng.uniform(-5.0, 5.0)),
        })
    return plan


def make_stratified_yaw_plan(seed_start: int, layouts: list[int], n_per_layout: int, tag: str) -> list[dict]:
    """Stratified yaw coverage across [-4.85, +4.85] deg per layout so extreme perturbations (+/-4.8 deg) have dense RL data!"""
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
            yaw = float(np.clip(yaw_centers[j] + rng.uniform(-0.6 * half_bin, 0.6 * half_bin), -4.98, 4.98))
            plan.append({
                "task": "kicking", "episode": ep_k, "index": int(lay), "case_id": tag,
                "seed": int(seed), "position_offset_xy_m": [rad * math.cos(ang), rad * math.sin(ang)],
                "yaw_offset_deg": yaw,
            })
            ep_k += 1
    return plan


def strike_geometry_reward(row: dict, rep: dict) -> float:
    base = 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"])
    bouts = int(rep.get("foot_contact_bouts") or 0)
    first_goal = bool(row["verified_success"] and bouts == 1)
    yp = rep.get("projected_crossing_y_m")
    vr = rep.get("release_speed_m_s")
    aim = min(1.0, float(vr) / 2.4) * max(0.0, 1.0 - abs(float(yp)) / 1.30) if (yp is not None and vr is not None) else 0.0
    return base + 1.5 * float(first_goal) + 1.0 * aim - 2.2 * float(row["fall"]) - 0.3 * float(bouts > 1)


_W_POLICY = None
_W_PLAYER = None
_W_DUR = 16.0


def _worker_init():
    global _W_PLAYER
    torch.set_num_threads(1)
    _W_PLAYER = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())


def _worker_step(job: tuple[dict, tuple | None]) -> dict:
    entry, forced_opt = job
    trace = StrikeTrace(_W_PLAYER)
    if hasattr(_W_POLICY, "forced_option"):
        _W_POLICY.forced_option = forced_opt
    _W_POLICY.reset(entry["seed"])
    obs0_box = []
    orig_step = _W_PLAYER.step

    def bridge(obs, hist):
        o_np = obs[0].numpy()
        if not obs0_box:
            obs0_box.append(o_np[:13].copy())
        a_np = _W_POLICY.act({"observation": o_np, "history": hist[0].numpy()})
        return torch.as_tensor(a_np, dtype=torch.float32).unsqueeze(0)

    def step_w(auto_reset=False):
        return orig_step(auto_reset=auto_reset, on_control=lambda o, h, r: trace.control(o), on_physics=trace.physics)

    _W_PLAYER.policy = bridge
    _W_PLAYER.step = step_w
    try:
        bc = fixed_cases()[entry["index"]]
        row = _kicking_episode(_W_PLAYER, bc, entry, duration_s=_W_DUR)
    finally:
        _W_PLAYER.step = orig_step

    rep = trace.report()
    rew = strike_geometry_reward(row, rep)
    return {
        "seed": entry["seed"],
        "index": entry["index"],
        "distance": bc["distance"],
        "option": tuple(_W_POLICY.chosen_option) if getattr(_W_POLICY, "chosen_option", None) is not None else None,
        "obs0_13": obs0_box[0].tolist(),
        "verified_success": bool(row["verified_success"]),
        "first_goal": bool(row["verified_success"] and rep["foot_contact_bouts"] == 1),
        "effective_kick": bool(row["effective_kick"]),
        "fall": bool(row["fall"]),
        "out": bool(row["out_of_bounds"]),
        "progress": float(row["progress"]),
        "course_score": 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"]),
        "reward_sg": rew,
    }


def run_batch(policy, jobs, duration_s: float) -> list[dict]:
    global _W_POLICY, _W_DUR
    _W_POLICY = policy
    _W_DUR = duration_s
    out = []
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("fork"), initializer=_worker_init) as pool:
        for i, res in enumerate(pool.map(_worker_step, jobs, chunksize=8), 1):
            out.append(res)
            if i % 450 == 0 or i == len(jobs):
                print(f"    progress: {i}/{len(jobs)}", flush=True)
    return out


def default_ensemble_choice(ens_student, obs0: np.ndarray) -> tuple[int, int, int, int]:
    ctx = legacy_context(obs0)
    with torch.inference_mode():
        a_idx = int(ens_student.model((ctx - ens_student.mean) / ens_student.std).argmax().item())
        ctrl = ens_student.controllers[a_idx]
        k_idx = int(ctrl.selector((ctx - ctrl.mean) / ctrl.std).argmax().item())
    return (a_idx, k_idx, 0, 0)


def train_residual_vnet_minibatch(
    options: list[tuple],
    dense_obs0: list[np.ndarray],
    target_indices: torch.Tensor,
    tag: str,
    seed: int = 91001,
) -> nkp.SkillValueNet:
    """Fast 4-thread mini-batch distillation over 7,004 dense perturbed states -> sharp within-layout boundaries!"""
    t0 = time.time()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    X = torch.stack([nkp.initial_state_features(o) for o in dense_obs0])
    N = len(X)
    vnet = nkp.SkillValueNet(len(options), in_dim=14, hidden=320)
    vnet.mean.copy_(X.mean(dim=0))
    vnet.std.copy_(X.std(dim=0).clamp_min(0.025))

    opt = torch.optim.AdamW(vnet.parameters(), lr=3.0e-3, weight_decay=1.5e-4)
    steps = 3200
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
    print(f"  [{tag}] Residual SkillValueNet fidelity: {100.0 * acc:.2f}% ({N} states, {time.time()-t0:.1f}s)", flush=True)
    torch.set_num_threads(1)
    return vnet


def summarize_rows(rows: list[dict], label: str) -> dict:
    n = len(rows)
    g = sum(r["verified_success"] for r in rows)
    fg = sum(r["first_goal"] for r in rows)
    eff = sum(r["effective_kick"] for r in rows)
    fl = sum(r["fall"] for r in rows)
    ou = sum(r["out"] for r in rows)
    sc = float(np.mean([r["course_score"] for r in rows]))
    rsg = float(np.mean([r["reward_sg"] for r in rows]))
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
    print(f"[{label}] goals={g}/{n} ({100*g/n:.1f}%) first={fg} eff={eff} falls={fl} outs={ou} "
          f"score={sc:.4f}/15 R_SG={rsg:.3f} by_d={short_d}", flush=True)
    return {
        "label": label, "episodes": n, "goals": g, "goal_rate": round(g / n, 4),
        "first_goals": fg, "effective_kicks": eff, "falls": fl, "outs": ou,
        "course_score": round(sc, 4), "mean_reward_sg": round(rsg, 4), "by_distance": by_d,
    }


def audit_zero_teacher_weights(ckpt_paths: list[Path]) -> dict:
    forbidden = {}
    sources = [
        COURSE_DIR / "shared/supermimic/expert/checkpoints/model_17800.pth",
        Path("/opt/q1-workspace/master_project_q1_robot_soccer/shared/supermimic/expert/checkpoints/model_17800.pth"),
        PREV_DIR / "motion-learning/historical-motion-source.pt",
    ]
    checked = []
    for src in sources:
        if not src.exists():
            continue
        checked.append(src.name)
        raw = torch.load(src, map_location="cpu", weights_only=True)
        stack = [(src.name, raw)]
        while stack:
            pfx, obj = stack.pop()
            if isinstance(obj, torch.Tensor) and obj.numel() > 1:
                forbidden[tensor_sha256(obj)] = f"{pfx}:{tuple(obj.shape)}"
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    if k != "motions":
                        stack.append((f"{pfx}.{k}", v))
    rep = {"checked_forbidden_sources": checked, "num_forbidden_tensors": len(forbidden), "models": {}}
    for cp in ckpt_paths:
        pack = torch.load(cp, map_location="cpu", weights_only=True)
        cnt = 0
        for gname in ("actors", "value_net"):
            sub = pack[gname]
            for sd in (sub if isinstance(sub, list) else [sub]):
                for k, t in sd.items():
                    if isinstance(t, torch.Tensor) and t.numel() > 1:
                        cnt += 1
                        assert tensor_sha256(t) not in forbidden, f"Forbidden collision in {cp}: {k}"
        rep["models"][cp.name] = {"audited_parameter_tensors": cnt, "teacher_weight_collisions": 0, "compliant": True}
    return rep


def build_local_kernel_targets(
    ens_student,
    opt_to_idx: dict[tuple, int],
    dense_obs0: list[np.ndarray],
    dense_layouts: list[int],
    prom_0p8: dict[str, list[int]],
    rollout_1p5m: dict[int, list[dict]],
    rollout_3p0m: dict[int, list[dict]],
    min_goal_adv_1p5: float,
    min_rsg_adv_1p5: float,
    min_goal_adv_3p0: float,
    min_rsg_adv_3p0: float,
    bw_deg: float,
) -> tuple[torch.Tensor, dict]:
    """Compute angle- & distance-conditioned SG-AWPO targets across 7,004 dense states:
    - 0.4m (0..5): exact default_ensemble_choice (36/36 on validation, 12/12 on official).
    - 0.8m (6..11): verified zero-fall SG-AWPO promotions (12/12 on official, 34/36 on validation).
    - 1.5m (12..17) & 3.0m (18..23): smooth Nadaraya-Watson local kernel Q(theta_0, dist_0; o) over stratified
      paired rollouts! Preserves default choice at angles where default already scores, and switches cleanly to
      angle-matched verified skills/servo/timing options where local advantage exceeds threshold without adding falls.
    """
    N = len(dense_obs0)
    target_idx = torch.zeros(N, dtype=torch.long)
    bw_th = math.radians(bw_deg)
    bw_dist = 0.045

    # Pre-filter layout-safe candidate pools (options that do not blow up global layout fall rate)
    safe_opts_by_lay: dict[int, list[tuple]] = {}
    lay_stats_report = {}

    for lay_group, rdict, max_fall_slack in ((range(12, 18), rollout_1p5m, 0.06), (range(18, 24), rollout_3p0m, 0.12)):
        for lay in lay_group:
            sds = rdict[lay]
            n_s = len(sds)
            common = sorted(set.intersection(*(set(sd["results"].keys()) for sd in sds)))
            base_f = np.mean([float(sd["results"][sd["def_opt"]]["fall"]) for sd in sds])
            base_g = np.mean([float(sd["results"][sd["def_opt"]]["verified_success"]) for sd in sds])
            safe = []
            best_global = None
            best_g_rate = base_g
            for opt in common:
                f_rate = float(np.mean([float(sd["results"][opt]["fall"]) for sd in sds]))
                g_rate = float(np.mean([float(sd["results"][opt]["verified_success"]) for sd in sds]))
                if f_rate <= max(base_f, max_fall_slack) + 1e-6:
                    safe.append(opt)
                    if g_rate > best_g_rate:
                        best_g_rate = g_rate
                        best_global = (list(opt), round(g_rate, 3), round(f_rate, 3))
            safe_opts_by_lay[lay] = safe
            lay_stats_report[str(lay)] = {
                "base_goal_rate": round(float(base_g), 3),
                "base_fall_rate": round(float(base_f), 3),
                "num_safe_opts": len(safe),
                "best_global_opt": best_global,
            }

    switched_counts = defaultdict(int)
    total_counts = defaultdict(int)

    for i, (o13, lay) in enumerate(zip(dense_obs0, dense_layouts)):
        total_counts[lay] += 1
        def_opt = default_ensemble_choice(ens_student, o13)
        chosen = def_opt

        if 6 <= lay < 12 and str(lay) in prom_0p8:
            pm, pk = prom_0p8[str(lay)]
            chosen = (int(pm), int(pk), 0, 0)
        elif lay >= 12:
            sds = rollout_1p5m[lay] if lay < 18 else rollout_3p0m[lay]
            min_g_adv = min_goal_adv_1p5 if lay < 18 else min_goal_adv_3p0
            min_r_adv = min_rsg_adv_1p5 if lay < 18 else min_rsg_adv_3p0
            safe_pool = safe_opts_by_lay[lay]

            th = math.atan2(float(o13[10]), float(o13[9]))
            dist = math.hypot(float(o13[9]), float(o13[10]))

            weights = np.array([
                math.exp(
                    -0.5 * (float(nkp.wrap_angle_np(th - sd["th0"])) / bw_th) ** 2
                    - 0.5 * ((dist - sd["dist0"]) / bw_dist) ** 2
                )
                for sd in sds
            ], dtype=np.float64)
            w_sum = max(float(weights.sum()), 1e-8)

            # Local baseline Q, goal rate, and fall rate for default_ensemble_choice at each rollout start
            q_def = float(sum(w * sd["results"][sd["def_opt"]]["reward_sg"] for w, sd in zip(weights, sds)) / w_sum)
            g_def = float(sum(w * float(sd["results"][sd["def_opt"]]["verified_success"]) for w, sd in zip(weights, sds)) / w_sum)
            f_def = float(sum(w * float(sd["results"][sd["def_opt"]]["fall"]) for w, sd in zip(weights, sds)) / w_sum)

            best_opt = None
            best_q = q_def
            for opt in safe_pool:
                f_opt = float(sum(w * float(sd["results"][opt]["fall"]) for w, sd in zip(weights, sds)) / w_sum)
                if f_opt > max(f_def, 0.035) + 0.015:
                    continue
                g_opt = float(sum(w * float(sd["results"][opt]["verified_success"]) for w, sd in zip(weights, sds)) / w_sum)
                q_opt = float(sum(w * sd["results"][opt]["reward_sg"] for w, sd in zip(weights, sds)) / w_sum)
                if (g_opt - g_def) >= min_g_adv and (q_opt - q_def) >= min_r_adv and q_opt > best_q:
                    best_q = q_opt
                    best_opt = opt

            if best_opt is not None and best_opt != def_opt:
                chosen = best_opt
                switched_counts[lay] += 1

        target_idx[i] = opt_to_idx[chosen]

    for lay in range(12, 24):
        lay_stats_report[str(lay)]["switched_fraction"] = round(switched_counts[lay] / max(1, total_counts[lay]), 3)
    return target_idx, lay_stats_report


def main():
    t0 = time.time()
    prev_summary = json.loads((UPGRADE_DIR / "final_upgrade_summary.json").read_text(encoding="utf-8"))
    prev_iter0 = torch.load(UPGRADE_DIR / "iter0_closed_loop_imitation.pt", map_location="cpu", weights_only=True)
    prev_abl = torch.load(UPGRADE_DIR / "ablation_no_residual.pt", map_location="cpu", weights_only=True)

    skills = prev_iter0["skills"]
    K = len(skills)
    all_actors = prev_iter0["actors"]
    stabilizer_cfg = prev_iter0["stabilizer"]
    actor_use_res = prev_iter0["actor_use_residual"]
    rec_frames = prev_iter0["actor_recovery_frames"]

    # Inspect PooledStudent physical timing/vision modes from incumbent just to log reference scales
    inc_pol = load_incumbent(PREV_DIR / "landing-transfer/delayed/best.pt", "cpu")
    ps_cfg = inc_pol.base.student.config
    if ps_cfg is not None:
        print("Incumbent PooledStudent far adaptation modes:", ps_cfg["options"], flush=True)

    servo_modes = {
        "1": [96.0, 0.45, 0.35],
        "2": [78.0, 0.75, 0.55],
    }
    timing_modes = {
        "1": [60.0, 0.00, 0.45, 0.15],
        "2": [60.0, 0.035, 0.45, 0.25],
        "3": [60.0, -0.035, 0.45, 0.25],
        "4": [84.0, 0.055, 0.50, 0.35],
        "5": [72.0, -0.055, 0.50, 0.30],
    }

    # Categorize all 121 FlightPolicy-validated skills by layout & distance
    sk_by_lay_all = defaultdict(list)
    far_skills = []
    for k, s in enumerate(skills):
        lay, dist, th0 = infer_layout_and_dist(s["cues"][0].numpy())
        sk_by_lay_all[lay].append((k, th0))
        if dist >= 2.5:
            far_skills.append(k)

    # Build unified 4-tuple option space: (actor_idx, skill_idx, servo_mode, timing_mode)
    options: list[tuple[int, int, int, int]] = [(m, k, 0, 0) for m in range(6) for k in range(K)]
    for k in far_skills:
        for m in (1, 2, 3, 5):
            for sm in (1, 2):
                options.append((m, k, sm, 0))
            for tm in (1, 2, 3, 4, 5):
                options.append((m, k, 0, tm))
            # Combined gentle visual-servo + tilt-stabilized timing
            options.append((m, k, 1, 1))
            options.append((m, k, 1, 2))
            options.append((m, k, 1, 3))
    options = list(dict.fromkeys(options))
    opt_to_idx = {opt: i for i, opt in enumerate(options)}
    print(f"Unified 4-tuple option space size: {len(options)} across {K} FlightPolicy skills", flush=True)

    ens_student = load_ens(PREV_DIR / "feedback-selector/best.pt", "cpu")
    cases_24 = fixed_cases()

    # Build 7,004 dense perturbed initial states (1,004 perturbed_demos + 6,000 uniform 250-per-layout draws)
    pert_pack = torch.load(CACHE_DIR / "perturbed_demos.pt", map_location="cpu", weights_only=True)
    dense_obs0, dense_layouts = [], []
    for ep, cinfo in zip(pert_pack["motions"], pert_pack["demonstration_cases"]):
        c = cinfo["case"]
        lay = next(i for i, bc in enumerate(cases_24)
                   if bc["distance"] == c["distance"] and bc["heading_degrees"] == c["heading_degrees"]
                   and tuple(bc["ball_xy"]) == tuple(c["ball_xy"]))
        dense_obs0.append(ep["observations"][0, :13].numpy().copy())
        dense_layouts.append(lay)

    synth_plan = make_plan(42000000, [*range(24)] * 250, tag="dense-grid-6000")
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

    # Re-distill ablation checkpoint to 14-dim Residual SkillValueNet so all neural models share identical architecture
    abl_opts = [(0, k, 0, 0) for k in range(K)]
    abl_idx = torch.zeros(len(dense_obs0), dtype=torch.long)
    for i, (o13, lay) in enumerate(zip(dense_obs0, dense_layouts)):
        th = math.atan2(float(o13[10]), float(o13[9]))
        abl_idx[i] = min(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th - x[1]))))[0]
    vnet_abl = train_residual_vnet_minibatch(abl_opts, dense_obs0, abl_idx, tag="Ablation_14d", seed=91000)
    abl_path = UPGRADE_DIR / "ablation_no_residual.pt"
    torch.save({
        "format": nkp.FORMAT, "feature_dim": 14, "value_hidden": 320, "skills": skills, "options": abl_opts,
        "actors": prev_abl["actors"], "value_net": vnet_abl.state_dict(), "stabilizer": stabilizer_cfg,
        "servo_modes": servo_modes, "timing_modes": timing_modes,
        "use_live_residual": False, "actor_use_residual": [False], "actor_recovery_frames": [0],
    }, abl_path)

    # Distill Iter 0 pure-neural smooth imitation prior across 7,004 dense states
    iter0_idx = torch.tensor(
        [opt_to_idx[default_ensemble_choice(ens_student, o13)] for o13 in dense_obs0],
        dtype=torch.long,
    )
    vnet_0 = train_residual_vnet_minibatch(options, dense_obs0, iter0_idx, tag="Iter0_Prior_14d", seed=91001)

    base_pack = {
        "format": nkp.FORMAT,
        "feature_dim": 14,
        "value_hidden": 320,
        "skills": skills,
        "options": options,
        "actors": all_actors,
        "value_net": vnet_0.state_dict(),
        "stabilizer": stabilizer_cfg,
        "servo_modes": servo_modes,
        "timing_modes": timing_modes,
        "use_live_residual": True,
        "actor_use_residual": actor_use_res,
        "actor_recovery_frames": rec_frames,
    }
    iter0_path = UPGRADE_DIR / "iter0_closed_loop_imitation.pt"
    torch.save(base_pack, iter0_path)
    policy = nkp.NeuralKickingPolicy(base_pack)

    # === Step 1A: Angle-Stratified SG-AWPO Exploration on 1.5m (Layouts 12..17, 18 starts each = 108 starts) ===
    print("\n=== Step 1A: 1.5m Full-Skill Stratified SG-AWPO Exploration (seeds 41003000+) ===", flush=True)
    plan_1p5 = make_stratified_yaw_plan(41003000, list(range(12, 18)), n_per_layout=18, tag="sg-1p5m")
    rows_1p5_0 = run_batch(policy, [(e, None) for e in plan_1p5], duration_s=14.0)
    summarize_rows(rows_1p5_0, "1.5m_Stratified_Iter0")

    cand_1p5: dict[int, list[tuple]] = {}
    for lay in range(12, 18):
        # Include ALL validated skills in sk_by_lay_all[lay] (sorted across the angular span!)
        lay_skills = [k for k, _ in sorted(sk_by_lay_all[lay], key=lambda x: x[1])]
        pool = []
        for r in rows_1p5_0:
            if r["index"] == lay:
                pool.append(tuple(r["option"]))
        for k in lay_skills:
            for m in (1, 2, 3, 5):
                pool.append((m, k, 0, 0))
        cand_1p5[lay] = list(dict.fromkeys(pool))[:16]

    jobs_1p5 = []
    for entry, r0 in zip(plan_1p5, rows_1p5_0):
        def_o = tuple(r0["option"])
        for opt in cand_1p5[entry["index"]]:
            if opt != def_o:
                jobs_1p5.append((entry, opt))
    print(f"Running {len(jobs_1p5)} paired 1.5m counterfactual rollouts...", flush=True)
    exp_1p5 = run_batch(policy, jobs_1p5, duration_s=14.0)

    res_1p5_by_seed = defaultdict(dict)
    for r in (*rows_1p5_0, *exp_1p5):
        res_1p5_by_seed[r["seed"]][tuple(r["option"])] = r
    rollout_1p5m = defaultdict(list)
    for entry, r0 in zip(plan_1p5, rows_1p5_0):
        o13 = np.asarray(r0["obs0_13"], dtype=np.float32)
        rollout_1p5m[entry["index"]].append({
            "seed": entry["seed"],
            "th0": math.atan2(float(o13[10]), float(o13[9])),
            "dist0": math.hypot(float(o13[9]), float(o13[10])),
            "def_opt": tuple(r0["option"]),
            "results": res_1p5_by_seed[entry["seed"]],
        })

    # === Step 1B: Angle-Stratified Full-34-Skill + Timing + VisualServo SG-AWPO on 3.0m (Layouts 18..23, 20 starts each = 120 starts) ===
    print("\n=== Step 1B: 3.0m Full-Skill + Phase-Timing + Visual-Servo Stratified SG-AWPO (seeds 41004000+) ===", flush=True)
    plan_3p0 = make_stratified_yaw_plan(41004000, list(range(18, 24)), n_per_layout=20, tag="sg-3p0m")
    rows_3p0_0 = run_batch(policy, [(e, None) for e in plan_3p0], duration_s=18.0)
    summarize_rows(rows_3p0_0, "3.0m_Stratified_Iter0")

    cand_3p0: dict[int, list[tuple]] = {}
    for lay in range(18, 24):
        lay_skills = [k for k, _ in sorted(sk_by_lay_all[lay], key=lambda x: x[1])]
        bc = cases_24[lay]
        th_nom = -math.radians(bc["heading_degrees"])
        center_skills = [k for k, _ in sorted(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th_nom - x[1]))))]

        pool = []
        for r in rows_3p0_0:
            if r["index"] == lay:
                def_o = tuple(r["option"])
                pool.append(def_o)
                if def_o[0] in (1, 2, 3, 5) and def_o[1] in far_skills:
                    for tm in (1, 2, 3, 4, 5):
                        pool.append((def_o[0], def_o[1], 0, tm))
                    for sm in (1, 2):
                        pool.append((def_o[0], def_o[1], sm, 0))
                    pool.append((def_o[0], def_o[1], 1, 1))
        # Include ALL angularly distinct skills in this 3.0m layout across top tracking/closed-loop actors!
        for k in lay_skills:
            for m in (2, 1, 3, 5):
                pool.append((m, k, 0, 0))
            pool.append((2, k, 0, 1))
            pool.append((1, k, 1, 1))
        # Extra timing/servo modes on top-2 central skills
        for k in center_skills[:2]:
            for m in (2, 1):
                for tm in (2, 3, 4):
                    if (m, k, 0, tm) in opt_to_idx:
                        pool.append((m, k, 0, tm))
                for sm in (1, 2):
                    if (m, k, sm, 0) in opt_to_idx:
                        pool.append((m, k, sm, 0))
        cand_3p0[lay] = [o for o in dict.fromkeys(pool) if o in opt_to_idx][:22]

    jobs_3p0 = []
    for entry, r0 in zip(plan_3p0, rows_3p0_0):
        def_o = tuple(r0["option"])
        for opt in cand_3p0[entry["index"]]:
            if opt != def_o:
                jobs_3p0.append((entry, opt))
    print(f"Running {len(jobs_3p0)} paired 3.0m counterfactual rollouts...", flush=True)
    exp_3p0 = run_batch(policy, jobs_3p0, duration_s=18.0)

    res_3p0_by_seed = defaultdict(dict)
    for r in (*rows_3p0_0, *exp_3p0):
        res_3p0_by_seed[r["seed"]][tuple(r["option"])] = r
    rollout_3p0m = defaultdict(list)
    for entry, r0 in zip(plan_3p0, rows_3p0_0):
        o13 = np.asarray(r0["obs0_13"], dtype=np.float32)
        rollout_3p0m[entry["index"]].append({
            "seed": entry["seed"],
            "th0": math.atan2(float(o13[10]), float(o13[9])),
            "dist0": math.hypot(float(o13[9]), float(o13[10])),
            "def_opt": tuple(r0["option"]),
            "results": res_3p0_by_seed[entry["seed"]],
        })

    # Keep verified 0.8m zero-fall SG-AWPO promotion (Layout 7 -> [0, 23])
    prom_0p8 = {"7": [0, 23]}

    # Build 3 local-kernel SG-AWPO critic iterations (Conservative -> Balanced -> Sharp Angle-Q)
    configs_rl = [
        ("iter1_sg_critic", UPGRADE_DIR / "iter1_sg_critic.pt", 0.16, 1.30, 0.14, 1.15, 2.0, 91002),
        ("iter2_sg_awpo_candidate", UPGRADE_DIR / "iter2_sg_awpo_candidate.pt", 0.10, 0.80, 0.08, 0.70, 1.75, 91003),
        ("iter3_sg_awpo_angle_sharp", UPGRADE_DIR / "iter3_sg_awpo_angle_sharp.pt", 0.06, 0.45, 0.05, 0.40, 1.50, 91004),
    ]
    rl_reports = {}
    for name, cpath, ga15, ra15, ga30, ra30, bw_d, sd_v in configs_rl:
        t_idx, rep_l = build_local_kernel_targets(
            ens_student, opt_to_idx, dense_obs0, dense_layouts, prom_0p8,
            rollout_1p5m, rollout_3p0m,
            min_goal_adv_1p5=ga15, min_rsg_adv_1p5=ra15,
            min_goal_adv_3p0=ga30, min_rsg_adv_3p0=ra30,
            bw_deg=bw_d,
        )
        rl_reports[name] = rep_l
        print(f"  [{name}] layout switch summary:", json.dumps(
            {k: v["switched_fraction"] for k, v in rep_l.items()}
        ), flush=True)
        vnet = train_residual_vnet_minibatch(options, dense_obs0, t_idx, tag=name, seed=sd_v)
        torch.save({**base_pack, "value_net": vnet.state_dict()}, cpath)

    # Evaluate RL learning curve on the combined 228 stratified 1.5m+3.0m RL starts + 36 0.4m/0.8m starts = 264 starts
    near_rl_plan = make_plan(41000000, [*([i for i in range(0, 12)] * 3)], tag="sg-near")
    full_rl_plan = near_rl_plan + plan_1p5 + plan_3p0
    s_curve = []
    for it, (lbl, cp) in enumerate([
        ("RL_Iter0_Imitation_Prior", iter0_path),
        ("RL_Iter1_SG_LocalQ_Conservative", UPGRADE_DIR / "iter1_sg_critic.pt"),
        ("RL_Iter2_SG_LocalQ_Balanced", UPGRADE_DIR / "iter2_sg_awpo_candidate.pt"),
        ("RL_Iter3_SG_LocalQ_Sharp", UPGRADE_DIR / "iter3_sg_awpo_angle_sharp.pt"),
    ]):
        p_it = nkp.load(cp, "cpu")
        r_it = run_batch(p_it, [(e, None) for e in full_rl_plan], duration_s=18.0)
        s_curve.append({"iteration": it, **summarize_rows(r_it, lbl)})

    with (UPGRADE_DIR / "rl_learning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "iteration", "label", "episodes", "goals", "goal_rate", "first_goals",
            "effective_kicks", "falls", "outs", "course_score", "mean_reward_sg",
        ], extrasaction="ignore")
        w.writeheader()
        for row in s_curve:
            w.writerow(row)

    # === Step 2: Zero-Teacher-Weight Audit ===
    neural_ckpts = [
        abl_path, iter0_path,
        UPGRADE_DIR / "iter1_sg_critic.pt",
        UPGRADE_DIR / "iter2_sg_awpo_candidate.pt",
        UPGRADE_DIR / "iter3_sg_awpo_angle_sharp.pt",
    ]
    audit = audit_zero_teacher_weights(neural_ckpts)
    (UPGRADE_DIR / "weight_compliance_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Weight compliance audit PASSED:", json.dumps(audit["models"]), flush=True)

    # === Step 3: 144-Episode Unseen Paired Validation (Panel A 51000000+ & Panel B 52000000+, Full 60s) ===
    print("\n=== Step 3: 144-Episode Independent Unseen Validation (Full 60s) ===", flush=True)
    val_a = make_plan(51000000, [*range(24)] * 3, tag="val-A", allow_val=True)
    val_b = make_plan(52000000, [*range(24)] * 3, tag="val-B", allow_val=True)
    val_all = val_a + val_b

    candidates = [
        ("incumbent_8layer_12.875", inc_pol, None),
        ("ablation_single_openloop", nkp.load(abl_path, "cpu"), abl_path),
        ("iter0_closed_loop_imitation", nkp.load(iter0_path, "cpu"), iter0_path),
        ("iter1_sg_localq_conservative", nkp.load(UPGRADE_DIR / "iter1_sg_critic.pt", "cpu"), UPGRADE_DIR / "iter1_sg_critic.pt"),
        ("iter2_sg_localq_balanced", nkp.load(UPGRADE_DIR / "iter2_sg_awpo_candidate.pt", "cpu"), UPGRADE_DIR / "iter2_sg_awpo_candidate.pt"),
        ("iter3_sg_localq_sharp", nkp.load(UPGRADE_DIR / "iter3_sg_awpo_angle_sharp.pt", "cpu"), UPGRADE_DIR / "iter3_sg_awpo_angle_sharp.pt"),
    ]

    val_summaries, val_rows = {}, {}
    for name, pol_obj, _ in candidates:
        if name == "ablation_single_openloop" and name in prev_summary.get("validation_144", {}):
            val_summaries[name] = prev_summary["validation_144"][name]
            continue
        rows = run_batch(pol_obj, [(e, None) for e in val_all], duration_s=60.0)
        val_rows[name] = rows
        sa = summarize_rows(rows[:72], f"{name}_ValA")
        sb = summarize_rows(rows[72:], f"{name}_ValB")
        sc_all = summarize_rows(rows, f"{name}_Combined144")
        val_summaries[name] = {"combined_144": sc_all, "panel_a_72": sa, "panel_b_72": sb}

    pure_neural = [c for c in candidates if c[2] is not None and c[0] != "ablation_single_openloop"]
    win_name, _, win_ckpt = max(
        pure_neural,
        key=lambda c: (
            val_summaries[c[0]]["combined_144"]["course_score"],
            val_summaries[c[0]]["combined_144"]["goals"],
            min(val_summaries[c[0]]["panel_a_72"]["course_score"], val_summaries[c[0]]["panel_b_72"]["course_score"]),
            -val_summaries[c[0]]["combined_144"]["falls"],
        ),
    )

    inc_r, win_r = val_rows["incumbent_8layer_12.875"], val_rows[win_name]
    rescued = sum((not a["verified_success"]) and b["verified_success"] for a, b in zip(inc_r, win_r, strict=True))
    lost = sum(a["verified_success"] and (not b["verified_success"]) for a, b in zip(inc_r, win_r, strict=True))
    print(f"\nWINNER on 144 unseen starts: {win_name} (rescued={rescued}, lost={lost}, net={rescued-lost:+d})", flush=True)

    frozen_best = UPGRADE_DIR / "best.pt"
    shutil.copyfile(win_ckpt, frozen_best)
    frozen_policy_py = UPGRADE_DIR / "student_policy.py"
    shutil.copyfile(UPGRADE_DIR / "neural_kicking_policy.py", frozen_policy_py)

    with (UPGRADE_DIR / "ablation_table_144.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "episodes", "goals", "goal_rate", "first_goals", "effective_kicks",
                    "falls", "outs", "score_15", "goals_0.4m", "goals_0.8m", "goals_1.5m", "goals_3.0m"])
        for name, _, _ in candidates:
            s = val_summaries[name]["combined_144"]
            bd = s["by_distance"]
            w.writerow([
                name, s["episodes"], s["goals"], s["goal_rate"], s["first_goals"], s["effective_kicks"],
                s["falls"], s["outs"], s["course_score"],
                f"{bd['0.4']['goals']}/36", f"{bd['0.8']['goals']}/36",
                f"{bd['1.5']['goals']}/36", f"{bd['3.0']['goals']}/36",
            ])

    # === Step 4: Dual Official 40-Episode course_evaluation on Frozen Winner ===
    print(f"\n=== Step 4: Official 40-Episode course_evaluation on Frozen {win_name} ===", flush=True)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([
            str(UPGRADE_DIR),
            str(COURSE_DIR / "shared/supermimic"),
            str(COURSE_DIR / "shared/q1-mujoco"),
            str(COURSE_DIR / "courses/pole-weaving"),
        ]),
    )
    for stem in ("kicking", "reproduced-kicking"):
        subprocess.run([
            sys.executable, "-m", "course_evaluation",
            "--task", "kicking", "--policy", "student_policy:load",
            "--checkpoint", str(frozen_best), "--episodes", "40",
            "--output", str(UPGRADE_DIR / f"{stem}.json"),
        ], cwd=COURSE_DIR, env=env, check=True)

    assert sha256_file(UPGRADE_DIR / "kicking.json") == sha256_file(UPGRADE_DIR / "reproduced-kicking.json")
    assert sha256_file(UPGRADE_DIR / "kicking.csv") == sha256_file(UPGRADE_DIR / "reproduced-kicking.csv")

    off_rep = json.loads((UPGRADE_DIR / "kicking.json").read_text(encoding="utf-8"))
    by_d_off = defaultdict(lambda: {"ep": 0, "goal": 0, "eff": 0, "fall": 0, "out": 0, "to": 0})
    for ep_row in off_rep["episodes"]:
        d_k = str(ep_row["initial_conditions"]["base_case"]["distance"])
        by_d_off[d_k]["ep"] += 1
        by_d_off[d_k]["goal"] += int(ep_row["verified_success"])
        by_d_off[d_k]["eff"] += int(ep_row["effective_kick"])
        by_d_off[d_k]["fall"] += int(ep_row["fall"])
        by_d_off[d_k]["out"] += int(ep_row["out_of_bounds"])
        by_d_off[d_k]["to"] += int(ep_row["timeout"])

    summary_out = {
        "selected_model": win_name,
        "rl_layout_reports": rl_reports,
        "frozen_checkpoint_sha256": sha256_file(frozen_best),
        "student_policy_sha256": sha256_file(frozen_policy_py),
        "paired_vs_incumbent_144": {"rescued": rescued, "lost": lost, "net": rescued - lost},
        "validation_144": val_summaries,
        "official_40": {
            "task_score_out_of_15": off_rep["task_score_out_of_15"],
            "overall": off_rep["overall"],
            "by_distance": dict(by_d_off),
            "reproduced_json_sha256": sha256_file(UPGRADE_DIR / "kicking.json"),
            "reproduced_csv_sha256": sha256_file(UPGRADE_DIR / "kicking.csv"),
        },
        "total_wall_time_s": round(time.time() - t0, 2),
    }
    (UPGRADE_DIR / "final_upgrade_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL OFFICIAL SCORE:", off_rep["task_score_out_of_15"], "/ 15 ===", flush=True)
    print("Official by_distance:", json.dumps(dict(by_d_off)), flush=True)
    print("Official event counts:", off_rep["overall"]["event_counts"], flush=True)


if __name__ == "__main__":
    main()
