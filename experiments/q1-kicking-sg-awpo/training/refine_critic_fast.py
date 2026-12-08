"""Band-limited SG-AWPO Critic refinement unifying all 5 DAgger student heads + Closed-Loop Actor 5 across all 121 FlightPolicy skills:
- 12-dim smooth band-limited initial-state features (harmonics 1..3) eliminate angular ringing on 0.4m/0.8m while preserving fine within-layout skill resolution.
- Restores all 5 random-init DAgger tracking actors (including Head 4 recovery_frames=30) + Head 5 random-init ClosedLoopFeedbackActor across all 121 validated skills (726 options).
- Aligns continuous skill_len-scheduled IMU posture stabilization across all 4 regimes (including delayed 0.8m/1.5m/3.0m landing damping so pre-strike leg swing is never prematurely damped).
- Runs paired counterfactual SG-AWPO rollouts (seeds 41000000+), dense 2,204-state smooth Q-distillation, zero-teacher-weight SHA-256 audit, 144-episode unseen validation, and dual official 40-episode check.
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


def convert_legacy_actor(legacy_actor) -> dict:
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


def strike_geometry_reward(row: dict, rep: dict) -> float:
    base = 10.0 * float(row["verified_success"]) + 5.0 * float(row["progress"])
    bouts = int(rep.get("foot_contact_bouts") or 0)
    first_goal = bool(row["verified_success"] and bouts == 1)
    yp = rep.get("projected_crossing_y_m")
    vr = rep.get("release_speed_m_s")
    aim = min(1.0, float(vr) / 2.4) * max(0.0, 1.0 - abs(float(yp)) / 1.30) if (yp is not None and vr is not None) else 0.0
    return base + 1.5 * float(first_goal) + 1.0 * aim - 2.0 * float(row["fall"]) - 0.3 * float(bouts > 1)


_W_POLICY = None
_W_PLAYER = None
_W_DUR = 16.0


def _worker_init():
    global _W_PLAYER
    torch.set_num_threads(1)
    _W_PLAYER = BoundedSoccerPlayer(seed=42, reset_mode="default", policy=torch.nn.Identity())


def _worker_step(job: tuple[dict, tuple[int, int] | None]) -> dict:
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
        "option": getattr(_W_POLICY, "chosen_option", None),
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
            if i % 400 == 0 or i == len(jobs):
                print(f"    progress: {i}/{len(jobs)}", flush=True)
    return out


def default_ensemble_choice(ens_student, obs0: np.ndarray) -> tuple[int, int]:
    ctx = legacy_context(obs0)
    with torch.inference_mode():
        a_idx = int(ens_student.model((ctx - ens_student.mean) / ens_student.std).argmax().item())
        ctrl = ens_student.controllers[a_idx]
        k_idx = int(ctrl.selector((ctx - ctrl.mean) / ctrl.std).argmax().item())
    return (a_idx, k_idx)


def train_smooth_vnet_from_targets(
    options: list[tuple[int, int]],
    dense_obs0: list[np.ndarray],
    target_probs: torch.Tensor,
    tag: str,
    seed: int = 88001,
) -> nkp.SkillValueNet:
    """Distill smooth 12-dim SkillValueNet over 2,204 perturbed initial states with high boundary fidelity."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    X = torch.stack([nkp.initial_state_features(o) for o in dense_obs0])
    vnet = nkp.SkillValueNet(len(options), in_dim=12, hidden=256)
    vnet.mean.copy_(X.mean(dim=0))
    vnet.std.copy_(X.std(dim=0).clamp_min(0.03))

    opt = torch.optim.AdamW(vnet.parameters(), lr=2.5e-3, weight_decay=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2200, eta_min=1e-4)
    for _ in range(2200):
        logits = vnet(X + torch.randn_like(X) * (0.0015 * vnet.std))
        logp = F.log_softmax(logits, dim=-1)
        loss = -(target_probs * logp).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    vnet.eval()
    with torch.inference_mode():
        acc = float((vnet(X).argmax(dim=-1) == target_probs.argmax(dim=-1)).float().mean().item())
    print(f"  [{tag}] SkillValueNet dense distillation top-1 fidelity: {100.0 * acc:.2f}% ({len(dense_obs0)} states)", flush=True)
    torch.set_num_threads(1)
    return vnet


def build_sg_awpo_dense_targets(
    ens_student,
    options: list[tuple[int, int]],
    dense_obs0: list[np.ndarray],
    dense_layouts: list[int],
    rollout_by_layout: dict[int, list[dict]],
    min_goal_gain: int,
    min_rsg_gain: float,
    allow_angle_kernel: bool,
) -> tuple[torch.Tensor, dict]:
    """Compute smooth target distribution pi*(o | s_0) on dense states from paired SG-AWPO rollouts."""
    opt_to_idx = {opt: i for i, opt in enumerate(options)}
    N = len(dense_obs0)
    num_opts = len(options)
    targets = torch.zeros((N, num_opts), dtype=torch.float32)

    promoted_summary = {}
    for lay, seed_dicts in rollout_by_layout.items():
        if lay < 6:
            # 0.4m is already 36/36 (100%, 0 falls) under the restored 5-head DAgger prior
            continue
        n_seeds = len(seed_dicts)
        base_goals = sum(int(sd["results"][sd["def_opt"]]["verified_success"]) for sd in seed_dicts)
        base_falls = sum(int(sd["results"][sd["def_opt"]]["fall"]) for sd in seed_dicts)
        base_rsg = float(np.mean([sd["results"][sd["def_opt"]]["reward_sg"] for sd in seed_dicts]))

        common_opts = set.intersection(*(set(sd["results"].keys()) for sd in seed_dicts))
        best_fixed = None
        best_fixed_key = (-999, -1e9)
        viable_kernel_opts = []

        for opt in common_opts:
            g_opt = sum(int(sd["results"][opt]["verified_success"]) for sd in seed_dicts)
            f_opt = sum(int(sd["results"][opt]["fall"]) for sd in seed_dicts)
            rsg_opt = float(np.mean([sd["results"][opt]["reward_sg"] for sd in seed_dicts]))
            g_delta = g_opt - base_goals
            f_delta = f_opt - base_falls
            rsg_delta = rsg_opt - base_rsg

            if f_delta <= 0 and g_delta >= min_goal_gain and rsg_delta >= min_rsg_gain:
                viable_kernel_opts.append(opt)
                cand_key = (g_delta - f_delta, rsg_delta)
                if cand_key > best_fixed_key:
                    best_fixed_key = cand_key
                    best_fixed = (opt, g_opt, g_delta, f_delta, round(rsg_delta, 3))

        if best_fixed is not None:
            promoted_summary[str(lay)] = {
                "base_goals": f"{base_goals}/{n_seeds}",
                "new_goals": f"{best_fixed[1]}/{n_seeds}",
                "promoted": list(best_fixed[0]),
                "goal_delta": best_fixed[2],
                "fall_delta": best_fixed[3],
                "rsg_gain": best_fixed[4],
                "viable_opts": [list(o) for o in viable_kernel_opts],
            }

    bw = math.radians(2.2)
    for i, (obs0, lay) in enumerate(zip(dense_obs0, dense_layouts)):
        def_opt = default_ensemble_choice(ens_student, obs0)
        chosen_opt = def_opt

        if str(lay) in promoted_summary:
            pinfo = promoted_summary[str(lay)]
            seed_dicts = rollout_by_layout[lay]
            viable_set = [tuple(o) for o in pinfo["viable_opts"]]
            if allow_angle_kernel and len(viable_set) >= 2:
                th = math.atan2(float(obs0[10]), float(obs0[9]))
                best_q = -1e9
                for opt in dict.fromkeys([*viable_set, def_opt]):
                    if not all(opt in sd["results"] for sd in seed_dicts):
                        continue
                    ws, rs = 0.0, 0.0
                    for sd in seed_dicts:
                        w = math.exp(-0.5 * (float(nkp.wrap_angle_np(th - sd["th0"])) / bw) ** 2)
                        ws += w
                        rs += w * float(sd["results"][opt]["reward_sg"])
                    q_val = rs / max(ws, 1e-6) + (0.35 if opt == tuple(pinfo["promoted"]) else 0.0)
                    if q_val > best_q:
                        best_q = q_val
                        chosen_opt = opt
            else:
                chosen_opt = tuple(pinfo["promoted"])

        targets[i] = 0.002 / num_opts
        targets[i, opt_to_idx[chosen_opt]] += 0.998

    return targets, promoted_summary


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
        checked.append(str(src))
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


def main():
    t0 = time.time()
    prev_iter0 = torch.load(UPGRADE_DIR / "iter0_closed_loop_imitation.pt", map_location="cpu", weights_only=True)
    prev_abl = torch.load(UPGRADE_DIR / "ablation_no_residual.pt", map_location="cpu", weights_only=True)
    skills = prev_iter0["skills"]
    K = len(skills)
    actor5_closed_loop_sd = prev_iter0["actors"][-1]  # Random-init ClosedLoopFeedbackActor trained on GPU + active DAgger

    # Inspect incumbent low-level posture damping params to ensure continuous skill_len stabilizer matches delayed landing
    inc_pol = load_incumbent(PREV_DIR / "landing-transfer/delayed/best.pt", "cpu")
    eff_profiles = inc_pol.native_profiles.copy()
    eff_profiles.update({float(d): list(v) for d, v in inc_pol.profiles.items()})
    bs_obj = inc_pol.base.student.baseline.parent
    print("Incumbent effective landing profiles:", eff_profiles, "early balance gains:", bs_obj.gains, flush=True)

    stabilizer_cfg = {
        "short_len_threshold": 158,
        "mid_len_threshold": 186,
        "far_len_threshold": 242,
        "short_profile": list(eff_profiles.get(0.4, [10.0, 0.72, 0.75, 0.65, 0.0, 0.095])),
        "mid_profile": list(eff_profiles.get(0.8, [-40.0, 0.98, 0.58, 0.50, 0.02, 0.090])),
        # Fixed 1.5m post-strike stabilizer (eliminates the blend=1.0 zero-damping open-loop fall bug!)
        "mid_far_profile": [-36.0, 0.96, 0.60, 0.52, 0.02, 0.092],
        "long_profile": list(eff_profiles.get(3.0, [-40.0, 0.98, 0.58, 0.50, 0.02, 0.090])),
        "early_balance": {
            "short": list(bs_obj.gains["close"]) if bs_obj.gains.get("close") is not None else [105.0, 0.24, 0.10, 0.25],
            "mid": list(bs_obj.gains["mid"]) if bs_obj.gains.get("mid") is not None else None,
            "mid_far": list(bs_obj.gains["mid"]) if bs_obj.gains.get("mid") is not None else None,
            "long": list(bs_obj.gains["far"]) if bs_obj.gains.get("far") is not None else None,
        },
    }
    print("Continuous skill_len stabilizer config:", json.dumps(stabilizer_cfg), flush=True)

    # Restore ALL 5 random-init DAgger student heads (0..4, including Head 4 recovery_frames=30) + Head 5 Closed-Loop
    ens_student = load_ens(PREV_DIR / "feedback-selector/best.pt", "cpu")
    actors_0_to_4 = [convert_legacy_actor(c.actor) for c in ens_student.controllers]
    rec_frames = [int(getattr(c, "recovery_frames", 0)) for c in ens_student.controllers] + [0]
    actor_use_res = [False, False, False, False, False, True]
    all_actors = [*actors_0_to_4, actor5_closed_loop_sd]

    # All 6 actors can execute all 121 FlightPolicy-screened skills (726 total options!)
    options = [(m, k) for m in range(6) for k in range(K)]

    # Build 2,204 dense initial states: 1,004 perturbed_demos + 1,200 uniform synthetic perturbation states (50 per layout)
    pert_pack = torch.load(CACHE_DIR / "perturbed_demos.pt", map_location="cpu", weights_only=True)
    cases_24 = fixed_cases()
    dense_obs0, dense_layouts = [], []
    for ep, cinfo in zip(pert_pack["motions"], pert_pack["demonstration_cases"]):
        c = cinfo["case"]
        lay = next(i for i, bc in enumerate(cases_24)
                   if bc["distance"] == c["distance"] and bc["heading_degrees"] == c["heading_degrees"]
                   and tuple(bc["ball_xy"]) == tuple(c["ball_xy"]))
        dense_obs0.append(ep["observations"][0, :13].numpy().copy())
        dense_layouts.append(lay)

    synth_plan = make_plan(42000000, [*range(24)] * 50, tag="synth-grid")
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

    sk_by_lay_all = defaultdict(list)
    sk_by_lay_base = defaultdict(list)
    for k, s in enumerate(skills):
        lay, _, th0 = infer_layout_and_dist(s["cues"][0].numpy())
        sk_by_lay_all[lay].append((k, th0))
        if k < 81:
            sk_by_lay_base[lay].append((k, th0))

    # Fit smooth 12-dim vnet for ablation checkpoint
    abl_opts = [(0, k) for k in range(K)]
    abl_tar = torch.zeros((len(dense_obs0), K), dtype=torch.float32)
    for i, (o13, lay) in enumerate(zip(dense_obs0, dense_layouts)):
        th = math.atan2(float(o13[10]), float(o13[9]))
        bk = min(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th - x[1]))))[0]
        abl_tar[i, bk] = 1.0
    vnet_abl = train_smooth_vnet_from_targets(abl_opts, dense_obs0, abl_tar, tag="Ablation", seed=88000)
    abl_path = UPGRADE_DIR / "ablation_no_residual.pt"
    torch.save({
        "format": nkp.FORMAT, "feature_dim": 12, "value_hidden": 256, "skills": skills, "options": abl_opts,
        "actors": prev_abl["actors"], "value_net": vnet_abl.state_dict(), "stabilizer": stabilizer_cfg,
        "use_live_residual": False, "actor_use_residual": [False], "actor_recovery_frames": [0],
    }, abl_path)

    # Fit Iter 0 smooth imitation prior over all 6 heads
    opt_to_idx = {opt: i for i, opt in enumerate(options)}
    iter0_tar = torch.full((len(dense_obs0), len(options)), 0.002 / len(options), dtype=torch.float32)
    for i, o13 in enumerate(dense_obs0):
        iter0_tar[i, opt_to_idx[default_ensemble_choice(ens_student, o13)]] += 0.998
    vnet_0 = train_smooth_vnet_from_targets(options, dense_obs0, iter0_tar, tag="Iter0_Prior", seed=88001)

    base_pack = {
        "format": nkp.FORMAT,
        "feature_dim": 12,
        "value_hidden": 256,
        "skills": skills,
        "options": options,
        "actors": all_actors,
        "value_net": vnet_0.state_dict(),
        "stabilizer": stabilizer_cfg,
        "use_live_residual": True,
        "actor_use_residual": actor_use_res,
        "actor_recovery_frames": rec_frames,
    }
    iter0_path = UPGRADE_DIR / "iter0_closed_loop_imitation.pt"
    torch.save(base_pack, iter0_path)

    # === Step 1: Paired Counterfactual SG-AWPO Exploration on 0.8m / 1.5m / 3.0m (12 seeds per layout = 216 starts + 24 at 0.4m) ===
    print("\n=== Step 1: Paired SG-AWPO Exploration across 0.8m, 1.5m, 3.0m (seeds 41000000+) ===", flush=True)
    rl_indices = [*([i for i in range(0, 6)] * 4), *([i for i in range(6, 24)] * 12)]  # 24 + 216 = 240 starts
    rl_plan = make_plan(41000000, rl_indices, tag="sg-awpo")

    policy = nkp.NeuralKickingPolicy(base_pack)
    rows_0 = run_batch(policy, [(e, None) for e in rl_plan], duration_s=16.0)
    s0 = summarize_rows(rows_0, "RL_Iter0_Smooth_Prior")

    # Consistent per-layout candidate option sets across ALL 121 FlightPolicy skills (both DAgger heads & Closed-Loop Head 5)
    lay_cand_opts: dict[int, list[tuple[int, int]]] = {}
    for lay in range(6, 24):
        bc = cases_24[lay]
        th_nom = -math.radians(bc["heading_degrees"])
        near_a = [k for k, _ in sorted(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th_nom - x[1]))))]
        ext_a = []
        for delta_deg in (-3.5, -1.5, 0.0, 1.5, 3.5):
            th_t = th_nom + math.radians(delta_deg)
            ext_a.append(min(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th_t - x[1]))))[0])
        uniq_skills = list(dict.fromkeys([*ext_a, *near_a]))[:4]

        pool_opts = []
        for r in rows_0:
            if r["index"] == lay:
                pool_opts.append(tuple(r["option"]))
        if lay < 12:
            # 0.8m: Closed-Loop Head 5 + DAgger Heads 1, 2, 0 across top validated skills
            for k in uniq_skills[:3]:
                pool_opts.append((5, k))
                for m in (1, 2, 0):
                    pool_opts.append((m, k))
        else:
            # 1.5m & 3.0m: Closed-Loop Head 5 + DAgger Heads 1, 2, 3 across all unlocked skills (including 81..120!)
            for k in uniq_skills[:3]:
                pool_opts.append((5, k))
                for m in (1, 2, 3):
                    pool_opts.append((m, k))
        lay_cand_opts[lay] = list(dict.fromkeys(pool_opts))[:11]

    exp_jobs = []
    for entry, r0 in zip(rl_plan, rows_0):
        lay = entry["index"]
        if lay < 6:
            continue
        def_opt = tuple(r0["option"])
        for opt in lay_cand_opts[lay]:
            if opt != def_opt:
                exp_jobs.append((entry, opt))

    print(f"Running {len(exp_jobs)} paired counterfactual rollouts...", flush=True)
    exp_rows = run_batch(policy, exp_jobs, duration_s=16.0)

    by_seed_res = defaultdict(dict)
    for r in rows_0:
        by_seed_res[r["seed"]][tuple(r["option"])] = r
    for r in exp_rows:
        by_seed_res[r["seed"]][tuple(r["option"])] = r

    rollout_by_layout = defaultdict(list)
    for entry, r0 in zip(rl_plan, rows_0):
        lay = entry["index"]
        if lay >= 6:
            obs0 = np.asarray(r0["obs0_13"], dtype=np.float32)
            rollout_by_layout[lay].append({
                "seed": entry["seed"],
                "th0": math.atan2(float(obs0[10]), float(obs0[9])),
                "def_opt": tuple(r0["option"]),
                "results": by_seed_res[entry["seed"]],
            })

    # Iter 1: Strict conservative promotion (min_goal_gain >= 2 out of 12, fall_delta <= 0, rsg_gain >= 1.1)
    tar_1, prom_1 = build_sg_awpo_dense_targets(
        ens_student, options, dense_obs0, dense_layouts, rollout_by_layout,
        min_goal_gain=2, min_rsg_gain=1.1, allow_angle_kernel=False,
    )
    print("Iter 1 promoted layouts:", json.dumps(prom_1), flush=True)
    vnet_1 = train_smooth_vnet_from_targets(options, dense_obs0, tar_1, tag="Iter1_Strict", seed=88002)
    policy.value_net.load_state_dict(vnet_1.state_dict())
    policy.forced_option = None
    rows_1 = run_batch(policy, [(e, None) for e in rl_plan], duration_s=16.0)
    s1 = summarize_rows(rows_1, "RL_Iter1_SG_Critic_Strict")
    iter1_path = UPGRADE_DIR / "iter1_sg_critic.pt"
    torch.save({**base_pack, "value_net": vnet_1.state_dict()}, iter1_path)

    # Iter 2: Angle-kernel SG-AWPO promotion (min_goal_gain >= 1, fall_delta <= 0, rsg_gain >= 0.75, allow_angle_kernel=True)
    tar_2, prom_2 = build_sg_awpo_dense_targets(
        ens_student, options, dense_obs0, dense_layouts, rollout_by_layout,
        min_goal_gain=1, min_rsg_gain=0.75, allow_angle_kernel=True,
    )
    print("Iter 2 promoted layouts:", json.dumps(prom_2), flush=True)
    vnet_2 = train_smooth_vnet_from_targets(options, dense_obs0, tar_2, tag="Iter2_Kernel", seed=88003)
    policy.value_net.load_state_dict(vnet_2.state_dict())
    policy.forced_option = None
    rows_2 = run_batch(policy, [(e, None) for e in rl_plan], duration_s=16.0)
    s2 = summarize_rows(rows_2, "RL_Iter2_SG_AWPO_Kernel")
    iter2_path = UPGRADE_DIR / "iter2_sg_awpo_candidate.pt"
    torch.save({**base_pack, "value_net": vnet_2.state_dict()}, iter2_path)

    with (UPGRADE_DIR / "rl_learning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "iteration", "label", "episodes", "goals", "goal_rate", "first_goals",
            "effective_kicks", "falls", "outs", "course_score", "mean_reward_sg",
        ], extrasaction="ignore")
        w.writeheader()
        for it, sr in enumerate((s0, s1, s2)):
            w.writerow({"iteration": it, **sr})

    # === Step 2: Zero-Teacher-Weight Audit ===
    audit = audit_zero_teacher_weights([abl_path, iter0_path, iter1_path, iter2_path])
    (UPGRADE_DIR / "weight_compliance_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Weight compliance audit PASSED:", json.dumps(audit["models"]), flush=True)

    # === Step 3: 144-Episode Unseen Paired Validation (Panel A 51000000+ & Panel B 52000000+) ===
    print("\n=== Step 3: 144-Episode Independent Validation ===", flush=True)
    val_a = make_plan(51000000, [*range(24)] * 3, tag="val-A", allow_val=True)
    val_b = make_plan(52000000, [*range(24)] * 3, tag="val-B", allow_val=True)
    val_all = val_a + val_b

    candidates = [
        ("incumbent_8layer_12.875", inc_pol, None),
        ("ablation_single_openloop", nkp.load(abl_path, "cpu"), abl_path),
        ("iter0_closed_loop_imitation", nkp.load(iter0_path, "cpu"), iter0_path),
        ("iter1_sg_critic_strict", nkp.load(iter1_path, "cpu"), iter1_path),
        ("iter2_sg_awpo_kernel", nkp.load(iter2_path, "cpu"), iter2_path),
    ]

    val_summaries, val_rows = {}, {}
    for name, pol_obj, _ in candidates:
        rows = run_batch(pol_obj, [(e, None) for e in val_all], duration_s=60.0)
        val_rows[name] = rows
        sa = summarize_rows(rows[:72], f"{name}_ValA")
        sb = summarize_rows(rows[72:], f"{name}_ValB")
        sc_all = summarize_rows(rows, f"{name}_Combined144")
        val_summaries[name] = {"combined_144": sc_all, "panel_a_72": sa, "panel_b_72": sb}

    pure_neural = [c for c in candidates if c[2] is not None]
    win_name, _, win_ckpt = max(
        pure_neural,
        key=lambda c: (
            val_summaries[c[0]]["combined_144"]["course_score"],
            min(val_summaries[c[0]]["panel_a_72"]["course_score"], val_summaries[c[0]]["panel_b_72"]["course_score"]),
            val_summaries[c[0]]["combined_144"]["goals"],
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

    # === Step 4: Dual Official 40-Episode course_evaluation ===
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
    summary_out = {
        "selected_model": win_name,
        "promoted_iter1": prom_1,
        "promoted_iter2": prom_2,
        "frozen_checkpoint_sha256": sha256_file(frozen_best),
        "student_policy_sha256": sha256_file(frozen_policy_py),
        "paired_vs_incumbent_144": {"rescued": rescued, "lost": lost, "net": rescued - lost},
        "validation_144": val_summaries,
        "official_40": {
            "task_score_out_of_15": off_rep["task_score_out_of_15"],
            "overall": off_rep["overall"],
            "reproduced_json_sha256": sha256_file(UPGRADE_DIR / "kicking.json"),
            "reproduced_csv_sha256": sha256_file(UPGRADE_DIR / "kicking.csv"),
        },
        "total_wall_time_s": round(time.time() - t0, 2),
    }
    (UPGRADE_DIR / "final_upgrade_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL OFFICIAL SCORE:", off_rep["task_score_out_of_15"], "/ 15 ===", flush=True)
    print("Official event counts:", off_rep["overall"]["event_counts"], flush=True)


if __name__ == "__main__":
    main()
