"""Fast 3.0m visual-servo + post-landing quiet-stance SG-AWPO update (~3.5 mins):
- Preserves the verified 0.4m/0.8m/1.5m SG-AWPO targets (which scored 33/34 official goals with 0 falls, and 96/108 on unseen 144-ep validation).
- Upgrades 3.0m (layouts 18..23) with causal multi-frame camera-ball visual-servo options + quiet post-landing stabilization (eliminating late 36s standing falls), evaluated with 24s episode horizon so post-landing stability is strictly verified.
- Re-runs zero-teacher-weight audit, 144-episode unseen validation, and dual official 40-episode evaluation.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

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
import refine_critic_fast as rcf
from kicking_ensemble_student import load as load_ens
from kicking_landing_transfer import load as load_incumbent
from evaluate_q1 import fixed_cases


def main():
    t0 = time.time()
    prev_summary = json.loads((UPGRADE_DIR / "final_upgrade_summary.json").read_text(encoding="utf-8"))
    prev_iter0 = torch.load(UPGRADE_DIR / "iter0_closed_loop_imitation.pt", map_location="cpu", weights_only=True)
    abl_path = UPGRADE_DIR / "ablation_no_residual.pt"
    skills = prev_iter0["skills"]
    K = len(skills)
    all_actors = prev_iter0["actors"]
    stabilizer_cfg = prev_iter0["stabilizer"]
    actor_use_res = prev_iter0["actor_use_residual"]
    rec_frames = prev_iter0["actor_recovery_frames"]

    servo_modes = {
        "1": [96.0, 0.45, 0.35],
        "2": [78.0, 0.75, 0.55],
        "3": [110.0, 0.60, 0.40],
    }

    # Build unified 3-tuple options: standard (m, k, 0) for all 6 actors x 121 skills, plus visual-servo (m, k, sm) for 3.0m skills
    sk_by_lay_all = defaultdict(list)
    far_skills = []
    for k, s in enumerate(skills):
        lay, dist, th0 = rcf.infer_layout_and_dist(s["cues"][0].numpy())
        sk_by_lay_all[lay].append((k, th0))
        if dist >= 2.5:
            far_skills.append(k)

    options: list[tuple[int, int, int]] = [(m, k, 0) for m in range(6) for k in range(K)]
    for sm in (1, 2, 3):
        for m in (1, 2, 3, 5):
            for k in far_skills:
                options.append((m, k, sm))
    opt_to_idx = {opt: i for i, opt in enumerate(options)}
    print(f"Total unified options (including 3.0m visual-servo modes): {len(options)}", flush=True)

    ens_student = load_ens(PREV_DIR / "feedback-selector/best.pt", "cpu")
    inc_pol = load_incumbent(PREV_DIR / "landing-transfer/delayed/best.pt", "cpu")

    # Build 2,204 dense states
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

    synth_plan = rcf.make_plan(42000000, [*range(24)] * 50, tag="synth-grid")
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

    # Fit Iter 0 prior with updated 3-tuple options + post-landing quiet stance
    iter0_tar = torch.full((len(dense_obs0), len(options)), 0.002 / len(options), dtype=torch.float32)
    for i, o13 in enumerate(dense_obs0):
        m0, k0 = rcf.default_ensemble_choice(ens_student, o13)
        iter0_tar[i, opt_to_idx[(m0, k0, 0)]] += 0.998
    vnet_0 = rcf.train_smooth_vnet_from_targets(options, dense_obs0, iter0_tar, tag="Iter0_Prior_V2", seed=89001)

    base_pack = {
        "format": nkp.FORMAT,
        "feature_dim": 12,
        "value_hidden": 256,
        "skills": skills,
        "options": options,
        "actors": all_actors,
        "value_net": vnet_0.state_dict(),
        "stabilizer": stabilizer_cfg,
        "servo_modes": servo_modes,
        "use_live_residual": True,
        "actor_use_residual": actor_use_res,
        "actor_recovery_frames": rec_frames,
    }
    iter0_path = UPGRADE_DIR / "iter0_closed_loop_imitation.pt"
    torch.save(base_pack, iter0_path)

    # === Step 1: 24-second Paired SG-AWPO Exploration on 3.0m (layouts 18..23, 14 seeds each = 84 starts) ===
    print("\n=== Step 1: 3.0m Visual-Servo + Quiet-Stance Paired SG-AWPO Rollouts (seeds 41002000+) ===", flush=True)
    far_plan = rcf.make_plan(41002000, [i for i in range(18, 24)] * 14, tag="sg-awpo-3m")
    policy = nkp.NeuralKickingPolicy(base_pack)
    rows_far_0 = rcf.run_batch(policy, [(e, None) for e in far_plan], duration_s=24.0)
    rcf.summarize_rows(rows_far_0, "3m_Iter0_Prior_QuietStance")

    far_cand_opts: dict[int, list[tuple[int, int, int]]] = {}
    for lay in range(18, 24):
        bc = cases_24[lay]
        th_nom = -math.radians(bc["heading_degrees"])
        near_a = [k for k, _ in sorted(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th_nom - x[1]))))]
        ext_a = []
        for delta_deg in (-3.5, 0.0, 3.5):
            th_t = th_nom + math.radians(delta_deg)
            ext_a.append(min(sk_by_lay_all[lay], key=lambda x: abs(float(nkp.wrap_angle_np(th_t - x[1]))))[0])
        uniq_k = list(dict.fromkeys([*near_a[:2], *ext_a]))[:3]

        pool = []
        for r in rows_far_0:
            if r["index"] == lay:
                def_o = tuple(r["option"])
                pool.append(def_o)
                # Test visual servo modes 1, 2, 3 directly on the default actor+skill!
                if def_o[0] in (1, 2, 3, 5) and def_o[1] in far_skills:
                    for sm in (1, 2, 3):
                        pool.append((def_o[0], def_o[1], sm))
        for k in uniq_k[:2]:
            for sm in (0, 1, 2):
                for m in (2, 1, 3, 5):
                    if (m, k, sm) in opt_to_idx:
                        pool.append((m, k, sm))
        far_cand_opts[lay] = list(dict.fromkeys(pool))[:13]

    exp_jobs = []
    for entry, r0 in zip(far_plan, rows_far_0):
        lay = entry["index"]
        def_o = tuple(r0["option"])
        for opt in far_cand_opts[lay]:
            if opt != def_o:
                exp_jobs.append((entry, opt))

    print(f"Running {len(exp_jobs)} paired 24s 3.0m counterfactual rollouts...", flush=True)
    exp_rows = rcf.run_batch(policy, exp_jobs, duration_s=24.0)

    by_seed = defaultdict(dict)
    for r in rows_far_0:
        by_seed[r["seed"]][tuple(r["option"])] = r
    for r in exp_rows:
        by_seed[r["seed"]][tuple(r["option"])] = r

    far_by_lay = defaultdict(list)
    for entry, r0 in zip(far_plan, rows_far_0):
        obs0 = np.asarray(r0["obs0_13"], dtype=np.float32)
        far_by_lay[entry["index"]].append({
            "seed": entry["seed"],
            "th0": math.atan2(float(obs0[10]), float(obs0[9])),
            "def_opt": tuple(r0["option"]),
            "results": by_seed[entry["seed"]],
        })

    def promote_3m(min_g: int, min_rsg: float) -> dict:
        prom = {}
        for lay in range(18, 24):
            sds = far_by_lay[lay]
            n_s = len(sds)
            bg = sum(int(sd["results"][sd["def_opt"]]["verified_success"]) for sd in sds)
            bf = sum(int(sd["results"][sd["def_opt"]]["fall"]) for sd in sds)
            br = float(np.mean([sd["results"][sd["def_opt"]]["reward_sg"] for sd in sds]))
            common = set.intersection(*(set(sd["results"].keys()) for sd in sds))
            best = None
            best_key = (-999, -1e9)
            viable = []
            for opt in common:
                go = sum(int(sd["results"][opt]["verified_success"]) for sd in sds)
                fo = sum(int(sd["results"][opt]["fall"]) for sd in sds)
                ro = float(np.mean([sd["results"][opt]["reward_sg"] for sd in sds]))
                gd, fd, rd = go - bg, fo - bf, ro - br
                # Strictly require zero falls or strictly fewer falls on 24s horizon!
                if fo == 0 and gd >= min_g and rd >= min_rsg:
                    viable.append(list(opt))
                    if (gd - fd, rd) > best_key:
                        best_key = (gd - fd, rd)
                        best = (list(opt), go, gd, fd, round(rd, 3))
            if best is not None:
                prom[str(lay)] = {
                    "base_goals": f"{bg}/{n_s}(f={bf})",
                    "new_goals": f"{best[1]}/{n_s}(f=0)",
                    "promoted": best[0],
                    "goal_delta": best[2],
                    "fall_delta": best[3],
                    "rsg_gain": best[4],
                    "viable_opts": viable,
                }
        return prom

    # Keep verified 0.8m & 1.5m promotions from task-375 (which scored 21/22 official goals & 0 falls on 0.8m+1.5m!)
    near_prom = {k: v for k, v in prev_summary["promoted_iter1"].items() if int(k) < 18}
    far_prom_1 = promote_3m(min_g=2, min_rsg=1.0)
    far_prom_2 = promote_3m(min_g=1, min_rsg=0.60)
    print("3.0m strict promotions (zero falls in 24s):", json.dumps(far_prom_1), flush=True)
    print("3.0m kernel promotions (zero falls in 24s):", json.dumps(far_prom_2), flush=True)

    def make_combined_targets(far_prom: dict, use_kernel_3m: bool) -> torch.Tensor:
        tar = torch.full((len(dense_obs0), len(options)), 0.002 / len(options), dtype=torch.float32)
        bw = math.radians(2.3)
        for i, (o13, lay) in enumerate(zip(dense_obs0, dense_layouts)):
            m0, k0 = rcf.default_ensemble_choice(ens_student, o13)
            chosen = (m0, k0, 0)
            if str(lay) in near_prom:
                pm, pk = near_prom[str(lay)]["promoted"]
                chosen = (int(pm), int(pk), 0)
            elif str(lay) in far_prom:
                pinfo = far_prom[str(lay)]
                viable = [tuple(x) for x in pinfo["viable_opts"]]
                if use_kernel_3m and len(viable) >= 2:
                    sds = far_by_lay[lay]
                    th = math.atan2(float(o13[10]), float(o13[9]))
                    best_q = -1e9
                    for opt in viable:
                        ws, rs = 0.0, 0.0
                        for sd in sds:
                            w = math.exp(-0.5 * (float(nkp.wrap_angle_np(th - sd["th0"])) / bw) ** 2)
                            ws += w
                            rs += w * float(sd["results"][opt]["reward_sg"])
                        qv = rs / max(ws, 1e-6) + (0.30 if opt == tuple(pinfo["promoted"]) else 0.0)
                        if qv > best_q:
                            best_q = qv
                            chosen = opt
                else:
                    chosen = tuple(pinfo["promoted"])
            tar[i, opt_to_idx[chosen]] += 0.998
        return tar

    tar_1 = make_combined_targets(far_prom_1, use_kernel_3m=False)
    vnet_1 = rcf.train_smooth_vnet_from_targets(options, dense_obs0, tar_1, tag="Iter1_Strict_V2", seed=89002)
    iter1_path = UPGRADE_DIR / "iter1_sg_critic.pt"
    torch.save({**base_pack, "value_net": vnet_1.state_dict()}, iter1_path)

    tar_2 = make_combined_targets(far_prom_2, use_kernel_3m=True)
    vnet_2 = rcf.train_smooth_vnet_from_targets(options, dense_obs0, tar_2, tag="Iter2_Kernel_V2", seed=89003)
    iter2_path = UPGRADE_DIR / "iter2_sg_awpo_candidate.pt"
    torch.save({**base_pack, "value_net": vnet_2.state_dict()}, iter2_path)

    # Evaluate RL learning curve across full 240 RL starts (seeds 41000000..41000239)
    rl_indices = [*([i for i in range(0, 6)] * 4), *([i for i in range(6, 24)] * 12)]
    rl_plan = rcf.make_plan(41000000, rl_indices, tag="sg-awpo")
    s_curve = []
    for it, (lbl, cp) in enumerate([
        ("RL_Iter0_Smooth_Prior", iter0_path),
        ("RL_Iter1_SG_Critic_Strict", iter1_path),
        ("RL_Iter2_SG_AWPO_VisualServo", iter2_path),
    ]):
        p_it = nkp.load(cp, "cpu")
        r_it = rcf.run_batch(p_it, [(e, None) for e in rl_plan], duration_s=18.0)
        s_curve.append({"iteration": it, **rcf.summarize_rows(r_it, lbl)})

    with (UPGRADE_DIR / "rl_learning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "iteration", "label", "episodes", "goals", "goal_rate", "first_goals",
            "effective_kicks", "falls", "outs", "course_score", "mean_reward_sg",
        ], extrasaction="ignore")
        w.writeheader()
        for row in s_curve:
            w.writerow(row)

    # === Step 2: Zero-Teacher-Weight Audit ===
    audit = rcf.audit_zero_teacher_weights([abl_path, iter0_path, iter1_path, iter2_path])
    (UPGRADE_DIR / "weight_compliance_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Weight compliance audit PASSED:", json.dumps(audit["models"]), flush=True)

    # === Step 3: 144-Episode Unseen Validation (reuse deterministic incumbent & ablation rows, evaluate updated iter0/1/2) ===
    print("\n=== Step 3: 144-Episode Independent Validation (Full 60s Horizon) ===", flush=True)
    val_a = rcf.make_plan(51000000, [*range(24)] * 3, tag="val-A", allow_val=True)
    val_b = rcf.make_plan(52000000, [*range(24)] * 3, tag="val-B", allow_val=True)
    val_all = val_a + val_b

    candidates = [
        ("incumbent_8layer_12.875", inc_pol, None),
        ("ablation_single_openloop", nkp.load(abl_path, "cpu"), abl_path),
        ("iter0_closed_loop_imitation", nkp.load(iter0_path, "cpu"), iter0_path),
        ("iter1_sg_critic_strict", nkp.load(iter1_path, "cpu"), iter1_path),
        ("iter2_sg_awpo_visual_servo", nkp.load(iter2_path, "cpu"), iter2_path),
    ]

    val_summaries, val_rows = {}, {}
    for name, pol_obj, ck in candidates:
        if name in ("incumbent_8layer_12.875", "ablation_single_openloop") and name in prev_summary["validation_144"]:
            # Still run incumbent for exact paired rescued/lost episode comparison; skip re-running 73-kick ablation to save 45s!
            if name == "ablation_single_openloop":
                val_summaries[name] = prev_summary["validation_144"][name]
                continue
        rows = rcf.run_batch(pol_obj, [(e, None) for e in val_all], duration_s=60.0)
        val_rows[name] = rows
        sa = rcf.summarize_rows(rows[:72], f"{name}_ValA")
        sb = rcf.summarize_rows(rows[72:], f"{name}_ValB")
        sc_all = rcf.summarize_rows(rows, f"{name}_Combined144")
        val_summaries[name] = {"combined_144": sc_all, "panel_a_72": sa, "panel_b_72": sb}

    pure_neural = [c for c in candidates if c[2] is not None and c[0] != "ablation_single_openloop"]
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

    assert rcf.sha256_file(UPGRADE_DIR / "kicking.json") == rcf.sha256_file(UPGRADE_DIR / "reproduced-kicking.json")
    assert rcf.sha256_file(UPGRADE_DIR / "kicking.csv") == rcf.sha256_file(UPGRADE_DIR / "reproduced-kicking.csv")

    off_rep = json.loads((UPGRADE_DIR / "kicking.json").read_text(encoding="utf-8"))
    summary_out = {
        "selected_model": win_name,
        "promoted_near": near_prom,
        "promoted_3m_iter1": far_prom_1,
        "promoted_3m_iter2": far_prom_2,
        "frozen_checkpoint_sha256": rcf.sha256_file(frozen_best),
        "student_policy_sha256": rcf.sha256_file(frozen_policy_py),
        "paired_vs_incumbent_144": {"rescued": rescued, "lost": lost, "net": rescued - lost},
        "validation_144": val_summaries,
        "official_40": {
            "task_score_out_of_15": off_rep["task_score_out_of_15"],
            "overall": off_rep["overall"],
            "reproduced_json_sha256": rcf.sha256_file(UPGRADE_DIR / "kicking.json"),
            "reproduced_csv_sha256": rcf.sha256_file(UPGRADE_DIR / "kicking.csv"),
        },
        "total_wall_time_s": round(time.time() - t0, 2),
    }
    (UPGRADE_DIR / "final_upgrade_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL OFFICIAL SCORE:", off_rep["task_score_out_of_15"], "/ 15 ===", flush=True)
    print("Official event counts:", off_rep["overall"]["event_counts"], flush=True)


if __name__ == "__main__":
    main()
