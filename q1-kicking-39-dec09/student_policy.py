"""Self-contained neural policy for Q1 robot soccer kicking (q1_neural_kicking_v1).

All neural networks (SkillValueNet and ClosedLoopFeedbackActor heads) are
trained strictly from random initialization without any teacher/demonstration
model weights. High-level skill & actor selection is 100% neural network
inference over continuous initial-state Fourier features; low-level ankle/hip
posture damping provides continuous post-strike balance stabilization.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

FORMAT = "q1_neural_kicking_v1"
HISTORY_OFFSETS = (0, 1, 2, 4, 7, 12, 20, 32, 49)


def wrap_angle_np(angle: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def wrap_angle_torch(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def initial_state_features(obs: np.ndarray) -> torch.Tensor:
    """14-dim smooth band-limited initial-state features (harmonics 1..4 for fine within-layout angle resolution)."""
    obs = np.asarray(obs, dtype=np.float32)
    gx, gy, c, s = float(obs[9]), float(obs[10]), float(obs[11]), float(obs[12])
    world_gx = c * gx - s * gy
    world_gy = s * gx + c * gy
    dist = math.hypot(gx, gy)
    theta = math.atan2(gy, gx)
    return torch.tensor([
        theta,
        math.sin(theta),
        math.cos(theta),
        math.sin(2.0 * theta),
        math.cos(2.0 * theta),
        math.sin(3.0 * theta),
        math.cos(3.0 * theta),
        math.sin(4.0 * theta),
        math.cos(4.0 * theta),
        world_gx,
        world_gy,
        dist,
        c,
        s,
    ], dtype=torch.float32)


def initial_state_features_batch(obs: torch.Tensor) -> torch.Tensor:
    """Batch version of initial_state_features: obs shape [B, >=13] -> [B, 14]."""
    gx, gy, c, s = obs[:, 9], obs[:, 10], obs[:, 11], obs[:, 12]
    world_gx = c * gx - s * gy
    world_gy = s * gx + c * gy
    dist = torch.hypot(gx, gy)
    theta = torch.atan2(gy, gx)
    return torch.stack([
        theta,
        torch.sin(theta),
        torch.cos(theta),
        torch.sin(2.0 * theta),
        torch.cos(2.0 * theta),
        torch.sin(3.0 * theta),
        torch.cos(3.0 * theta),
        torch.sin(4.0 * theta),
        torch.cos(4.0 * theta),
        world_gx,
        world_gy,
        dist,
        c,
        s,
    ], dim=-1)


def estimate_ball_body(history: np.ndarray) -> np.ndarray | None:
    """Causal multi-frame delay-compensated ball position estimate in current body frame."""
    camera = history[0:20:2]
    pose = history[6:26:2]
    good = camera[:, 8] > 0.5
    if int(good.sum()) < 3:
        return None
    x, y = (camera[good, 6:8] - pose[good, 9:11]).T
    cosine, sine = pose[good, 11:13].T
    world = np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1)
    bx, by = np.median(world, axis=0)
    current = history[0]
    c, s = float(current[11]), float(current[12])
    return current[9:11] + np.asarray([c * bx + s * by, -s * bx + c * by], dtype=np.float32)


def compute_live_residual_np(
    obs: np.ndarray,
    history: np.ndarray,
    planned_cue: np.ndarray,
    ref_cue0: np.ndarray,
    obs0: np.ndarray,
    ref_ball_xy: np.ndarray | None,
    remaining: float,
) -> np.ndarray:
    """10-dim bounded causal sensory residual between live state and planned reference."""
    theta_live = math.atan2(float(obs[10]), float(obs[9]))
    theta_plan = math.atan2(float(planned_cue[4]), float(planned_cue[3]))
    theta_0 = math.atan2(float(obs0[10]), float(obs0[9]))
    theta_ref0 = math.atan2(float(ref_cue0[4]), float(ref_cue0[3]))

    yaw_live = math.atan2(float(obs[12]), float(obs[11]))
    yaw_0 = math.atan2(float(obs0[12]), float(obs0[11]))
    yaw_plan = math.atan2(float(planned_cue[6]), float(planned_cue[5]))
    yaw_ref0 = math.atan2(float(ref_cue0[6]), float(ref_cue0[5]))

    d_theta_t = float(np.clip(wrap_angle_np(theta_live - theta_plan), -0.25, 0.25)) / 0.10
    d_theta_0 = float(np.clip(wrap_angle_np(theta_0 - theta_ref0), -0.20, 0.20)) / 0.10
    d_yaw_drift = float(np.clip(wrap_angle_np((yaw_live - yaw_0) - (yaw_plan - yaw_ref0)), -0.25, 0.25)) / 0.10

    dist_live = math.hypot(float(obs[9]), float(obs[10]))
    dist_plan = math.hypot(float(planned_cue[3]), float(planned_cue[4]))
    d_dist = float(np.clip(dist_live - dist_plan, -0.60, 0.60)) / 0.25

    ball_est = estimate_ball_body(history)
    if (
        ball_est is not None
        and ref_ball_xy is not None
        and abs(float(ref_ball_xy[0])) < 10.0
        and float(np.linalg.norm(ball_est)) < 3.6
    ):
        vis = 1.0
        dbx = float(np.clip(ball_est[0] - float(ref_ball_xy[0]), -0.45, 0.45)) / 0.20
        dby = float(np.clip(ball_est[1] - float(ref_ball_xy[1]), -0.45, 0.45)) / 0.20
    else:
        vis = 0.0
        dbx = 0.0
        dby = 0.0

    rem_gate = float(np.clip(remaining / 50.0, 0.0, 1.0))
    mid_gate = float(np.clip(min(remaining / 25.0, 1.0), 0.0, 1.0))
    range_norm = float(np.clip((dist_live - 6.0) / 5.0, 0.0, 1.2))
    return np.array(
        [d_theta_t, d_theta_0, d_yaw_drift, d_dist, dbx, dby, vis, rem_gate, mid_gate, range_norm],
        dtype=np.float32,
    )


class SkillValueNet(nn.Module):
    """Residual MLP predicting expected physical strike return Q(s_0, option) over unified options."""

    def __init__(self, num_options: int, in_dim: int = 14, hidden: int = 320):
        super().__init__()
        self.in_dim = in_dim
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, num_options),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = (features[..., :self.in_dim] - self.mean) / self.std
        h = self.in_proj(x)
        h = h + self.res_block(h)
        return self.head(h)


class ClosedLoopFeedbackActor(nn.Module):
    """Randomly initialized residual tracking actor with closed-loop heading & camera ball residual branch."""

    def __init__(self, residual_dim: int = 10):
        super().__init__()
        self.register_buffer("offsets", torch.tensor(HISTORY_OFFSETS, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(79))
        self.register_buffer("std", torch.ones(79))
        self.encoder = nn.Sequential(
            nn.Linear(len(HISTORY_OFFSETS) * 79, 384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.SiLU(),
        )
        self.reference = nn.Sequential(
            nn.Linear(32, 224),
            nn.SiLU(),
            nn.Linear(224, 128),
            nn.SiLU(),
        )
        self.residual_encoder = nn.Sequential(
            nn.Linear(residual_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(256 + 128 + 64, 384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.SiLU(),
            nn.Linear(256, 22),
        )
        nn.init.normal_(self.decoder[-1].weight, std=0.0005)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(
        self,
        history: torch.Tensor,
        action: torch.Tensor,
        cues: torch.Tensor,
        remaining: torch.Tensor,
        frame: torch.Tensor,
        gain: torch.Tensor,
        live_residual: torch.Tensor,
    ) -> torch.Tensor:
        norm_hist = (history - self.mean) / self.std
        proprio = self.encoder(norm_hist.flatten(1))
        phase = frame[:, None].float() / 50.0
        rem = remaining[:, None].float() / 50.0
        params = torch.cat((action, cues, rem, phase, gain[:, None].float()), dim=1)
        planned = self.reference(params)
        res_feat = self.residual_encoder(live_residual)
        delta = self.decoder(torch.cat((proprio, planned, res_feat), dim=1))
        return action + delta


class NeuralKickingPolicy:
    """Unified runtime policy implementing reset(seed) and act(observation)."""

    def __init__(self, pack: dict, device: str = "cpu"):
        self.device = torch.device("cpu")
        self.skills = pack["skills"]
        self.options = [tuple(opt) for opt in pack["options"]]

        self.actors = nn.ModuleList([ClosedLoopFeedbackActor() for _ in pack["actors"]])
        for actor, state in zip(self.actors, pack["actors"], strict=True):
            actor.load_state_dict(state, strict=True)
            actor.eval().requires_grad_(False)

        self.value_net = SkillValueNet(
            len(self.options),
            in_dim=int(pack.get("feature_dim", 14)),
            hidden=int(pack.get("value_hidden", 320)),
        )
        self.value_net.load_state_dict(pack["value_net"], strict=True)
        self.value_net.eval().requires_grad_(False)

        self.actor_recovery_frames: list[int] = [
            int(x) for x in pack.get("actor_recovery_frames", [0] * len(self.actors))
        ]

        self.stabilizer_cfg = pack.get("stabilizer", {
            "short_len_threshold": 158,
            "mid_len_threshold": 186,
            "far_len_threshold": 242,
            "short_profile": [10.0, 0.72, 0.75, 0.65, 0.0, 0.095],
            "mid_profile": [-40.0, 0.98, 0.58, 0.50, 0.02, 0.090],
            "mid_far_profile": [-36.0, 0.96, 0.60, 0.52, 0.02, 0.092],
            "long_profile": [10.0, 0.70, 0.75, 0.65, 0.0, 0.095],
            "early_balance": {
                "short": [105.0, 0.24, 0.10, 0.25],
                "mid": None,
                "mid_far": None,
                "long": None,
            },
        })
        raw_servo = pack.get("servo_modes", {"1": [96.0, 0.45, 0.35], "2": [78.0, 0.70, 0.50]})
        self.servo_modes: dict[int, list[float]] = {int(k): [float(x) for x in v] for k, v in raw_servo.items()}
        raw_timing = pack.get("timing_modes", {
            "1": [60.0, 0.00, 0.45, 0.15],
            "2": [60.0, 0.035, 0.45, 0.25],
            "3": [60.0, -0.035, 0.45, 0.25],
            "4": [84.0, 0.055, 0.50, 0.35],
        })
        self.timing_modes: dict[int, list[float]] = {int(k): [float(x) for x in v] for k, v in raw_timing.items()}
        self.forced_option: tuple | None = None
        self.use_live_residual: bool = bool(pack.get("use_live_residual", True))
        default_actor_res = [self.use_live_residual] * len(self.actors)
        self.actor_use_residual: list[bool] = [bool(x) for x in pack.get("actor_use_residual", default_actor_res)]
        self.reset(0)

    def _landing_profile(self, skill_len: int) -> tuple[list[float], list[float] | None]:
        cfg = self.stabilizer_cfg
        eb_map = cfg.get("early_balance", {})
        if skill_len <= cfg["short_len_threshold"]:
            eb = eb_map.get("short", cfg.get("close_early_balance"))
            return cfg["short_profile"], eb
        if skill_len <= cfg["mid_len_threshold"]:
            return cfg["mid_profile"], eb_map.get("mid")
        if skill_len <= cfg.get("far_len_threshold", 242):
            return cfg.get("mid_far_profile", [-36.0, 0.96, 0.60, 0.52, 0.02, 0.092]), eb_map.get("mid_far")
        return cfg["long_profile"], eb_map.get("long")

    def reset(self, seed: int) -> None:
        self.seed = int(seed)
        self.frame = 0
        self.obs0: np.ndarray | None = None
        self.chosen_option: tuple | None = None
        self.active_actor_idx: int = 0
        self.active_servo_mode: int = 0
        self.active_timing_mode: int = 0
        self.phase: float | None = None
        self.active_actor: ClosedLoopFeedbackActor | None = None
        self.active_skill: dict | None = None
        self.landing_profile: list[float] | None = None
        self.early_balance_params: list[float] | None = None
        self.early_filtered = np.zeros(2, dtype=np.float32)
        self.landing_filtered = np.zeros(2, dtype=np.float32)
        self.landing_blend = 0.0
        self.last_raw_action = np.zeros(22, dtype=np.float32)

    @torch.inference_mode()
    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        obs = np.asarray(observation["observation"], dtype=np.float32)
        history = np.asarray(observation["history"], dtype=np.float32)

        if self.frame == 0:
            self.obs0 = obs.copy()
            if self.forced_option is not None:
                self.chosen_option = self.forced_option
            else:
                feat0 = initial_state_features(obs).unsqueeze(0)
                q_values = self.value_net(feat0)[0]
                best_idx = int(q_values.argmax().item())
                self.chosen_option = self.options[best_idx]
            adapt_option = getattr(self, "adapt_selected_option", None)
            if adapt_option is not None:
                self.chosen_option = adapt_option(self.chosen_option, obs)
            actor_idx = int(self.chosen_option[0])
            skill_idx = int(self.chosen_option[1])
            self.active_servo_mode = int(self.chosen_option[2]) if len(self.chosen_option) > 2 else 0
            self.active_timing_mode = int(self.chosen_option[3]) if len(self.chosen_option) > 3 else 0
            self.active_actor_idx = actor_idx
            self.active_actor = self.actors[actor_idx]
            self.active_skill = self.skills[skill_idx]
            self.landing_profile, self.early_balance_params = self._landing_profile(len(self.active_skill["u"]))

        frame = self.frame
        self.frame += 1
        skill = self.active_skill
        actor = self.active_actor
        u_seq: torch.Tensor = skill["u"]
        cues_seq: torch.Tensor = skill["cues"]
        skill_len = len(u_seq)
        offsets = actor.offsets
        hist_t = torch.from_numpy(history)
        selected = hist_t[offsets].clone()
        fade = float(skill.get("fade", 20.0))
        gain = float(skill.get("gain", 0.85))

        phase_schedule = getattr(self, "phase_schedule", None)
        use_timing = phase_schedule is not None or (
            self.active_timing_mode in self.timing_modes
            and frame >= self.timing_modes[self.active_timing_mode][0]
        )
        if use_timing:
            t_start, rate_bias, slow, live_pose = self.timing_modes.get(
                self.active_timing_mode, (0., 0., 0., 0.))
            if self.phase is None:
                self.phase = float(frame)
            phase_now = self.phase
            pitch_roll = float(math.hypot(float(obs[0]), float(obs[1])))
            t_end = min(float(skill_len - 16), 244.0)
            t_win = min(1.0, max(0.0, (frame - t_start + 1.0) / 18.0), max(0.0, (t_end - frame) / 22.0))
            rate = float(np.clip(1.0 + t_win * (rate_bias - slow * max(0.0, pitch_roll - 0.12)), 0.75, 1.16))
            if phase_schedule is not None:
                rate *= phase_schedule.rate(phase_now, pitch_roll)
            self.phase = phase_now + rate

            remaining = float(skill_len) - phase_now
            pos = (min(phase_now, float(skill_len - 1)) - offsets.to(dtype=torch.float32)).clamp_min(0.0)
            idx0 = pos.long()
            idx1 = (idx0 + 1).clamp_max(skill_len - 1)
            frac = (pos - idx0.float()).unsqueeze(1)
            planned_cues = cues_seq[idx0].lerp(cues_seq[idx1], frac)
            i0 = int(idx0[0].item())
            i1 = int(idx1[0].item())
            ref_raw = u_seq[i0].lerp(u_seq[i1], float(pos[0].item() - i0))
            ref_scale = min(1.0, max(0.0, remaining / max(1.0, fade)))
            ref_action = ref_raw * ref_scale
            if live_pose > 0.0 and t_win > 0.0:
                planned_cues[:, 3:7] = planned_cues[:, 3:7].lerp(hist_t[offsets, 9:13], float(live_pose * t_win))
            cue_now = planned_cues[0]
            index = i0
            phase_arg = float(phase_now)
        else:
            index = min(frame, skill_len - 1)
            remaining = float(skill_len - frame)
            tick_idx = (torch.tensor(index, dtype=torch.long) - offsets).clamp_min(0)
            planned_cues = cues_seq[tick_idx].clone()
            cue_now = cues_seq[index]
            ref_scale = min(1.0, max(0.0, remaining / max(1.0, fade)))
            ref_action = u_seq[index] * ref_scale
            phase_arg = float(frame)

        if self.active_servo_mode in self.servo_modes and phase_arg < skill_len:
            s_start, b_gain, p_gain = self.servo_modes[self.active_servo_mode]
            if phase_arg >= s_start:
                ball_est = estimate_ball_body(history)
                env_w = min(1.0, (phase_arg - s_start + 1.0) / 15.0, max(0.0, (skill_len - 22.0 - phase_arg) / 22.0))
                if ball_est is not None and env_w > 0.0:
                    delta_b = torch.from_numpy(ball_est) - planned_cues[0, :2]
                    if float(np.linalg.norm(ball_est)) < 2.2:
                        planned_cues[:, :2] += (env_w * b_gain) * delta_b.clamp(-0.6, 0.6) * (
                            1.0 - offsets[:, None].float() / 60.0
                        )
                    planned_cues[:, 3:7] = planned_cues[:, 3:7].lerp(hist_t[offsets, 9:13], env_w * p_gain)
                    cue_now = planned_cues[0]

        selected[:, 6:13] = planned_cues

        use_res_now = self.use_live_residual and self.actor_use_residual[self.active_actor_idx]
        if use_res_now and remaining > -20:
            ref_ball_seq = skill.get("ref_ball")
            ref_ball_xy = ref_ball_seq[index].numpy() if ref_ball_seq is not None else None
            res_np = compute_live_residual_np(
                obs=obs,
                history=history,
                planned_cue=cues_seq[index].numpy(),
                ref_cue0=cues_seq[0].numpy(),
                obs0=self.obs0,
                ref_ball_xy=ref_ball_xy,
                remaining=float(remaining),
            )
            live_res = torch.from_numpy(res_np).unsqueeze(0)
        else:
            live_res = torch.zeros((1, 10), dtype=torch.float32)

        rec_frames = self.actor_recovery_frames[self.active_actor_idx]
        if rec_frames > 0 and remaining <= 0.0:
            elapsed = 1.0 - remaining
            raw_action = self.last_raw_action * float(max(0.0, 1.0 - elapsed / rec_frames))
        else:
            raw_action = actor(
                selected.unsqueeze(0),
                ref_action.unsqueeze(0),
                cue_now.unsqueeze(0),
                torch.tensor([remaining], dtype=torch.float32),
                torch.tensor([phase_arg], dtype=torch.float32),
                torch.tensor([gain], dtype=torch.float32),
                live_res,
            )[0].clamp(-1.0, 1.0).numpy()
            if rec_frames > 0:
                self.last_raw_action = raw_action.copy()

        # Continuous low-level IMU posture stabilization (Q9 compliant)
        action = raw_action.copy()
        if self.early_balance_params is not None:
            eb_start, eb_ang, eb_vel, eb_hip = self.early_balance_params
            eb_ramp = min(1.0, max(0.0, (self.frame - eb_start) / 20.0))
            if eb_ramp > 0.0:
                tilt = np.asarray((obs[0], -obs[1]), dtype=np.float32)
                rate = np.asarray((obs[4], obs[3]), dtype=np.float32)
                target = np.clip(eb_ang * tilt + eb_vel * rate, -0.075, 0.075)
                self.early_filtered += 0.35 * (target - self.early_filtered)
                ep, er = self.early_filtered * eb_ramp
                corr = np.array([ep, er, ep, er], dtype=np.float32)
                action[[4, 5, 10, 11]] += corr
                action[[0, 1, 6, 7]] -= eb_hip * corr
                action = np.clip(action, -1.0, 1.0)

        lead, blend, pitch_gain, roll_gain, knee, damping = self.landing_profile
        ramp = min(1.0, max(0.0, (lead - remaining) / 18.0))
        if ramp <= 0.0:
            return np.asarray(action, dtype=np.float32)

        tilt = np.array([obs[0], -obs[1]], dtype=np.float32)
        rate = np.array([obs[4], obs[3]], dtype=np.float32)
        signal = np.clip(tilt * [pitch_gain, roll_gain] + damping * rate, -0.18, 0.18)
        self.landing_filtered += 0.35 * (signal - self.landing_filtered)
        p, r = ramp * self.landing_filtered

        eff_blend = blend
        if skill_len > self.stabilizer_cfg.get("far_len_threshold", 242) and remaining < -45:
            quiet = min(1.0, (-remaining - 45.0) / 40.0)
            eff_blend = blend + (0.98 - blend) * quiet
        target_blend = eff_blend * min(1.0, max(0.0, (lead - remaining - 5.0) / 38.0))
        self.landing_blend += 0.18 * (target_blend - self.landing_blend)

        output = action.copy()
        output[:14] *= 1.0 - self.landing_blend
        output[14:] *= 1.0 - 0.65 * self.landing_blend
        output[[0, 3, 4, 6, 9, 10]] += np.asarray(
            [
                -0.38 * p - knee * ramp,
                2.0 * knee * ramp,
                p - knee * ramp,
                -0.38 * p - knee * ramp,
                2.0 * knee * ramp,
                p - knee * ramp,
            ],
            dtype=np.float32,
        )
        output[[1, 5, 7, 11]] += np.asarray([-0.45 * r, r, -0.45 * r, r], dtype=np.float32)
        return np.clip(output, -1.0, 1.0).astype(np.float32)


def load(checkpoint: Path | str | None, device: str = "cpu") -> NeuralKickingPolicy:
    if checkpoint is None:
        raise ValueError("Kicking policy requires --checkpoint")
    pack = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if pack.get("format") != FORMAT:
        raise ValueError(f"Expected checkpoint format {FORMAT!r}, got {pack.get('format')!r}")
    return NeuralKickingPolicy(pack, device=device)
