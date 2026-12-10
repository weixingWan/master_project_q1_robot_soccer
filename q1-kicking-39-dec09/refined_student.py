"""PR #9 student with a return model fitted on new simulated approach starts."""
import numpy as np
import torch

import student_policy
from motion_choice import motion_choice

POSITION_SCALE = 0.10
HEADING_SCALE = np.deg2rad(2.5)
SCALES = np.array([POSITION_SCALE, POSITION_SCALE, HEADING_SCALE])

def start_features(cues):
    gx, gy, cosine, sine = cues
    return np.array([cosine*gx-sine*gy, sine*gx+cosine*gy, np.arctan2(gy,gx)])

def angle_delta(delta):
    return np.arctan2(np.sin(delta), np.cos(delta))

class RefinedStudent(student_policy.NeuralKickingPolicy):
    def __init__(self, pack, device):
        super().__init__(pack, device)
        self.refinements = [
            (
                np.asarray(row["center"]),
                np.asarray(row["features"]),
                np.asarray(row["gains"]),
                row["modes"],
            )
            for row in pack["start_return_model"]
        ]
        self.centers = np.array([entry[0] for entry in self.refinements])

    @torch.inference_mode()
    def act(self, observation):
        if self.frame == 0:
            self.forced_option = None
            obs = observation["observation"]
            state = start_features(obs[9:13])
            distances = state - self.centers
            distances[:, 2] = angle_delta(distances[:, 2])
            distance_squared = np.square(distances / SCALES).sum(axis=1)
            closest = int(distance_squared.argmin())
            # Reuse the original value network outside the sampled starting regions.
            if distance_squared[closest] <= 9.0:
                _, features, gains, modes = self.refinements[closest]
                residual = state - features
                residual[:, 2] = angle_delta(residual[:, 2])
                weights = np.exp(-0.5*np.square(residual/SCALES).sum(axis=1))
                estimates = (weights @ gains)/(weights.sum() + 3.0)
                winner = int(estimates.argmax())
                if estimates[winner] > .07:
                    self.forced_option = motion_choice(self, obs, modes[winner])
        return super().act(observation)

def load(checkpoint, device="cpu"):
    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return RefinedStudent(pack, device)
