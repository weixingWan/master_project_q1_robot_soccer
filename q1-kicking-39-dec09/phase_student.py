"""Frozen student with a rollout-fitted choice of turn schedule."""
import numpy as np
import torch
from refined_student import RefinedStudent, SCALES, angle_delta, start_features
from phase_timing import SCHEDULES

class PhaseStudent(RefinedStudent):
    def __init__(self, pack, device):
        super().__init__(pack, device)
        self.schedule_models = pack["turn_schedule_model"]
        self.schedule_centers = np.asarray([row["center"] for row in self.schedule_models])

    @torch.inference_mode()
    def act(self, observation):
        if self.frame == 0:
            state = start_features(observation["observation"][9:13])
            distances = state - self.schedule_centers
            distances[:, 2] = angle_delta(distances[:, 2])
            scaled_distances = np.square(distances / SCALES).sum(axis=1)
            region = int(scaled_distances.argmin())
            self.phase_schedule = None
            if scaled_distances[region] <= 9.0:
                model = self.schedule_models[region]
                residual = state - np.asarray(model["features"])
                residual[:, 2] = angle_delta(residual[:, 2])
                weights = np.exp(-.5*np.square(residual/SCALES).sum(axis=1))
                gain = weights @ np.asarray(model["gains"]) / (weights.sum() + 4.)
                best = int(gain.argmax())
                if gain[best] > .08:
                    self.phase_schedule = SCHEDULES[model["modes"][best]]
        return super().act(observation)

def load(checkpoint, device="cpu"):
    pack = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return PhaseStudent(pack, device)
