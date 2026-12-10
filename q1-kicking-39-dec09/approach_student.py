"""Substitute a reference motion using paired return estimates for the unstable approach."""
import numpy as np
import torch

from phase_student import PhaseStudent
from refined_student import SCALES, angle_delta, start_features

UNSTABLE_MOTION = 54
OPTIONS = {
    "stable-31": (2,31,0,0),
    "visual-31": (2,31,2,0),
    "turn-15": (1,15,0,0),
    "turn-37": (2,37,0,0),
    "actor-54": (3,54,0,0),
}

class ApproachStudent(PhaseStudent):
    def __init__(self, pack, device):
        super().__init__(pack,device)
        self.probe_option = None
        fitted = pack.get("approach_replacement")
        self.approach_model = None
        if fitted is not None:
            self.approach_model = (
                np.asarray(fitted["features"]), np.asarray(fitted["gains"]),
                fitted["options"])

    def adapt_selected_option(self, option, obs):
        if self.probe_option is not None:
            return self.probe_option
        if option[1] != UNSTABLE_MOTION or self.approach_model is None:
            return option
        features,gains,options = self.approach_model
        residual = start_features(obs[9:13]) - features
        residual[:,2] = angle_delta(residual[:,2])
        distance = np.square(residual/SCALES).sum(axis=1)
        if distance.min() > 9.:
            return option
        weights = np.exp(-.5*distance)
        values = (weights @ gains)/(weights.sum()+4.)
        winner = int(values.argmax())
        return OPTIONS[options[winner]] if values[winner]>.08 else option

def load(checkpoint,device="cpu"):
    pack = torch.load(checkpoint,weights_only=True,map_location="cpu")
    return ApproachStudent(pack,device)
