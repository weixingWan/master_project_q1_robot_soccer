"""Kicking v4 student: PR #10 ApproachStudent (39/40, 0 falls) + Layout-22 (3.0m, +60 deg)
return-kernel selector informed by v3 SG-AWPO zero-fall far-skill search.

Outside the Layout-22 start region (`scaled_distance > 9.0`), behavior is 100% identical
to `q1-kicking-39-dec09/approach_student.py` (39/40, 14.71875/15, 0 falls).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
_BASE_DIR = (_REPO_ROOT / "q1-kicking-39-dec09").resolve()
_BASE_STR = str(_BASE_DIR)

# Guarantee `q1-kicking-39-dec09/student_policy.py` (which implements `phase_schedule`
# and `adapt_selected_option`) is ALWAYS imported ahead of repo-root `student_policy.py`
# even when `python -m course_evaluation` is launched from `$REPO_ROOT`.
while _BASE_STR in sys.path:
    sys.path.remove(_BASE_STR)
sys.path.insert(0, _BASE_STR)
for _mod_name in ("student_policy", "refined_student", "phase_student", "approach_student"):
    _loaded = sys.modules.get(_mod_name)
    if _loaded is not None:
        _src = getattr(_loaded, "__file__", None)
        if _src is None or Path(_src).resolve().parent != _BASE_DIR:
            sys.modules.pop(_mod_name, None)

import student_policy as _sp_check  # noqa: E402
assert Path(_sp_check.__file__).resolve().parent == _BASE_DIR, (
    f"Shadowed student_policy imported from {_sp_check.__file__}; expected under {_BASE_DIR}"
)

from approach_student import ApproachStudent  # noqa: E402
from refined_student import SCALES, angle_delta, start_features  # noqa: E402


class KickingV4Student(ApproachStudent):
    def __init__(self, pack: dict, device: str = "cpu"):
        super().__init__(pack, device)
        self.probe_clear_phase: bool = False
        fitted = pack.get("l22_replacement")
        self.l22_model = None
        if fitted is not None:
            self.l22_model = {
                "center": np.asarray(fitted["center"], dtype=np.float64),
                "features": np.asarray(fitted["features"], dtype=np.float64),
                "gains": np.asarray(fitted["gains"], dtype=np.float64),
                "options": [tuple(o) for o in fitted["options"]],
                "scales": np.asarray(fitted.get("scales", SCALES), dtype=np.float64),
                "prior": float(fitted.get("prior", 4.0)),
                "threshold": float(fitted.get("threshold", 0.08)),
            }

    def adapt_selected_option(self, option, obs):
        if self.probe_option is not None:
            if self.probe_clear_phase:
                self.phase_schedule = None
            return self.probe_option

        option = super().adapt_selected_option(option, obs)
        if self.l22_model is None:
            return option

        m = self.l22_model
        state = start_features(obs[9:13])
        c_res = state - m["center"]
        c_res[2] = float(angle_delta(c_res[2]))
        if float(np.square(c_res / SCALES).sum()) > 9.0:
            return option

        residual = state - m["features"]
        residual[:, 2] = angle_delta(residual[:, 2])
        dist_sq = np.square(residual / m["scales"]).sum(axis=1)
        if float(dist_sq.min()) > 9.0:
            return option

        weights = np.exp(-0.5 * dist_sq)
        values = (weights @ m["gains"]) / (weights.sum() + m["prior"])
        winner = int(values.argmax())
        if float(values[winner]) > m["threshold"]:
            opt = m["options"][winner]
            if len(opt) >= 5 and bool(opt[4]):
                self.phase_schedule = None
            return (int(opt[0]), int(opt[1]), int(opt[2]), int(opt[3]))
        return option


def load(checkpoint: Path | str, device: str = "cpu") -> KickingV4Student:
    pack = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
    return KickingV4Student(pack, device=device)
