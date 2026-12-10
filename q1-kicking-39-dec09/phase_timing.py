"""Time-warp learned turns smoothly while keeping the same reference motion."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ApproachSchedule:
    turn_end: float
    turn_rate: float
    in_motion_damping: float = 0.

    def rate(self, phase, tilt):
        blend = max(0., min(1., (self.turn_end + 12. - phase) / 12.))
        tilt_excess = max(0., tilt - .10)
        return max(.62, 1. + blend * (self.turn_rate - 1. - self.in_motion_damping * tilt_excess))

SCHEDULES = {
    "turn-short": ApproachSchedule(28., .91),
    "turn-mild": ApproachSchedule(50., .93),
    "turn-slow": ApproachSchedule(50., .84),
    "turn-fast": ApproachSchedule(46., 1.07),
    "turn-adaptive": ApproachSchedule(63., .97, .85),
    "approach-adaptive": ApproachSchedule(125., .99, .60),
}
