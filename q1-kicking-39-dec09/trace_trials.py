"""Observe approach, contact and ball flight without altering course evaluation."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M, DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import KICKING_DURATION_S, _kicking_episode
from evaluate_q1 import fixed_cases, foot_gap, has_foot_contact
from expert.control import BoundedSoccerPlayer
from phase_student import load
from student_policy import estimate_ball_body

CASES = fixed_cases()

class TracePlayer(BoundedSoccerPlayer):
    def __init__(self, policy):
        super().__init__(seed=42, reset_mode="default", policy=torch.nn.Identity())
        self.student = policy
        self.policy = self.act
        self.foot_bodies = [self.model.body(name).id for name in self.cfg["asset"]["foot_names"]]
        self.foot_geoms = {i for i in range(self.model.ngeom)
                           if self.model.geom_contype[i] and self.model.geom_bodyid[i] in self.foot_bodies}
        self.ball_geom = self.model.geom("soccer_ball").id

    def begin(self,seed):
        self.student.reset(seed)
        self.contact_starts = []
        self.ticks = []
        self.closest = None
        self.last_contact_step = None
        self.flight = {}
        self.final_ball = None

    def act(self, observation, history):
        self.obs = observation[0].numpy()
        self.history_for_vision = history[0].numpy()
        action = self.student.act(dict(observation=self.obs, history=self.history_for_vision))
        return torch.from_numpy(action).unsqueeze(0)

    def step(self, auto_reset=True):
        return super().step(auto_reset=auto_reset, on_physics=self.trace)

    def trace(self):
        step = self.physics_steps
        dt = self.model.opt.timestep
        time = step*dt
        ball = self.data.qpos[self.ball_addr:self.ball_addr+2]
        if has_foot_contact(self, self.foot_geoms, self.ball_geom):
            if self.last_contact_step is None or (step-self.last_contact_step)*dt > .10:
                self.contact_starts.append(step)
            self.last_contact_step = step

        if self.contact_starts:
            elapsed = (step-self.contact_starts[0])*dt
            for offset in (.08,.16,.30):
                tag=str(offset)
                if tag not in self.flight and abs(offset-elapsed)<dt/2:
                    velocity = self.data.qvel[self.ball_vel_addr:self.ball_vel_addr+2]
                    goal = np.array([7.,0.])-ball
                    cross = goal[0]*velocity[1]-goal[1]*velocity[0]
                    speed = np.linalg.norm(velocity)
                    heading = math.degrees(math.atan2(cross,float(goal @ velocity))) if speed>.05 else None
                    goal_line_y = float(ball[1]+(7.-ball[0])*velocity[1]/velocity[0]) if velocity[0]>.05 else None
                    self.flight[tag] = dict(heading_error_deg=heading, speed_mps=float(speed),
                                            projected_goal_line_y_m=goal_line_y)
        if step % self.decimation != 0:
            return
        self.final_ball = ball.tolist()
        gap = foot_gap(self)
        if gap>.5 and not self.ticks:
            return
        root = self.data.qpos[self.root_addr:self.root_addr+3]
        frame = dict(t=time, gap_m=gap, tilt_deg=math.degrees(math.asin(min(1.,np.linalg.norm(self.obs[:2])))),
                     root_z_m=float(root[2]), ball_xy=ball.tolist(), feet_xy=self.data.xpos[self.foot_bodies,:2].tolist())
        if gap<.5:
            estimate = estimate_ball_body(self.history_for_vision)
            if estimate is not None:
                cosine,sine=self.obs[11:13]
                x,y=ball-root[:2]
                actual=np.array([cosine*x+sine*y,-sine*x+cosine*y])
                frame["vision_error_m"]=(estimate-actual).tolist()
        if self.closest is None or frame["gap_m"]<self.closest["gap_m"]:
            self.closest=frame
        self.ticks.append(frame)
        if self.contact_starts and (step-self.contact_starts[0])*dt>2.:
            self.ticks.pop()

def sample(player,case,seed):
    player.begin(seed)
    rng=np.random.default_rng(seed)
    theta=rng.uniform(0,2*math.pi)
    radius=DEFAULT_POSITION_JITTER_M*math.sqrt(rng.random())
    plan=dict(seed=seed,case_id=f"diagnostic-{case}",
              position_offset_xy_m=[radius*math.cos(theta),radius*math.sin(theta)],
              yaw_offset_deg=rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))
    result=_kicking_episode(player,CASES[case],plan,duration_s=KICKING_DURATION_S)
    return dict(case=case,seed=seed,goal=result["verified_success"],end=result["terminal_cause"],
                touch=result["first_touch_s"],closest=player.closest,flight=player.flight,
                contact_clusters_s=[s*player.model.opt.timestep for s in player.contact_starts],
                final_ball=player.final_ball, option=player.student.chosen_option,ticks=player.ticks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--output",type=Path,default=Path("diagnostic.jsonl"))
    args=p.parse_args()
    torch.set_num_threads(1)
    player=TracePlayer(load("phase.pt"))
    with args.output.open("x") as out:
        for i in range(args.repeats):
            for case in (18,22):
                row=sample(player,case,10111000+24*i+case)
                print(json.dumps(row),file=out,flush=True)
                print(case,i+1,row["end"],row["touch"],flush=True)

if __name__=="__main__":
    main()
