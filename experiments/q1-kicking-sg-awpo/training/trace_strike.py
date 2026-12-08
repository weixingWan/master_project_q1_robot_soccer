"""Read MuJoCo measurements without modifying controls, state, or the sensor RNG."""

from math import atan2, degrees

import numpy as np


class StrikeTrace:
    def __init__(self, player):
        self.player = player
        self.ball = player.model.geom('soccer_ball').id
        self.feet = {player.model.body(name).id: name.split('_')[0]
                     for name in player.cfg['asset']['foot_names']}
        self.knees = {player.model.body(f'{side}_knee_link').id for side in ('left', 'right')}
        self.bodies = player.model.geom_bodyid
        self.dt = player.model.opt.timestep
        self.gap = round(.10 / self.dt)
        self.release_count = round(.04 / self.dt)
        self.first_sight = None
        self.first_knee = None
        self.last_foot = None
        self.bouts = 0
        self.first_contact = None
        self.release = []
        self.planted = {}
        self.previous_ball = None
        self.crossing = None
        self.closest_body_distance = float('inf')
        self.observed_frames = 0
        self.post_strike_min_height = None

    def control(self, observation):
        now = self.player.physics_steps * self.dt
        if observation[8] > .5 and self.first_sight is None:
            self.first_sight = now
        data = self.player.data
        ball = data.qpos[self.player.ball_addr:self.player.ball_addr + 2]
        base = data.qpos[self.player.root_addr:self.player.root_addr + 3]
        if self.previous_ball is None:
            self.previous_ball = ball.copy()
        self.closest_body_distance = min(self.closest_body_distance, float(np.linalg.norm(ball - base[:2])))
        if self.first_contact is not None:
            height = float(base[2])
            self.post_strike_min_height = min(self.post_strike_min_height or height, height)
        self.observed_frames += 1

    def physics(self):
        player = self.player
        data = player.data
        step = player.physics_steps
        ball = data.qpos[player.ball_addr:player.ball_addr + 2]
        if self.crossing is None and self.previous_ball[0] <= 7. < ball[0]:
            previous = self.previous_ball
            fraction = (7. - previous[0]) / (ball[0] - previous[0])
            self.crossing = [float((step - 1 + fraction) * self.dt),
                             float(previous[1] + fraction * (ball[1] - previous[1]))]
        self.previous_ball[:] = ball
        foot = None
        knee = False
        for contact in data.contact:
            if contact.dist > 0:
                continue
            first, second = contact.geom1, contact.geom2
            if self.ball in (first, second):
                other = second if first == self.ball else first
                body = self.bodies[other]
                foot = self.feet.get(body) or foot
                knee |= body in self.knees
            elif self.first_contact is None:
                a, b = self.bodies[first], self.bodies[second]
                support = self.feet.get(b if a == 0 else a) if 0 in (a, b) else None
                if support is not None:
                    self.planted[support] = step
        if knee and self.first_knee is None:
            self.first_knee = step
        if foot is not None:
            if self.last_foot is None or step - self.last_foot >= self.gap:
                self.bouts += 1
            self.last_foot = step
            if self.first_contact is None:
                self.first_contact = dict(step=step, foot=foot, support_feet=[
                    side for side, last in self.planted.items() if step - last <= round(.04 / self.dt)
                ])
            if self.bouts == 1:
                self.release.clear()
        elif self.bouts == 1 and len(self.release) < self.release_count:
            velocity = data.qvel[player.ball_vel_addr:player.ball_vel_addr + 2]
            self.release.append((ball.copy(), velocity.copy()))

    def report(self):
        speed = angle = projected = None
        if self.release:
            position, velocity = np.mean(self.release, axis=0)
            speed = float(np.linalg.norm(velocity))
            to_goal = np.asarray([7., 0.]) - position
            angle = degrees(atan2(to_goal[0] * velocity[1] - to_goal[1] * velocity[0],
                                  to_goal @ velocity))
            if velocity[0] > .05:
                projected = float(position[1] + (7. - position[0]) * velocity[1] / velocity[0])
        return dict(first_sight_s=self.first_sight, first_foot_contact=self.first_contact,
                    first_knee_s=None if self.first_knee is None else self.first_knee * self.dt,
                    knee_before_foot=self.first_knee is not None and
                    (self.first_contact is None or self.first_knee < self.first_contact['step']),
                    foot_contact_bouts=self.bouts, release_speed_m_s=speed,
                    release_error_deg=angle, projected_crossing_y_m=projected,
                    goal_line_crossing=self.crossing, observed_frames=self.observed_frames,
                    closest_body_ball_m=self.closest_body_distance,
                    post_strike_min_height_m=self.post_strike_min_height)
