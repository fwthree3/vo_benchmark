"""
agent.py
--------
Agent dataclass shared across all four methods.
"""

import numpy as np
from dataclasses import dataclass, field
from copy import deepcopy


@dataclass
class Agent:
    agent_id: int
    pos: np.ndarray       # (2,) world-frame position  [m]
    vel: np.ndarray       # (2,) world-frame velocity  [m/s]
    goal: np.ndarray      # (2,) goal position  [m]
    r: float = 0.3        # radius  [m]
    v_pref: float = 1.0   # preferred speed  [m/s]
    max_speed: float = 1.5

    # Trajectory history (populated by simulator)
    history: list = field(default_factory=list)

    def goal_reached(self, tol: float = 0.15) -> bool:
        return float(np.linalg.norm(self.goal - self.pos)) < tol

    def pref_vel(self) -> np.ndarray:
        """Unit vector toward goal scaled by v_pref."""
        diff = self.goal - self.pos
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return np.zeros(2)
        return self.v_pref * diff / dist

    def clone(self) -> "Agent":
        """Deep copy without history (used to initialise independent runs)."""
        a = Agent(
            agent_id=self.agent_id,
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            goal=self.goal.copy(),
            r=self.r,
            v_pref=self.v_pref,
            max_speed=self.max_speed,
        )
        return a


def clip_speed(v: np.ndarray, max_speed: float) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v if norm <= max_speed else v * max_speed / norm
