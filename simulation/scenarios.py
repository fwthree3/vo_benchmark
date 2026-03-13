"""
scenarios.py
------------
Three benchmark scenarios: Circular, FRP, Head-on.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.agent import Agent


def make_circular(
    n: int = 4,
    radius: float = 5.0,
    v_pref: float = 1.0,
    r: float = 0.3,
    asymmetry: float = 0.15,   # random angular jitter [rad] to break symmetry
    seed: int = 0,
) -> list[Agent]:
    """
    N agents on a circle, each heading to the antipodal goal.
    A small random angular offset is applied to each agent to break
    perfect symmetry and prevent deadlock at the centre.
    """
    rng    = np.random.default_rng(seed)
    agents = []
    for i in range(n):
        base_angle = 2 * np.pi * i / n
        jitter     = rng.uniform(-asymmetry, asymmetry)
        angle      = base_angle + jitter
        pos        = radius * np.array([np.cos(angle), np.sin(angle)])
        # Goal is the exact antipodal of the base angle (not jittered)
        goal_angle = base_angle + np.pi
        goal       = radius * np.array([np.cos(goal_angle), np.sin(goal_angle)])
        agents.append(Agent(
            agent_id=i, pos=pos, vel=np.zeros(2),
            goal=goal, r=r, v_pref=v_pref,
        ))
    return agents


def make_frp(
    n: int = 4,
    radius: float = 5.0,
    v_pref: float = 1.0,
    r: float = 0.3,
    seed: int = 42,
    min_sep_factor: float = 4.0,
) -> list[Agent]:
    """N agents at random positions on a circle (Free Random Placement)."""
    rng     = np.random.default_rng(seed)
    min_sep = r * min_sep_factor
    positions: list[np.ndarray] = []

    for _ in range(10_000):
        if len(positions) >= n:
            break
        angle = rng.uniform(0, 2 * np.pi)
        pos   = radius * np.array([np.cos(angle), np.sin(angle)])
        if all(np.linalg.norm(pos - p) >= min_sep for p in positions):
            positions.append(pos)

    # Fallback: uniform placement
    if len(positions) < n:
        positions = [
            radius * np.array([np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)])
            for i in range(n)
        ]

    return [
        Agent(agent_id=i, pos=p.copy(), vel=np.zeros(2),
              goal=-p.copy(), r=r, v_pref=v_pref)
        for i, p in enumerate(positions)
    ]


def make_headon(
    v_pref: float = 1.0,
    r: float = 0.3,
    offset: float = 0.0,
) -> list[Agent]:
    """Two agents on a direct collision course."""
    return [
        Agent(agent_id=0,
              pos=np.array([-5.0,  offset]), vel=np.zeros(2),
              goal=np.array([ 5.0, -offset]), r=r, v_pref=v_pref),
        Agent(agent_id=1,
              pos=np.array([ 5.0, -offset]), vel=np.zeros(2),
              goal=np.array([-5.0,  offset]), r=r, v_pref=v_pref),
    ]


SCENARIOS = {
    'circular': make_circular,
    'frp':      make_frp,
    'headon':   make_headon,
}