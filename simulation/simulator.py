"""
simulator.py
------------
Runs all four methods (VO, τ-VO, RVO, ORCA) independently on the same
scenario and records per-step state for animation.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataclasses import dataclass, field
from core.agent import Agent
from core.vo_methods import select_velocity, vo_cone_params, cone_polygon
from core.orca import select_velocity_orca, orca_halfplanes_for_viz

METHODS = ['vo', 'tau_vo', 'rvo', 'orca']


@dataclass
class StepData:
    """Snapshot at one time step for one method."""
    t:          float
    positions:  np.ndarray           # (N, 2)
    velocities: np.ndarray           # (N, 2)
    new_vels:   np.ndarray           # (N, 2)  chosen velocity
    cones:      list[list[dict]]     # cones[i] = list of cone dicts for agent i
    collisions: list[tuple[int,int]]


@dataclass
class MethodResult:
    method: str
    steps:  list[StepData] = field(default_factory=list)
    agents: list[Agent]    = field(default_factory=list)

    @property
    def total_collisions(self) -> int:
        seen = set()
        for s in self.steps:
            for pair in s.collisions:
                seen.add(tuple(sorted(pair)))
        return len(seen)


def _check_collisions(agents: list[Agent]) -> list[tuple[int, int]]:
    pairs = []
    n = len(agents)
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(agents[i].pos - agents[j].pos) < agents[i].r + agents[j].r:
                pairs.append((i, j))
    return pairs


def run_all(
    template_agents: list[Agent],
    tau: float       = 3.0,
    dt: float        = 0.05,
    n_steps: int     = 400,
    n_samples: int   = 40,
) -> dict[str, MethodResult]:
    """
    Run all four methods from the same initial state.

    Returns
    -------
    dict mapping method name -> MethodResult
    """
    results: dict[str, MethodResult] = {}

    for method in METHODS:
        agents = [a.clone() for a in template_agents]
        result = MethodResult(method=method)

        for step in range(n_steps):
            t = step * dt

            if all(a.goal_reached() for a in agents):
                break

            positions  = np.array([a.pos.copy() for a in agents])
            velocities = np.array([a.vel.copy() for a in agents])
            new_vels   = np.zeros_like(velocities)
            cones_all  = []

            for i, ego in enumerate(agents):
                others = [a for j, a in enumerate(agents) if j != i]

                if method == 'orca':
                    new_v = select_velocity_orca(ego, others, tau)
                    cones_all.append([])
                else:
                    new_v = select_velocity(ego, others, method, tau, n_samples)
                    cones_i = []
                    for other in others:
                        cp = vo_cone_params(ego, other, tau, method)
                        if cp is not None:
                            cp['poly']   = cone_polygon(cp, ego.max_speed)
                            cp['obs_id'] = other.agent_id
                        cones_i.append(cp)
                    cones_all.append(cones_i)

                new_vels[i] = new_v

            collisions = _check_collisions(agents)

            result.steps.append(StepData(
                t=t,
                positions=positions,
                velocities=velocities,
                new_vels=new_vels,
                cones=cones_all,
                collisions=collisions,
            ))

            # Integrate
            for i, agent in enumerate(agents):
                agent.vel = new_vels[i].copy()
                agent.pos = agent.pos + agent.vel * dt
                agent.history.append(agent.pos.copy())

        result.agents = agents
        results[method] = result

    return results