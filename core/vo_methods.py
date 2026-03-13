"""
vo_methods.py
-------------
VO, τ-truncated VO, and RVO velocity selection.

All three methods share the same cone-based representation.
Velocity is selected by sampling candidates over the speed disk
and choosing the best one outside all forbidden cones.

Cone definitions (in velocity space)
--------------------------------------
VO (plain):
    Infinite cone with apex at v_B, axis along p_rel, half-angle λ.
    Forbidden if the relative velocity ray hits the collision disk at ANY t > 0.

τ-VO:
    Same cone but truncated at t = τ.
    Forbidden if collision occurs within t ∈ (0, τ].

RVO:
    τ-VO cone translated from apex v_B to apex (v_A + v_B) / 2.
    Each agent takes half the avoidance responsibility.
"""

import numpy as np
from .agent import Agent, clip_speed


# ---------------------------------------------------------------------------
# Low-level geometry
# ---------------------------------------------------------------------------

def _time_to_collision(
    v_rel: np.ndarray,   # relative velocity v_A - v_B
    p_rel: np.ndarray,   # relative position p_B - p_A
    r_sum: float,        # r_A + r_B
) -> float:
    """
    Smallest positive time t such that |p_rel - t * v_rel| = r_sum.
    Returns inf if no collision.
    """
    a = float(np.dot(v_rel, v_rel))
    b = float(-2.0 * np.dot(p_rel, v_rel))
    c = float(np.dot(p_rel, p_rel) - r_sum ** 2)

    if a < 1e-12:
        return np.inf

    disc = b ** 2 - 4.0 * a * c
    if disc < 0:
        return np.inf

    sq = np.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    valid = [t for t in (t1, t2) if t > 1e-6]
    return float(min(valid)) if valid else np.inf

def _time_to_collision_batch(
    v_rels: np.ndarray,   # (K, 2)
    p_rel:  np.ndarray,   # (2,)
    r_sum:  float,
) -> np.ndarray:
    """Vectorised TTC for K candidate velocities. Returns (K,) array."""
    a = np.einsum('ki,ki->k', v_rels, v_rels)           # (K,)
    b = -2.0 * (v_rels @ p_rel)                          # (K,)
    c = float(np.dot(p_rel, p_rel)) - r_sum ** 2

    disc = b ** 2 - 4.0 * a * c                         # (K,)
    tc   = np.full(len(v_rels), np.inf)

    valid = (disc >= 0) & (a > 1e-12)
    sq    = np.where(valid, np.sqrt(np.maximum(disc, 0.0)), 0.0)
    t1    = np.where(valid, (-b - sq) / (2.0 * a), np.inf)
    t2    = np.where(valid, (-b + sq) / (2.0 * a), np.inf)
    t1    = np.where(t1 > 1e-6, t1, np.inf)
    t2    = np.where(t2 > 1e-6, t2, np.inf)
    tc    = np.minimum(t1, t2)
    return tc

def in_vo(
    v_a: np.ndarray,
    agent_a: Agent,
    agent_b: Agent,
) -> bool:
    """Plain VO membership (infinite horizon)."""
    p_rel = agent_b.pos - agent_a.pos
    v_rel = v_a - agent_b.vel
    r_sum = agent_a.r + agent_b.r
    tc = _time_to_collision(v_rel, p_rel, r_sum)
    return tc < np.inf


def in_tau_vo(
    v_a: np.ndarray,
    agent_a: Agent,
    agent_b: Agent,
    tau: float,
) -> bool:
    """τ-truncated VO membership."""
    p_rel = agent_b.pos - agent_a.pos
    v_rel = v_a - agent_b.vel
    r_sum = agent_a.r + agent_b.r
    tc = _time_to_collision(v_rel, p_rel, r_sum)
    return tc <= tau


def in_rvo(
    v_a: np.ndarray,
    agent_a: Agent,
    agent_b: Agent,
    tau: float,
) -> bool:
    """
    RVO membership.
    RVO translates the τ-VO apex from v_B to (v_A_cur + v_B) / 2,
    meaning the forbidden region is checked against the "blended" reference.
    """
    p_rel  = agent_b.pos - agent_a.pos
    v_mid  = (agent_a.vel + agent_b.vel) / 2.0   # midpoint of current velocities
    v_rel  = v_a - v_mid                          # velocity relative to midpoint
    r_sum  = agent_a.r + agent_b.r
    tc = _time_to_collision(v_rel, p_rel, r_sum)
    return tc <= tau


# ---------------------------------------------------------------------------
# Cone geometry for visualisation
# ---------------------------------------------------------------------------

def vo_cone_params(
    agent_a: Agent,
    agent_b: Agent,
    tau: float,
    method: str = 'tau_vo',   # 'vo' | 'tau_vo' | 'rvo'
) -> dict | None:
    """
    Compute cone parameters in velocity space for drawing.

    Returns dict with keys:
        apex      : (2,) cone apex in velocity space
        axis      : (2,) unit vector along cone axis
        half_angle: float [rad]
        tau       : float  (inf for plain VO)
        r_cap     : float  radius of the cap circle (r_sum / tau)
    Returns None if agents are already overlapping.
    """
    p_rel = agent_b.pos - agent_a.pos
    dist  = float(np.linalg.norm(p_rel))
    r_sum = agent_a.r + agent_b.r

    if dist <= r_sum:
        return None   # already colliding

    axis       = p_rel / dist
    half_angle = float(np.arcsin(min(r_sum / dist, 1.0)))

    if method == 'vo':
        apex  = agent_b.vel.copy()
        tau_c = np.inf
        r_cap = 0.0
    elif method == 'tau_vo':
        apex  = agent_b.vel + p_rel / tau
        tau_c = tau
        r_cap = r_sum / tau
    else:  # rvo
        apex  = (agent_a.vel + agent_b.vel) / 2.0 + p_rel / tau
        tau_c = tau
        r_cap = r_sum / tau

    return {
        'apex':       apex,
        'axis':       axis,
        'half_angle': half_angle,
        'tau':        tau_c,
        'r_cap':      r_cap,
    }


def cone_polygon(
    cone: dict,
    v_max: float,
    n_pts: int = 60,
) -> np.ndarray:
    """
    Convert cone parameters into a closed polygon for matplotlib fill.

    Returns (N, 2) array of polygon vertices in velocity space.
    For τ-VO / RVO: bullet shape (arc cap + two side lines).
    For plain VO  : wedge clipped at v_max * 3.
    """
    apex       = cone['apex']
    axis       = cone['axis']
    half_angle = cone['half_angle']
    tau        = cone['tau']
    r_cap      = cone['r_cap']

    axis_angle = float(np.arctan2(axis[1], axis[0]))
    clip_r     = v_max * 3.0

    if not np.isfinite(tau):
        # Plain VO: wedge from apex (= v_B) opening toward +axis direction
        left_a  = axis_angle + half_angle
        right_a = axis_angle - half_angle
        pts = [
            apex,
            apex + clip_r * np.array([np.cos(left_a),  np.sin(left_a)]),
            apex + clip_r * np.array([np.cos(right_a), np.sin(right_a)]),
        ]
        return np.array(pts)

    # ── τ-VO / RVO: bullet shape ──────────────────────────────────────────
    #
    # cap_center = v_B + p_rel/τ  (apex in truncated-cone terminology)
    # The bullet opens in the +axis direction (t→0, large velocities).
    # The rounded cap faces toward v_B (-axis direction, inner boundary at t=τ).
    #
    # Tangent points on the cap circle where the side lines touch:
    #   angle from cap_center = ±(π/2 + half_angle) relative to +axis
    # Side lines extend from the tangent points in the ±half_angle direction
    #   (away from the cap, toward the open end).

    cap_center = apex  # cap disk centre

    # ── Cap arc ───────────────────────────────────────────────────────────
    # Sweeps the half facing v_B: from left tangent angle → right tangent angle
    # going counterclockwise through (axis_angle + π).
    arc_start  = axis_angle + np.pi/2  + half_angle   # left  tangent angle
    arc_end    = axis_angle + 3*np.pi/2 - half_angle  # right tangent angle (CCW from arc_start)
    arc_angles = np.linspace(arc_start, arc_end, n_pts)
    cap_pts    = np.column_stack([
        cap_center[0] + r_cap * np.cos(arc_angles),
        cap_center[1] + r_cap * np.sin(arc_angles),
    ])

    # ── Tangent points ────────────────────────────────────────────────────
    # At ±(π/2 + half_angle) from +axis direction (coincide with arc endpoints).
    left_tangent  = cap_center + r_cap * np.array([
        np.cos(axis_angle + np.pi/2 + half_angle),
        np.sin(axis_angle + np.pi/2 + half_angle),
    ])
    right_tangent = cap_center + r_cap * np.array([
        np.cos(axis_angle - np.pi/2 - half_angle),
        np.sin(axis_angle - np.pi/2 - half_angle),
    ])

    # ── Side rays ─────────────────────────────────────────────────────────
    # From each tangent point, extend toward the open end (+axis ± half_angle).
    far_left  = left_tangent  + clip_r * np.array([
        np.cos(axis_angle + half_angle),
        np.sin(axis_angle + half_angle),
    ])
    far_right = right_tangent + clip_r * np.array([
        np.cos(axis_angle - half_angle),
        np.sin(axis_angle - half_angle),
    ])

    # Polygon: open-end upper → cap arc (facing v_B) → open-end lower
    # Matplotlib closes by connecting far_right back to far_left across the open end.
    poly = np.vstack([far_left, left_tangent, cap_pts, right_tangent, far_right])
    return poly


# ---------------------------------------------------------------------------
# Velocity selection  (sampling-based)
# ---------------------------------------------------------------------------

def _candidate_velocities(n: int, v_max: float) -> np.ndarray:
    """
    Sample candidate velocities uniformly on a grid inside the speed disk.
    Returns (K, 2) array.
    """
    lin = np.linspace(-v_max, v_max, n)
    gx, gy = np.meshgrid(lin, lin)
    pts    = np.column_stack([gx.ravel(), gy.ravel()])
    mask   = np.linalg.norm(pts, axis=1) <= v_max
    return pts[mask]


def select_velocity(
    ego: Agent,
    others: list[Agent],
    method: str,
    tau: float,
    n_samples: int = 40,
) -> np.ndarray:
    v_pref_vec = ego.pref_vel()
    candidates = _candidate_velocities(n_samples, ego.max_speed)  # (K, 2)

    forbidden = np.zeros(len(candidates), dtype=bool)

    for other in others:
        p_rel = other.pos - ego.pos
        r_sum = ego.r + other.r

        if method == 'vo':
            v_rels = candidates - other.vel          # (K, 2)
            tc     = _time_to_collision_batch(v_rels, p_rel, r_sum)
            forbidden |= tc < np.inf

        elif method == 'tau_vo':
            v_rels = candidates - other.vel
            tc     = _time_to_collision_batch(v_rels, p_rel, r_sum)
            forbidden |= tc <= tau

        else:  # rvo
            v_mid  = (ego.vel + other.vel) / 2.0
            v_rels = candidates - v_mid
            tc     = _time_to_collision_batch(v_rels, p_rel, r_sum)
            forbidden |= tc <= tau

    free_mask = ~forbidden
    if free_mask.any():
        free_arr = candidates[free_mask]
        dists    = np.linalg.norm(free_arr - v_pref_vec, axis=1)
        return clip_speed(free_arr[np.argmin(dists)], ego.max_speed)

    # All forbidden: maximise minimum TTC across neighbours
    min_tc = np.full(len(candidates), np.inf)
    for other in others:
        p_rel  = other.pos - ego.pos
        r_sum  = ego.r + other.r
        v_rels = candidates - other.vel
        tc     = _time_to_collision_batch(v_rels, p_rel, r_sum)
        min_tc = np.minimum(min_tc, tc)

    return clip_speed(candidates[np.argmax(min_tc)], ego.max_speed)