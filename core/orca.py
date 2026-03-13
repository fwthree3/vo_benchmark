"""
orca.py
-------
ORCA (Optimal Reciprocal Collision Avoidance).
Reference: van den Berg et al., "Reciprocal n-Body Collision Avoidance" (2011).

Key idea
--------
For each neighbour B of agent A:
  1. Find the minimum-change velocity u that moves the relative velocity
     out of the τ-VO cone (in relative velocity space).
  2. Agent A takes half responsibility: ORCA half-plane passes through
     v_rel + 0.5 * u with normal u / |u|.

Then solve:
    min  ||v_new - v_pref||^2
    s.t. ORCA half-plane constraints (one per neighbour)
         ||v_new|| <= v_max

Solver: OSQP if available, scipy SLSQP otherwise.
"""

import numpy as np
from dataclasses import dataclass
from .agent import Agent, clip_speed

try:
    import osqp
    from scipy import sparse as sp
    _OSQP = True
except ImportError:
    _OSQP = False

from scipy.optimize import minimize, Bounds


# ---------------------------------------------------------------------------
# ORCA half-plane computation
# ---------------------------------------------------------------------------

@dataclass
class HalfPlane:
    """(v - point) . normal >= 0"""
    point:  np.ndarray   # (2,) a point on the boundary line
    normal: np.ndarray   # (2,) inward-facing unit normal


def _orca_halfplane(
    ego: Agent,
    other: Agent,
    tau: float,
) -> HalfPlane | None:
    """
    Compute the ORCA half-plane for `ego` due to `other`.

    Steps
    -----
    1. Translate into relative-velocity space centred at p_rel / tau.
       w = v_rel - p_rel / tau
    2. Determine if w is inside the "Minkowski obstacle" disk of radius r_sum / tau.
       - Inside disk  → closest boundary is on the cap (flat front face).
       - Outside disk but inside cone → closest boundary is on the side.
       - Outside both → no constraint needed.
    3. Compute u (minimum push to exit VO).
    4. Build ORCA half-plane: point = v_A + 0.5 * u, normal = u / |u|.
    """
    p_rel = other.pos - ego.pos    # vector from ego to other
    v_rel = ego.vel - other.vel    # current relative velocity
    r_sum = ego.r + other.r
    dist  = float(np.linalg.norm(p_rel))

    # --- Already colliding ---
    if dist < r_sum:
        # Push apart: normal points away from other
        if dist < 1e-9:
            n = np.array([1.0, 0.0])
        else:
            n = -p_rel / dist
        # Move ego's velocity in the direction away from other
        return HalfPlane(point=ego.vel.copy(), normal=n)

    # --- Translate to truncated-VO frame ---
    # The τ-VO disk in relative velocity space has:
    #   centre: p_rel / tau
    #   radius: r_sum / tau
    centre = p_rel / tau
    r_vo   = r_sum / tau
    w      = v_rel - centre      # w = v_rel in the VO-centred frame

    w_norm = float(np.linalg.norm(w))

    if w_norm < r_vo:
        # --- Inside the cap disk ---
        # Closest boundary point: project outward from disk centre
        if w_norm < 1e-9:
            n = np.array([1.0, 0.0])
        else:
            n = w / w_norm
        u = n * (r_vo - w_norm)      # push w to disk boundary
    else:
        # --- Check cone side ---
        # Cone axis direction and half-angle
        axis        = p_rel / dist
        half_angle  = float(np.arcsin(min(r_sum / dist, 1.0)))

        axis_angle  = float(np.arctan2(axis[1], axis[0]))
        w_angle     = float(np.arctan2(w[1], w[0]))
        delta_angle = w_angle - axis_angle

        # Normalise delta_angle to (-pi, pi]
        delta_angle = (delta_angle + np.pi) % (2 * np.pi) - np.pi

        if abs(delta_angle) > half_angle:
            # Outside cone → no constraint needed
            return None

        # Inside cone side: closest point is on the cone surface
        # Project w onto the nearer side ray
        if delta_angle >= 0:
            side_angle = axis_angle + half_angle
        else:
            side_angle = axis_angle - half_angle

        side_dir = np.array([np.cos(side_angle), np.sin(side_angle)])
        proj     = float(np.dot(w, side_dir))

        if proj <= 0:
            # Behind the apex → push forward along axis
            n = axis.copy()
            u = (r_vo - w_norm) * (w / (w_norm + 1e-9))
        else:
            # Project w onto the side and push perpendicular to it
            w_proj = proj * side_dir
            w_perp = w - w_proj
            perp_norm = float(np.linalg.norm(w_perp))

            # Normal is perpendicular to the side ray, pointing outward
            # Outward normal from the side ray = rotate side_dir by ±90°
            if delta_angle >= 0:
                n = np.array([-side_dir[1], side_dir[0]])   # left normal
            else:
                n = np.array([ side_dir[1], -side_dir[0]])  # right normal

            u = n * (perp_norm if perp_norm > 1e-9 else 0.0)
            u = -w_perp   # push w out perpendicular to the side

            if np.linalg.norm(u) < 1e-9:
                return None

            n = u / np.linalg.norm(u)

    # --- Build ORCA half-plane in absolute velocity space ---
    # Agent A takes half responsibility:
    # New v_A must satisfy: (v_A - hp_point) . n >= 0
    # where hp_point = v_A_cur + 0.5 * u (translated back to abs velocity)
    hp_point = ego.vel + 0.5 * u

    return HalfPlane(point=hp_point, normal=n)


# ---------------------------------------------------------------------------
# QP solver
# ---------------------------------------------------------------------------

def _solve_qp(
    v_pref: np.ndarray,
    half_planes: list[HalfPlane],
    v_max: float,
) -> np.ndarray:
    """
    min  0.5 * ||v - v_pref||^2
    s.t. (v - hp.point) . hp.normal >= 0   for each hp
         ||v|| <= v_max   (approximated as box: -v_max <= v_i <= v_max)
    """
    if _OSQP:
        return _solve_osqp(v_pref, half_planes, v_max)
    return _solve_slsqp(v_pref, half_planes, v_max)


def _solve_osqp(v_pref, half_planes, v_max):
    n = 2
    P = sp.eye(n, format='csc')
    q = -v_pref

    if half_planes:
        A_hp  = np.vstack([hp.normal for hp in half_planes])
        b_hp  = np.array([float(np.dot(hp.normal, hp.point)) for hp in half_planes])
        A_mat = sp.csc_matrix(np.vstack([A_hp, np.eye(n)]))
        l     = np.concatenate([b_hp,       np.full(n, -v_max)])
        u     = np.concatenate([np.full(len(b_hp), np.inf), np.full(n, v_max)])
    else:
        A_mat = sp.eye(n, format='csc')
        l     = np.full(n, -v_max)
        u     = np.full(n,  v_max)

    prob = osqp.OSQP()
    prob.setup(P, q, A_mat, l, u,
               verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000)
    res = prob.solve()
    if res.info.status == 'solved':
        return clip_speed(np.array(res.x), v_max)
    return clip_speed(v_pref, v_max)


def _solve_slsqp(v_pref, half_planes, v_max):
    def obj(v):   return 0.5 * float(np.dot(v - v_pref, v - v_pref))
    def grad(v):  return v - v_pref

    cons = [
        {
            'type': 'ineq',
            'fun':  lambda v, hp=hp: float(np.dot(hp.normal, v - hp.point)),
            'jac':  lambda v, hp=hp: hp.normal,
        }
        for hp in half_planes
    ]
    bounds = Bounds([-v_max, -v_max], [v_max, v_max])
    res = minimize(obj, v_pref, jac=grad, method='SLSQP',
                   constraints=cons, bounds=bounds,
                   options={'ftol': 1e-8, 'maxiter': 200})
    return clip_speed(res.x if res.success else v_pref, v_max)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def select_velocity_orca(
    ego: Agent,
    others: list[Agent],
    tau: float,
) -> np.ndarray:
    """
    Compute the ORCA-optimal velocity for `ego`.

    Returns v* ∈ {v : ||v|| <= v_max} closest to v_pref
    satisfying all ORCA half-plane constraints.
    """
    v_pref     = ego.pref_vel()
    half_planes = []

    for other in others:
        hp = _orca_halfplane(ego, other, tau)
        if hp is not None:
            half_planes.append(hp)

    return _solve_qp(v_pref, half_planes, ego.max_speed)


def orca_halfplanes_for_viz(
    ego: Agent,
    others: list[Agent],
    tau: float,
) -> list[HalfPlane]:
    """Return all ORCA half-planes for visualisation."""
    hps = [_orca_halfplane(ego, other, tau) for other in others]
    return [hp for hp in hps if hp is not None]
