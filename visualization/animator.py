"""
animator.py
-----------
2×2 animation: one world-space subplot per method.

For agent 0, the forbidden velocity region is overlaid on the world plot:
  - VO / τ-VO / RVO : filled cone polygons
  - ORCA            : shaded half-plane (forbidden side filled)

Layout
------
[ VO    ]  [ τ-VO ]
[ RVO   ]  [ ORCA ]
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path
import matplotlib.patheffects as pe
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.agent import Agent

METHODS      = ['vo', 'tau_vo', 'rvo', 'orca']
METHOD_NAMES = ['VO', 'τ-VO', 'RVO', 'ORCA']
AGENT_COLORS = plt.cm.tab10(np.linspace(0, 1, 8))
CONE_COLORS  = ['#ff4444', '#ff8800', '#aa44ff', '#00aaff']


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _world_bounds(results: dict):
    all_pos = np.concatenate([
        np.array([s.positions for s in r.steps]).reshape(-1, 2)
        for r in results.values()
    ])
    m = 1.5
    return (all_pos[:, 0].min() - m, all_pos[:, 0].max() + m,
            all_pos[:, 1].min() - m, all_pos[:, 1].max() + m)


def _to_world(poly: np.ndarray, origin: np.ndarray, scale: float) -> np.ndarray:
    """Map velocity-space polygon to world space centred at origin."""
    return origin + poly * scale


def _draw_cone_world(ax, poly, origin, scale, color, alpha=0.30):
    if poly is None or len(poly) < 3:
        return
    patch = MplPolygon(_to_world(poly, origin, scale), closed=True,
                       facecolor=color, edgecolor=color,
                       alpha=alpha, linewidth=0.8, zorder=3)
    ax.add_patch(patch)


def _draw_orca_world(ax, ego: Agent, others: list[Agent],
                     tau: float, origin: np.ndarray,
                     scale: float, v_max: float,
                     xmin, xmax, ymin, ymax,
                     colours: list):                 
    """
    Draw ORCA half-plane for each neighbour:
      - Solid boundary line
      - Shaded polygon covering the forbidden side within the plot bounds
    """
    from core.orca import orca_halfplanes_for_viz
    hps = orca_halfplanes_for_viz(ego, others, tau)

    # Clip box corners (used to build the shaded polygon)
    corners = np.array([
        [xmin, ymin], [xmax, ymin],
        [xmax, ymax], [xmin, ymax],
    ])

    for k, hp in enumerate(hps):
        colour  = colours[k % len(colours)]              
        tangent = np.array([-hp.normal[1], hp.normal[0]])
        centre  = origin + hp.point * scale

        # Boundary line endpoints (extended across the full plot)
        ext   = (xmax - xmin + ymax - ymin)
        p1    = centre + tangent * ext
        p2    = centre - tangent * ext

        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                color=colour, lw=1.5, alpha=0.9, zorder=4)

        # ---- Shade the forbidden half (opposite to normal) ------------ #
        # Collect corners on the forbidden side
        forbidden_corners = [
            c for c in corners
            if np.dot(c - centre, hp.normal) < 0
        ]
        if len(forbidden_corners) >= 1:
            # Build a clipped polygon: boundary segment + forbidden corners
            shade_pts = [p1, p2] + forbidden_corners
            # Sort by angle around centroid for convex hull ordering
            centroid  = np.mean(shade_pts, axis=0)
            shade_pts.sort(key=lambda p: np.arctan2(p[1] - centroid[1],
                                                     p[0] - centroid[0]))
            shade_patch = MplPolygon(
                shade_pts, closed=True,
                facecolor=colour, edgecolor='none',
                alpha=0.12, zorder=3,
            )
            ax.add_patch(shade_patch)

        # Arrow indicating forbidden direction
        ax.annotate(
            '', xy=centre - hp.normal * scale * 0.5, xytext=centre,
            arrowprops=dict(arrowstyle='->', color=colour,
                            lw=1.2, alpha=0.75, mutation_scale=10),
            zorder=5,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def animate(
    results: dict,
    template_agents: list[Agent],
    tau: float        = 3.0,
    interval_ms: int  = 60,
    save_path: str    = None,
    cone_scale: float = 0.9,
    agent_draw_r: float = None,  # override draw radius (default: actual r * 2.5)
):
    """
    Parameters
    ----------
    results         : output of simulator.run_all()
    template_agents : original agents (used for goal positions)
    tau             : time horizon [s]
    interval_ms     : ms per frame
    save_path       : '.gif' or '.mp4'; None -> plt.show()
    cone_scale      : vel-space [m/s] -> world [m] scale for forbidden region
    agent_draw_r    : visual radius for agent circles (default: r * 2.5)
    """
    n_agents = len(template_agents)
    n_frames = min(len(results[m].steps) for m in METHODS)
    v_max    = template_agents[0].max_speed
    # draw_r matches the actual collision radius so what you see = what the algorithm uses
    draw_r   = agent_draw_r or template_agents[0].r

    # 2×2 layout
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    fig.patch.set_facecolor('#1a1a2e')

    for ax in axes_flat:
        ax.set_facecolor('#16213e')
        for sp in ax.spines.values():
            sp.set_edgecolor('#444')
        ax.tick_params(colors='#aaa', labelsize=8)

    xmin, xmax, ymin, ymax = _world_bounds(results)

    # Pre-build trajectory arrays (n_frames, n_agents, 2)
    traj = {m: np.array([s.positions for s in results[m].steps]) for m in METHODS}

    other_ids    = [ag.agent_id for ag in template_agents if ag.agent_id != 0]
    other_colors = [AGENT_COLORS[i] for i in other_ids]

    def update(frame):
        for ax in axes_flat:
            ax.cla()
            ax.set_facecolor('#16213e')

        for col, method in enumerate(METHODS):
            ax   = axes_flat[col]
            step = results[method].steps[frame]

            # ---- Axes styling ----------------------------------------- #
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect('equal')
            ax.set_title(METHOD_NAMES[col], color='white', fontsize=13, pad=6)
            ax.set_xlabel('x [m]', color='#aaa', fontsize=8)
            ax.set_ylabel('y [m]', color='#aaa', fontsize=8)
            ax.grid(True, alpha=0.15, color='#555')

            # ---- Goal markers ----------------------------------------- #
            for i, ag in enumerate(template_agents):
                ax.plot(*ag.goal, '*', color=AGENT_COLORS[i],
                        markersize=12, alpha=0.45, zorder=2)

            # ---- Forbidden region for agent 0 ------------------------- #
            ego_pos = step.positions[0]

            if method != 'orca':
                cones = step.cones[0]
                for k, cone in enumerate(cones):
                    if cone is not None and 'poly' in cone:
                        _draw_cone_world(ax, cone['poly'], ego_pos,
                                         cone_scale,
                                         other_colors[k % len(other_colors)])
            else:
                tmp = [
                    Agent(agent_id=i,
                          pos=step.positions[i].copy(),
                          vel=step.velocities[i].copy(),
                          goal=template_agents[i].goal.copy(),
                          r=template_agents[i].r,
                          v_pref=template_agents[i].v_pref,
                          max_speed=template_agents[i].max_speed)
                    for i in range(n_agents)
                ]
                _draw_orca_world(ax, tmp[0],
                                 [tmp[j] for j in range(n_agents) if j != 0],
                                 tau, ego_pos, cone_scale, v_max,
                                 xmin, xmax, ymin, ymax,
                                 other_colors)

            # ---- Trajectories ----------------------------------------- #
            for i in range(n_agents):
                xs = traj[method][:frame + 1, i, 0]
                ys = traj[method][:frame + 1, i, 1]
                ax.plot(xs, ys, '-', color=AGENT_COLORS[i],
                        lw=1.4, alpha=0.5, zorder=4)

            # ---- Agent circles + velocity arrows ----------------------- #
            colliding = {idx for pair in step.collisions for idx in pair}

            for i in range(n_agents):
                pos = step.positions[i]
                vel = step.new_vels[i]
                ec  = 'red' if i in colliding else AGENT_COLORS[i]
                lw  = 3.0  if i in colliding else 1.2

                circle = mpatches.Circle(pos, draw_r,
                                         color=AGENT_COLORS[i], alpha=0.75,
                                         ec=ec, lw=lw, zorder=5)
                ax.add_patch(circle)

                # Thin velocity arrow for agents 1+
                if i != 0 and np.linalg.norm(vel) > 0.05:
                    ax.annotate('', xy=pos + vel * cone_scale, xytext=pos,
                                arrowprops=dict(arrowstyle='->',
                                               color=AGENT_COLORS[i],
                                               lw=1.2, mutation_scale=8),
                                zorder=6)

                ax.text(*pos, str(i), ha='center', va='center',
                        color='white', fontsize=8, fontweight='bold', zorder=7)

            # ---- Agent 0 velocity arrow (prominent, same scale as cones) #
            pos0  = step.positions[0]
            vel0  = step.new_vels[0]
            speed0 = np.linalg.norm(vel0)
            if speed0 > 0.05:
                tip = pos0 + vel0 * cone_scale
                # White halo for readability over the shaded forbidden region
                ax.annotate('', xy=tip, xytext=pos0,
                            arrowprops=dict(arrowstyle='->,head_width=0.25,head_length=0.18',
                                           color='white', lw=4.5,
                                           alpha=0.5, mutation_scale=18),
                            zorder=8)
                # Coloured arrow on top
                ax.annotate('', xy=tip, xytext=pos0,
                            arrowprops=dict(arrowstyle='->,head_width=0.25,head_length=0.18',
                                           color='#00ff88', lw=2.5,
                                           mutation_scale=18),
                            zorder=9)
                # Speed label at arrow tip
                ax.text(tip[0], tip[1] + 0.15, f'{speed0:.2f} m/s',
                        color='#00ff88', fontsize=7, ha='center',
                        fontweight='bold', zorder=9)

            # ---- Collision warning ------------------------------------- #
            if step.collisions:
                ax.text(0.5, 0.97, '⚠ COLLISION',
                        transform=ax.transAxes, ha='center', va='top',
                        color='red', fontsize=10, fontweight='bold')

            # ---- Legend (agent 0 forbidden region colours) ------------ #
            other_ids = [ag.agent_id for ag in template_agents if ag.agent_id != 0]
            label_word = 'half-plane' if method == 'orca' else 'VO cone'
            handles = [
                mpatches.Patch(color=other_colors[k % len(other_colors)],
                               alpha=0.6,
                               label=f'Agent {other_ids[k]} {label_word}')
                for k in range(len(other_ids))
            ]
            # Agent 0 velocity arrow legend entry
            handles.append(mpatches.FancyArrow(
                0, 0, 1, 0, width=0.3, color='#00ff88', alpha=0.9,
            ))
            from matplotlib.lines import Line2D
            handles.append(Line2D([0], [0], color='#00ff88', lw=2.5,
                                  label='Agent 0  v*'))
            ax.legend(handles=handles, fontsize=7,
                      loc='lower left', framealpha=0.3,
                      labelcolor='white', facecolor='#222')

        t = results[METHODS[0]].steps[frame].t
        fig.suptitle(
            f'Collision Avoidance Benchmark  —  forbidden region: agent 0'
            f'   t = {t:.2f} s',
            color='white', fontsize=13,
        )
        return []

    anim = FuncAnimation(fig, update, frames=n_frames,
                         interval=interval_ms, repeat=False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        fps    = max(1, 1000 // interval_ms)
        writer = 'pillow' if save_path.endswith('.gif') else 'ffmpeg'
        anim.save(save_path, writer=writer, fps=fps,
                  savefig_kwargs={'facecolor': '#1a1a2e'})
        print(f"[animator] Saved: {save_path}")
    else:
        plt.show()

    return anim