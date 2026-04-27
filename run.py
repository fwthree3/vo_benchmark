"""
run.py
------
Entry point for the VO benchmark.

Usage examples
--------------
    python3 run.py                           # default: circular, n=4
    python3 run.py --scenario frp --n 6
    python3 run.py --scenario headon
    python3 run.py --n 4 --save result.gif
    python3 run.py --n 4 --save result.mp4  # requires ffmpeg
    python3 run.py --config my_config.yaml
"""

import argparse
import yaml
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from simulation.scenarios import SCENARIOS
from simulation.simulator import run_all
from visualization.animator import animate


# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------

DEFAULT_CFG = {
    'scenario':    'circular',
    'n_agents':    4,
    'radius':      5.0,
    'v_pref':      1.0,
    'r':           0.5,        # actual collision + draw radius
    'tau':         3.0,
    'dt':          0.05,
    'n_steps':     400,
    'n_samples':   40,
    'interval_ms': 60,
    'cone_scale':  0.9,
    'save_path':   None,
    'seed':        0,
    'asymmetry':   0.15,
}


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return {**DEFAULT_CFG, **yaml.safe_load(f)}


def make_agents(cfg: dict):
    scenario = cfg['scenario']
    fn       = SCENARIOS[scenario]

    if scenario == 'circular':
        return fn(n=cfg['n_agents'], radius=cfg['radius'],
                  v_pref=cfg['v_pref'], r=cfg['r'])
    elif scenario == 'frp':
        return fn(n=cfg['n_agents'], radius=cfg['radius'],
                  v_pref=cfg['v_pref'], r=cfg['r'], seed=cfg['seed'])
    elif scenario == 'headon':
        return fn(v_pref=cfg['v_pref'], r=cfg['r'])
    else:
        raise ValueError(f"Unknown scenario: {scenario}")


def print_summary(results: dict):
    print("\n" + "=" * 50)
    print(f"  {'Method':<10}  Collisions")
    print("  " + "-" * 30)
    for method, result in results.items():
        print(f"  {method:<10}  {result.total_collisions}")
    print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='VO / τ-VO / RVO / ORCA Benchmark'
    )
    parser.add_argument('--config',   type=str,   default=None)
    parser.add_argument('--scenario', type=str,
                        choices=['circular', 'frp', 'headon'])
    parser.add_argument('--n',        type=int,   dest='n_agents')
    parser.add_argument('--tau',      type=float)
    parser.add_argument('--save',     type=str,   dest='save_path',
                        help='Output path (.gif or .mp4)')
    parser.add_argument('--cone_scale', type=float)
    parser.add_argument('--seed',     type=int)
    args = parser.parse_args()

    cfg = DEFAULT_CFG.copy()
    if args.config:
        cfg.update(load_config(args.config))
    for key in ('scenario', 'n_agents', 'tau', 'save_path', 'seed', 'cone_scale'):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val

    print(f"[run] scenario={cfg['scenario']}  n={cfg['n_agents']}  tau={cfg['tau']}")

    agents  = make_agents(cfg)
    results = run_all(
        template_agents=agents,
        tau=cfg['tau'],
        dt=cfg['dt'],
        n_steps=cfg['n_steps'],
        n_samples=cfg['n_samples'],
    )

    print_summary(results)

    animate(
        results=results,
        template_agents=agents,
        tau=cfg['tau'],
        interval_ms=cfg['interval_ms'],
        save_path=cfg['save_path'],
        cone_scale=cfg['cone_scale'],
    )


if __name__ == '__main__':
    main()