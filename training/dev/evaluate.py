"""Score submission/agent.py in-process on WAD maps with the scorer's own metrics (fast dev loop).

Run with the scorer's environment (it provides doom_env + scorer):
    cd ../devforge-doom-scorer && uv run python ../test-doom-model/training/dev/evaluate.py [--hidden] [maps...]
"""

import argparse
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TIER_TICKS = {1: 2100, 2: 2800, 3: 3500, 4: 4200}


def load_agent():
    spec = importlib.util.spec_from_file_location("agent", REPO / "submission" / "agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DoomAgent


def exit_segments(wad):
    import struct
    from doom_env import mapinfo as MI
    from doom_env.wad import map_lumps, read_wad
    L = map_lumps(read_wad(wad), "MAP01"); D = L["LINEDEFS"]; V = MI._vertices(L["VERTEXES"])
    segs = [V[v1] + V[v2] for v1, v2, _f, sp, *_ in (struct.unpack_from("<HHHHhHH", D, i * 14) for i in range(len(D) // 14))
            if sp in (11, 52, 197)]
    return np.array(segs, float).reshape(-1, 4)


def seg_dist(p, segs):
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(a + t[:, None] * ab - p, axis=1).min())


def run_one(job):
    wad, tier, ticks, seed, reachable, god = job
    from doom_env import make_env
    from scorer.config import Config
    from scorer.metrics import MapMetrics

    Agent = load_agent()
    env = make_env(wad, "MAP01", episode_ticks=ticks)
    obs, _ = env.reset(seed=seed)
    agent = Agent(env.observation_space, env.action_space, "cpu")
    agent.reset()
    if god:
        for cmd in ("sv_cheats 1", "god"):
            env._game.send_game_command(cmd)
    metrics = MapMetrics(env, Config().scoring, reachable)
    st0 = env.privileged_state()
    a0 = math.radians(st0["angle"])
    worst_drift, t_agent = 0.0, 0.0
    moved, fighting, last = 0.0, 0, (st0["x"], st0["y"])
    exits = exit_segments(wad)
    closest = 1e9
    while True:
        t = time.perf_counter()
        action = agent.act(obs)
        t_agent += time.perf_counter() - t
        obs, _, term, trunc, info = env.step(action)
        st = env.privileged_state()
        metrics.update(st)
        if not st.get("finished"):
            moved += math.hypot(st["x"] - last[0], st["y"] - last[1]); last = (st["x"], st["y"])
            fighting += agent.fight_steps > 0
            if len(exits):
                closest = min(closest, seg_dist(np.array([st["x"], st["y"]]), exits))
            # true position in the agent's start frame vs the agent's estimate
            dx, dy = st["x"] - st0["x"], st["y"] - st0["y"]
            true = np.array([dx * math.cos(-a0) - dy * math.sin(-a0), dx * math.sin(-a0) + dy * math.cos(-a0)])
            worst_drift = max(worst_drift, float(np.linalg.norm(true - agent.pos)))
        if term or trunc:
            break
    res = metrics.finalize(bool(info["exit_reached"]), metrics.steps * 4)
    env.close()
    s = res["stats"]
    return {"map": Path(wad).stem, "tier": tier, "score": res["score"], "exit": s["exit_reached"], "dead": s["dead"],
            "tic": s["tic"], "kills": s["kills"], "keys": s["keys"], "doors": s["doors_opened"] + s["locked_doors_opened"],
            "cells": f"{s['cells_visited']}/{s['reachable_cells']}", "drift": round(worst_drift),
            "ms_step": round(1000 * t_agent / max(1, metrics.steps), 2),
            "speed": round(moved / max(1, metrics.steps), 1), "fight%": round(100 * fighting / max(1, metrics.steps)),
            "exit_dist": round(closest)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="*")
    ap.add_argument("--hidden", action="store_true", help="the scorer's hidden suite (final check only)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--god", action="store_true", help="what-if: player can't die (dev diagnostic only)")
    ap.add_argument("--tick-scale", type=float, default=1.0, help="multiply every map's tick cap (what-if)")
    args = ap.parse_args()
    jobs = []
    if args.hidden:
        from scorer.manifest import load_manifest
        for m in load_manifest(Path("maps/manifest.toml")):
            for k in range(args.seeds):
                jobs.append((str(m.wad), m.tier, int(m.episode_ticks * args.tick_scale), m.seed + k, m.reachable_cells, args.god))
    else:
        paths = [Path(p) for p in args.maps] or sorted((HERE / "maps").glob("t*.wad")) + sorted((HERE / "maps").glob("c_t*.wad"))
        for p in paths:
            log = p.with_suffix(".log")
            if log.exists() and "PROBLEMS" in log.read_text():
                continue
            text = log.read_text() if log.exists() else ""
            tier = int(p.stem.split("t")[1][0]) if "t" in p.stem else 1
            reach = None
            if '"reachable_cells":' in text:
                reach = int(text.split('"reachable_cells":')[1].split(",")[0])
            for k in range(args.seeds):
                jobs.append((str(p), tier, int(TIER_TICKS[tier] * args.tick_scale), k, reach, args.god))
    with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as ex:
        rows = list(ex.map(run_one, jobs))
    weights = {1: 1.0, 2: 1.5, 3: 2.0, 4: 2.5}
    for r in rows:
        print(json.dumps(r))
    total = sum(r["score"] * weights[r["tier"]] for r in rows) / args.seeds
    print(f"weighted total {total:.1f}  exits {sum(r['exit'] for r in rows)}/{len(rows)}  kills {sum(r['kills'] for r in rows)}  "
          f"deaths {sum(r['dead'] for r in rows)}  max ms/step {max(r['ms_step'] for r in rows)}")


if __name__ == "__main__":
    sys.exit(main())
