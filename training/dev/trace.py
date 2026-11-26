import math, sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from evaluate import load_agent
from doom_env import make_env
wad = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
env = make_env(wad, "MAP01", episode_ticks=4000); obs, _ = env.reset(seed=0)
ag = load_agent()(env.observation_space, env.action_space, "cpu"); ag.reset()
st0 = env.privileged_state(); a0 = st0["angle"]
names = "F B L R TL TR AT US NW".split()
for i in range(n):
    act = ag.act(obs)
    obs, _, t, tr, _ = env.step(act); st = env.privileged_state()
    d = np.asarray(obs["rays"]["distance"]) * 1024
    print(i, "".join(f"{x}," for x, b in zip(names, act) if b), "hd est %.1f true %.1f" % (ag.heading, (st["angle"] - a0 + 180) % 360 - 180),
          "pos est", ag.pos.round(), "true", np.round([st["x"] - st0["x"], st["y"] - st0["y"]]), "front %.0f" % d[0], "tgt", None if ag.target is None else round(ag.target),
          "vel", obs["vitals"][14:16].round(2))
