"""How deterministic is turning, and how well does integrating vitals velocity track the true position?"""
import math, numpy as np
from doom_env import make_env
from doom_env.spaces import VITALS_INDEX as VI
from scorer.manifest import load_manifest
m = load_manifest("maps/manifest.toml")[0]
env = make_env(str(m.wad), m.map, episode_ticks=4000)
obs, _ = env.reset(seed=0)
g = env._game
def ang(): return g.get_game_variable(__import__("vizdoom").GameVariable.ANGLE)
a0 = ang(); deltas = []
for i in range(12):
    a = np.zeros(9, np.int8); a[4] = 1
    env.step(a); a1 = ang(); deltas.append(round((a1 - a0 + 180) % 360 - 180, 3)); a0 = a1
print("turn-left deg/step held:", deltas)
# release then press again
env.step(np.zeros(9, np.int8)); a0 = ang(); d2 = []
for i in range(4):
    a = np.zeros(9, np.int8); a[5] = 1; env.step(a); a1 = ang(); d2.append(round((a1 - a0 + 180) % 360 - 180, 3)); a0 = a1
print("turn-right after release:", d2)
# odometry: random-ish walk, integrate vel in player frame with true heading vs estimated heading
rng = np.random.default_rng(0)
st = env.privileged_state(); x, y = st["x"], st["y"]; est = np.array([x, y], float)
errs = []
for i in range(400):
    a = np.zeros(9, np.int8); a[0] = 1
    if i % 20 < 4: a[4] = 1
    if i % 50 > 44: a[3] = 1
    obs, _, term, trunc, _ = env.step(a)
    v = obs["vitals"]; h = math.radians(ang())
    vf, vr = v[VI["vel_forward"]], v[VI["vel_right"]]
    # velocity in world frame (right = heading - 90deg)
    est += 4 * np.array([vf * math.cos(h) + vr * math.sin(h), vf * math.sin(h) - vr * math.cos(h)])
    st = env.privileged_state(); errs.append(np.hypot(est[0] - st["x"], est[1] - st["y"]))
    if term or trunc: break
print("odometry err after 50/100/200/400 steps:", [round(errs[k], 1) for k in (49, 99, 199, len(errs) - 1)])
print("sample vitals vel:", obs["vitals"][VI["vel_forward"]:], "privileged keys:", list(st)[:30])
