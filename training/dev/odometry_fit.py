import math, numpy as np, vizdoom as vzd
from doom_env import make_env
from doom_env.spaces import VITALS_INDEX as VI
from scorer.manifest import load_manifest
m = load_manifest("maps/manifest.toml")[2]
env = make_env(str(m.wad), m.map, episode_ticks=4000); obs, _ = env.reset(seed=0); g = env._game
A = lambda: math.radians(g.get_game_variable(vzd.GameVariable.ANGLE))
rows = []; st = env.privileged_state(); prev = (st["x"], st["y"], A()); pv = obs["vitals"][VI["vel_forward"]:VI["vel_forward"] + 2].copy()
rng = np.random.default_rng(1)
for i in range(600):
    a = np.zeros(9, np.int8); a[0] = rng.random() < 0.8; a[4] = rng.random() < 0.15; a[3] = rng.random() < 0.1
    obs, _, t, tr, _ = env.step(a)
    st = env.privileged_state(); cur = (st["x"], st["y"], A())
    d = np.array([cur[0] - prev[0], cur[1] - prev[1]])
    h = prev[2]; f = np.array([math.cos(h), math.sin(h)]); r = np.array([math.sin(h), -math.cos(h)])
    v = obs["vitals"][VI["vel_forward"]:VI["vel_forward"] + 2]
    rows.append((d @ f, d @ r, pv[0], pv[1], v[0], v[1]))
    prev, pv = cur, v.copy()
    if t or tr: break
R = np.array(rows)
for name, cols in (("prev v", (2, 3)), ("cur v", (4, 5)), ("mean", None)):
    X = (R[:, 2:4] + R[:, 4:6]) / 2 if cols is None else R[:, cols]
    for j, lab in ((0, "fwd"), (1, "right")):
        k = np.linalg.lstsq(X[:, [j]], R[:, j], rcond=None)[0][0]
        res = R[:, j] - k * X[:, j]
        print(f"{name:6s} {lab:5s} scale {k:6.3f}  resid rms {np.sqrt((res**2).mean()):5.2f}  disp rms {np.sqrt((R[:, j]**2).mean()):5.2f}")
