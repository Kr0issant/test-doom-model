"""Exit-sign detector check: frames facing exit switches (should fire) vs frames from normal play (shouldn't)."""
import sys, struct, math, numpy as np
sys.path.insert(0, "../test-doom-model/submission")
from agent import exit_sign_column
from doom_env import make_env, mapinfo as MI
from doom_env.wad import map_lumps, read_wad
from scorer.mapcheck import _cheats, _self
import glob
pos = neg = fp = tp = 0
MISSES = []
for wad in sorted(glob.glob("../test-doom-model/training/dev/maps/*.wad")):
    L = map_lumps(read_wad(wad), "MAP01"); D = L["LINEDEFS"]; V = MI._vertices(L["VERTEXES"])
    ex = [(np.array(V[v1]), np.array(V[v2])) for v1, v2, fl, sp, *_ in (struct.unpack_from("<HHHHhHH", D, i * 14) for i in range(len(D) // 14)) if sp == 11]
    env = make_env(wad, "MAP01", episode_ticks=8000); obs, _ = env.reset(seed=0); g = env._game; _cheats(g)
    rng = np.random.default_rng(0)
    for k in range(300):  # random play: negatives (exit far away)
        obs, *_ = env.step(rng.integers(0, 2, 9).astype(np.int8))
        st = env.privileged_state()
        far = all(np.linalg.norm((a + b) / 2 - [st["x"], st["y"]]) > 600 for a, b in ex) if ex else True
        if far:
            neg += 1; fp += exit_sign_column(obs["rgb"]) is not None
    for p1, p2 in ex:  # positives: facing the exit switch from 100-250 units
        d = p2 - p1; n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        for back in (100, 180, 250):
            s = (p1 + p2) / 2 + n * back
            g.send_game_command(f"warp {s[0]:.0f} {s[1]:.0f}")
            for _ in range(3): obs, *_ = env.step(np.zeros(9, np.int8))
            want = math.degrees(math.atan2(-n[1], -n[0])) % 360
            for _ in range(60):
                me = _self(g); delta = ((want - me.angle + 180) % 360) - 180
                if abs(delta) < 4: break
                a = np.zeros(9, np.int8); a[4 if delta > 0 else 5] = 1; obs, *_ = env.step(a)
            if _self(g) is not None:
                pos += 1; hit = exit_sign_column(obs['rgb']) is not None; tp += hit
                if not hit and len(MISSES) < 8: MISSES.append(obs['rgb'])
    env.close()
print(f"detected at exit switches {tp}/{pos}; false alarms in normal play {fp}/{neg}")
import cv2
if MISSES:
    cv2.imwrite("../test-doom-model/training/dev/shots/exit_misses.png", cv2.cvtColor(cv2.resize(np.concatenate([np.concatenate(MISSES[:4], 1), np.concatenate((MISSES + MISSES)[4:8], 1)], 0), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
