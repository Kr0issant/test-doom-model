"""Top-down picture of one run: walls (grey), path (green -> red over time), exit sectors (blue), deaths (x)."""
import sys, numpy as np, cv2
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from evaluate import load_agent
from doom_env import make_env
wad, out = sys.argv[1], sys.argv[2]; ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 2800
env = make_env(wad, "MAP01", episode_ticks=ticks); obs, _ = env.reset(seed=0)
ag = load_agent()(env.observation_space, env.action_space, "cpu"); ag.reset()
polys = env.sector_polygons(); path = []
while True:
    obs, _, t, tr, info = env.step(ag.act(obs)); st = env.privileged_state()
    if not st.get("finished"): path.append((st["x"], st["y"]))
    if t or tr: break
segs = np.concatenate([l for _, l in polys if len(l)])
lo, hi = segs.reshape(-1, 2).min(0) - 64, segs.reshape(-1, 2).max(0) + 64
S = 1000 / max(hi - lo)
P = lambda p: (int((p[0] - lo[0]) * S), int((hi[1] - p[1]) * S))
img = np.full((int((hi[1] - lo[1]) * S) + 1, int((hi[0] - lo[0]) * S) + 1, 3), 255, np.uint8)
try:
    import struct
    from doom_env.wad import map_lumps, read_wad
    L = map_lumps(read_wad(wad), "MAP01"); D = L["LINEDEFS"]
    from doom_env import mapinfo as MI
    V = MI._vertices(L["VERTEXES"])
    for i in range(len(D) // 14):
        v1, v2, fl, sp, tag, fr, bk = struct.unpack_from("<HHHHhHH", D, i * 14)
        if sp in (11, 52, 197, 51, 124, 198):  # exit specials (normal + secret)
            cv2.line(img, P(V[v1]), P(V[v2]), (255, 0, 0), 6)
        elif sp in MI.DOOM_MANUAL_DOORS:
            cv2.line(img, P(V[v1]), P(V[v2]), (0, 200, 255), 4)   # use-door: yellow
        elif sp in (29, 46, 61, 63, 103, 111, 112, 114, 115, 99, 133, 134, 135, 136, 137, 18, 20, 21, 23, 62, 101, 102, 70, 71, 7, 9, 14, 15, 122, 123, 127, 131, 132, 140, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272) or (sp >= 0x2F80 and (sp & 7) in (2, 3, 4, 5)):
            cv2.line(img, P(V[v1]), P(V[v2]), (0, 120, 255), 4)   # switch/gun-triggered: orange
        elif sp:
            cv2.line(img, P(V[v1]), P(V[v2]), (200, 0, 200), 2)   # other (walk-over etc.): purple
except Exception as e:
    print("exit lines:", e)
for s in segs:
    cv2.line(img, P(s[:2]), P(s[2:]), (150, 150, 150), 1)
for k in range(1, len(path)):
    f = k / len(path); cv2.line(img, P(path[k - 1]), P(path[k]), (0, int(255 * (1 - f)), int(255 * f)), 2)
cv2.circle(img, P(path[0]), 8, (0, 160, 0), -1)
if st["dead"]:
    cv2.drawMarker(img, P(path[-1]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 20, 3)
cv2.imwrite(out, img)
print("exit" if info["exit_reached"] else "no exit", "dead" if st["dead"] else "", "steps", len(path))
