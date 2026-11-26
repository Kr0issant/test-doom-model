"""Heuristic test baseline for the DevForge scorer (organizer testing only).

NOT a valid competition submission: the rules require actions to come from trained neural
parameters. This agent is hand-written so organizers have a reference that fights, explores and
sometimes finishes maps, using only the official observations (no engine access).

How it works
- Self-localisation: the agent tracks its own heading exactly (turning is deterministic: 7.03 deg for
  the first held step, then 12.3, then 14.06 deg per step) and its position by integrating the
  ego-centric velocity in `vitals` (a few % drift). Positions are relative to the start.
- Memory: a 64-unit grid of visit counts in that frame. Exploration prefers open directions whose
  cells have not been visited; doors are attractive; walls trigger USE (doors, switches, exits).
- Combat: aims at the nearest visible enemy (visible_entities), fires when aligned, backs off from
  melee monsters, turns toward enemies seen in the 360-degree rays (e.g. attacking from behind).
- Items: walks to visible keys and weapons, to health/armor/ammo when low.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

SUBMISSION_DIR = Path(__file__).resolve().parent

# --- observation layout (doom_env.spaces) -------------------------------------------------------
NUM_RAYS = 64
RAY_RANGE = 1024.0
RAY_STEP = 360.0 / NUM_RAYS
HIT_NONE, HIT_WALL, HIT_DOOR, HIT_LOCKED, HIT_ENEMY, HIT_ITEM = range(6)
E_MELEE, E_HITSCAN, E_PROJ, E_PROJECTILE, E_HEALTH, E_ARMOR, E_AMMO, E_WEAPON, E_KEY, E_BARREL = range(1, 11)
V_HEALTH, V_ARMOR, V_WEAPON, V_WEAPON_AMMO = 0, 1, 2, 3
V_KEYS = slice(8, 14)
V_VEL_F, V_VEL_R = 14, 15
FWD, BACK, LEFT, RIGHT, TURN_L, TURN_R, ATTACK, USE, NEXT_WEAPON = range(9)

FRAME_SKIP = 4
SLOW_TURN, FAST_TURN = 320 * 360 / 65536, 640 * 360 / 65536  # degrees per tic
SWEEP_MEDIAN, SWEEP_P90 = 180.0, 420.0  # "small room" thresholds for the switch sweep
CELL = 64.0  # visit grid (same size as the scorer's exploration cells)
GRID = 32.0  # occupancy grid for path planning
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def exit_sign_column(rgb) -> float | None:
    """Horizontal position (-1 left .. 1 right) of a red EXIT sign in the frame, or None.

    Obsidian puts bright red EXIT signs next to exit switches: saturated red text on a dark panel,
    above the floor. Blood and monsters are darker or browner and sit lower, so require a compact
    cluster of pure red pixels with dark pixels around it, in the upper 2/3 of the image."""
    img = np.asarray(rgb)[:80].astype(np.int16)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    red = (r > 150) & (g < 60) & (b < 60)
    if red.sum() < 10:
        return None
    ys, xs = np.nonzero(red)
    cx = int(np.median(xs))
    near = (np.abs(xs - cx) < 14)
    if near.sum() < 10:
        return None
    ys, xs = ys[near], xs[near]
    if ys.max() - ys.min() > 16 or xs.max() - xs.min() < 5:  # text-like: wider than tall, short
        return None
    y0, y1, x0, x1 = max(0, ys.min() - 3), ys.max() + 4, max(0, xs.min() - 3), xs.max() + 4
    box = img[y0:y1, x0:x1].sum(-1)
    if (box < 120).mean() < 0.25:  # dark panel around the letters
        return None
    return (float(np.mean(xs)) - 80.0) / 80.0


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str):
        self.n_actions = action_space.shape[0]
        self.reset()

    # ------------------------------------------------------------------ episode state
    def reset(self) -> None:
        self.rng = np.random.default_rng(7)
        self.t = 0
        self.heading = 0.0  # degrees, CCW, relative to the start
        self.pos = np.zeros(2)
        self.turn_held = 0  # consecutive steps with a turn button pressed
        self.visits: dict[tuple[int, int], float] = {}
        self.trail: deque = deque(maxlen=20)
        self.target: float | None = None  # world-frame direction we are walking toward
        self.target_age = 0
        self.unstick = 0
        self.unstick_dir = 1
        self.weapon_cooldown = 0
        self.last_health = 100.0
        self.hurt_timer = 0
        self.strafe_dir = 1
        self.use_cooldown = 0
        self.fight_steps = 0  # consecutive steps spent fighting
        self.ignore_enemies = 0  # steps left in which visible enemies don't take over (unreachable ones)
        # occupancy map (GRID cells, start frame): rays mark cells free / wall / door
        self.free: dict[tuple[int, int], int] = {}
        self.wall: dict[tuple[int, int], int] = {}
        self.door: dict[tuple[int, int], int] = {}  # cell -> lock flag (0 door, 1 locked)
        self.goal: tuple[int, int] | None = None
        self.path: list[tuple[int, int]] = []
        self.goal_age = 0
        self.replan_in = 0
        self.blacklist: set[tuple[int, int]] = set()
        # closet sweep: in small enclosed spaces, touch every wall direction once and press USE
        self.swept: set[tuple[int, int, int]] = set()  # (64-cell x, y, direction index 0..7)
        self.sweep: tuple[int, int, int] | None = None
        self.sweep_age = 0
        self.press_use = False
        self.use_last = False
        self.fired_last = False
        self.door_tries: dict[tuple[int, int], int] = {}
        self.item_steps: dict[tuple[int, int], int] = {}  # steps spent walking to an item (by its cell)
        # exit signs (red EXIT text in the RGB frame): walk there, then sweep the walls with USE
        self.sign_seen: deque = deque(maxlen=3)
        self.exit_dir: float | None = None
        self.exit_steps = 0
        self.sign_cooldown = 0
        self.force_sweep = 0

    # ------------------------------------------------------------------ odometry
    def _cell(self, p) -> tuple[int, int]:
        return (int(math.floor(p[0] / CELL)), int(math.floor(p[1] / CELL)))

    def _update_pose(self, obs) -> None:
        v = obs["vitals"]
        h = math.radians(self.heading)
        vf, vr = float(v[V_VEL_F]), float(v[V_VEL_R])
        self.pos += FRAME_SKIP * np.array([vf * math.cos(h) + vr * math.sin(h), vf * math.sin(h) - vr * math.cos(h)])
        c = self._cell(self.pos)
        self.visits[c] = self.visits.get(c, 0.0) + 1.0
        self.trail.append(self.pos.copy())

    def _apply_turn(self, direction: int) -> None:
        """Predict the heading change of this step's turn command (deterministic engine behaviour)."""
        if direction == 0:
            self.turn_held = 0
            return
        base = 4 * self.turn_held
        deg = sum(SLOW_TURN if base + i < 5 else FAST_TURN for i in range(FRAME_SKIP))
        self.heading = wrap(self.heading + direction * deg)
        self.turn_held += 1

    def _turn_toward(self, err: float, tol: float) -> int:
        """Turn command for a heading error (deg, + = left). A held turn button turns 12-14 deg per
        step even after switching direction, so near the target release it for a step: the next
        press then turns only 7 deg."""
        if abs(err) <= tol:
            return 0
        if abs(err) < 11.0 and self.turn_held > 0:
            return 0
        return 1 if err > 0 else -1

    # ------------------------------------------------------------------ mapping + planning
    def _gcell(self, p) -> tuple[int, int]:
        return (int(math.floor(p[0] / GRID)), int(math.floor(p[1] / GRID)))

    def _update_map(self, dist, hits) -> None:
        idx = np.arange(0, NUM_RAYS, 2)
        ang = np.radians(self.heading + idx * RAY_STEP)
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
        for k, i in enumerate(idx):
            d = float(dist[i])
            reach = min(d - 20.0, 640.0)
            if reach > 0:
                pts = self.pos + np.outer(np.arange(8.0, reach, GRID / 2), dirs[k])
                for c in set(map(tuple, np.floor(pts / GRID).astype(int))):
                    self.free[c] = self.free.get(c, 0) + 1
            if d < 640 and hits[i] in (HIT_WALL, HIT_DOOR, HIT_LOCKED):
                c = self._gcell(self.pos + (d + 6.0) * dirs[k])
                if hits[i] == HIT_WALL:
                    self.wall[c] = self.wall.get(c, 0) + 1
                else:
                    self.door[c] = 1 if hits[i] == HIT_LOCKED else 0

    def _passable(self, c, keys_held: bool) -> bool:
        if c in self.door:
            return keys_held or self.door[c] == 0
        f = self.free.get(c, 0)
        return f > 0 and f >= 2 * self.wall.get(c, 0)

    def _is_frontier(self, c, keys_held: bool) -> bool:
        if c in self.blacklist:
            return False
        if c in self.door:  # closed doors stay targets until opened (or given up), visited or not
            return keys_held or self.door[c] == 0
        if self.visits.get((int(math.floor(c[0] * GRID / CELL)), int(math.floor(c[1] * GRID / CELL))), 0):
            return False
        return any((c[0] + dx, c[1] + dy) not in self.free and (c[0] + dx, c[1] + dy) not in self.wall
                   for dx, dy in NEIGHBOURS[:4])

    def _plan(self, keys_held: bool) -> None:
        """BFS over the occupancy grid to the nearest unvisited frontier cell."""
        start = self._gcell(self.pos)
        prev = {start: None}
        queue = deque([start])
        goal = None
        while queue and len(prev) < 30000:
            c = queue.popleft()
            if c != start and abs(c[0] - start[0]) + abs(c[1] - start[1]) > 3 and self._is_frontier(c, keys_held):
                goal = c
                break
            for dx, dy in NEIGHBOURS:
                n = (c[0] + dx, c[1] + dy)
                if n in prev or not self._passable(n, keys_held):
                    continue
                if dx and dy and not (self._passable((c[0] + dx, c[1]), keys_held) and self._passable((c[0], c[1] + dy), keys_held)):
                    continue  # no corner cutting
                prev[n] = c
                queue.append(n)
        self.path, self.goal, self.goal_age = [], goal, 0
        while goal is not None:
            self.path.append(goal)
            goal = prev[goal]
        self.path.reverse()

    def _waypoint(self) -> float | None:
        """World direction to a point a few cells ahead on the planned path."""
        while self.path and np.linalg.norm((np.array(self.path[0]) + 0.5) * GRID - self.pos) < 40:
            self.path.pop(0)
        if not self.path:
            return None
        p = (np.array(self.path[min(3, len(self.path) - 1)]) + 0.5) * GRID
        d = p - self.pos
        return math.degrees(math.atan2(d[1], d[0]))

    # ------------------------------------------------------------------ perception helpers
    @staticmethod
    def _entities(obs):
        e = obs["visible_entities"]
        mask = np.asarray(e["mask"]).astype(bool)
        f = np.asarray(e["features"])[mask]
        types = np.asarray(e["entity_type"])[mask]
        dist = f[:, 0] * 1024.0
        ang = np.degrees(np.arctan2(f[:, 1], f[:, 2]))  # 0 ahead, + left
        return types, dist, ang

    def _novelty(self, world_deg: float, reach: float) -> float:
        h = math.radians(world_deg)
        d = np.arange(CELL, max(CELL, min(reach, 768.0)) + 1, CELL)
        score = 0.0
        for s in d:
            c = self._cell(self.pos + s * np.array([math.cos(h), math.sin(h)]))
            score += 1.0 / (1.0 + self.visits.get(c, 0.0))
        return score / max(1, len(d))

    def _choose_direction(self, dist, hits, keys_held: bool) -> float:
        best, best_score = self.heading, -1e9
        for i in range(0, NUM_RAYS, 2):
            reach = dist[i]
            rel = i * RAY_STEP if i < NUM_RAYS // 2 else i * RAY_STEP - 360.0
            world = wrap(self.heading + rel)
            hit = hits[i]
            score = 1.5 * min(reach, 600.0) / 600.0 + 2.0 * self._novelty(world, reach)
            if hit == HIT_DOOR and reach < 700:
                score += 1.5
            if hit == HIT_LOCKED:
                score += 1.5 if keys_held else -0.5
            if reach < 160 and hit not in (HIT_DOOR, HIT_LOCKED):
                score -= 3.0
            if self.target is not None:
                score -= 0.3 * abs(wrap(world - self.target)) / 180.0  # keep going roughly the same way
            score += 0.05 * self.rng.random()
            if score > best_score:
                best, best_score = world, score
        return best

    # ------------------------------------------------------------------ policy
    def act(self, observation: dict) -> np.ndarray:
        obs = observation
        self.t += 1
        a = np.zeros(self.n_actions, np.int8)
        if self.t <= 2:  # the engine ignores most of the first steps' input; don't let it skew the heading
            return a
        self._update_pose(obs)
        v = obs["vitals"]
        dist = np.asarray(obs["rays"]["distance"]) * RAY_RANGE
        hits = np.asarray(obs["rays"]["hit_type"])
        self._update_map(dist, hits)
        health = float(v[V_HEALTH])
        keys_held = bool(np.any(v[V_KEYS] > 0))
        if health < self.last_health - 0.5:
            self.hurt_timer = 12
        self.last_health = health
        self.hurt_timer = max(0, self.hurt_timer - 1)
        front = float(min(dist[0], dist[1], dist[-1]))

        types, edist, eang = self._entities(obs)
        enemies = np.isin(types, (E_MELEE, E_HITSCAN, E_PROJ))

        # weapon: switch away from an empty one
        self.weapon_cooldown = max(0, self.weapon_cooldown - 1)
        if v[V_WEAPON_AMMO] <= 0 and v[V_WEAPON] > 1 and self.weapon_cooldown == 0:
            a[NEXT_WEAPON] = 1
            self.weapon_cooldown = 6

        # enemies behind windows, bars or ledges (the ray toward them stops at a wall first) can't
        # be walked to: shoot them when they're in the crosshair, but don't stop exploring for them
        if enemies.any():
            ray_i = np.round(eang / RAY_STEP).astype(int) % NUM_RAYS
            blocked = (dist[ray_i] < edist - 48) & (hits[ray_i] != HIT_ENEMY)
            if (enemies & blocked & (np.abs(eang) < 5.0)).any():
                a[ATTACK] = 1
            enemies = enemies & ~blocked
        self.ignore_enemies = max(0, self.ignore_enemies - 1)
        if enemies.any() and self.ignore_enemies > 0:
            if (enemies & (np.abs(eang) < 5.0)).any():  # explore, but shoot whatever is in the crosshair
                a[ATTACK] = 1
            enemies = np.zeros_like(enemies)
        self.fight_steps = self.fight_steps + 1 if enemies.any() else 0
        if self.fight_steps > 80:  # stuck in a duel (behind bars, out of reach): move on for a while
            self.fight_steps = 0
            self.ignore_enemies = 50
            enemies = np.zeros_like(enemies)

        # ---- where to walk (world direction) and where to face
        move = self._navigate(obs, dist, hits, types, edist, eang, health, keys_held, front)
        face = move
        if enemies.any():
            j = int(np.flatnonzero(enemies)[np.argmin(edist[enemies])])
            ang, d = float(eang[j]), float(edist[j])
            face = wrap(self.heading + ang)
            barrel_close = np.any((types == E_BARREL) & (edist < 160) & (np.abs(eang) < 10))
            weapon = int(v[V_WEAPON])
            rocket_close = weapon == 5 and d < 180
            # pistol / chaingun: only the first shot after releasing the trigger is accurate
            tap = weapon in (2, 4) and d > 250 and self.fired_last
            if abs(ang) < 7.0 and not barrel_close and not rocket_close and not tap:
                a[ATTACK] = 1
            # hold ground and strafe (harder to hit) instead of walking into more monsters
            if self.t % 14 == 0 or dist[16 if self.strafe_dir > 0 else 48] < 48:
                self.strafe_dir = -self.strafe_dir
            move = wrap(face + 90.0 * self.strafe_dir)
            hitscan_far = types[j] == E_HITSCAN and d > 400
            if (types[j] == E_MELEE and d < 220) or (health < 35 and d < 600):
                move = wrap(face + 180.0 - 30.0 * self.strafe_dir)  # back off: melee monster / low health
            elif hitscan_far and health < 50 and len(self.trail) > 3:
                back = self.trail[0] - self.pos  # break line of sight: back the way we came
                move = math.degrees(math.atan2(back[1], back[0]))
            elif (d > 700 or hitscan_far) and health > 50:
                move = wrap(face + 35.0 * self.strafe_dir)  # far away: close in (pistol is inaccurate far)
        else:
            enemy_rays = np.flatnonzero((hits == HIT_ENEMY) & (dist < 900))
            if len(enemy_rays) and self.ignore_enemies == 0 and (self.hurt_timer > 0 or dist[enemy_rays].min() < 400):
                # an enemy outside the field of view (rays are 360 degrees): face it, keep walking
                i = int(enemy_rays[np.argmin(dist[enemy_rays])])
                face = wrap(self.heading + (i * RAY_STEP if i < NUM_RAYS // 2 else i * RAY_STEP - 360.0))

        if self.unstick > 0:
            self.unstick -= 1
            move = wrap(self.heading + (180.0 if self.unstick > 5 else 0.0) + 60.0 * self.unstick_dir)
            face = wrap(self.heading + 40.0 * self.unstick_dir)
        self._move_toward(a, move, dist)
        turn = 0 if face is None else self._turn_toward(wrap(face - self.heading), 4.0 if enemies.any() else 8.0)

        # USE when something is right in front (doors, switches, exit switches; use range is 64).
        # Doom only triggers USE on a fresh press, and pressing it on a door that is still moving
        # reverses the door: press once, then wait ~1.5 s (a door needs ~9 steps to open).
        self.use_cooldown = max(0, self.use_cooldown - 1)
        if ((front < 70 and self.use_cooldown == 0) or self.press_use) and not self.use_last:
            a[USE] = 1
            self.use_cooldown = 12
            self.press_use = False
        self.use_last = bool(a[USE])  # USE only triggers on a fresh press

        if turn > 0:
            a[TURN_L] = 1
        elif turn < 0:
            a[TURN_R] = 1
        self._apply_turn(turn)
        self.fired_last = bool(a[ATTACK])
        self._check_stuck(None if enemies.any() else move)  # strafing in a fight is not being stuck
        return a

    def _closet_sweep(self, dist, front) -> float | None:
        """Switches (exits, doors) are mostly in small rooms and alcoves. In a small enclosed space,
        walk up to each wall direction (8 world directions) once and press USE against it."""
        if self.sweep is not None:
            self.sweep_age += 1
            want = self.sweep[2] * 45.0
            if abs(wrap(want - self.heading)) < 12 and front < 36:
                self.press_use = True  # touching the wall: press USE now (ignores the cooldown)
                self.swept.add(self.sweep)
                self.sweep = None
                return None
            if self.sweep_age > 25:
                self.swept.add(self.sweep)
                self.sweep = None
                return None
            return want
        enclosed = self.force_sweep > 0 or (np.median(dist) < SWEEP_MEDIAN and np.percentile(dist, 90) < SWEEP_P90)
        if not enclosed:
            return None
        cell = self._cell(self.pos)
        best = None
        for k in range(8):
            if (cell[0], cell[1], k) in self.swept:
                continue
            rel = wrap(k * 45.0 - self.heading)
            i = int(round(rel / RAY_STEP)) % NUM_RAYS
            if dist[i] < 260:
                cost = abs(rel)
                if best is None or cost < best[0]:
                    best = (cost, k)
        if best is None:
            return None
        self.sweep, self.sweep_age = (cell[0], cell[1], best[1]), 0
        # also count this direction as swept from the neighbouring cells (same small room)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                self.swept.add((cell[0] + dx, cell[1] + dy, best[1]))
        self.swept.discard(self.sweep)
        return best[1] * 45.0

    def _move_toward(self, a, move: float | None, dist) -> None:
        """Walk toward a world direction whatever we are facing: forward/back + strafe."""
        if move is None:
            return
        rel = math.radians(wrap(move - self.heading))
        i = int(round(math.degrees(rel) / RAY_STEP)) % NUM_RAYS
        if dist[i] < 26 and dist[(i + 1) % NUM_RAYS] < 26 and dist[i - 1] < 26:
            return  # wall right there
        c, s_ = math.cos(rel), math.sin(rel)
        if c > 0.38:
            a[FWD] = 1
        elif c < -0.38:
            a[BACK] = 1
        if s_ > 0.38:
            a[LEFT] = 1
        elif s_ < -0.38:
            a[RIGHT] = 1

    def _check_stuck(self, move) -> None:
        """No progress for a while although we want to move: back off sideways, give up the goal."""
        if move is None or self.unstick > 0:
            self.trail.clear()
            return
        if len(self.trail) == self.trail.maxlen and np.linalg.norm(self.trail[-1] - self.trail[0]) < 40:
            self.unstick = 10
            self.unstick_dir = 1 if self.rng.random() < 0.5 else -1
            self.target = None
            if self.goal is not None:
                self.blacklist.add(self.goal)
                self.goal = None
            self.trail.clear()

    def _navigate(self, obs, dist, hits, types, edist, eang, health, keys_held, front) -> float | None:
        """World direction to walk in: visible items worth a detour, else the planned path to the
        nearest frontier, else the best local direction."""
        v = obs["vitals"]
        want = (types == E_KEY) | (types == E_WEAPON)
        if health < 80:
            want |= types == E_HEALTH
        if v[V_ARMOR] < 50:
            want |= types == E_ARMOR
        if v[V_WEAPON_AMMO] < 20:
            want |= types == E_AMMO
        want &= edist < 600
        if want.any():
            # only items we can walk straight to (the ray toward them isn't stopped by a wall first),
            # and not ones we already chased for a while without getting them
            ray_i = np.round(eang / RAY_STEP).astype(int) % NUM_RAYS
            want &= ~((dist[ray_i] < edist - 24) & (hits[ray_i] != HIT_ITEM))
            for j in np.flatnonzero(want):
                h = math.radians(self.heading + float(eang[j]))
                c = self._cell(self.pos + float(edist[j]) * np.array([math.cos(h), math.sin(h)]))
                if self.item_steps.get(c, 0) > 40:
                    want[j] = False
        if want.any():
            j = int(np.flatnonzero(want)[np.argmin(edist[want])])
            h = math.radians(self.heading + float(eang[j]))
            c = self._cell(self.pos + float(edist[j]) * np.array([math.cos(h), math.sin(h)]))
            self.item_steps[c] = self.item_steps.get(c, 0) + 1
            return wrap(self.heading + float(eang[j]))

        # ---- an exit sign in view (seen in 2 of the last 3 frames): go there
        col = exit_sign_column(obs["rgb"]) if self.sign_cooldown == 0 else None
        self.sign_cooldown = max(0, self.sign_cooldown - 1)
        self.sign_seen.append(col)
        seen = [c for c in self.sign_seen if c is not None]
        if len(seen) >= 2 and col is not None:
            if self.exit_dir is None:
                self.exit_steps = 0
            self.exit_dir = wrap(self.heading - 45.0 * col)  # +col = right of centre
        if self.exit_dir is not None:
            self.exit_steps += 1
            if self.exit_steps > 90:  # not reachable from here (window, ledge): ignore signs for a while
                self.exit_dir, self.sign_cooldown = None, 200
            elif front < 60 and abs(wrap(self.exit_dir - self.heading)) < 30:
                self.exit_dir, self.force_sweep = None, 60  # arrived: sweep this area with USE
                cell = self._cell(self.pos)
                self.swept = {s for s in self.swept if abs(s[0] - cell[0]) > 2 or abs(s[1] - cell[1]) > 2}
            else:
                return self.exit_dir
        self.force_sweep = max(0, self.force_sweep - 1)

        sweep_dir = self._closet_sweep(dist, front)
        if sweep_dir is not None:
            return sweep_dir

        self.target_age += 1
        self.goal_age += 1
        self.replan_in -= 1
        if self.goal is not None and self.goal_age > 25 + 3 * len(self.path):
            self.blacklist.add(self.goal)  # can't get there (ledge, window, drift): try elsewhere
            self.goal = None
        if self.goal is None or not self.path or self.replan_in <= 0:
            self._plan(keys_held)
            self.replan_in = 12
        if self.goal is not None and self.goal in self.door:
            gp = (np.array(self.goal) + 0.5) * GRID
            dvec = gp - self.pos
            if np.linalg.norm(dvec) < 70:  # at the door: face it and press USE; give up after 2 tries
                want_dir = math.degrees(math.atan2(dvec[1], dvec[0]))
                if abs(wrap(want_dir - self.heading)) < 15:
                    self.press_use = True
                    self.door_tries[self.goal] = self.door_tries.get(self.goal, 0) + 1
                    if self.door_tries[self.goal] >= 2:
                        self.blacklist.add(self.goal)
                    del self.door[self.goal]  # if it opened, rays now pass; if not, rays mark it again
                    self.goal = None
                    self.replan_in = 10  # give the door time to open before replanning through it
                return want_dir
        way = self._waypoint() if self.goal is not None else None
        if way is not None:
            self.target = way
            self.target_age = 0
            return way
        # no frontier known: local choice; walk right up to walls (touching presses switches)
        reached = self.target is not None and abs(wrap(self.target - self.heading)) < 10 and front < 34 \
            and hits[0] not in (HIT_DOOR, HIT_LOCKED)
        if self.target is None or self.target_age > 20 or reached:
            self.target = self._choose_direction(dist, hits, keys_held)
            self.target_age = 0
        return self.target
