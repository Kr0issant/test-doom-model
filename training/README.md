# Heuristic test baseline (organizer testing)

`submission/agent.py` is a **hand-written** agent for testing the DevForge scorer end to end. It is not a
valid competition entry (the rules require trained neural parameters). It uses only the official
observations:

- **Self-localisation:** exact heading from the deterministic turn rates (7.0 / 12.3 / 14.1 degrees per
  step), position by integrating the ego-centric velocity in `vitals` (~100 units of drift per map).
- **Mapping + exploration:** the 64 rays build an occupancy grid; BFS to the nearest unvisited
  frontier; doors are frontier targets (walk up, press USE once, wait while it opens).
- **Switches:** small rooms are swept (walk up to each wall, press USE); red EXIT signs in the RGB
  frame are walked to and swept.
- **Combat:** aims at the nearest reachable enemy (`visible_entities`), tap-fires the pistol/chaingun,
  strafes, backs off from melee monsters and when hurt; shoots unreachable enemies (behind
  bars/windows) only when they're in the crosshair. Picks up keys, weapons, and health/armor/ammo
  when low.

Dev loop (needs the private scorer repo next to this one):

```bash
cd ../devforge-doom-scorer
uv run python ../test-doom-model/training/dev/evaluate.py --seeds 3          # dev maps (training/dev/maps)
uv run python ../test-doom-model/training/dev/evaluate.py --hidden --seeds 3 # the hidden suite
uv run python ../test-doom-model/training/dev/viz.py <wad> out.png <ticks>   # top-down path picture
```
