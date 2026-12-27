# Experiments

Run the scripts from inside `../code` with `../tools/python/bin/python`.

| Folder | What |
|---|---|
| `scripts/` | Still needed: `mistakes.py` (22 planted mistakes), `bad_inputs.py` (difficult photos), `scales.sh` (coarser pixels), `looks.py`, `above.py`, `modes.py`, `cells.py`, `queue5.sh` (final training as planned for the Mac) |
| `scripts/finished/` | Done, kept as a record |
| `scores/` | Saved scores, print with `--show` |
| `logs/` | Training and test logs |
| `bad_inputs/` | Difficult and broken photos for `bad_inputs.py`, with the scripts that made them |
| `india_laser/` | Laser points of ICESat-2 over Imphal against our surface: `get.sh` fetches them, `lines.py` gives the table, `roofs.py` the building heights, `profile.png` shows two tracks. `kerala.py` chose and cut the squares in Kerala, `kochi_lines.png` shows why ground between palms had to be left out. The paths inside point to a temporary folder and must be set again. |
| `tile_lists/` | Which GAMUS tiles were downloaded |
| `sample_outputs/` | Results of early complete runs |
