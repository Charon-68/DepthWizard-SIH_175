# Eight jobs that need no training result: plan

Written on 27 December 2026, before any of them. Asked for by Shourya: plan first, then do them, no mistakes.
Carried out in this session, one after another, test first.

**Rules for all of them:** no network on closed test files. Nothing on Prajna under `~/depthwizard/code` changes while C1 to C9
run. No data and no models in Git. One heavy job at a time (`tools/heavy`). Results are written down whatever they are.
Every change ends with: its own tests, `ruff check .`, all tests, commit, push, GitHub green.

## 1. ISRO's question page
Compare date and comments with our notes. **Done when** the result is in the progress log.

## 2. Faulty height strips in Philadelphia (first, because the rule must stand before a result is seen)
- Look at the heights of the known bad tiles (2000, 2294, 5568, 2972) and some good ones, on Prajna.
- New `scripts/check_strips.py`: a rule from the heights alone, no model asked. Writes `splits/bad_strips.txt`.
- `RandomCrops(..., strips: Path | None)` and `--strips FILE` in `scripts/train.py`. Off by default, so C1 to C9 stay as they are
  and no validation or test tile can disappear. Only C10 uses it. **Changed while doing it:** only the strips count as not measured, the
  rest of the tile is used. Leaving out whole tiles would have thrown away 962 of 2,178.
- Tests: made-up tiles with strips are found; a street grid, a long straight wall, a tower and a tile edge without data are not;
  a strip on the list never counts; an unknown name on the list does no harm.
- Look at a sample of what was found and of what was nearly found. **Done when** few good tiles are lost and the numbers are in
  `docs/EXPERIMENTS.md` with date.

## 3. Clean install and Windows
- Fresh clone from GitHub into an empty folder, `sh start.sh --model S4`, one sample through the page, one photo through the command.
- New `.github/start_check.py`: starts the start script like a person, waits for the page, runs a sample, fetches every file, stops.
  With a small untrained model, since none is published. Runs on Linux, macOS and **Windows** machines of GitHub, with all tests.
- **Done when** all three are green. A person on a real Windows computer is still needed.

## 4. Two missing comparisons
- New `scripts/evaluate_simple.py`, validation only:
  a) Depth Anything V2 Small untouched, with one scale and offset fitted on our training tiles; also with a scale fitted to the
  true heights of each tile, which nobody has in real use, as its best case;
  b) ridge regression from colour and local texture, fitted on the same training tiles.
- Both are shaped like our networks, so `evaluate.score` and `evaluate_scenes.score` treat them exactly like S4.
- **Done when** both tables are in `docs/EXPERIMENTS.md`.

## 5. Building list
- New `src/buildings.py`: `find_buildings(result) -> list[Building]`; `save` writes `buildings.geojson` (longitude and latitude) and
  `buildings.csv` (opens in Excel). Per building: height, ground and top above sea level, area, place, probable error if known.
- S4 cannot tell a tree from a house. Limits are set on training tiles, then precision and recall are measured once on the 60
  validation tiles and printed in the docs. If it is poor, the name and the text say so.
- Photo without place: CSV with pixel positions. Without scale: no list, because there are no metres.
- Tests: two boxes give two entries with right height, area and place; a green crown is left out; a box cut by the border is marked;
  turned grids; empty photo; nothing raised.

## 6. Stress tests with S4
- `bad_inputs.py` and `mistakes.py` (22 planted mistakes, text of 21 and 22 adapted, new ones for the new code).
- Five journeys in a real browser: sample; own GeoTIFF with reference; JPG without scale; JPG with scale; wrong file, then a right one.
- **Done when** no traceback, no missed mistake, or a fix with a test.

## 7. Documents
README with real pictures, `TECHNICAL.md`, `REQUIREMENTS.md` (the text on India is out of date), final report, 6 slides, demo script.
Numbers of the final model stay visibly open in the drafts. Every number is checked against its score file.

## 8. Final check
All tests, all links, clean Git state, log, list of what needs Shourya.

## Most likely to go wrong
1. A strip rule that throws away good city tiles. So: look at what it finds.
2. Tests that pass only on this Mac (paths, line ends, file locks on Windows).
3. A building list that sells trees as houses.
4. A comparison that is unfair to the simple method. So: also its best case.
5. Old numbers in the documents. So: compare with the score files.
