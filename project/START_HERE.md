# DepthWizard: start here

**The report for the next session. Read this first.** Written 28 December 2026, 00:40, when Shourya paused the work. The diary with every detail is `reports/PROGRESS_LOG.md`, the older start file `archive/START_HERE_2026-12-27.md`.

## In one minute

- **What it is:** our entry for Smart India Hackathon 2026, ISRO problem 26175. One photo from above in, heights (GeoTIFF) and an interactive 3D view out, also without internet. The app works from start to end.
- **Online:** code https://github.com/Charon-68/DepthWizard-SIH_175, website https://charon-68.github.io/DepthWizard-SIH_175/
- **Final network: C10x** (Shourya's choice, made before its scores were seen). Average error (RMSE) 6.40 m on the validation places, probably too good because they were used for many decisions. Uncertainty map: C11b, same heights.
- **Final test: done on 31 December 2026, never again.** France against laser: 7.58 m, elevation model alone 9.32 m (difference -1.74, range -2.38 to -1.19). American tiles: 3.98 m above ground, S4 4.57. India: **no gain measured** (Kerala ground 2.32 against 2.30, Chamoli 10.66 against 10.56). Things of 20 m and taller come out 12 m too low in France. The network does not change any more.
- **Published on 1 January 2027** (Shourya's yes): release v2.0 on GitHub, `depthwizard-v2.safetensors`, 671 MB, the tested file C11b. README and TECHNICAL.md have the final numbers.
- **Not done:** slides, reports, website and film with the final model (the website still shows C5b, the film C5).
- **New Delhi, 1 January 2027:** DFC2023 (Shourya's download) has building heights there. Version 2.0 fails on them: 15.49 m, one guess for all buildings 9.63 m, 12.9 m too low. D1 (longer training): a tie, 6.27 against 6.40 m. D2 (tall places picked more often): not accepted, tall things 0.84 m less too low, 1 m was asked. D3 (with these photos): buildings 5.38 m, but it lifts streets by 2.8 m, so not accepted. **D4 (version 2.0 tells the heights between the buildings) passes all three rules on the open photos: buildings 6.23 m, streets not lifted, other places as before.** **Confirmed on the 36 closed photos, scored once: 5.05 m, version 2.0 12.93 m, one guess for all 7.61 m.** These photos are used up now. The repeat D4b passes the three rules too (6.63 m on the open photos). **D4 is the network to build on.** It has no uncertainty map yet and is not published. Shourya decided to publish nothing until Hong Kong is trained. **H1 and H1b** (D4 plus 36 laser sheets of Kowloon) are judged by the rules in `EXPERIMENTS.md`; rules 2 and 3 hold (New Delhi only just, and worse than D4), Atlanta's tall things did not get better. **Rule 1, 2 January 2027: taken, by a rule changed before the scoring** (towers in the unseen city district T11-SW-B 52.8 to 42.8 m and 53.4 to 44.9 m; by the first rule, on the wooded mountain T7-NW-C, it would have failed: tall trees 14% and 39% worse). It does not carry over to Atlanta or New Delhi. New closed districts T11-SE-A and T7-SW-C load in `raw/hongkong` (`get3.log`): score H1, D4 and version 2.0 on them once. Running or planned: D2, and D4 (as D3, with the heights of version 2.0 between the buildings). Rules in `code/docs/EXPERIMENTS.md`. 36 photos of New Delhi are closed: score them once, and only if D4 passes.
- **Critical look at everything, 1 January 2027:** `reports/ANALYSIS_2027-01-01.md`. In short: more training on the same data is nearly used up, the presentation (half of the marks) still shows old networks, and India is the open wound.
- **What can be done about each gap, and how likely it is:** `reports/GAP_PLAN.md`. Website, film and slides wait until about February 2027 (Shourya, 1 January 2027).
- **Direction since the evening of 1 January 2027:** safe height file, then new training data (Hong Kong, Tokyo), then tests like the final. Last part of `reports/GAP_PLAN.md`. Hong Kong's first district loads on Prajna in `raw/hongkong` (`get.log`), ISRO's sample photos on the Mac in `code/data/bhoonidhi`.
- **What holds us up:** nothing. Prajna works again since 31 December 2026.

**Update, 31 December 2026, evening.** All in `code/docs/EXPERIMENTS.md`:
- Repeats: C4b and C5b are a tie. The rule said C4b, Shourya chose the extras for their two functions.
- Final trainings: C10 6.46 m, C10x 6.40 m. About 0.3 m better than the short runs, from more steps and from leaving out bad strips, which cannot be told apart.
- Settings of the final test: nothing changes (joining as it is, no mirrored looks, photos up to 10 m, leaning photos as they are).
- Uncertainty: C11 failed its check, C11b is taken. It ranks errors rightly, but is too sure in Atlanta (53%) and too careful elsewhere (75%), where 63% would be right.
- India, open ground: in Imphal the elevation model alone is better by 0.32 m, near Kochi a tie. Say so openly.

## First steps in the next session

1. **Log in** if Prajna is needed: campus VPN on, Shourya types `ssh prajna` in the app's terminal, with password and code there, never in the chat. At most one look at the queue every half hour.
2. **Do not run the final test again.** Results: end of the chapter "The final test" in `code/docs/EXPERIMENTS.md`, scores in `experiments/scores/final_test/`. Final model: `~/depthwizard/runs/C11b/model.safetensors` on Prajna, SHA-256 `59ea64f8...a248a9`.
3. **Never claim a gain in India.** The one on the open places did not repeat.
4. **The network is published.** Never replace the file of release v2.0: `src/weights.py` accepts only this checksum.
5. **Then the presentation, half of the marks:** website, film, slides and README with the final network. From Shourya: theme, team ID, team name.

## What was done

| When | What |
|---|---|
| 24 and 25 December | Version 2 of the program: app, 3D view, exports, tests, documentation. Small networks S1 to S4 trained on this Mac |
| 26 December | Prajna: 10,299 training tiles from 8 places collected and checked. Networks C1 to C9 planned and trained. Rivals and datasets looked up |
| 27 December, night | Prajna stops starting jobs. Eight jobs without training (clean install, Windows on GitHub's computers, list of buildings, stress tests, slides, film). Website built and put online by a side chat |
| 27 December, morning | Kaggle as backup, first run: website places with C5b, tests of joining, India, grey photos |
| 27 December, afternoon | 81 GB of training data to Kaggle (private). First training there: six hours, nothing finished, nothing saved |
| 28 December, 00:07 | Improved training script started. Website now shows C5b everywhere. Everything brought to GitHub |

## Results so far (validation, not the final test)

RMSE in metres of absolute heights, 12 Swiss validation scenes of 1 km:

| | All | Urban | Sparse | Hilly | Forest |
|---|---|---|---|---|---|
| **Against laser** | | | | | |
| Elevation model alone (Copernicus, 30 m) | 7.85 | 9.68 | 2.81 | 8.57 | 8.48 |
| S4 (small, trained on the Mac) | 6.49 | 7.91 | 2.16 | 6.75 | 7.47 |
| C5b (large, short training) | 6.27 | 7.47 | 2.02 | 6.53 | 7.42 |
| **C10x (final)** | **6.09** | **7.24** | **1.94** | **6.39** | **7.18** |
| **Against SRTM, averages of its 30 m cells** | | | | | |
| Elevation model alone | **4.28** | **3.34** | **2.30** | **5.28** | **5.37** |
| S4 | 5.60 | 4.41 | 2.73 | 7.35 | 6.63 |
| C5b | 5.89 | 4.52 | 2.76 | 7.80 | 7.03 |
| C10x | 5.89 | 4.65 | 2.75 | 7.77 | 6.98 |

So we are closer to real heights and farther from SRTM, which shows no buildings.

**All runs**, average of five errors in metres (four Swiss landscapes and Atlanta), smaller is better: C1 7.12, C2 6.92, C3 7.43, C4 failed, C4b 6.81, C4b1 6.73, C4b2 6.72, C5b 6.72, C5b1 6.74, C5b2 6.53, C10 6.46, **C10x 6.40**, C5 7.04, C6 6.96, C7 6.98, C8 6.91, C9 failed. C4 and C9 failed because the learning rate 5e-4 is too high for the large network.

**India, C10x against laser from space** (open ground / raised things): Imphal ours 1.02 / 2.64, elevation model alone 0.70 / 3.30. Near Kochi ours 2.00 / 6.38, alone 2.07 / 7.09. So raised things get better (few pieces: 41 and 60). Open ground gets worse in Imphal and is a tie near Kochi.

**Weak spots:** things over 20 m come out too low (a 217 m tower in Basel became 44 m with the small network), India, one Cartosat photo only looked at and without true heights (Bhubaneswar), height jumps in square blocks in large forests, a large file (671 MB, 9 s for 1000 x 1000 pixels on this Mac, 32 s without graphics card).

**Joining with the elevation model stays as it is** (measured on 27 December, log of 09:00). Mirrored looks help a little everywhere (0.03 to 0.18 m). Use them in the final test or not: decide it in the protocol before the test.

## Website, film, slides

- **Website:** eight places and all numbers use C5b since 28 December. How to build it: `code/website/README.md`. Online are only the light files (branch `gh-pages`, no `layers.bin` and `photo.webp`).
- **Film** (`media/videos/DepthWizard_demo.mp4`, also on the website) still shows the older network C5. Make it again with the final model, not before.
- **Slides** (`reports/slides/`): blank boxes for theme, team ID and team name, which Shourya fills in.
- Small thing to mend: `Listener` in `code/website/export.py` wraps the network again for each place and gets slower. The same mistake was mended in `experiments/scripts/join_cache.py`. Test first.

## Kaggle and Prajna

- **Kaggle** (all scripts in `experiments/scripts/kaggle/`): the run "Height tests" is public (Shourya wants that). The two data packages are private, because their photos and heights belong to others. The run "Height training" is private, because its output holds trained networks, and publishing the model is a separate decision.
- **Prajna:** our folder is `~/depthwizard/`. Login node: only light work. Computers with GPUs have no internet. Send jobs with `code/cluster/send.sh`, queue commands need `bash -lc`.
- **This Mac:** no training and no networks over many photos, it freezes.

## What is where

Everything about DepthWizard is in this one folder, `~/Downloads/DepthWizard-SIH2026`:

| Folder | What is in it | On GitHub? |
|---|---|---|
| `code/` | The project itself, a Git repository: branch `depthwizard/v2` of github.com/Charon-68/DepthWizard-SIH_175 (public) | Yes, all of it |
| `data/` | Training photos and heights, laser scenes, Indian test scenes (6.8 GB). See `data/README.md` | No, too large |
| `models/` | Trained models and downloaded starting networks. **The final, tested and published one is in `models/C11b/`** (training step before it: `models/C10x/`). See `models/README.md` | No |
| `experiments/` | Lab scripts, saved scores, logs, difficult test photos. See `experiments/README.md` | Scripts, scores and logs, in `project/experiments/` |
| `reports/` | `PROGRESS_LOG.md` (diary, newest at the end), `FINAL_REPORT_DRAFT.md`, `DEMO_SCRIPT.md` (demo, backup plan, hard questions), `slides/` (six slides), `RESEARCH.md` (sources with links), `README_DRAFT.md` (what to change in the README at the end) | Yes, in `project/reports/` |
| `media/` | The demo film, the two older explainer videos with their Blender file, and screenshots | No |
| `website/` | The finished website. Made from `code/website/` | Yes, branch `gh-pages` |
| `tools/` | `python/` (Python with all packages), `heavy` (runs one heavy job at a time) | No |
| `archive/` | Logs of the first night and the restart report as first written. Not needed for the work | No |

`code/data` is a link to `data/`, so every command in the documentation works from inside `code/`.
`main` and `depthwizard/v2` on GitHub are kept the same.

Start the app (opens in the browser):

```bash
cd ~/Downloads/DepthWizard-SIH2026/code && ../tools/python/bin/python -m scripts.app --model ../models/S4/model.safetensors
```

Run the tests:

```bash
cd ~/Downloads/DepthWizard-SIH2026/code && ../tools/all_tests
```

After changing this file, `reports/` or lab scripts, bring them to GitHub: `tools/copy_to_github`, then commit and push in `code/`.

If this folder is moved or renamed: the lab scripts, `tools/heavy` and `tools/python/bin` contain its path and need it replaced. `code/`, `data/` and `models/` work anywhere.

## Decisions already made (do not reopen without a reason)

1. Network: the largest one, **Depth Anything 3 Mono-Large** (Apache 2.0), won by the rule written down before (27 December). Depth Anything V2 Small stays as reserve for weak computers. V2 Base and Large forbid commercial use.
2. Swiss scenes in training: kept. Wide loss (delta 10): dropped. Half precision on the Mac: dropped.
3. Surface = elevation model + detail finer than 30 m (half a cell for finer models, nothing below 4 m cells). Cubic enlargement, **to be decided again with the final model**: it helps the plain elevation model (7.97 to 7.85 m) and S2 (6.86 to 6.81), but not S4 (6.46 to 6.49), and it moves everything away from SRTM (S4 5.03 to 5.60). It is one word in `on_photo_grid`, `src/terrain.py`.
4. Both versions are always saved, each with its score: "buildings and trees" (closer to laser) and "large shapes only" (closer to SRTM). ISRO's README says LiDAR or reference data, its FAQ says "such as SRTM or Copernicus". Nobody has asked ISRO which one it is.
5. GAMUS pixels are 0.25 m, not the published 0.33 m.
6. French scenes, Indian scenes, the 40 closed Kerala squares and the 150 GAMUS test tiles are **final tests: no network has been run on them.**

## Later steps

### 2. Before the final test
- The rules are written in `docs/EXPERIMENTS.md`, "The final test" (26 December, before any run). Still to add there before the run: checksums of the three models, commit, and the settings that were open.
- `COARSEST` is decided: 10 m (27 December, on validation scenes).
- Rebuild the "with or without detail" table with the final model.

### 3. Final test, once
Old (`models/version1/v1.safetensors`) and new model together: `scripts.evaluate --split test`, `scripts.evaluate_scenes --split test --also-at ...`, `scripts.evaluate_india`, `scripts.evaluate_laser_points` (closed Kerala squares, on Prajna in `data/kerala/closed`). With 3 to 6 scenes per landscape, list every scene and give no narrow ranges.

### 4. Publish and finish
- Done on 1 January 2027: checksum in `src/weights.py`, release v2.0.
- The edits in `reports/README_DRAFT.md`, every @@ in `reports/`, the slides (their notes say which numbers).
- Once more with the final model: clean clone, 35 planted mistakes, bad inputs, user journeys, list of buildings, one fresh review.
- Look at ISRO's FAQ again for new answers.

### Small things still open from the reviews
- A comparison with SRTM must be stated first where we lose (method review, point 2).
- France: the test scene Mouthe lies 11 km from the Swiss training scene Le Brassus. Say so.

## Decisions only Shourya can make
- Publishing the model (place and files are named first).
- Theme, team ID and team name on the slides, the stage of the hackathon and its dates.

## Rules that stay
Code, reports and lab scripts may be pushed to our own repository, `main` too (Shourya, 26 and 28 December: nothing in the project needs to be kept private). Still not in Git: passwords and keys, training data, models. No releases, published models or spending without asking. No licence for the code. Photo and heights of Joshimath are CC BY-NC: test only, never bundle. The final tests are scored once, after the protocol is written. Failing test first, one topic per commit. Never invent results, report failures too.
