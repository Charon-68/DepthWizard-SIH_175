# DepthWizard v2: progress log

A diary, newest at the end. For the current state read `../START_HERE.md`.

Entries up to 25 December name the old places. Since 26 December they are:

| Old | New, in `~/Downloads/DepthWizard-SIH2026` |
|---|---|
| `~/overnight/DepthWizard-SIH_175` | `code/` |
| `~/overnight/_exp/runs`, `runs/v1` | `models/`, `models/version1` |
| `~/overnight/_exp/weights` | `models/pretrained` |
| `~/overnight/_exp/*.py`, `*.sh` | `experiments/scripts` (finished ones in `finished/`) |
| `~/overnight/_exp/scores`, `*.log` | `experiments/scores`, `experiments/logs` |
| `~/overnight/_audit/scenes/data`, `_audit/india/scenes` | `data/scenes`, `data/scenes_in` |
| `~/overnight/.venvs/depth`, `_tools/heavy` | `tools/python`, `tools/heavy` |
| `DEPTHWIZARD_HANDOFF.md`, `_REPORT.md`, `_DEMO.md` | `START_HERE.md`, `reports/FINAL_REPORT_DRAFT.md`, `reports/DEMO_SCRIPT.md` |

Brief: strongest honest SIH 26175 entry. Branch `depthwizard/v2` from `overnight/improvements` (a1e5c9f) in ~/overnight/DepthWizard-SIH_175.
Rules that matter: no push/merge/publish without asking; one heavy job at a time (`~/overnight/_tools/heavy <cmd>`); keep 8 GB disk free; runs capped at 60 min; final test set scored once.

## Log
- 25 Dec: started. Phase 1. Python env: ~/overnight/.venvs/depth. Old model: runs/unet/best.pt (not in git).
- OFFICIAL STATEMENT FOUND: https://www.sih.gov.in/sih2026PS (26175) + ISRO FAQ https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026/issues/1 (read by me). 50% = absolute DSM accuracy (RMSE, MAE, correlation; urban/sparse/hilly/forested), GeoTIFF in -> absolute DSM out matching SRTM/Copernicus; PNG/JPG -> relative DSM. 50% = interactive 3D (Unity/Three.js/Babylon), first person, heights + slopes, upload, validate against reference, standalone (local web app is fine). Test images: Cartosat-2S 0.6 m nadir; must work 0.35-10 m. Any model/DEM allowed. Idea submissions closed; finale Dec 2026 -> ask user which stage.
- Decision: evaluation = (a) GAMUS val/final test, (b) open georeferenced lidar scenes in 4 landscapes with Copernicus DEM alone as baseline. Extra diverse training data: Switzerland (swisstopo). External final test: France (IGN).
- Baseline (a1e5c9f, fresh clone): install 34 s (pip cache), 1.1 GB env, 39 tests 20 s, flythrough 48 frames 16 s / 0.7 GB RSS, 7.8 MB GIF; prediction 0.14 s MPS (0.97 s first), 2.65 s CPU per 1024x1024.
- Research: viewer = three.js r188 bundled to one classic script, custom tops+walls mesh, offline single HTML (iPhone Files preview runs no JS). Encoder candidates: ImageNet ResNet-34 (torchvision, BSD) or Depth Anything V2 Small (Apache-2.0). Rivals mostly fine-tune Depth Anything V2 + three.js; two of five barely beat the plain DEM.
- Commits: downloader compact/resumable (tests). Next: splits/v2.json (needs NYC id geography from the data audit: ~/overnight/_audit/data/GEOGRAPHY.md), audits running.
- Evaluation locked: splits/v2.json (test 150 / val 60 / train 960; NYC ids = row*185+col, verified by drawing the city; NYC val = rows 123-136 of official train). Final test must be scored ONCE at the end, old and new model. src/scores.py = per-tile sums, paired bootstrap.
- Training speed on this M1 (8 crops of 256 px): small U-Net 18.0k steps/h, ResNet-34 U-Net 7.6k, ConvNeXt-Nano 6.3k, Depth Anything V2 Small (252 px) 5.6k, 392 px x4 4.0k; all under 3.7 GB.
- RUNNING: GAMUS download -> data/gamus_v2 (log ~/overnight/_exp/download.log; rerun `python -m scripts.download_gamus_samples --tiles splits/v2.json --out data/gamus_v2` to resume). Pretrained weights in ~/overnight/_exp/weights (all Apache-2.0). Scene fetcher agent -> ~/overnight/_audit/scenes.
- Idea: work at a fixed 0.5 m pixel (photo resampled to it, training with blur/zoom augmentation), DSM = DEM + fine detail of predicted height; choose on Swiss val scenes; fall back to plain DEM at pixel sizes where the model does not help on val.
- docs/PLAN.md written and committed; critic agent aff9ce44330a3cacb is attacking it. Built so far on depthwizard/v2: downloader, splits, scores, crops, networks, model file, resumable trainer (scripts/train.py), photo reader. NYC ids are column-major (n+1 = south, n+185 = east; test = columns 0-123, val = 123-136, train >= 137).
- RESULT zero-shot Depth Anything V2 Small on 12 old val tiles, correlation with height: DC 0.15, PHL 0.46 (at 0.5 m/px) -> fine-tuning is essential. transformers v5 renamed attention weights: load the original file with from_pretrained only; PIN transformers.

## Audit: 3D view and judge (a33f..., done; evidence in ~/overnight/_audit/view/_frames)
CONFIRMED twice by the agent. C = Critical, H, M, L.
- C1 no height map for the user's own photo (only a GIF) -> src/pipeline.save, scripts/predict.py
- C2 orbit only, camera never over the photo (0 of 360 positions) -> new viewer (first person, guided flight)
- H1 predicted buildings look melted (jumps >1.5 m: 213,187 measured vs 1,594 predicted, NYC_18254) -> better model + viewer walls
- H2 small photos put the camera inside trees (altitude ignores terrain) -> viewer collision; old GIF script to fix or retire
- H3 first README command shows brown streaked trees (DC_01_25) -> new first command and example
- M: 0.1 m/px fills the screen; jerky 12.5 fps/3.84 s; hero image shows laser heights under "photo in, heights out"; laser needles up to 144 m (PHL_3725)
- L: far aliasing; 128-colour palette dulls roofs; narrow photos leave half empty; shading recomputed per frame; README GIF command not documented
- Projection maths is RIGHT (20 m box matches hand calculation within 1 px). Leave alone: projection, near walls, shared palette, supersampling, baselines.
- Old model: windows of 518 px make it better (old 18 test tiles 5.97 -> 5.78), so the comparison gives the old model the windows.
- Running: queue1 (S2, S1, S0) log ~/overnight/_exp/queue1.log; viewer builder a649579a3991fa8f7 in ~/overnight/_wt/viewer; web app scripts/app.py + src/app.html being written.

## KEY FINDING (High, CONFIRMED by me): GAMUS pixels are 0.25 m, not the paper's 0.33 m
- Areas: at 0.33 m DC tiles cover 247 km2 (city 177), PHL ids 739 km2 (city 370). At 0.25 m: 141 and 424.
- Tennis courts (23.77 m): DC_33_09 about 92 px -> 0.258; PHL_1527 about 96 px -> 0.247. NYC grid step 256 m hits JFK, Forest Park etc. -> 0.25.
- So version 1's README scale and its 3D view were wrong by a third. GAMUS_PIXEL = 0.25 from here on. No training was done with 0.33 (queue1 stopped before its first step).
## Plan critic (aff9..., done), accepted: scale per city; report lidar accuracy and Copernicus agreement separately; validate at 0.35/0.6/1.2/2.5 m; big photos in windows; warn on datum offsets; fix --minutes resume bug; clip heights below 0 in training; cut S4 and S5, keep S0-S3 + Swiss scenes; three seeds. Not accepted: model file inside the repo (user's rule: no large model files).
## Repo/security audit (a0f7..., done): README clone command fails on main; heights never saved; "quick check" overwrote best.pt (fixed: refuses); 16-bit white (fixed: photo.py); no LICENSE (needs Shourya); EPS named .jpg starts Ghostscript (to fix: formats=); HDF5 external storage reads local files (to fix); unpinned requirements; dead scripts to delete; pandas/tqdm/torchvision unused.

## Audit: training and scoring (a529..., done) - CONFIRMED items
- C: GroupNorm lets distant content change heights (PHL_6303 patch 0.35 -> 20.5 m). -> ResNet decoder must use BatchNorm; windows bound the effect.
- H: tall things missed (bias -12 m at 20-30 m, -17 m at 30-50 m); brightness 0.7x adds 2.5 m (now recolour augmentation); DC_44_37 has wrong heights (92% of building pixels under 1 m); baselines too easy (add "0 m" and "class average per city"); 18 tiles are too few (range 3.9-6.4 m).
- M: loss nearly L1 (squared error gave 5.05 vs 5.25/5.21 after 250 steps, one seed); 55-57% of batches have no tall building; checkpoint choice is noise (now none).
- Fine: scoring matches an independent NumPy version; same seed gives same weights; CPU = MPS.
## Audit: prediction and bad input (aa12..., done) - files: /private/tmp/claude-501/s/189822840758/scratchpad/dw (photos/, bad/, b1..b7.txt, t.sh, log1 = before)
- C: 12 MP photo out of memory (capped run); C: 11-bit, float and 16-bit files read black/white (fixed: photo.py); H: transparent borders become terrain and spoil the rest (to do: fill unseen pixels); sideways phone photos (fixed); no warning for non-aerial photos (to do: say it in the page); tracebacks (fixed in predict.py).

## Audit: data (a52d..., done; scripts in ~/overnight/_audit/data/_out)
- H: scale 0.25 m confirmed independently (city spans, DC lane markings 0.26). H: heights erased around the US Capitol: DC_44_37, DC_44_36 (over 90% of building pixels under 1 m), DC_45_35 57%. H: v1's Philadelphia "win" came from a weak baseline (class average per city: PHL 2.17 vs model 2.95; overall 5.50 vs 5.97). H: v1 splits touch. 
- M: tree heights differ by city (median DC 12.5, NYC 10.0, PHL 3.3 m); NYC trees speckled (4.84 m RMS from 5x5 median: a floor for smooth models); DC trees start at exactly 3.00 m (class baseline leaks height). PHL spikes up to 159 m.
- Classes: 3 building, 6 tree in all cities. Offsets photo-height: DC 3 px (0.75 m), NYC and PHL 1 px.
- RULE fixed before any scoring: reject a tile when buildings cover at least 2% and over 40% of building pixels are under 1 m. List goes to splits/bad_tiles.txt.

## 13:40 state
- Commits up to "Let the split list hold more training tiles". Uncommitted: scripts/app.py, src/app.html, tests/test_app.py, notebooks/train_on_gpu.ipynb (has {DELTA} to fill in), src/viewer.py (THROWAWAY STUB, never commit; the viewer branch brings the real one).
- Running: ~/overnight/_exp/queue1.sh (S2 Depth Anything, S1 ResNet-34, S0 small U-Net on data/screen, 1,500 steps); GAMUS download stages; viewer agent (branch viewer); scene agent.
- S2 is slow (1.4 s/step, not 0.64): the Mac is short of memory (user's Spotify, Brave, mysqld and another Claude session with Playwright). Do not stop those.
- New scripts: evaluate_scenes, scenes_to_tiles, inspect_tile, check_tiles. runs/v1/v1.safetensors re-saved with 0.25 m.
- Bad inputs: ~/overnight/_exp/bad_inputs.py (run from the repo; first half checked and fine; rerun with the final model, also with --big).

## 14:22 state
- GAMUS download DONE (all done 14:14). TODO: rerun check_tiles on data/gamus_v2 + data/gamus_small, commit splits/bad_tiles.txt if it changes.
- Viewer branch head ddc317b (worktree ~/overnight/_wt/viewer): reviewed by me, code good; measured 60 fps while flying at 2256x1800, page shows after 0.7 s (tile) / 1.1 s (12 MP), camera never below terrain, no requests. NEXT: merge over the stub src/viewer.py, let the app's header allow the page's font.
- New commits on depthwizard/v2: 8eedfc8 (--pieces: split a batch to save memory).
- New, uncommitted: tests/test_docs.py (every command and link in README/docs/notebook must be real; fails until the new README replaces the old one).
- ~/overnight/_exp/mistakes.py REPO [first last]: 22 planted mistakes; 20 fit, numbers 21-22 (viewer) need their text adapted after the merge.
- ~/overnight/DEPTHWIZARD_REPORT.md: draft with findings; @@ marks what is missing.
- Full suite at 14:05: 160 passed + 44 (training/network/crops) passed; only the 5 README commands failed.
- LESSON: the Mac swaps when training runs together with pytest or Chrome. Run ONE thing at a time; freeze training with kill -STOP / -CONT if needed.
- Queue: S2 (Depth Anything) resumed from step 500 at 14:04, then S1, S0.

## 14:31 STOPPED: usage limit reached. RESUME HERE
Repo depthwizard/v2 at ad7dadd, nothing pushed. Done since 14:22: viewer merged (48f271a), web app + start.sh/start.bat (cab6963), example St. Gallen (9c33011), scene downloader + lists (ad7dadd).
Uncommitted on purpose: docs/REQUIREMENTS.md (@@NETWORK@@), notebooks/train_on_gpu.ipynb (DELTA = 1.0 until S3 decides; not run locally yet), tests/test_docs.py (5 failures until the new README replaces the old one).
data/scenes is a link to ~/overnight/_audit/scenes/data.

Left running, no tokens needed:
- Training queue ~/overnight/_exp/queue1.sh (S2, S1, S0; log queue1.log). S2 was past step 1000 of 1500 and saved there. If it stopped, run the same script again: it resumes.
- NOT running: the Swiss training scenes stopped at 29 of 60 when the agent was stopped. Resume from the repo: `~/overnight/.venvs/depth/bin/python -m scripts.fetch_scenes --list splits/scenes_ch.json --workers 2` (skips finished scenes). All 24 French and 12 Swiss validation scenes are complete.

NEXT, in this order:
1. Compare S2/S1/S0: python -m scripts.evaluate --data data/screen --split val ... ; write results in docs/EXPERIMENTS.md (also: half precision tried and dropped).
2. If memory is short use --pieces 2 for depth-anything (not possible for resnet34).
3. check_tiles on all tiles; scenes_to_tiles; S3 (delta 10, 3 seeds); S4 with Swiss tiles; blur.py on validation scenes.
4. Final run (max 60 min), then the final GAMUS test and French scenes ONCE, for runs/v1/v1.safetensors and the new model.
5. Fill README draft (~/overnight/_exp/README_draft.md), REQUIREMENTS, SHA256 in src/weights.py; figures.
6. Full suite, bad inputs, mistakes.py (22), start.sh in a clean clone (never run for real yet), five journeys, fresh reviewers, finish DEPTHWIZARD_REPORT.md.
- Check once: compare splits/scenes_ch.json with ~/overnight/_audit/scenes/scenes_ch.json (the agent may have changed it after 14:28).

## NEW CONTEXT FROM SHOURYA (25 Dec, second brief; it wins over the first where they differ)
Situation: IIT Bombay team, nominated for the SIH 2026 national screening (62 IITB teams). Form was due 4 Sep; idea submission reported closed 5 Oct. IIC prototype money (up to Rs 10,000, no equipment, approval before buying) UNCONFIRMED: spend nothing; if a GPU clearly helps, write a one-page budget case (gain, hours, cost, sources).
Requirements R1 PNG/JPG -> relative rDSM. R2 GeoTIFF with CRS -> absolute DSM in metres. R3 standard geospatial export. R4 PNG, JPG, TIFF. R5 pretrained monocular depth model (other methods allowed). R6 calibration by scene statistics, coarse DEM, semantic priors or GCPs. R7 photo projected on a 3D mesh (Unity/Three.js/Babylon). R8 smooth first person + any aerial angle. R9 height and slope tools. R10 upload, explore, validate against a reference. R11 one standalone app, full source, technical docs.
Marks: 50% DSM accuracy (RMSE, MAE, correlation; urban/sparse/hilly/forested), 50% visualisation (projection accuracy, fidelity, navigation, interface, stability, standalone deployment).
FAQ: Cartosat-2S 0.6 m nadir, must work 0.35-10 m, no overfitting to 0.6 m; no sun angle/time in metadata; GeoTIFF scored as absolute DSM against "such as SRTM or Copernicus"; PNG/JPG any reasonable relative scale; any DEM/open data; scored relative to other teams; local web app fine; extras earn no marks; more technical docs after selection.
Design risks: (1) reference may be coarse OR lidar: measure both, make the choice visible to the user. (2) show the unchanged coarse DEM beside us in every GeoTIFF evaluation, say where we lose. (3) vertical datums: convert, record in output, test. (4) GAMUS proves nothing about hills/sparse/forest/India. (5) poor internet at the venue: tested offline mode, bundled samples, local weights, user DEM/GCP path. (6) judges' files: large, 16-bit, multi-band, no CRS, nodata, rotated geotransforms, unusual projections. (7) PNG without location: relative only, never metres unless the user gives a scale.
Priorities: A thin complete path first; B accuracy and 3D in parallel (half the marks each); C hardening; D extras only when R1-R11 work (flood-level view = first candidate, labelled illustration, not forecast). Always a working demo on the branch.
Evaluation: locked splits, final test once for old and new; RMSE/MAE/bias/correlation per landscape with ranges; coarse DEM vs old vs new; against lidar AND SRTM/Copernicus (not independent if used for calibration: say so); pixels 0.35, 0.6, 1, 2.5, 5, 10 m (resampled = stand-in, label it); look for open Indian imagery with reference heights, else state the gap; viewer load time, fps, memory, photo-mesh alignment, viewer readings = exported DSM; cold judge journey.
Deliverables: app with one command + offline samples; docs/REQUIREMENTS.md R1-R11; technical documentation (architecture, calibration, datasets+licences, experiments, results, limits); README with real app screenshots; 3-min demo script, backup plan, 10 hardest questions; progress + report files.
Ask before: pushing, merging, publishing, deploying, contacting anyone, forms, licences, money. Subagents explicitly wanted: one writer per file, separate worktrees, one heavy job at a time.
Links to read: ISRO repo https://github.com/IMG-PROCESS-SAC/SIH2026/ , FAQ issue 1 (check again near the end), HTC-DC-Net arXiv 2309.16486, IM2HEIGHT arXiv 1802.10249, rival https://github.com/zaidnansari2011/sih2026-depthwizard , video fCwlbQzQEfw, prompting guide for Opus 5.6.

## 15:04 STOPPED: usage limit reached. RESUME HERE (replaces the 14:31 list)
Repo depthwizard/v2 at 1af51ed, nothing pushed. New: b488d2d (class 255 = unlabelled crashed the class-average baseline; 2 training tiles, none in val/test), 1af51ed (screening results in docs/EXPERIMENTS.md).
RESULT, 60 validation tiles, RMSE: v1 5.65, class average per city 5.44, S0 6.86, S1 5.06, S2 (Depth Anything V2 Small) 4.35. S2 wins. Scores: ~/overnight/_exp/scores/screen_val.json.

RUNNING, detached, no tokens: ~/overnight/_exp/queue2.sh (log queue2.log): rest of the Swiss scenes, then S3 (delta 10) against S2, seeds 0-2, with --pieces 2. Wrapped in caffeinate so the Mac does not idle-sleep. Stop: pkill -f queue2.sh; pkill -f scripts.train; pkill -f scripts.fetch_scenes. Rerun the script to resume.

PLAN CHANGES from the second brief:
1. FIRST the complete path with S2 as working model: predict + app + viewer on examples/ (GeoTIFF) and on a plain PNG, look at the result, fix what breaks. S2 file: ~/overnight/_exp/runs/S2/model.safetensors (--model FILE).
2. Add 5 and 10 m to the scale tests (was 0.35/0.6/1.2/2.5; now 0.35, 0.6, 1, 2.5, 5, 10), labelled as resampled.
3. Vertical datums: today only noted/warned about. Needed: convert (EGM96/EGM2008/ellipsoid where the grids are open), write the datum into the GeoTIFF, test it.
4. Visible choice for the user: "match a coarse reference" (elevation model's shapes) or "show buildings" (fine detail); measure both against laser and against Copernicus.
5. Offline mode TESTED with the network off: bundled samples (GeoTIFF and PNG), local weights, own DEM or points, clear message when no DEM can be fetched.
6. More bad files: no CRS, nodata, rotated geotransform, odd projections, multi-band, 16-bit, large.
7. Check viewer readings = exported DSM, and photo-mesh alignment, on a real result.
8. docs/REQUIREMENTS.md by R1-R11; new docs/TECHNICAL.md; demo script, backup plan, 10 questions.
9. Search once for open Indian imagery with reference heights; else state the gap.
10. Flood-level view only after R1-R11 work. GPU budget page only if S3/S4 show a gain that needs a GPU.
11. Read the new links (ISRO repo, rival zaidnansari2011, HTC-DC-Net, IM2HEIGHT); check the FAQ again near the end.
Then: S4 with Swiss tiles, blur.py, final run, final tests ONCE, README, reviews, report as in the older list.

## 18:43 state (25 Dec, evening)
- The Mac was restarted normally at 15:13, which ended queue2. Runs again as ~/overnight/_exp/queue3.sh: S4 (Swiss tiles added, data/screen_ch) then S3 (delta 10). battery.sh pauses them below 25% on battery.
- WHOLE PATH WORKS with S2 (GeoTIFF, PNG, PNG with scale), 8-10 s per 1000x1000 photo. Viewer readings = exported file (4 pixels, 1 mm).
- S2 on 12 Swiss VAL scenes, laser RMSE: elevation model alone 7.97, v1 8.10, S2 6.86 (better in all four landscapes). Above ground 20 m+ still -17 m. scores in ~/overnight/_exp/scores/scenes_val_S2.json
- Blending: blur 30 m gain 1 is on a flat optimum, kept. "Cells matched" dropped.
- DESIGN RISK 1 MEASURED (val): laser prefers detail (6.86 vs 7.97), SRTM prefers the plain model (3.85 vs 4.40 cell averages, 5.42 pixel by pixel). So: a visible choice (--no-detail / "Large shapes only").
- Committed on depthwizard/v2 (nothing pushed): relative_height.tif without unit; give up on a dead network after 10 s (was > 100 s); odd grids tested; three bundled samples (town, valley, picture); detail choice; SRTM (NASADEM) for all 84 scenes; src/datum.py (EGM2008/EGM96/WGS84, offline, <= 0.16 m in India) wired into command and page; evaluate_scenes: SRTM question, --also-at, correlation within scenes.
- docs/REQUIREMENTS.md rewritten by R1-R11, docs/TECHNICAL.md written; both have @@ placeholders for final numbers (staged, not committed).
- Agents: flood view (branch flood, ~/overnight/_wt/flood) running; research (~/overnight/_exp/research2.md) running; srtm and datum merged.
- NEXT: S4 result -> decide; looks.py (grey/BGR/dark) -> maybe grey in training; scale test 1/2.5/5/10 m with COARSEST lifted; final training; final tests ONCE; README; reviews; clean install; report.

## 19:05 state
- S4 KEPT (Swiss scenes in training): Swiss VAL laser RMSE 6.46 (S2 6.86, elevation model 7.97, v1 8.10); GAMUS val 4.29 (S2 4.35). 20 m+ now -7.0 m (was -17.1). Against SRTM 5.03 (elevation model 3.83). Logged in docs/EXPERIMENTS.md (21f6189).
- looks.py on S4: darker/hazy no change (v1 lost 2.5 m); grey +0.6 m, swapped bands +0.5 m -> final training: colour strength 0..1.3 instead of 0.3..1.3 in src/crops.py recolour (log as not tested alone).
- Committed: 26f33c8 four unnamed bands = blue, green, red, infrared; --bands and page field.
- Research done (~/overnight/_exp/research2.md): OPEN INDIAN DATA EXISTS: Joshimath/Chamoli photo 0.39 m + 2 m stereo DSM (both CC BY-NC, never bundle). ISRO README says LiDAR/reference, FAQ says SRTM/Copernicus: unresolved. Slides max 6. No loss idea from HTC-DC-Net/IM2HEIGHT worth adopting. Rival zaidnansari2011 has uncertainty layer, error bars, flood tool; it never compares with the plain elevation model in the documents read.
- RUNNING: queue4.sh = S5 (S4 + delta 10, log queue4.log), started 18:54; battery.sh pauses it below 25%. Then scales.sh S4 (1/2.5/5/10 m with COARSEST lifted -> _exp/scores/scales_val_S4.json) waits for the lock.
- Agents: flood view (branch flood, first commit 5ba5b8c); Indian test scenes (branch india; must NOT score, final test).
- data/gamus_v2 now holds 960 GAMUS + 48 Swiss training tiles. TODO before the final training: check_tiles on data/gamus_v2.
- README draft rewritten (~/overnight/_exp/README_draft.md), demo script in ~/overnight/DEPTHWIZARD_DEMO.md.
- THEN: decide S5; final training (all tiles, <= 60 min, new colour range); COARSEST from the scale test; final tests once (GAMUS test, French, Indian) for v1 and new; screenshots; README; reviews; planted mistakes; clean install; report.

## 19:50 state
- S5 (delta 10) DROPPED: RMSE 5.27 vs S4 5.24, mean error 2.92 vs 2.72. Final recipe = S4 (delta 1, Swiss scenes) + grey photos (195fa2b), all tiles.
- bad_tiles: +DC_45_26, +PHL_3042 (both training). Always run check_tiles with BOTH folders (data/gamus_v2 data/gamus_small), otherwise DC_44_37 drops out.
- Flood view merged (8c26ee6), reviewed. Page: samples in order town/valley/picture, real titles (d039c98). Journey with sample "valley": 10 s, RMSE 6.63 vs 10.26 elevation model. Phone width, light, dark checked.
- WAITING FOR THE CHARGER: ~/overnight/_exp/queue5.sh (started, log queue5.log) = scale scores for S4, then final training V2 (data/gamus_v2, 4000 steps, runs/V2, up to 2 x 60 min). If it is not running, start it: nohup zsh ~/overnight/_exp/queue5.sh > ~/overnight/_exp/queue5.log 2>&1 &
- Agent on branch india (~/overnight/_wt/india) still running.

## 19:40 state
- India merged: 6 scenes (data/scenes_in), scripts/fetch_india.py, scripts/evaluate_india.py. FINAL TEST: score once with v1 and V2 together. Photo and stereo surface CC BY-NC: never bundle. Copernicus is wrong by > 10 m in 11-15% of cells in 3 scenes.
- Reviewers running (read only): correctness, security, experiment method. Their findings come as messages.
- docs/REQUIREMENTS.md and docs/TECHNICAL.md are untracked until their @@ are filled.

## 19:50 NEW: training moves to IIT Bombay's Prajna GPU cluster (Shourya, 25 Dec)
- Shourya logs in personally in the Terminal tab "Prajna login" (campus VPN first). NEVER ask for, accept or type the password or code. ~/.ssh/config has Host prajna with ControlMaster (4 h): after the login use `ssh -o BatchMode=yes prajna <cmd>` and rsync -e ssh.
- Local queue5 (final training on the Mac) cancelled. No public guide for Prajna found: read its MOTD, sinfo, quotas first and follow its rules (no heavy work on the login node).
- Licences checked on Hugging Face: Depth Anything V1 Base (97.5M) and Large (335M) are Apache 2.0; V2 Base/Large are CC-BY-NC (not used). Plan: a larger network becomes possible.


## 25 Dec, 23:30: PAUSED by Shourya. Start next time with ~/overnight/DEPTHWIZARD_HANDOFF.md. All pushed: depthwizard/v2 at 2e27b78.

## 26 Dec: moved to ~/Downloads/DepthWizard-SIH2026
- Shourya asked for one tidy folder in Downloads; work goes on there. Moved, not copied. Models, videos: same checksums; data: same number of files and bytes.
- 2,280 links in data/screen and data/screen_ch are now relative. Lab scripts, tools/heavy and tools/python point to the new folder.

## 26 Dec: leftovers deleted, training moves to Prajna only
- Deleted with Shourya's yes: ~/overnight/_audit, _clean/depth, _depth_base, _wt (3.7 GB) and the five merged helper branches (local only). Nothing in them was missing on GitHub. 12 old links in experiments/bad_inputs repaired first.
- Shourya decided: large data is downloaded on Prajna and all training runs there. The Mac keeps the present data for tests and the demo.
- Checked: GAMUS has 5,004 training tiles, we used 957. Depth Anything 3 Base, Mono-Large and Metric-Large are Apache 2.0 on Hugging Face; DA3-Large is CC BY-NC. GeoNRW is CC BY 4.0. SynRS3D: data CC BY-NC on Hugging Face, code MIT. DFC2019: CC BY 4.0 according to the SynRS3D authors, not checked at the source. DFC2023: terms not found.
- sih.gov.in: idea submission closed on 9 October 2026. No finale date or list of finalists for 2026 found there. Shourya has to say where the team stands.

## 26 Dec (later): research, decisions, main updated
- Shourya decided: both height versions, larger networks, more data with satellite photos, coarse photos in training, uncertainty map, about 10 GPU hours, no code licence, GitHub kept up to date, angled photos to be handled.
- `main` on GitHub moved forward to 2e27b78, same as depthwizard/v2. 391 tests passed before.
- Wrote DATASETS.md, RIVALS.md and PLAN_2026-12-26.md. Nothing downloaded or trained.

## 26 Dec (evening): step 1 of the plan done, the code is ready for Prajna
- One reader for all sources with lean, sharpness, kinds and shares. Scripts for satellite photos, GeoNRW and 300 more Swiss scenes (list in splits/scenes_ch_more.json).
- Networks: Depth Anything 1 Base, Depth Anything 3 Base (own encoder in src/da3.py) and Mono-Large. Options: height steps, kinds, lean, sharpness, spread.
- 446 tests pass. Every option ran 20 steps on real tiles on the Mac (experiments/scores/option_trials_2026-12-26.json). Stop at step 10 and go on: works.
- Three real satellite photos fetched. Photo and heights fit by eye. The lean direction is clear in Atlanta (143 given, 145 measured), roughly right in Jacksonville (250 and 280), and not measurable in Buenos Aires (weak signal).
- NOT checked: CUDA; training Mono-Large (too large for 8 GB, only one photo passed through); the real Depth Anything 3 weights against the original program; GeoNRW with real tiles (only 6 files came in 75 s, no complete tile).
- Found on the way: GeoNRW stores the parts of a tile far apart, which would have needed up to 15 GB of memory. They now wait on disk. Half precision rounded the loss of the two older networks. Fixed.
- Rules for the cluster runs C0 to C11 written into docs/EXPERIMENTS.md before any run.

## 26 December 2026, late evening: Prajna and the app
- Shourya logged in to Prajna at 21:37. Python and the four starting networks are set up there. Downloads run: GeoNRW, satellite set, Swiss scenes, GAMUS.
- GPU test (job 439615) and conversion job are written. The test waits in the queue. Nothing has run on a GPU yet.
- Wrong at first: I took the refusals of the `debug` queue for a full group. The limit is one of the whole cluster. `a40` takes jobs.
- App: both versions of the surface are always saved, each with its score. The question about it on the page is gone.
- New: `uncertainty.tif`, a note when a photo was taken from the side, and `--upright` (`src/lean.py`). With laser heights and the given lean, walls that still leaned in the Atlanta photo fell from 130 to 11 per 10,000 pixels (32 to 12 in Jacksonville). NOT yet tested with heights and lean guessed by a network.
- 466 tests pass.
- **First GPU test (one A40, experiments/scores/gpu_check_2026-12-26.json).** Photos of 518 pixels, 16 at a time, with all extras: V2 Small 60.6 photos a second (13.1 GB), V1 Base 32.0 (19.8 GB), DA3 Base 25.9 (21.6 GB), DA3 Mono-Large 12.9 (40.3 GB). Reading photos is not in these numbers.
- 20 training steps on the GPU: DA3 Base and Mono-Large worked. V2 Small and V1 Base FAILED, because the `transformers` library wanted to fetch code from the internet when training began. Switched off, with a test. The repeat (job 439637) waits in the queue.
- DA3 Base looked wrong at first: on overhead photos it did not agree with V1 Base (0.01 and -0.70). On two ordinary pictures it does (0.99 and 0.84), and a copy broken on purpose falls to 0.37. So our version sees near and far. Still not compared with the original program number by number.
- Jobs now go to whichever queue starts first (`cluster/send.sh`).
- Repeat of the GPU test (job 439637, A40): V2 Small and V1 Base now train too, so all four networks do. The scores after 20 steps on 2 tiles say nothing about quality.
- `scripts/judge.py` compares finished runs by the rules in docs/EXPERIMENTS.md (written and tested before any run).
- The 3D view can colour by uncertainty and tells it on a click. Checked in the browser with MADE-UP uncertainty only: no trained network gives it yet (that is run C11). A mistake was found by looking: the colours were taken from the wrong scale.
- The 3D view finds level ground ("Land", key G): choose a width and a greatest slope, places are striped green, water is left out with a click. Looked at with laser heights of a flat, a hilly and a city scene; in the city the widest place was the Rhine until it was left out. Not tried on heights from a network. How often it is right has not been measured.
- Converting GeoNRW took 2 s per tile in one process (about 30 per minute). It now uses several processors.
- Results in metres are also saved as a 3D model, `scene.glb` (at most a million triangles, photo on it, true size). Opened with the glTF reader of three.js, a separate program: right size, right way round. Not opened in Blender, PowerPoint or Windows 3D Viewer yet.
- The list of buildings waits for a network that tells buildings from trees (run C5 tries that).
- A measured line also says how wrong its height difference probably is, and the saved table has a column for it. Only with a network that knows its errors (C11); looked at with MADE-UP uncertainty.
- The rules of the final test are written and committed (docs/EXPERIMENTS.md), before the cluster runs. Main question: on the 24 French scenes, is the final model closer to laser than the elevation model alone?
- Two Indian samples in the app: Imphal and a hillside at Toribari, both Manipur, from OpenAerialMap (CC BY 4.0, 0.5 m per pixel, 0.7 MB). They work offline. No laser heights were found there, so they show results, not accuracy. The landing tool was tried on network heights there for the first time and picked open fields; its accuracy is not measured. 490 tests passed.
- Looked at 20 pairs each from GeoNRW, Switzerland, Washington, New York, Argentina, Jacksonville and Omaha (Philadelphia and Atlanta are still being downloaded). Height edges follow roofs and crowns, lean arrows match the visible walls. Known flaws, left as they are: some photos and laser flights are from different years (parked planes in New York, a hall in Jacksonville without height), motorway bridges in Jacksonville partly count as ground, 16 of 2,500 German tiles have less than 10% known heights because GeoNRW's land map is blank there (mean 95% known). Unknown pixels do not count in training.
- First C0 (job 439686) was cancelled: its list named Philadelphia, which had no tiles yet. Sent again without it (439690). It measures speed only.
- First laser check in India (ICESat-2 over Imphal, 1,673 pieces of 10 m, 2018 to 2021): S4 is WORSE than Copernicus alone, RMSE 1.81 against 1.36 m. It probably makes the low buildings there too tall. One flat town, most laser points hit the ground, photo from 2025. Written in docs/EXPERIMENTS.md, scripts in experiments/india_laser/. To be repeated with the final model.
- Tried taking away only 0.9 of the blurred heights instead of all: 6.39 against 6.49 m on the Swiss validation scenes, but open ground gets 0.4 m higher. Nothing changed, to be decided with the final model (scores/share_S4_val.json).
- C0 (job 439694) needs about 2 minutes extra for each start, so the largest network may not fit into its hour. It is also measured alone in job 439701.
- C1 to C9 now follow each other without me: `cluster/compare.sh` sends them by the written rules, sends a run again if it was cut off, and stops with FAILED otherwise. It was made clear, before any run, what "the best two" means. Tested with stand-in cluster commands only. The final model C10 is not started by a program. 500 tests passed.
- C0 finished: Small 145, V1 Base 94, DA3 Base 71, DA3 Mono-Large 47 steps a minute (A40, 518 pixels, 16 at a time). So C1 to C4 get 5,800, 3,760, 2,840 and 1,880 steps, written into docs/EXPERIMENTS.md before they start. `cluster/compare.sh` is waiting on Prajna for the tiles.
- Found: four open satellite photos of Kerala (0.5 m, 2018, OpenAerialMap, given there as CC BY 4.0) crossed by the laser satellite ICESat-2. Kochi and Aluva are open for looking, Vembanad and Kottayam are closed for the final test. The split and the rules were committed before any network saw them.
- First result near Kochi: S4 worse than Copernicus alone (2.97 against 2.61 m). Then seen in a picture: the test punished S4 for seeing coconut palms, because the sure laser points come from the ground between them. The rule for usable pieces was changed (looks at the laser only) and Imphal scored again: on open ground S4 is worse (1.34 against 0.70 m), on large roofs and closed crowns better (2.65 against 3.30 m, 41 pieces). The earlier sentence that S4 makes low buildings there too tall was wrong and is taken back. Kochi is being scored again.
- A real mistake seen there: S4 gives one pond near Kochi about 4 m of height.
- The 40 closed and 40 open Kerala squares are named in code/splits/kerala.json. 107 closed and 24 open squares of water were taken out by eye. No network has seen a closed square.
- The page has a Cancel button. Tried in the browser with a photo of several hundred windows: back at the start in 22 ms, the upload deleted, the next photo works. All 512 tests pass.
- All downloads finished (27 December, 00:26). The conversion was first refused by the full queue and then sent again (job 439743). My waiting Kochi check was cancelled to make room and must be sent again.
- Conversion finished (00:38): train DC 1103, NYC 849, PHL 2178, CH 348, ARG 1102, JAX 660, OMA 1559, NRW 2500 (10,299 together); validation DC, NYC, PHL, NRW 20 each, CH 12, ATL 60. It took 11 minutes.
- Looked at 20 pairs each from Philadelphia and Atlanta: heights fit the photos, lean arrows match the towers. Flaws in the heights of Philadelphia: vertical strips of bad values in 3 of the 20 pairs (2000, 2294, 5568), false triangles over a bright area (2972), moored ships without height (3102). Not repaired: it was seen after the rules were fixed, and all runs C1 to C9 see the same tiles. A filter is an idea for the final run.
- C1 to C4 are being sent. a40 was full for a moment, so C2 landed in a queue that would start it on 28 December. Moved to a40 (estimated 04:11). `cluster/move.sh` now does that by itself.
- Wrote reports/WEBSITE_PLAN.md: features and three ways to work on a visitor's photo. Not approved yet, nothing built.

## 27 December 2026, night: eight jobs that needed no training result
Plan: PLAN_2026-12-27_EIGHT_JOBS.md.
- ISRO's question page: unchanged (last change 24 September, question page 5 October, two comments).
- Clean install from GitHub on this Mac: 13 minutes, 1.0 GB, all five samples and an upload with a Hindi name work with S4.
- Windows, macOS and Linux: GitHub's computers now start the program like a person would, make heights and fetch every file, on each change. All six checks are green. On the way 15 failures on Windows were repaired, one of them serious (asking whether the app is alive would have ended it). Python 3.15 was chosen and does not work yet: now 3.11 to 3.14. No person has tried a real Windows computer.
- Comparisons: the untouched network and colours alone hardly help (7.66 and 7.74 m against laser, elevation model alone 7.85, S4 6.49).
- List of buildings (GeoJSON, CSV) is in the app. 82% of the entries are buildings, 68% of the buildings are found, heights 1.8 m off (60 American tiles, S4). It works without a network that knows buildings, so the older line that it waits for one is out of date. It misses many blue and green tin roofs in Imphal.
- Stress tests: 62 difficult files, no crash (52 worked, 10 refused with a clear sentence). 35 planted mistakes: 5 got past at first, now all are caught.
- Faulty height strips: 962 of 2,178 Philadelphia tiles, 3% of their pixels. Left out of the final training only.
- Coarse photos: the program ignored the photo above 3 m per pixel, a guess of mine. It helps down to 10 m (5.86 against 6.86 m at 5 m, 5.79 against 6.00 m at 10 m). Limit raised, at most 100 square kilometres.
- Documents: README with real pictures, requirements, technical text, final report draft, demo script, six slides (slides/). Open places are marked @@.
- **C1 to C4 are finished, 10 to 12 minutes each.** Average of the five judged errors: Small 7.12, V1 Base 6.92, DA3 Base 7.43, DA3 Mono-Large failed. By the rule Small goes on (Base is 2.8% better, 3% was asked for).
- **C4 failed and nobody was told:** it answered 0 m everywhere. Cause found by repeating the first steps: the learning rate was too high for that wide network. Repeated as C4b with a lower rate, rule written down first. Training now stops with a message when that happens.
- Kochi scored again with the corrected rule: S4 is worse than Copernicus alone on open ground (2.43 against 2.07 m) and equal on 60 raised pieces. India stays the weak spot. S4 never saw satellite photos, C1 and later have.
- A mistake of my own: in zsh a test command silently ran 203 of 559 tests. `tools/all_tests` runs all in three parts and compares the count.
- **C5 is finished:** average 7.04 against 7.12 for C1, so the four extras are kept by the rule. The gain (1.1%) may be chance, C6 to C9 will show. Tall things are still guessed 5 m too low.
- The program and its documents of tonight are on GitHub, `main` included. All six checks were green (Windows, macOS, Linux).
- **C4b, the repeat of the failed run, won:** 6.81 against 7.12 for C1. The limit written down before was 6.90. So the largest network goes on. Honest limits: only 1.6% better than C2, only its learning rate was adjusted after a look, and tall things stay 5.8 m too low.
- Its price, measured with random weights on this Mac: 1000 x 1000 pixels 9.1 s (Small 1.0 s), without graphics card 31.7 s (3.0 s), 3.0 GB of memory, file 671 MB.
- Sent: C5b, C4b1, C4b2. A small helper on Prajna (experiments/scripts/follow.sh) moves them to the fast queue when there is room.
- C6 and C8 are trained, C9 is running, C7 waits.
- **C5b, C4b1 and C6 to C9 are finished (03:00).** Largest network 6.81 and 6.73, with extras 6.72. Small with extras 7.04, 6.96, 6.98. Medium 6.92, 6.91. C9 (medium, third start) died like C4: 0 m everywhere. The learning rate of 5e-4 is a risk in general, my explanation "only the wide network" was too narrow. C10 uses 1e-4.
- Chance moves the average by about 0.08 m, as much as the extras gain with the largest network. C5b1 and C5b2 decide whether they stay.
- 03:12: C4b2 (job 439826), C5b1 (439840) and C5b2 (439844) are sent but do not start. Prajna marks its nodes as failed at the moment of starting, for other users too, since about 02:56. Not a fault of the jobs. They are put back in the queue by themselves. If one shows "launch failed requeued held", release it with `scontrol release JOBID` once other jobs start again.

## 27 December 2026, 03:15 to 04:30: website, film, slides
- **Website built** (`code/website/`, finished in `website/`, double-click `Open website.command`). Eight ready places, every phase as a real intermediate result, laser comparison, accuracy with "Where we lose". Checked at 1440, 820 and 390 pixels wide, with keys, dragging, switching and "Play all steps". Not online.
- Basel was tried and left out of the ready places: a tower of 217 m comes out at 44 m (C5). The page says so.
- Places with laser, computed with C5: St. Gallen 5.6 m (elevation model alone 8.2), Nesslau 6.2 (9.1), Atlanta 5.6, Washington 3.9 above ground.
- **Film** `media/videos/DepthWizard_demo.mp4` (2:08, Full HD, subtitles inside and as .srt, small version 35 MB). Recorded from the website itself. Voice: Kokoro-82M, spoken on Prajna, checked by letting a speech recognizer write it down again: every sentence came back. No person has listened to it yet.
- The film's accuracy numbers are C5b on validation places, its scenes C5. The end card says so. To be made again with the final model.
- Slides: three blank boxes for theme, team ID and team name.
- The program's page has the colours of the website now.
- **Our own Depth Anything 3 compared with the original program** (`cluster/check_da3.py`): the same numbers, for Base and for Mono-Large. That was open since 26 December.
- The internet here gave 0.05 to 0.4 MB/s, Prajna 40 MB/s. Large downloads belong there. The best network (C5b) is still on its way to this Mac.
- Prajna still starts no job. A job `dw-show` waits there: it computes the website's places with C5b into `~/depthwizard/show/website/scenes`.
- Did the training go as planned, gaps, decisions: `GAPS_AND_DECISIONS.md`.
- The Linux check on GitHub failed for 355edff: a photo of two colours led to 0 / 0 in the website's patch colours. Fixed, with tests. On the way it turned out that these colours changed from run to run (a random start). They are exact now. Heights were never affected: every layer but the colours is the same to the last bit. All eight places were computed again. The film still shows the colours of an earlier run.

## 27 December 2026, 04:50 to 05:20: joining photo and terrain, cluster fault
- Shourya: no trainings or heavy runs on the Mac, it stops working. Everything with a network over many photos goes to Prajna.
- **The cluster fault is understood better.** Our jobs do not just wait. Since 02:53 each start ends in the same second with NODE_FAIL and goes back to the queue, about 230 times, on nine different computers (cn23, 26, 29, 30, 33, 34, 35, 38, 39). So it is not single computers. `sdiag` counts 3,669 starts for 548 submitted jobs since 05:30 yesterday, so others are probably hit too. Only the administrators can repair it. `srun` is only allowed in the queue `interactive`, whose computers are busy or down.
- Tried with C5 on 12 Swiss validation scenes (`experiments/scripts/join_*.py`, C5): now 5.76 m. Take away 0.9 of the average height: 5.67. Weights for buildings and trees fitted on the other eleven scenes: 5.62, but 4 of 12 scenes get more than 2 cm worse. Extra weight for tall buildings: 5.78, no help. Imphal, open ground: C5 1.02 m, S4 1.34, elevation model alone 0.70. No fitted way helps there. Nothing changed in the program.
- Research on joining (one agent, sources in its report): radar terrain shows only about half of a crown's height, which fits the weight below 1 for trees. Nobody was found who tested our formula. The second agent, on tall buildings, was stopped before it reported.
- Waiting on Prajna: C4b2, C5b1, C5b2 (repeats), dw-show (website with C5b), dw-join 439867 (the same tries with C5b, Imphal, Kerala, grey 2.5 m photos as an imitation of Cartosat, mirrored looks).
- 05:20: C5b is complete on this Mac, checksum equal to Prajna (939f6919...).
- 05:30: every queue tried. `l40` fails like `a40` (NODE_FAIL in the same second). `dgx`, `dgx-mpi` and `interactive` accept a job, but have no free GPU: Slurm expects a start on 28 to 31 December. `debug` refuses us. Of all users together, since 02:30: 3,195 failed starts on a40, 472 on l40, 114 on dgx, and no job that started after 02:50 has run. So it is the whole cluster, not us. Test jobs removed, our five jobs stay in the queue and start by themselves.

## 27 December 2026, 05:35 to 05:55: Kaggle prepared as a backup
- Shourya: "Prepare Kaggle". Read in Kaggle's own pages: 30 free GPU hours a week or a little more, 12 hours at most per run, two T4 GPUs with 29 GB of memory. The older P100 is retired.
- `experiments/scripts/kaggle/`: `pack.sh` builds the package on Prajna (1.72 GB, `~/depthwizard/kaggle/data/package.bin`), `run.py` runs there on both GPUs at once, `send.sh` uploads and fetches, always private, five hours at most.
- It does what dw-join and dw-show wait for on Prajna, and a speed test of training with the largest network (60 steps, long and short numbers), which decides whether the last training could run there.
- In the package: code, C5b, 12 Swiss validation scenes, 40 open Kerala squares, Imphal, website photos, 24 training and 12 validation tiles. Checked: no closed Kerala square, no French or Joshimath scene, none of the 150 GAMUS test tiles, no names or passwords.
- Rehearsed on Prajna without a GPU. Found and fixed on the way: height files of the speed test and the Washington photo were missing, one file was packed twice.
- **Nothing is uploaded.** It needs Shourya's Kaggle account, checked phone number and login.
- 06:12: Shourya logged in personally and approved the upload. The package is on Kaggle, private (checked: refused without login). 30 of 30 GPU hours were free, the week starts again on 2 January, 05:30.
- 06:15: the run "height-tests", version 1, is sent, private too. It waits in Kaggle's queue. `send.sh status` shows it, `send.sh fetch` brings the results.
- 06:49 to 07:00: Kaggle listed the run as public, although it was sent as private. Shourya had switched it to public on purpose. Set to private by mistake for some minutes, then public again. **The run stays public, the package with data and model stays private.** Versions 2 and 3 of the run show an error: they are only these two saves. Version 1 is the real run and still waits.
- Kaggle's GPU queue is long for everyone: Kaggle writes that demand has doubled. Users report waits from hours to days.
- Shourya: few requests to Prajna, one look every half hour. The scripts `try/follow.sh` and `follow2.sh`, which asked every minute, are stopped. The waiting jobs start again by themselves without them.

## 27 December 2026: website online
- Shourya chose GitHub Pages. Live and public: https://charon-68.github.io/DepthWizard-SIH_175/ . Branch `gh-pages` (c771d62) holds only the files of `website/`, without the start file for the Mac. All 50 files compared with the local ones by size: the same.
- To update: put the new files of `website/` in the branch `gh-pages` and push. Still with C5 scenes and the earlier film.
- Hosts compared: Cloudflare Pages takes at most 25 MiB per file (film is 35 MB), Vercel 100 MB per upload, Netlify pauses at 300 credits.

## 27 December 2026: website runs smoothly

- Cause: each place was downloaded only on click (2 to 8 MB) and prepared inside the page, which stopped it for up to 2 seconds.
- Now all places load by themselves in the background and are prepared beside the page. Files are smaller: 32 MB to about 13 MB for all eight, phones about 4.5 MB.
- After every new `website.export`, run `python -m website.shrink`, then build. Otherwise the page uses the large files.

## 27 December 2026, 07:27 to 07:45: first results from Kaggle (C5b, validation scenes only)
- Version 1 ran about 20 minutes and used 0.31 of 30 GPU hours. Results in `experiments/kaggle_v1/` and `experiments/scores/join_C5b_*.json`.
- **All eight website places are computed with C5b.** They lie in `experiments/kaggle_v1/scenes/`, not yet in `website/`, because the side chat works there. `dw-show` on Prajna is cancelled.
- **Joining, 12 Swiss scenes, average RMSE.** Photo at 0.5 m: Copernicus alone 7.22, now 5.65 (C5: 5.76), take away 0.9 of the average height 5.56. At 2.5 m: alone 6.77, now 5.27, take away 0.9: 5.16. Grey photo at 2.5 m, an imitation of Cartosat: now 5.57, take away 0.8 or 0.9: 5.46 / 5.49. So 0.9 is about 0.1 m better in all three, but on open ground it is 0.2 to 0.4 m too high on top. Not decided before India is measured.
- **Failed: India, grey at 0.5 m and mirrored looks.** Killed for lack of memory. Cause: our `join_cache.py` kept everything the network said about all earlier places. Mended and shown with a small model. The tables for grey 0.5 m (10 of 12 scenes) and mirrored (11 of 12) are not comparable and are not used. `join_try.py` now refuses fewer than 12 scenes.
- **Training the largest network fits on one T4.** 60 steps with the start and 12 validation tiles: 2.4 minutes with long numbers, 3.5 with short ones, so use `--no-half` there. That is at most 2.4 s per step (Prajna: about 0.33 s). The training data is 81 GB. Whether Kaggle takes that is not checked.
- 07:40: version 4 is sent with only the missing parts.

## 27 December 2026, 09:00: India measured on Kaggle, joining stays as it is
- Version 4 ran without errors, all 12 Swiss scenes in every table (`experiments/kaggle_v4/`, `experiments/scores/join_C5b*.json`). Used so far: 0.91 of 30 GPU hours.
- **India, C5b against laser from space (RMSE, ground / raised things).** Imphal: Copernicus alone 0.70 / 3.30, ours 1.01 / 2.46. Open Kerala squares near Kochi: alone 2.07 / 7.09, ours 2.02 / 6.61. So buildings and trees get better in both places. Open ground near Kochi is now equal to Copernicus (S4 was worse there, 2.43), in Imphal it is still 0.3 m worse.
- **Decision: the way of joining is not changed.** Taking away 0.9 of the average height is 0.09 m better in Switzerland, but things near Kochi get 0.28 m worse (6.89 against 6.61), more than the 0.2 m we allow. Fitted weights: 0.12 to 0.15 m better in Switzerland, but Imphal's raised things 0.6 to 0.7 m worse. "Detail x 0.9" is a little better nearly everywhere in India (0.02 to 0.07 m) and 0.03 m in Switzerland, less than chance (0.08 m), with cities 0.11 m worse. Picking the best of more than 20 ways on the same places would fool us.
- **Mirrored looks** (average over mirrored photos): Switzerland 5.62 against 5.65, Imphal's things 2.39 against 2.46, Kerala's 6.43 against 6.61. Small, never worse in the averages, but more computing. Kept as an option for the final test, to be fixed in the protocol before it.
- Grey photo at 0.5 m: 5.77 against 5.65 in colour. The network hardly needs colour.
- `dw-join` on Prajna is cancelled, Kaggle did it. Still waiting there: C4b2, C5b1, C5b2.
- Kaggle allows 200 GB of private data (its documentation). The training data is 81 GB, so training there is possible. Not uploaded, Shourya is asked first.

## 27 December 2026, 13:12 to 13:45: training moves to Kaggle
- 13:12: Prajna still fails for everyone (about 3,760 failed starts between 12 and 13 o'clock). C4b2, C5b1 and C5b2 stay in its queue.
- Shourya: "Upload and train". `experiments/scripts/kaggle/`: `pack_training.sh` packs 10,299 training and 152 validation tiles, 12 Swiss validation scenes and the network that training starts from (Depth Anything 3 Mono-Large, Apache 2.0). `upload_training.sh` uploads them, private. None of the 150 closed GAMUS tiles is among them (checked by name).
- `train_run.py` runs C5b1, C5b2 and C4b2 with the same program version (ab31f02) and settings as on Prajna. One difference: long numbers (float32), because this GPU is slower with short ones. `send.sh check` tests without a GPU, `send.sh train` trains. **This run is private, because its output holds trained networks.**
- Rehearsed on Prajna: all tiles found, settings accepted.

## 27 December 2026, 14:53: training data uploaded
- Upload ran from 13:26 to 14:53. All 11 files arrived, and the file counts per place match (10,299 training tiles, three files each).
- Private: without login Kaggle answers 403. At 14:55 the package was not in our own list yet, so Kaggle seems to be still unpacking it. `send.sh check` comes when it is ready.
- Prajna, 14:42: C4b2, C5b1 and C5b2 are still waiting.

## 27 December 2026, 15:31 to 16:05: check without a GPU, then training started on Kaggle
- 15:31: Kaggle finished unpacking. Package marked private, 403 without login.
- First check (no GPU): all tiles there, settings accepted, but reading too slow: 5.64 s per step with 2 readers, 2.36 s with 4 (needed: at most 2.4 s for each of two GPUs, which share 4 processors).
- Second check: the brake is the network disk, not the processor (0.18 s per crop, 0.04 s of it computing). Files already read once came faster: 0.45 s with 4 readers, 0.24 s with 8. Copying all 87 GB to the machine's own disk took 7.1 min; from there 0.17 s with 4 readers.
- Fix in `train_run.py`: 4 readers per GPU, and the tiles are copied to the own disk while training already runs. Tested with 400 small files: no wrong read during the swap. Crops depend only on the seed, so the data is the same as on Prajna.
- Training started (`send.sh train`, private, six hours at most): C5b1 then C4b2 on one GPU, C5b2 on the other.
- 17:58: the training on Kaggle runs on two GPUs (seen starting; submitted around 16:00). All tiles found. The step-by-step progress goes to files that only arrive at the end, so the live log shows no speed. For the next run: print it to the log too.

## 27 December 2026, 22:16: training on Kaggle much slower than expected
- After 4 h 18 min no network has finished. Expected: about 75 minutes each (from the short speed test; Prajna needed 10). That means more than 8 s per step, or a hang. The cause is unknown, because this script version shows no progress live and saves its state only on the machine. **My mistake in the script.** The run stops at its limit around midnight, and what is unfinished then is probably lost. GPU hours: 5.19 of 30 used.
- `train_run.py` now shows every line live, shows every 15 minutes what the GPUs, processors and program are doing, stops after 5 hours by itself, saves the state to the output and can go on from it. Tried with a stand-in program, not yet on Kaggle.
- Prajna, 22:13: the three jobs still wait.
- 23:15: connection to Prajna restored after Shourya logged in again. Kaggle training still running after 5.3 h with no network finished (6.21 of 30 GPU hours used). `next.sh` now runs on Prajna by itself: waits for the end, fetches what exists, starts the missing networks with the improved script. New emergency brake: if a training has not done 250 steps after 45 minutes, the run saves its state and ends.

## 28 December 2026, 00:07: first Kaggle training failed
- Stopped at the six-hour limit. **No network finished and nothing was saved**, cost about 6 GPU hours (6.91 of 30 used). Cause of the slowness still unknown.
- `next.sh` started the improved script at 00:07 (version 4, private): all three networks again, with live measurements and the 45-minute brake. In the queue at 00:17. Prajna: three jobs still waiting.

## 28 December 2026, 00:25 to 00:45: work paused, everything to GitHub
- Shourya pauses the work. Nothing in the project needs to stay private, so reports, lab scripts, scores and logs go to GitHub too (`code/project/`, made by `tools/copy_to_github`). Not in Git as before: passwords, data, models.
- Website: the eight places now show C5b (computed on Kaggle on 27 December) instead of C5, for example St. Gallen 5.31 instead of 5.58 m, and the India paragraph has the C5b numbers. The film still shows C5. Old places: `archive/website_scenes_C5/`.
- `START_HERE.md` written anew as the report for the next session.
- Kaggle training, version 4: in the queue at 00:31, goes on by itself. Prajna: three jobs waiting.

## 31 December 2026, 10:15: Kaggle failed again, Prajna works again
- **Second Kaggle training (version 4): stopped at the six-hour limit, log and output empty.** So neither the 45-minute brake nor the five-hour stop ended it in time, and the cause is still unknown. Cost: 6 GPU hours (12.91 of 30 used). No third try without a short test that shows the cause.
- **Prajna starts jobs again:** in the last six hours 69 finished, 116 running, no NODE_FAIL. Our three waiting jobs had been cancelled there on 28 December, 11:28, all in the same second, not by us in this session.
- Sent again with the same settings and program (ab31f02): C5b1 4042 (runs since 10:16), C5b2 4046, C4b2 4050, all a40.
- 10:50: **all three repeats finished** (about 11 minutes each). Averages: C4b2 6.72, C5b1 6.74, C5b2 6.53. Means of three: 6.75 without extras, 6.66 with. Difference 0.09 m, chance up to 0.21 m, so **a tie, and by the rule the simpler network (C4b) goes on**. Written in `code/docs/EXPERIMENTS.md`, commit 79e3e9b, before the next runs were sent.
- 10:57: final training sent to Prajna, 7,050 steps, both ways: C10 (4097, without extras) and C10x (4100, with extras). Which one is final is not chosen by score: C10 by the rule, unless Shourya wants the two functions of the extras (ground/building/tree, noticing slanted photos).
- **Decision by Shourya: C10x (with extras) is the final network**, for its two functions, before any score of C10 or C10x was seen. This departs from the written rule and is stated so in `code/docs/EXPERIMENTS.md`.
- 11:48: **both final trainings finished** (40 and 43 minutes). Validation averages: C10 6.46 m, C10x 6.40 m, against 6.53 to 6.81 m for the short trainings. Table in `code/docs/EXPERIMENTS.md`.
- 16:55: new check `code/scripts/evaluate_spread.py` (is the network as unsure as it is wrong?), 573 tests pass.
- 17:00: sent to Prajna: C11 (4667, uncertainty), dw-settings (4687, joining, mirrored looks, coarsest pixel with C10x), dw-spread (4688, starts after C11). The rule for the open settings was committed first (8243558). They run in `~/depthwizard/final`.
- 17:36: **settings trials finished: nothing changes** (joining as it is, no mirrored looks, photos up to 10 m, leaning photos as they are). **C11 failed its check:** 52% of the errors are inside the stated spread instead of 63%, and larger spreads do not mean larger errors. Heights identical to C10x. Next try C11b, 6,000 steps at a higher rate. All in `code/docs/EXPERIMENTS.md`.
- 18:40: **C11b finished and taken**: 19.3 points against 23.2, larger spreads now mean larger errors. 60% inside overall, but 53% in Atlanta and 75% elsewhere. Heights identical to C10x. SHA-256 59ea64f8819a063d5b70dae56c42d43b2562eabb5f5c3d49533f8eebc2a248a9.
- 18:45: copy of C10x on the Mac complete, checksum identical (the first copy had broken off at 634 of 671 MB).
- 19:00: **three overstated points corrected** at Shourya's wish: the gain of the final training has two possible causes, "slightly better near Kochi" was within chance, and "no loss through the extras" only means that none was measured. Also added: the settings rule could never have helped India alone.
- 19:20: ranges for India measured (`experiments/scripts/india_range.py`): {'Kochi ground': '-0.07 m (-0.21 to +0.08)', 'Imphal ground': '+0.32 m (+0.18 to +0.47)', 'Kochi raised': '-0.71 m (-1.47 to -0.18)', 'Imphal raised': '-0.66 m (-1.21 to -0.10)'}. Near Kochi a tie on open ground, better on raised things. In Imphal worse on open ground, and that is not chance.
- 19:44: **rehearsal of the final test passed** (job 4964): the same commands on validation and open places. S4 and version 1 give the same numbers as on the Mac. Height files of American tiles differ between Mac and Prajna by at most 1 cm of rounding (three compared).
- 19:44: **protocol of the final test written and pushed** (checksums, commit, settings, job script, expectations). No network has seen a test file.
- 19:47 to 20:06: **final test run once** (job 5007, commit 9f01147). France: 7.58 m against 9.32 m for the elevation model alone, difference -1.74 (-2.38 to -1.19), better in all four landscapes. Kerala: tie on ground (2.32 against 2.30), no gain on raised things. Chamoli: slightly worse (10.66 against 10.56). Tall things 12.2 m too low in France. GAMUS crashed before any score (training tiles for the simple guesses not linked, my mistake) and is repeated by rule 2.
- 20:19: **GAMUS part of the final test repeated** (job 5055): 3.98 m, S4 4.57, version 1 6.20. The final test is complete.

## 1 January 2027

- 14:25: **network published** as release v2.0 on GitHub, with Shourya's yes: `depthwizard-v2.safetensors`, 670,721,454 bytes, SHA-256 `59ea64f8...a248a9`, the tested file. GitHub reports the same checksum. README and TECHNICAL.md have the final numbers, 574 tests pass.
- 14:33: a fresh copy fetched 216 MB because of the website's branch. README now clones with `--depth 1` (40 MB).
- 15:05: Prajna: all GPUs in use, 29 jobs wait for A40 and 35 for L40, expected start about half an hour. C10x was still improving at its last checks, so **D1** (28,200 steps) and **D2** (the same with tall places drawn more often) are planned for a later version. Rules in `docs/EXPERIMENTS.md`, written before sending.
- 15:15: D1 (job 6782) and D2 (job 6787) sent. DFC2023: terms read, CC BY by the help of IEEE DataPort. Shourya has an IEEE account and will ask for access to `track2.zip`.
- 15:44: **fresh copy tried as a judge would** (clone of 40 MB, `sh start.sh`, network downloaded and checked, Imphal photo with its 3D view, uncertainty and 75 buildings). Works. Over the VPN the setup took 30 minutes and the network 13.
- 15:50: **DFC2023 track 2 checked** (Shourya's download, archive intact): 1,773 training photos with heights, 512 pixels of 0.5 m, coordinates inside, 131 of New Delhi (116 SuperView-1, 15 Gaofen-2). **Heights exist for buildings only, trees are given as 0 m**, so zero may not be taught as ground. One Gaofen tile reaches 183 m, probably a fault. New York is left out because it may overlap our old test tiles. Packed without radar: `data/dfc2023/rgb_dsm.zip`.
- 15:53: converter for DFC2023 (`scripts/dfc_to_tiles.py`, 4 tests). New Delhi split: 59 training, 36 validation, 36 closed. Rule for the test of version 2.0 on its buildings written before the run.
- 16:00: **New Delhi, test of version 2.0 (job 6852): not of use on buildings there.** RMSE 15.49 m, one average height for all buildings 9.63 m, S4 16.47, version 1 20.99. 12.9 m too low on average, 23 m for buildings of 20 m and more. Order partly right (correlation 0.45 and 0.63). Written into README and limits. The 36 closed photos were not touched.
- 16:05: D3 planned with its rules: C10x's recipe plus DFC2023, and a check that the ground between buildings is not lifted.
- 16:15: DFC2023 photos on Prajna, checksum right. **D3 sent (job 6885)**, 8,800 steps, expected start at once.
- 16:30: new measures (median, LE90, shares within 1, 2 and 5 m): `scripts/evaluate_limits.py` with 5 tests, for version 2.0 on validation places.
- 17:27: **D3 (job 6885) fails its rules.** New Delhi, 36 validation photos: RMSE 5.38 m (version 2.0 15.49, one guess 9.63), 2.5 m too low instead of 12.9. Elsewhere unchanged: average 6.41 m (6.40), no landscape more than 0.02 m worse. **But it lifts what lies between the buildings:** 4.12 m on average, version 2.0 1.32 m, 1 m more was allowed. The closed photos were not touched.
- 17:30: the error measures had failed at once at 16:49 on the dgx queue (log file not writable there), unnoticed until now. `send.sh` leaves that queue out. Repeated as job 7060.
- 17:41: **median, LE90, shares:** version 2.0 on 12 Swiss scenes: median 1.90 m (elevation model alone 2.66), LE90 8.35 (11.93), within 2 m 51% (44%), within 5 m 78% (65%). On hills and open land a usual pixel does not get better.
- 17:42: **D1: a tie by the rule**, average 6.27 m (C10x 6.40).
- 17:45: why D3 lifts the ground: flat places (below 0.5 m in version 2.0) get 3.3 m, edges run out into the streets. D4 planned: version 2.0 tells the heights between the buildings (`--between`, test first).
- 18:00: **critical analysis** (`reports/ANALYSIS_2027-01-01.md`). New measurement without a network: with perfect heights our way of joining would still be about 4.0 m off on the Swiss scenes (now 6.09, elevation model alone 7.85). Against SRTM even perfect heights lose (6.39 against 4.28). Requirements table corrected: it still named the small network.
- 18:10: **plan for the gaps** (`reports/GAP_PLAN.md`). Found: free sample photos of Cartosat-2S and -3 on the Bhoonidhi portal (not downloaded yet), and a free bare-ground model (GEDTM30, CC BY 4.0). Presentation waits until about February.
- 18:35: **ISRO's statement and answers reread.** New: a height file with buildings whose cell averages stay those of the elevation model loses nothing against SRTM or Copernicus cell by cell and still beats the elevation model against laser (6.33 against 7.22 m, network C5, `reference_choice.py`). Found: laser heights with sharp photos of Hong Kong and Tokyo, and a laser survey of Thiruvananthapuram on request. Started: one district of Hong Kong on Prajna, four of ISRO's sample products on the Mac.
- 18:40: **Height files of version 2.0 against laser, SRTM and Copernicus.** Cell averages kept: 6.16 m against laser (now 5.48, elevation model 7.22) and as good as the elevation model by cell. Correction to 18:35: this file is not the best compromise everywhere, buildings at half height beat it against laser (5.90) and by pixel, but show wrong buildings. Not decided.
- 18:50: **D2 judged: not accepted.** Things of 20 m and taller 2.90 m too low (D1 3.74), gain 0.84 m, 1 m was asked. Things of 3 to 20 m are guessed taller than before. Average 6.21 m (D1 6.27, version 2.0 6.40), within chance.
- 22:00: **ISRO's sample photos have arrived**, all four archives tested whole (`code/data/bhoonidhi`, never committed). The Cartosat-2S black-and-white photo shows Bhubaneswar on 16 May 2020, 0.6 m pixels, 11 bits, tilt 8.9 degrees, 20,491 x 20,332 pixels. Not yet put through the program. Prajna not reachable from the Mac since the VPN is off, D4 not judged yet.
- 22:00: **D4 passes its three rules on the open photos of New Delhi.** Buildings 6.23 m (version 2.0 15.49 m, one guess for all 9.63 m), average elsewhere 6.41 m (6.40 m), away from buildings 1.40 m (1.32 m). The single scoring of the 36 closed photos is fixed in `EXPERIMENTS.md` and `delhi_closed.sbatch`, before they are opened.
- 22:10: Sent: closed photos of New Delhi, once (job 7607), D4b, the repeat of D4 with another random start (7609), and a look at the Cartosat pieces (7617). **Hong Kong:** the laser sheets of the first district are complete (50 files, highest point of one sheet 143 m), its photo is loading, three more districts started. **Cartosat-2S, Bhubaneswar:** four places of 1.2 km cut out (`cartosat_parts.py`). Seen on the way: with one stretch for all colours, as our program does it, the raw colour bands come out green. To be tested with each colour stretched by itself.
- 22:25: **Hong Kong, first look at photo and laser together** (`hongkong_pair.py`, two pieces of 350 m in Kowloon): streets and low buildings lie on top of each other. Roofs of towers of 100 m and more are moved by several metres, since the buildings lean in the photo. To be solved before training. Heights above ground reach 142 m there. Shourya asked IIST for the laser survey of Thiruvananthapuram by email.
- 22:25: **D4 confirmed on the 36 closed photos of New Delhi, scored once:** buildings 5.05 m (version 2.0 12.93 m, one guess for all 7.61 m), away from buildings 2.10 m (1.93 m). The Cartosat look stopped at once, since the copy from the Mac had brought hidden files along. Repaired and sent again.
- 22:41: **First real Cartosat-2S photo through the program** (Bhubaneswar, four places, no true heights): houses, blocks and streets come out in grey, colour and joined photos, and D4 gives clearly taller buildings than version 2.0. Two weaknesses seen: raw colours turn green with one stretch for all, and large forest changes its height in square blocks of our windows. Rules for the test of both written down, test sent.
- 22:55: **Colours and windows tested against laser.** Each colour stretched by itself: passed, built in (5.43 against 5.54 m with version 2.0, 5.38 against 5.43 m with D4, within chance). More overlap between windows: 0.02 and 0.04 m better, not passed by the rule. Larger windows: worse. The square blocks in large forests stay.
- 22:57: **Towers in the first Hong Kong photo lean little:** less than 0.06 m per metre of height in 19 of 23 sheets (rough measure, `hongkong_lean.py`). So the district can be used, sheets that lean more can be left out. Whole test suite after the change of colours: 585 passed.
- 23:19: **D4b, the repeat of D4, passes all three rules too:** buildings in New Delhi 6.63 m (D4 6.23 m, version 2.0 15.49 m), elsewhere 6.39 m (6.40 m), away from buildings 1.42 m (1.32 m). D4 is the network to build on. Not published, an uncertainty map is missing.
- 23:28: **Hong Kong became training tiles:** 48 sheets from two districts (`scripts/hongkong_to_tiles.py`, tested), 36 are used. The plan and the rules of H1 are written. Publishing D4 waits for Hong Kong (decided by Shourya).
- 23:32: **H1 (job 7764) and H1b (job 7768) sent**, 10,000 steps each, after the plan was published (ab6c0a9). H1 has started, H1b waits for a GPU.

## 2 January 2027

- 18:45: **H1 and H1b finished (00:52).** No harm elsewhere: average 6.32 and 6.36 m (partners 6.41 and 6.39 m). New Delhi just within the limit: 6.87 m on average, 6.93 m allowed, but worse than D4 and D4b (6.43 m). Tall things in Atlanta did not get better (0.1 m). The connection to Prajna had been lost overnight, the trainings were not touched by that.
- 18:45: **The open test district of Hong Kong turned out to be a wooded mountain.** Towers are therefore judged on T11-SW-B, the old rule is scored as well, and two new closed districts (T11-SE-A, T7-SW-C) are loading. Written in `EXPERIMENTS.md` before any network saw either.
- 18:46: The scoring of both open districts is sent (job 10135), after the changed rules were published (d9df086).
- 19:15: **H1 taken by rule 1 as changed before the scoring:** towers in the unseen city district 52.8 to 42.8 m (-19%), repeat 53.4 to 44.9 m (-16%). By the rule as first written, on the wooded mountain, it would have failed (tall trees 14% and 39% worse). Things of 10 to 20 m in the city are 2 m worse. No gain in Atlanta or New Delhi. Photos of the two new closed districts are complete, their laser sheets (90 files) are loading.
