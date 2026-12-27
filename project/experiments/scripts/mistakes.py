"""Plant realistic mistakes in a throwaway copy and see whether the tests notice.
   python mistakes.py REPO [first last]     (each runs only the tests of the files it touches, then stops)"""
import shutil, subprocess, sys, tempfile, time
from pathlib import Path
repo = Path(sys.argv[1]).resolve()
MISTAKES = [  # name, file, old, new, tests
 ("photo not scaled to 0..1 in training", "src/crops.py", ".permute(2, 0, 1).float() / 255", ".permute(2, 0, 1).float()", "test_crops test_training"),
 ("red and blue swapped in GeoTIFFs", "src/photo.py", "[ColorInterp.red, ColorInterp.green, ColorInterp.blue]", "[ColorInterp.blue, ColorInterp.green, ColorInterp.red]", "test_photo"),
 ("--metres-per-pixel ignored", "scripts/predict.py", "read_photo(args.photo, args.metres_per_pixel, bands=args.bands)", "read_photo(args.photo, bands=args.bands)", "test_predict"),
 ("downloader always takes the train list", "scripts/download_gamus_samples.py", "list_photos(args.split)", 'list_photos("train")', "test_download"),
 ("only the photo is mirrored, not the heights", "src/crops.py", "layers, across = layers.flip(2), -across", "layers[:3], across = layers[:3].flip(2), -across", "test_crops"),
 ("windows are added without their fade", "src/height_model.py", "[here] += guess * fade", "[here] += guess", "test_training"),
 ("scale upside down in prediction", "src/height_model.py", "[side / self.pixel for side in sides]", "[self.pixel / side for side in sides]", "test_training"),
 ("building heights counted twice in the DSM", "src/terrain.py", "detail = above_ground - smooth(above_ground, photo.pixel, width)", "detail = above_ground", "test_terrain test_pipeline"),
 ("bias with the wrong sign", "src/scores.py", "return (g - h) / count", "return (h - g) / count", "test_scores"),
 ("neighbouring tiles allowed in two splits", "scripts/make_splits.py", "abs(row - other_row) <= 1", "abs(row - other_row) < 1", "test_splits"),
 ("missing heights take part in the loss", "scripts/train.py", "F.huber_loss(guess[mask], height[mask], delta=delta)", "F.huber_loss(guess, height, delta=delta)", "test_training"),
 ("zero level shifted the wrong way", "scripts/evaluate_scenes.py", "add(LASER, name, result.surface, laser + level)", "add(LASER, name, result.surface, laser - level)", "test_evaluate_scenes"),
 ("-5 read as a real height", "src/gamus_dataset.py", "MISSING_BELOW = -4.0", "MISSING_BELOW = -40.0", "test_dataset test_crops"),
 ("tiles with erased buildings are used", "src/gamus_dataset.py", "if bad_tiles.exists():", "if not bad_tiles.exists():", "test_dataset test_check_tiles"),
 ("downloaded model not checked", "src/weights.py", "if checksum(unfinished) != SHA256:", "if False:", "test_weights"),
 ("other websites may use the local app", "scripts/app.py", "        origin = self.headers.get(\"Origin\")", "        return\n        origin = self.headers.get(\"Origin\")", "test_app"),
 ("GeoTIFF written without coordinates", "src/terrain.py", 'place = {"crs": photo.crs, "transform": photo.transform} if photo.crs else {}', "place = {}", "test_terrain test_pipeline"),
 ("sideways phone photos stay sideways", "src/photo.py", "ImageOps.exif_transpose(", "(lambda x: x)(", "test_photo"),
 ("test tiles scored a second time without asking", "scripts/evaluate.py", "if out.exists():", "if False:", "test_evaluate"),
 ("averaged weights are not the ones saved", "scripts/train.py", "model = HeightModel(average,", "model = HeightModel(network,", "test_training"),
 ("3D view: heights one row off", "src/viewer.py", "numbers[seen] = ", "numbers = np.roll(numbers, 1, 0); numbers[np.roll(seen, 1, 0)] = ", "test_viewer"),
 ("list: x and y of the buildings swapped", "src/buildings.py", "x, y = place * middle[::-1]", "x, y = place * middle", "test_buildings"),
 ("list: trees are listed too", "src/buildings.py", "raised & (score > LIKELY)", "raised", "test_buildings"),
 ("list: doubtful places are listed", "src/buildings.py", "keep = sure >= SURE * size", "keep = size > 0", "test_buildings"),
 ("list: ground level is the roof level", "src/buildings.py", 'layers["ground"] = layers["top"] - layers["height"]', 'layers["ground"] = layers["top"]', "test_buildings"),
 ("list: metres claimed for a photo without a scale", "src/pipeline.py", 'if result.kind != "relative" and result.estimated:\n        buildings', 'if result.estimated:\n        buildings', "test_pipeline test_buildings"),
 ("list: score counts wrong entries as right", "scripts/evaluate_buildings.py", "right = np.bincount(number[both]", "right = np.bincount(number[found]", "test_evaluate_buildings"),
 ("faulty strips: rows taken for columns", "src/crops.py", 'kind == "rows"', 'kind != "rows"', "test_crops"),
 ("faulty strips never found", "scripts/check_strips.py", "STEP, PLACES = 24, 0.02, 1.0, 5", "STEP, PLACES = 24, 0.02, 99.0, 5", "test_check_strips"),
 ("start with a Python that is too new", "start.sh", "sys.version_info < (3, 15)", "sys.version_info < (4, 0)", "test_start_script"),
 ("comparison: scale of the untouched network ignored", "scripts/evaluate_simple.py", "def solve(", "def solve_not(", "test_evaluate_simple"),
 ("results of a running program are deleted", "scripts/app.py", "if not is_running(", "if is_running(", "test_app"),
 ("coarse photos are ignored again", "src/pipeline.py", "COARSEST = 10.0", "COARSEST = 3.0", "test_pipeline"),
 ("a dead training run goes on to the end", "scripts/train.py", "if not torch.stack(norms).any():", "if False:", "test_training"),
 ("3D view: photo mirrored", "src/viewer.py", "Image.fromarray(rgb)", "Image.fromarray(rgb[:, ::-1].copy())", "test_viewer"),
]
first, last = (int(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (1, len(MISTAKES))
with tempfile.TemporaryDirectory() as temp:
    copy = Path(temp) / "copy"
    shutil.copytree(repo, copy, ignore=shutil.ignore_patterns(".git", "data", "runs", "outputs", "node_modules", "models", "scores", ".venv"))
    caught = 0
    for number, (name, file, old, new, tests) in enumerate(MISTAKES, 1):
        if not first <= number <= last:
            continue
        path = copy / file
        original = path.read_text() if path.exists() else ""
        if original.count(old) < 1:
            print(f"{number:2} CANNOT PLANT  {name}: text not found in {file}", flush=True); continue
        path.write_text(original.replace(old, new))
        start = time.time()
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", *(f"tests/{t}.py" for t in tests.split())], cwd=copy, capture_output=True, text=True)
        path.write_text(original)
        failed = [l for l in done.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
        caught += done.returncode == 1
        print(f"{number:2} {'caught' if done.returncode == 1 else 'MISSED' if done.returncode == 0 else 'BROKEN'}  {name}  ({time.time() - start:.0f} s)  {failed[0][:110] if failed else ''}", flush=True)
    print(f"{caught} caught")
