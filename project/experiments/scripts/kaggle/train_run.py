"""Runs on Kaggle: the repeats C5b1, C5b2 and C4b2 on two T4 GPUs, as on Prajna but with long numbers.

Without a GPU it only checks: are the tiles there, does the program accept the settings, how fast are crops read.
The run stays private, because its output holds trained networks.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "ab31f02"  # what the runs on Prajna use
INPUT, OUT = Path(os.environ.get("INPUT", "/kaggle/input")), Path(os.environ.get("OUT", "/kaggle/working"))
WORK = Path(os.environ.get("WORK", "/tmp/work"))
BIG = ["--network", "da3-mono-large", "--pretrained", "../models/da3-mono-large", "--steps", "1880", "--lr", "1e-4"]
EXTRAS = ["--bins", "64", "--kinds", "0.2", "--lean", "0.5", "--sees-sharpness"]
RUNS = {"C5b1": [*BIG, *EXTRAS, "--seed", "1"], "C5b2": [*BIG, *EXTRAS, "--seed", "2"], "C4b2": [*BIG, "--seed", "2"]}
QUEUES = {0: ["C5b1", "C4b2"], 1: ["C5b2"]}
SHARED = ["--data", "../data/training", "--shares", "DC=1,NYC=1,PHL=1,CH=3,ARG=1,JAX=1,OMA=1,NRW=3", "--coarsest", "8",
          "--workers", "4", "--save-every", "250", "--no-half", "--pieces", "2"]
FINISHED = []  # next.sh fills in what an earlier run has already finished
HOURS = 5.0  # then every training saves its state and stops, well before the limit of six hours in send.sh
BEGAN = time.time()
PLACES = {"ARG": 1102, "CH": 348, "DC": 1103, "JAX": 660, "NRW": 2500, "NYC": 849, "OMA": 1559, "PHL": 2178}


def find():
    """Folders that hold images/, scenes/ or models/, wherever Kaggle put them, and tars it left alone."""
    tiles, tars, others = [], [], {}
    for at, folders, files in os.walk(INPUT):
        at = Path(at)
        tars += [at / f for f in files if f.endswith(".tar")]
        if "images" in folders:
            tiles.append(at)
            folders[:] = []
        for name in ("scenes", "models"):
            if name in folders:
                others[name] = at / name
                folders.remove(name)
    return tiles, tars, others


def prepare():
    began = time.time()
    tiles, tars, others = find()
    print("tiles in", [str(t) for t in tiles], "tars", [t.name for t in tars], "others", others, flush=True)
    if tars:
        need, free = sum(t.stat().st_size for t in tars), shutil.disk_usage(WORK).free
        print(f"unpacking {need / 1e9:.0f} GB, {free / 1e9:.0f} GB free", flush=True)
        if need * 1.05 > free:
            raise SystemExit("not enough room to unpack")
        for t in tars:
            to = WORK / "unpacked" / t.stem
            to.mkdir(parents=True, exist_ok=True)
            with tarfile.open(t) as file:
                file.extractall(to, filter="data")
        more = [p for p in (WORK / "unpacked").iterdir()]
        tiles += [p for p in more if (p / "images").exists()]
        others |= {n: p / n for p in more for n in ("scenes", "models") if (p / n).exists()}
    for source in tiles:
        for kind in ("images", "heights", "classes"):
            for split in ("train", "val"):
                if (source / kind / split).exists():
                    to = WORK / "data/training" / kind / split
                    to.mkdir(parents=True, exist_ok=True)
                    for file in os.scandir(source / kind / split):
                        (to / file.name).symlink_to(file.path)
    (WORK / "data/scenes").symlink_to(others["scenes"])
    (WORK / "models").symlink_to(others["models"])
    for kind in ("images", "heights", "classes"):
        names = [n.split("_")[0] for n in os.listdir(WORK / "data/training" / kind / "train")]
        count = {p: names.count(p) for p in sorted(set(names))}
        print(kind, count, len(os.listdir(WORK / "data/training" / kind / "val")), "for validation", flush=True)
        if count != PLACES:
            raise SystemExit(f"{kind}: tiles are missing")
    print(f"ready after {time.time() - began:.0f} s", flush=True)


def bring_closer(stop, threads=16):
    """Replaces the links to Kaggle's slow network disk by copies, while the training already reads.

    Each copy takes its link's place in one step, so a reader finds either the one or the other.
    """
    links = sorted(p for p in (WORK / "data/training").rglob("*.h5") if p.is_symlink())
    need, free = sum(p.stat().st_size for p in links), shutil.disk_usage(WORK).free
    print(f"{need / 1e9:.0f} GB to copy, {free / 1e9:.0f} GB free", flush=True)
    if need * 1.2 > free:
        return print("not enough room: reading from the network disk", flush=True)

    def copy(link):
        if stop.is_set():
            return 0
        try:
            new = link.with_suffix(".copy")
            shutil.copyfile(link, new)
            new.replace(link)
            return 1
        except OSError as problem:
            print("not copied:", link.name, problem, flush=True)
            return 0

    began = time.time()
    with ThreadPoolExecutor(threads) as pool:
        done = sum(pool.map(copy, links))
    print(f"copied {done} of {len(links)} files in {(time.time() - began) / 60:.1f} min", flush=True)


def show(name, command, env):
    """Runs a command, and writes what it says to the live log and to a file."""
    with open(OUT / f"{name}.txt", "a") as log:
        running = subprocess.Popen(command, cwd=WORK / "code", env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in running.stdout:
            log.write(line)
            print(f"[{(time.time() - BEGAN) / 60:.0f} min] {name}: {line}", end="", flush=True)
        return running.wait()


TOO_SLOW = threading.Event()


def brake(stop, minutes=45):
    """Ends the run if a training has not even done its first 250 steps by then, to save the free GPU hours."""
    if stop.wait(minutes * 60):
        return
    saved = list((WORK / "runs").glob("*/unfinished.pt")) + list((WORK / "runs").glob("*/model.safetensors"))
    if len({file.parent for file in saved}) < sum(any(n not in FINISHED for n in names) for names in QUEUES.values()):
        print("TOO SLOW: stopping", flush=True)
        TOO_SLOW.set()
        subprocess.run(["pkill", "-TERM", "-f", "scripts.train --out"])  # it saves its state after the current step
        if not stop.wait(300):
            subprocess.run(["pkill", "-KILL", "-f", "scripts.train --out"])


def watch(stop):
    """Shows every few minutes what the GPUs and processors do and where each training stands, to find a brake."""
    wait = 240
    while not stop.wait(wait):
        wait = 900
        print(f"--- {(time.time() - BEGAN) / 60:.0f} min", flush=True)
        for file in sorted((WORK / "runs").glob("*/unfinished.pt")):
            print(file.parent.name, "last saved", f"{(time.time() - file.stat().st_mtime) / 60:.1f} min ago", flush=True)
        for command in ("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,clocks.sm,temperature.gpu --format=csv",
                        "top -b -n 1 -w 150 | head -22 | tail -17; free -g | head -2",
                        "for p in $(pgrep -of 'out .*C5b1') $(pgrep -of 'out .*C5b2'); do py-spy dump --pid $p | head -14; done"):
            try:
                print(subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60).stdout, flush=True)
            except subprocess.TimeoutExpired:
                print("no answer from", command[:20], flush=True)


def work(gpu, names):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "HF_HUB_OFFLINE": "1", "PYTHONWARNINGS": "ignore", "PYTHONUNBUFFERED": "1"}
    for name in names:
        began, run = time.time(), WORK / "runs" / name
        left = HOURS * 60 - (began - BEGAN) / 60
        if name in FINISHED or left < 10 or TOO_SLOW.is_set():
            print(name, "not started: finished earlier, or no time left", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=True)
        for earlier in INPUT.rglob(f"{name}/unfinished.pt"):  # from a run before this one
            shutil.copyfile(earlier, run / "unfinished.pt")
        code = show(name, [sys.executable, "-m", "scripts.train", "--out", str(run), *SHARED, *RUNS[name],
                           "--minutes", f"{left:.0f}"], env)
        if code == 0:
            code = show(name, [sys.executable, "-m", "scripts.evaluate_scenes", str(run / "model.safetensors"),
                               "--scenes", "../data/scenes", "--out", str(run / "scenes.json")], env)
        (OUT / name).mkdir(exist_ok=True)
        for file in ("model.safetensors", "history.json", "val_scores.json", "scenes.json", "unfinished.pt"):
            if (run / file).exists():
                shutil.copyfile(run / file, OUT / name / file)
        print(name, "ended with", code, f"after {(time.time() - began) / 60:.0f} min", flush=True)


PROBE = r'''
import json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, ".")
from scripts import train
from src.crops import RandomCrops
from torch.utils.data import DataLoader


def crops(args, seed, count=4000):
    return RandomCrops(args.data, args.crop, args.pixel, count, seed, zoom=args.zoom, tall=args.tall, blur=args.blur,
                       coarsest=args.coarsest, shares=args.shares, kinds=True)


def one(args, seed, what):  # is it the processor or the waiting?
    found, wall, busy = crops(args, seed), time.time(), time.process_time()
    for n in range(80):
        found[n]
        if time.time() - wall > 40: break
    print(f"{what}, one reader: {(time.time() - wall) / (n + 1):.2f} s per crop, of which the processor works "
          f"{(time.process_time() - busy) / (n + 1):.2f} s", flush=True)


def many(args, seed, workers, what):
    began = time.time()
    for n, batch in enumerate(DataLoader(crops(args, seed), args.batch, num_workers=workers), 1):
        if n == workers + 2: warm = time.time()
        if time.time() - began > 60: break
    print(f"{what}, {workers} readers: {(time.time() - warm) / max(n - workers - 2, 1):.2f} s per batch", flush=True)


if __name__ == "__main__":
    runs, shared = json.loads(sys.argv[1]), json.loads(sys.argv[2])
    for name, more in runs.items():
        args = train.options([*shared, *more, "--out", "/tmp/none"])
        print(name, "steps", args.steps, "batch", args.batch, "crop", args.crop, "half", args.half, "seed", args.seed)
    one(args, 101, "network disk")
    for workers in (4, 8, 16, 32):
        many(args, 200 + workers, workers, "network disk")
    here = Path("/tmp/work/local")
    files = sorted(f for f in args.data.rglob("*.h5"))
    def copy(f):
        to = here / f.relative_to(args.data)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, to)
        return to.stat().st_size
    began = time.time()
    with ThreadPoolExecutor(32) as pool:
        size = sum(pool.map(copy, files))
    print(f"copied {len(files)} files, {size / 1e9:.0f} GB in {(time.time() - began) / 60:.1f} min", flush=True)
    args.data = here
    one(args, 301, "own disk")
    for workers in (2, 4, 8):
        many(args, 400 + workers, workers, "own disk")
'''

if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    print(os.cpu_count(), "processors,", f"{shutil.disk_usage(WORK).free / 1e9:.0f} GB free", flush=True)
    subprocess.run(["git", "clone", "-q", "--single-branch", "--branch", "main",
                    "https://github.com/Charon-68/DepthWizard-SIH_175.git", str(WORK / "code")], check=True)
    subprocess.run(["git", "checkout", "-q", COMMIT], cwd=WORK / "code", check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio==1.4.4", "timm==1.0.32",
                    "transformers==5.27.1", "safetensors", "h5py", "py-spy"], check=True)
    prepare()
    gpus = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                          capture_output=True, text=True).stdout.strip()
    print(gpus, "GPUs", flush=True)
    if gpus == "0":
        (WORK / "probe.py").write_text(PROBE)
        subprocess.run([sys.executable, "-W", "ignore", str(WORK / "probe.py"), json.dumps(RUNS), json.dumps(SHARED)],
                       cwd=WORK / "code", env=os.environ | {"PYTHONPATH": ".", "OMP_NUM_THREADS": "1"}, check=True)
        print("CHECK DONE")
    else:
        threads = [threading.Thread(target=work, args=a) for a in QUEUES.items()]
        stop = threading.Event()
        copying = threading.Thread(target=bring_closer, args=(stop,))
        watching = threading.Thread(target=watch, args=(stop,), daemon=True)
        braking = threading.Thread(target=brake, args=(stop,), daemon=True)
        [t.start() for t in [*threads, copying, watching, braking]]
        [t.join() for t in threads]
        stop.set()
        copying.join()
        print("ALL DONE")
