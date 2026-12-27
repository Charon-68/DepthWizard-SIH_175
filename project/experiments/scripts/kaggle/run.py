"""Runs on Kaggle with two T4 GPUs: the tests that wait on Prajna, and a speed test of training."""
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

DRY = "DRY" in os.environ
INPUT, OUT = Path(os.environ.get("INPUT", "/kaggle/input")), Path(os.environ.get("OUT", "/kaggle/working"))
WORK = Path(os.environ.get("WORK", "/tmp/work"))
began = time.time()
package = next(INPUT.rglob("package.bin"))
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
with tarfile.open(package) as file:
    file.extractall(WORK, filter="data")
code = WORK / "show/code"


def link(at, to):
    at.parent.mkdir(parents=True, exist_ok=True)
    at.symlink_to(to)


link(code / "data", WORK / "show/data")
link(WORK / "show/data/scenes", WORK / "data/scenes")
link(WORK / "show/data/kerala/open_light", WORK / "data/kerala/open")
link(WORK / "show/data/imphal_laser/photo/imphal_all.tif", WORK / "try/india/imphal_all.tif")
(WORK / "show/experiments/scores").mkdir(parents=True, exist_ok=True)
home = WORK / "home"
link(home / ".cache/depthwizard", WORK / "cache/depthwizard")
if not DRY:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio==1.4.4", "timm==1.0.32",
                    "transformers==5.27.1", "safetensors", "h5py"], check=True)
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-c", "import torch, sys; print(sys.version, torch.__version__, torch.cuda.device_count(), 'GPUs')"])

MODEL = str(WORK / "runs/C5b/model.safetensors")
SCRIPTS = "../experiments/scripts/"
SHARES = "DC=1,NYC=1,PHL=1,CH=3,ARG=1,JAX=1,OMA=1,NRW=3"
TRAIN = ["-m", "scripts.train", "--data", str(WORK / "data/training"), "--workers", "2", "--minutes", "12",
         "--shares", SHARES, "--coarsest", "8", "--start", MODEL, "--lr", "1e-4", "--bins", "64", "--kinds", "0.2",
         "--lean", "0.5", "--sees-sharpness", "--steps", "60", "--validate-every", "1000", "--save-every", "1000"]
# Version 1 did the website, the speed test and the photos of 2.5 m. Its other parts ran out of memory,
# because join_cache.py kept what the network said about every earlier place. The package has the old scripts.
def mend(name, old, new):
    path = WORK / "show/experiments/scripts" / name
    text = path.read_text()
    assert text.count(old) == 1, name
    path.write_text(text.replace(old, new))


look = "        found = model.look(torch.from_numpy(rgb.copy()).permute(2, 0, 1), photo.pixel, flips=args.flips)\n"
mend("join_cache.py", look, look + "        model.network.everything = listener.asked\n")
mend("join_try.py", "    jobs = []\n", "    assert len(scenes) == 12, f'only {len(scenes)} of 12 scenes'\n    jobs = []\n")
join = [[SCRIPTS + "join_cache.py", MODEL, "C5b", "swiss", "imphal", "kerala"],
        [SCRIPTS + "join_fit.py", "C5b"], [SCRIPTS + "join_try.py", "C5b"]]
show = [[SCRIPTS + "join_cache.py", MODEL, "C5b_grey", "swiss", "--grey"], [SCRIPTS + "join_try.py", "C5b_grey"],
        [SCRIPTS + "join_cache.py", MODEL, "C5b_flips", "swiss", "imphal", "kerala", "--flips"],
        [SCRIPTS + "join_try.py", "C5b_flips"]]
results = {}


def work(gpu, name, jobs):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "HOME": str(home), "OMP_NUM_THREADS": "2",
                        "PYTHONWARNINGS": "ignore"}
    with open(OUT / f"{name}.txt", "w") as log:
        for job in jobs:
            start = time.time()
            command = [sys.executable, *(["-m", "py_compile", job[0]] if DRY and job[0].endswith(".py") else
                                         [*job[:2], "--help"] if DRY else job)]
            log.write(f"\n== {' '.join(job)}\n")
            log.flush()
            # One part that fails must not stop the others.
            ended = subprocess.run(command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            results[f"{name}: {' '.join(job)[-90:]}"] = [ended, round(time.time() - start)]
            print(name, "ended with", ended, "after", round(time.time() - start), "s:", " ".join(job)[:110], flush=True)
            (OUT / "results.json").write_text(json.dumps(results, indent=1))


both = [threading.Thread(target=work, args=a) for a in ((0, "join", join), (1, "show", show))]
[t.start() for t in both]
[t.join() for t in both]
with tarfile.open(OUT / "answers.tar.gz", "w:gz") as file:
    file.add(WORK / "show/experiments/scores", "scores")
    if (WORK / "show/website/scenes").exists():
        file.add(WORK / "show/website/scenes", "scenes")
    for name in ("speed_long_numbers", "speed_short_numbers"):
        if (WORK / "runs" / name / "history.json").exists():
            file.add(WORK / "runs" / name / "history.json", f"{name}.json")
for name in ("join", "show"):
    print(f"\n######## {name}\n" + (OUT / f"{name}.txt").read_text()[-9000:])
print("ALL DONE after", round((time.time() - began) / 60), "minutes")
