"""
Speak the narration with Kokoro-82M (Apache 2.0) and write down when each sentence starts.

    ../tools/voice/env/bin/python website/film/voice.py OUT_FOLDER [--voice af_heart]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile
from kokoro_onnx import Kokoro

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
DIGITS = "zero one two three four five six seven eight nine".split()
BEFORE, BETWEEN, AFTER = 0.45, 0.35, 0.65  # seconds of silence


def said(value: float) -> str:
    whole, tenth = f"{value:.1f}".split(".")
    return f"{DIGITS[int(whole)]} point {DIGITS[int(tenth)]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=0.98)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores = json.loads((ROOT / "website/scores.json").read_text("utf-8"))["against laser"]
    patches = json.loads((ROOT / "website/scenes/imphal/scene.json").read_text("utf-8"))["patches"][
        1
    ]
    names = {
        "ours": f"{scores['ours']['all']['RMSE']:.1f}",
        "alone": f"{scores['alone']['all']['RMSE']:.1f}",
        "ours_said": said(scores["ours"]["all"]["RMSE"]),
        "alone_said": said(scores["alone"]["all"]["RMSE"]),
        "patches": f"{patches:,}",
        "patches_said": {
            384: "three hundred and eighty four",
            768: "seven hundred and sixty eight",
            1024: "one thousand and twenty four",
        }[patches],
    }
    model = next((ROOT / "tools/voice").glob("kokoro*.onnx"))
    kokoro = Kokoro(str(model), str(ROOT / "tools/voice/voices-v1.0.bin"))
    shots, whole, at = [], [], 0.0
    for shot in json.loads((HERE / "shots.json").read_text("utf-8")):
        parts, lines, rate = [], [], 24000
        clock = BEFORE
        parts.append(np.zeros(int(BEFORE * rate), np.float32))
        for sentence in shot["say"]:
            sound, rate = kokoro.create(
                sentence[-1].format(**names), voice=args.voice, speed=args.speed, lang="en-us"
            )
            lines.append(
                {
                    "text": sentence[0].format(**names),
                    "from": round(clock, 3),
                    "to": round(clock + len(sound) / rate, 3),
                }
            )
            parts += [sound.astype(np.float32), np.zeros(int(BETWEEN * rate), np.float32)]
            clock += len(sound) / rate + BETWEEN
        seconds = max(clock - BETWEEN + AFTER, shot.get("least", 0))
        seconds = np.ceil(seconds * 30) / 30  # whole pictures
        sound = np.concatenate(parts)
        count = round(seconds * rate)
        sound = np.pad(sound, (0, max(0, count - len(sound))))[:count]
        whole.append(sound)
        shots.append(shot | {"start": round(at, 3), "seconds": float(seconds), "lines": lines})
        at += seconds
        print(f"{shot['id']:9} {seconds:5.1f} s", flush=True)
    sound = np.concatenate(whole)
    soundfile.write(args.out / "voice.wav", sound / np.abs(sound).max() * 0.89, rate)
    (args.out / "timed.json").write_text(json.dumps(shots, indent=1, ensure_ascii=False), "utf-8")
    print(f"together {at:.1f} s")


if __name__ == "__main__":
    main()
