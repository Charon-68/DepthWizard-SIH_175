"""Does the photo still help above 3 m per pixel, where the program leaves it out today?
   From code/: python ../experiments/scripts/coarsest.py MODEL OUT.json   (validation scenes only)"""
import sys; sys.path.insert(0, ".")
from src import pipeline
from scripts import evaluate_scenes
pipeline.COARSEST = 99.0
evaluate_scenes.main(["--split", "val", "--also-at", "4", "5", "7.5", "10", "--out", sys.argv[2], sys.argv[1]])
