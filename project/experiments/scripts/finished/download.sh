cd ~/Downloads/DepthWizard-SIH2026/code
for n in 1 2 3 4; do echo "stage $n $(date +%H:%M)"; for try in 1 2 3 4 5; do ~/Downloads/DepthWizard-SIH2026/tools/python/bin/python -m scripts.download_gamus_samples --tiles ~/Downloads/DepthWizard-SIH2026/experiments/tile_lists/stage$n.json --out data/gamus_v2 && break; sleep 20; done; done; echo "all done $(date +%H:%M)"
