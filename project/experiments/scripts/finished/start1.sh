# Wait for download stage 1, link its tiles into data/screen, then run the screening queue.
cd ~/Downloads/DepthWizard-SIH2026/code
until grep -q "^stage 2" ~/Downloads/DepthWizard-SIH2026/experiments/logs/download.log; do sleep 10; done
~/Downloads/DepthWizard-SIH2026/tools/python/bin/python - <<'P'
import json, os
from pathlib import Path
from src.gamus_dataset import GamusHeightDataset, tile_id
stage = json.load(open(os.path.expanduser("~/Downloads/DepthWizard-SIH2026/experiments/tile_lists/stage1.json")))
full, small = Path("data/gamus_v2"), Path("data/screen")
for split, names in stage.items():
    wanted = {tile_id(Path(n).stem) for n in names}
    for kind in ("images", "heights", "classes"):
        (small / kind / split).mkdir(parents=True, exist_ok=True)
        found = [p for p in (full / kind / split).glob("*.h5") if tile_id(p.stem) in wanted]
        assert len(found) == len(names), (kind, split, len(found), len(names))
        for p in found:
            link = small / kind / split / p.name
            if not link.exists():
                link.symlink_to(p.resolve())
    print(split, len(GamusHeightDataset(small, crop_size=None, split=split)), "tiles linked")
P
[ $? -eq 0 ] && zsh ~/Downloads/DepthWizard-SIH2026/experiments/scripts/finished/queue1.sh
