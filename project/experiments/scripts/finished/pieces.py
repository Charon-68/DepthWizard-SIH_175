import sys, torch, tempfile, pytest
sys.path.insert(0,'.')
import tests.test_training as t
from src.height_model import HeightModel
def test_size(tiles, tmp_path):
    import h5py
    with h5py.File(tiles/"heights/train/DC_00_01_AGL.h5","r+") as f: f["image"][:, :100] = -5
    for n, more in (("a",()),("b",("--pieces","2")),("c",())): t.run(tiles, tmp_path/n, "--steps","4","--batch","4",*more)
    m={n:HeightModel.load(tmp_path/n/"model.safetensors","cpu").network for n in "abc"}
    for x,y in ("ab","ac"): print(x,y,max(float((p-q).abs().max()) for p,q in zip(m[x].parameters(),m[y].parameters())), sum(int(((p-q).abs()>1e-4).sum()) for p,q in zip(m[x].parameters(),m[y].parameters())), sum(p.numel() for p in m[x].parameters()))
tiles = t.tiles
