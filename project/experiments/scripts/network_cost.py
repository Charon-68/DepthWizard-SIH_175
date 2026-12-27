import sys, time, resource
import torch
from src.height_model import HeightModel
from src.networks import build
torch.manual_seed(0)
x = torch.randint(0, 255, (3, 1000, 1000), dtype=torch.uint8)
for name in sys.argv[2:]:
    m = HeightModel(build(name).eval().to(sys.argv[1]), 0.5, name)
    m.heights(x[:, :300, :300], 0.5)
    t = time.time(); m.heights(x, 0.5)
    gpu = torch.mps.driver_allocated_memory() / 1e9 if sys.argv[1] == "mps" else 0
    print(sys.argv[1], name, f"{time.time() - t:.1f} s for 1000 x 1000 pixels, gpu {gpu:.1f} GB, program {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB", flush=True)
    del m
