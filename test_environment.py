import sys

import torch
import numpy as np
import h5py
import PIL
import datasets
import huggingface_hub


def main():
    print("=" * 60)
    print("DepthWizard Environment Check")
    print("=" * 60)

    print(f"Python:              {sys.version.split()[0]}")
    print(f"PyTorch:             {torch.__version__}")
    print(f"NumPy:               {np.__version__}")
    print(f"h5py:                {h5py.__version__}")
    print(f"Pillow:              {PIL.__version__}")
    print(f"datasets:            {datasets.__version__}")
    print(f"huggingface_hub:     {huggingface_hub.__version__}")

    print("\nPyTorch device:")
    print(f"CPU available:       {torch.device('cpu')}")

    if torch.backends.mps.is_available():
        print("MPS available:       YES")
    else:
        print("MPS available:       NO")

    print("\nEnvironment looks good.")


if __name__ == "__main__":
    main()