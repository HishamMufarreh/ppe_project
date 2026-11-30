"""Check that PyTorch can use the Apple Silicon GPU (MPS) for training."""
import torch

print(f'PyTorch version: {torch.__version__}')
if torch.backends.mps.is_available():
    print('Ready: Apple Silicon MPS is available and will be used for training.')
else:
    print('Warning: MPS is not available - training will fall back to the CPU.')
