"""The Fourier Neural Operator on the Phase 2 flow data (Phase 3).

fno.model          FNO2d, SpectralConv2d, the relative L2 error
fno.spectral_conv  the spectral convolution's backends and its hand-derived backward
fno.config         training configuration: YAML files in configs/fno/ plus overrides
fno.tracking       experiment tracking: MLflow, or plain JSON files
fno.train          the training loop: python -m spectral.fno.train --config ...
"""
