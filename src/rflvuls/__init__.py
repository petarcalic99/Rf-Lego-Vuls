"""Experiments on the robustness of the RF-LEGO detector against classical CFAR."""

import os

# Let PyTorch run ops that Apple's MPS backend lacks on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

UPSTREAM_COMMIT = "31aa2b22c86c90e08029338042e81ea010c32641"
SEQ_LEN = 128
