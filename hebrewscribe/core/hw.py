"""Hardware capability probes.

Both probes import torch lazily: the import is the expensive part, and every
caller that can tolerate "no" as an answer must be able to ask without paying
for it at module load.
"""

import logging

logger = logging.getLogger("HebrewScribe")


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        logger.debug("CUDA availability check failed", exc_info=True)
        return False


def mps_available() -> bool:
    """Check if Apple Silicon MPS backend is available (macOS only)."""
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False
