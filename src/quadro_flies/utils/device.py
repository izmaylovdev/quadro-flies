"""Cross-platform compute device selection (CUDA / Apple MPS / CPU)."""

from __future__ import annotations

VALID_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})


def select_device(preferred: str = "auto") -> str:
    """Return the best available PyTorch compute device across Linux and macOS.

    Parameters
    ----------
    preferred : str
        One of ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.

    Returns
    -------
    str
        Resolved device string (``"cuda"``, ``"mps"``, or ``"cpu"``).
    """
    choice = preferred.lower()
    if choice not in VALID_DEVICES:
        raise ValueError(f"Unsupported device '{preferred}'. Choose from: {sorted(VALID_DEVICES)}")

    if choice == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError as exc:
        if choice == "auto":
            return "cpu"
        raise RuntimeError(f"Device '{choice}' requested, but PyTorch is not installed.") from exc

    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if choice == "auto":
        if has_cuda:
            return "cuda"
        if has_mps:
            return "mps"
        return "cpu"

    if choice == "cuda" and not has_cuda:
        raise RuntimeError("Device 'cuda' requested, but CUDA is not available on this machine.")

    if choice == "mps" and not has_mps:
        raise RuntimeError(
            "Device 'mps' requested, but Apple MPS is not available on this machine."
        )

    return choice
