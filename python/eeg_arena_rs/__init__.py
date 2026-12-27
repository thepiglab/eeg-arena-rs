"""Thin Python bridge for eeg-arena-rs (.eegbin mmap reader, HDF5 converter, and C-ABI probe FFI)."""

from .bridge import ArenaProbeFFI, EegBinDataset

__all__ = ["ArenaProbeFFI", "EegBinDataset"]
