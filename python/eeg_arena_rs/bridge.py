"""Zero-copy Python bridge for eeg-arena-rs (.eegbin mmap store + C-ABI arena-probe FFI)."""

from __future__ import annotations

import ctypes
import json
import platform
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _default_lib_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    ext = "dylib" if platform.system() == "Darwin" else "so"
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / f"libarena_io.{ext}"
        if cand.exists():
            return cand
    return repo_root / "target" / "release" / f"libarena_io.{ext}"


class EegBinDataset:
    """Zero-copy memory-mapped `.eegbin` + `.meta.json` dataset reader (PyTorch DataLoader friendly)."""

    def __init__(self, meta_path: str | Path) -> None:
        self.meta_path = Path(meta_path)
        with self.meta_path.open("r", encoding="utf-8") as fh:
            self.manifest: dict[str, Any] = json.load(fh)
        self.bin_path = self.meta_path.parent / self.manifest["data_file"]
        self.n_windows = int(self.manifest["n_windows"])
        self.n_channels = int(self.manifest["n_channels"])
        self.n_times = int(self.manifest["n_times"])
        self.sfreq = float(self.manifest["sfreq"])
        self.ch_names: list[str] = list(self.manifest["ch_names"])
        self.coords6 = np.asarray(self.manifest["coords6"], dtype=np.float32)
        self.data = np.memmap(
            self.bin_path,
            dtype="<f4",
            mode="r",
            shape=(self.n_windows, self.n_channels, self.n_times),
        )
        self.windows = self.manifest["windows"]
        self.labels_int = np.asarray(
            [w.get("label_int", -1) for w in self.windows], dtype=np.int64
        )
        self.subject_ids = [w["subject_id"] for w in self.windows]

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        return np.array(self.data[idx], copy=False), int(self.labels_int[idx])


class ArenaProbeFFI:
    """Zero-copy ctypes wrapper around `libarena_io` multi-threaded Rust linear probe & exact metrics."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        path = Path(lib_path) if lib_path is not None else _default_lib_path()
        if not path.exists():
            raise FileNotFoundError(
                f"libarena_io shared library not found at {path}. Run `cargo build --release` first."
            )
        self._lib = ctypes.CDLL(str(path))

        # arena_probe_fit_predict_proba
        self._lib.arena_probe_fit_predict_proba.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.arena_probe_fit_predict_proba.restype = ctypes.c_int32

        # arena_probe_metrics_cls
        self._lib.arena_probe_metrics_cls.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.arena_probe_metrics_cls.restype = ctypes.c_int32

        # arena_probe_wilcoxon
        self._lib.arena_probe_wilcoxon.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.arena_probe_wilcoxon.restype = ctypes.c_int32

    def fit_predict_proba(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        n_classes: int,
        c: float = 1.0,
        balanced: bool = True,
        max_iter: int = 500,
        tol: float = 1e-4,
    ) -> np.ndarray:
        x_tr = np.ascontiguousarray(x_train, dtype=np.float32)
        y_tr = np.ascontiguousarray(y_train, dtype=np.int64)
        x_te = np.ascontiguousarray(x_test, dtype=np.float32)
        n_tr, dim = x_tr.shape
        n_te = x_te.shape[0]
        out = np.empty((n_te, n_classes), dtype=np.float64)

        rc = self._lib.arena_probe_fit_predict_proba(
            x_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_tr,
            x_te.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_te,
            dim,
            n_classes,
            float(c),
            1 if balanced else 0,
            int(max_iter),
            float(tol),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"arena_probe_fit_predict_proba failed with rc={rc}")
        return out

    def classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        probs: Optional[np.ndarray],
        n_classes: int,
    ) -> dict[str, float]:
        yt = np.ascontiguousarray(y_true, dtype=np.int64)
        yp = np.ascontiguousarray(y_pred, dtype=np.int64)
        probs_ptr = ctypes.POINTER(ctypes.c_double)()
        probs_arr = None
        if probs is not None:
            probs_arr = np.ascontiguousarray(probs, dtype=np.float64)
            probs_ptr = probs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out = np.empty(6, dtype=np.float64)
        rc = self._lib.arena_probe_metrics_cls(
            yt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            yp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            probs_ptr,
            len(yt),
            n_classes,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"arena_probe_metrics_cls failed with rc={rc}")
        return {
            "balanced_accuracy": float(out[0]),
            "accuracy": float(out[1]),
            "auroc": float(out[2]),
            "f1_macro": float(out[3]),
            "f1_weighted": float(out[4]),
            "cohen_kappa": float(out[5]),
        }

    def wilcoxon(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        aa = np.ascontiguousarray(a, dtype=np.float64)
        bb = np.ascontiguousarray(b, dtype=np.float64)
        out = np.empty(2, dtype=np.float64)
        rc = self._lib.arena_probe_wilcoxon(
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            min(len(aa), len(bb)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"arena_probe_wilcoxon failed with rc={rc}")
        return float(out[0]), float(out[1])
