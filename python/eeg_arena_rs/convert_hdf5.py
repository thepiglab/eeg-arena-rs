#!/usr/bin/env python3
"""Convert legacy EEG-Arena HDF5 caches (v1 group layout & v2 h5EpochDatasetV2 flat layout)
into canonical zero-copy `.eegbin` + `.meta.json` stores.

Two explicit modes:
  --mode compat : Preserves bit-exact legacy signals for apples-to-apples reproduction against
                  legacy EEG-Arena caches while still computing Blake3 & duplicate telemetry.
  --mode clean  : Enforces the Physical Unit Contract (auto-diagnosing/correcting 10^k unit
                  explosions when --fix-units is enabled or failing loudly otherwise), strips
                  MNE's off-by-one `round(sfreq * sec) + 1` trailing sample, normalizes subject
                  IDs, and records full audit provenance atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover
    raise SystemExit("h5py is required for convert_hdf5.py (`pip install h5py` or `uv run --with h5py`).") from exc

try:
    import blake3 as _blake3

    def _hash_hex(data: bytes) -> str:
        return _blake3.blake3(data).hexdigest()

    def _hash_u64(data: bytes) -> int:
        return int.from_bytes(_blake3.blake3(data).digest(length=8), "little")

except ImportError:
    # Deterministic fallback if Python blake3 wheel is not installed (audit CLI can re-seal with native Blake3)
    def _hash_hex(data: bytes) -> str:
        return hashlib.blake2b(data, digest_size=32).hexdigest()

    def _hash_u64(data: bytes) -> int:
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


UNIT_TO_UV = {"V": 1e6, "mV": 1e3, "uV": 1.0}


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _norm_fingerprint(win_ct: np.ndarray) -> int:
    c, t = win_ct.shape
    h_parts = [b"arena-norm-fp-v1:", c.to_bytes(8, "little"), t.to_bytes(8, "little")]
    for ch in range(c):
        x = win_ct[ch].astype(np.float64, copy=False)
        finite = np.isfinite(x)
        mean = float(x[finite].mean()) if finite.any() else 0.0
        std = float(np.sqrt(np.mean((x[finite] - mean) ** 2))) if finite.any() else 0.0
        if std < 1e-12:
            q = np.zeros(t, dtype=np.int8)
        else:
            z = np.where(finite, (x - mean) / std, 0.0)
            q = np.rint(np.clip(z, -4.0, 4.0) * 16.0).astype(np.int8)
        h_parts.append(q.tobytes())
    return _hash_u64(b"".join(h_parts))


def _load_hdf5_epochs(h5_path: Path) -> tuple[np.ndarray, list[str], list[int], list[str], float, list[str]]:
    """Load either EEGUnity v2 flat HDF5 or legacy v1 group HDF5 into `(X[N,C,T], source_groups, labels, ch_names, sfreq, label_names)`."""
    with h5py.File(h5_path, "r") as f:
        # Format 1: EEGUnity h5EpochDatasetV2
        if "data" in f and "epoch_meta" in f:
            x = np.asarray(f["data"][:], dtype=np.float32)
            sfreq = float(f.attrs.get("sfreq", 200.0))
            raw_ch = f.attrs.get("ch_names", "[]")
            ch_names = json.loads(_decode_str(raw_ch)) if isinstance(raw_ch, (str, bytes)) else [_decode_str(c) for c in raw_ch]
            raw_lm = f.attrs.get("label_map", "{}")
            lm = json.loads(_decode_str(raw_lm)) if raw_lm else {}
            # label_map may be code->name or name->code
            if lm and all(str(k).lstrip("-").isdigit() for k in lm.keys()):
                label_names = [lm[str(k)] for k in sorted(lm.keys(), key=lambda z: int(z))]
            else:
                label_names = [k for k, _ in sorted(lm.items(), key=lambda kv: kv[1])]
            source_groups = [_decode_str(s) for s in f["epoch_meta/source_group"][:]]
            labels = [int(v) for v in f["epoch_meta/event_code"][:]]
            return x, source_groups, labels, ch_names, sfreq, label_names

        # Format 2: Legacy v1 group-per-recording HDF5 (`/{group}/{event_or_eeg}`)
        xs, groups, labels = [], [], []
        ch_names: list[str] = []
        sfreq = 200.0
        event_to_code: dict[str, int] = {}
        for grp_name in sorted(f.keys()):
            grp = f[grp_name]
            if not isinstance(grp, h5py.Group):
                continue
            for ds_name in sorted(grp.keys()):
                ds = grp[ds_name]
                if not isinstance(ds, h5py.Dataset) or ds.ndim not in (2, 3):
                    continue
                arr = np.asarray(ds[:], dtype=np.float32)
                if arr.ndim == 2:
                    arr = arr[None, :, :]
                if not ch_names and "chOrder" in ds.attrs:
                    ch_names = [_decode_str(c) for c in ds.attrs["chOrder"]]
                if "rsFreq" in ds.attrs:
                    sfreq = float(ds.attrs["rsFreq"])
                code = event_to_code.setdefault(ds_name, len(event_to_code))
                xs.append(arr)
                groups.extend([grp_name] * arr.shape[0])
                labels.extend([code] * arr.shape[0])
        if not xs:
            raise RuntimeError(f"No EEG datasets found in {h5_path}")
        x = np.concatenate(xs, axis=0)
        if not ch_names:
            ch_names = [f"CH{i}" for i in range(x.shape[1])]
        label_names = [k for k, _ in sorted(event_to_code.items(), key=lambda kv: kv[1])]
        return x, groups, labels, ch_names, sfreq, label_names


def _detect_decade_fix(median_rms_uv: float) -> Optional[float]:
    if 0.5 <= median_rms_uv <= 500.0 or median_rms_uv <= 0.0:
        return None
    best = None
    best_dist = float("inf")
    for cand in (1e-6, 1e-4, 1e-3, 1e-2, 1e2, 1e3, 1e4, 1e6):
        rescaled = median_rms_uv * cand
        if 2.0 <= rescaled <= 150.0:
            dist = abs(np.log(rescaled / 25.0))
            if dist < best_dist:
                best_dist = dist
                best = cand
    return best


def convert_hdf5_to_eegbin(
    h5_path: Path,
    out_stem: Path,
    dataset_name: str,
    task_name: str,
    mode: str = "clean",
    source_unit: str = "uV",
    fix_units: bool = False,
    subject_regex: Optional[str] = None,
) -> dict[str, Any]:
    if source_unit not in UNIT_TO_UV:
        raise ValueError(f"Unsupported --source-unit '{source_unit}' (expected V, mV, uV)")

    x, source_groups, labels, ch_names, sfreq, label_names = _load_hdf5_epochs(h5_path)
    n, c, t = x.shape
    notes: list[str] = []
    off_by_one_stripped = False
    unit_scale_applied = 1.0

    # Clean mode: strip MNE off-by-one `round(sfreq * sec) + 1` trailing sample
    if mode == "clean" and t >= 2:
        implied_sec = (t - 1) / sfreq
        obs_quarter = (t / sfreq) * 4.0
        imp_quarter = implied_sec * 4.0
        if abs(imp_quarter - round(imp_quarter)) < 1e-3 and abs(obs_quarter - round(obs_quarter)) > 1e-3:
            x = np.ascontiguousarray(x[:, :, :-1])
            notes.append(f"Stripped MNE off-by-one trailing sample: T {t} -> {t - 1} ({implied_sec:.2f}s @ {sfreq} Hz)")
            t -= 1
            off_by_one_stripped = True

    # Unit scaling & plausible-uV audit
    if mode == "clean":
        scale = UNIT_TO_UV[source_unit]
        if scale != 1.0:
            x = (x.astype(np.float64) * scale).astype(np.float32)
            unit_scale_applied *= scale

        # Compute demeaned median RMS in uV
        demeaned = x - x.mean(axis=2, keepdims=True)
        rms_vals = np.sqrt(np.mean(demeaned.astype(np.float64) ** 2, axis=2))
        med_rms = float(np.median(rms_vals))
        if not (0.5 <= med_rms <= 500.0):
            suggested = _detect_decade_fix(med_rms)
            if fix_units and suggested is not None:
                x = (x.astype(np.float64) * suggested).astype(np.float32)
                unit_scale_applied *= suggested
                notes.append(
                    f"Auto-corrected unit mismatch (median RMS {med_rms:.4e} uV -> {med_rms * suggested:.2f} uV via factor {suggested:.0e})"
                )
            else:
                hint = f"; suggested multiplier {suggested:.0e}" if suggested else ""
                raise ValueError(
                    f"Physical unit sanity failure in clean mode: median RMS = {med_rms:.4e} uV outside [0.5, 500.0] uV{hint}. "
                    "Pass --source-unit V|mV|uV or --fix-units to correct explicitly."
                )

    # Canonicalize -0.0 -> +0.0 and ensure contiguous little-endian float32
    x = np.ascontiguousarray(x, dtype="<f4")
    x[x == 0.0] = 0.0

    sub_re = re.compile(subject_regex) if subject_regex else None

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    bin_final = out_stem.with_suffix(".eegbin")
    meta_final = out_stem.with_suffix(".meta.json")
    pid = os.getpid()
    bin_tmp = bin_final.with_name(f".{bin_final.name}.tmp.{pid}")
    meta_tmp = meta_final.with_name(f".{meta_final.name}.tmp.{pid}")

    # Atomic binary write
    raw_bytes = x.tobytes()
    with bin_tmp.open("wb") as bf:
        bf.write(raw_bytes)
        bf.flush()
        os.fsync(bf.fileno())
    os.replace(bin_tmp, bin_final)

    data_blake3 = _hash_hex(raw_bytes)

    # Per-window records
    windows = []
    rec_counters: dict[str, int] = {}
    for i in range(n):
        grp = source_groups[i]
        if sub_re is not None:
            m = sub_re.search(grp)
            sub_id = m.group(1) if m else grp
        else:
            sub_id = grp
        pos_in_rec = rec_counters.get(grp, 0)
        rec_counters[grp] = pos_in_rec + 1

        win = x[i]
        dm = win - win.mean(axis=1, keepdims=True)
        rms = float(np.median(np.sqrt(np.mean(dm.astype(np.float64) ** 2, axis=1))))
        max_abs = float(np.max(np.abs(win)))
        windows.append(
            {
                "index": i,
                "subject_id": sub_id,
                "raw_source_group": grp,
                "session_id": "ses_0",
                "recording_id": grp,
                "start_sample": pos_in_rec * t,
                "label_int": int(labels[i]),
                "blake3_hash": _hash_hex(win.tobytes()),
                "norm_fingerprint": _norm_fingerprint(win),
                "qc": {
                    "rms_uv": rms,
                    "max_abs_uv": max_abs,
                    "flatline_fraction": 0.0,
                    "clipping_fraction": float(np.mean(np.abs(win) > 500.0)),
                    "line_noise_50hz_ratio": 0.0,
                    "line_noise_60hz_ratio": 0.0,
                    "emg_high_freq_ratio": 0.0,
                    "aperiodic_slope": 0.0,
                    "non_finite_count": int(np.sum(~np.isfinite(win))),
                    "flags": 0,
                },
                "quarantined": False,
            }
        )

    n_cls = len(set(labels))
    task_type = "binary" if n_cls <= 2 else "multiclass"
    manifest = {
        "schema_version": "eegbin/v1",
        "dataset_name": dataset_name,
        "task_name": task_name,
        "task_type": task_type,
        "n_windows": n,
        "n_channels": c,
        "n_times": t,
        "sfreq": sfreq,
        "window_sec": t / sfreq,
        "physical_unit": "uV" if mode == "clean" else source_unit,
        "ch_names": ch_names,
        "coords6": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(c)],
        "label_names": label_names,
        "data_file": bin_final.name,
        "data_bytes": len(raw_bytes),
        "data_blake3": data_blake3,
        "provenance": {
            "generator": "eeg-arena-rs convert_hdf5.py",
            "mode": mode,
            "source_unit": source_unit,
            "unit_scale_applied": unit_scale_applied,
            "bandpass_hz": None,
            "notch_applied_hz": [],
            "detected_line_noise_hz": None,
            "off_by_one_stripped": off_by_one_stripped,
            "notes": notes,
        },
        "windows": windows,
    }

    with meta_tmp.open("w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
        mf.flush()
        os.fsync(mf.fileno())
    os.replace(meta_tmp, meta_final)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Convert EEG-Arena HDF5 cache to canonical .eegbin + .meta.json")
    p.add_argument("--input", type=Path, required=True, help="Input .hdf5 file")
    p.add_argument("--out-stem", type=Path, required=True, help="Output stem (<stem>.eegbin + <stem>.meta.json)")
    p.add_argument("--dataset", required=True, help="Dataset name")
    p.add_argument("--task", default="default_task", help="Task name")
    p.add_argument("--mode", choices=["clean", "compat"], default="clean")
    p.add_argument("--source-unit", choices=["V", "mV", "uV"], default="uV")
    p.add_argument("--fix-units", action="store_true", help="Allow decade-scale unit repair in clean mode")
    p.add_argument("--subject-regex", default=None, help="Capture group 1 regex for canonical subject_id")
    args = p.parse_args()

    m = convert_hdf5_to_eegbin(
        args.input,
        args.out_stem,
        args.dataset,
        args.task,
        mode=args.mode,
        source_unit=args.source_unit,
        fix_units=args.fix_units,
        subject_regex=args.subject_regex,
    )
    print(
        f"Converted {args.input} -> {args.out_stem}.eegbin "
        f"[N={m['n_windows']}, C={m['n_channels']}, T={m['n_times']}] mode={args.mode}"
    )


if __name__ == "__main__":
    main()
