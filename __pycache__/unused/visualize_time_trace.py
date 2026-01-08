#!/usr/bin/env python3
"""
visualize_time_trace.py

Simple viewer for a single ECG beat file (.mat or .csv) showing the 1D time trace.

Features:
 - reads MATLAB .mat (prefers 'sinyal') or CSV/TXT
 - plots a single lead or stacked leads
 - optional downsampling (decimate when integer factor)
 - optional simple R-peak detection and overlay
 - save to PNG or show interactively

Example:
  python visualize_time_trace.py "archive/Psychiatry ECG/Bipolar/1_bi (1).mat" --lead 0 --fs 5000 --resample 500 --mark_peaks --out beat.png
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy import signal

# optional h5py for v7.3 .mat
try:
    import h5py
except Exception:
    h5py = None

def read_mat_or_csv(path: str) -> np.ndarray:
    path = str(path)
    if path.lower().endswith('.mat'):
        try:
            mat = scipy.io.loadmat(path)
        except NotImplementedError:
            # HDF5 v7.3
            if h5py is None:
                raise RuntimeError("v7.3 .mat file found but h5py not installed.")
            with h5py.File(path, 'r') as f:
                candidates = {}
                def collect(name, obj):
                    try:
                        if hasattr(obj, 'shape'):
                            candidates[name] = np.array(obj)
                    except Exception:
                        pass
                f.visititems(collect)
                if 'sinyal' in candidates:
                    arr = np.asarray(candidates['sinyal']).squeeze()
                else:
                    # pick largest numeric dataset
                    nums = [v for v in candidates.values() if np.issubdtype(v.dtype, np.number)]
                    if not nums:
                        raise ValueError("No numeric arrays in v7.3 .mat file")
                    arr = max(nums, key=lambda x: x.size)
        else:
            # scipy returned dict
            if isinstance(mat, dict) and 'sinyal' in mat:
                arr = np.asarray(mat['sinyal']).squeeze()
            else:
                # choose largest numeric array
                candidates = []
                for k,v in mat.items():
                    if k.startswith('__'):
                        continue
                    try:
                        a = np.asarray(v).squeeze()
                    except Exception:
                        continue
                    if np.issubdtype(a.dtype, np.number):
                        candidates.append(a)
                if len(candidates) == 0:
                    raise ValueError("No numeric arrays found in .mat")
                arr = max(candidates, key=lambda x: x.size)
    elif path.lower().endswith(('.csv', '.txt')):
        import pandas as pd
        df = pd.read_csv(path, header=None)
        arr = np.asarray(df.values).squeeze()
    else:
        raise ValueError("Unsupported file type. Use .mat or .csv/.txt")

    arr = np.asarray(arr, dtype=float)
    # normalize to (n_leads, time)
    if arr.ndim == 1:
        arr = arr.reshape((1, arr.size))
    elif arr.ndim == 2:
        r,c = arr.shape
        # many .mat are (time, 12) -> convert to (12, time)
        if r > c and c == 12:
            arr = arr.T
        elif r == 12:
            pass
        elif c == 12:
            arr = arr.T
        # else leave as-is
    else:
        # collapse to 2D with last axis as time
        s = arr.shape
        arr = arr.reshape((s[0], -1))
    return arr

def decimate_lead(lead: np.ndarray, from_hz: int, to_hz: int) -> np.ndarray:
    if from_hz == to_hz:
        return lead
    if from_hz % to_hz == 0:
        factor = from_hz // to_hz
        try:
            return signal.decimate(lead, factor, ftype='iir', zero_phase=True)
        except Exception:
            return signal.resample(lead, int(round(lead.size * (to_hz / from_hz))))
    # fallback
    return signal.resample(lead, int(round(lead.size * (to_hz / from_hz))))

def detect_r_peaks_simple(lead: np.ndarray, fs: int):
    # bandpass 5-40 Hz to emphasize QRS
    ny = fs / 2.0
    low = 5.0 / ny
    high = 40.0 / ny
    b, a = signal.butter(3, [low, high], btype='band')
    try:
        filt = signal.filtfilt(b, a, lead)
    except Exception:
        filt = signal.lfilter(b, a, lead)
    diff = np.ediff1d(filt, to_begin=0)
    sq = diff**2
    window = max(3, int(0.120 * fs))
    ma = np.convolve(sq, np.ones(window)/window, mode='same')
    min_dist = int(0.25 * fs)
    for perc in (90,80,70,60,50):
        height = np.percentile(ma, perc)
        peaks, props = signal.find_peaks(ma, distance=min_dist, height=height)
        if len(peaks) > 0:
            return peaks
    peaks, props = signal.find_peaks(ma, distance=min_dist, prominence=np.max(ma)*0.02)
    return peaks

def plot_time_trace(arr: np.ndarray,
                    fs: float,
                    lead_idx: int = 0,
                    leads=None,
                    mark_peaks=False,
                    peaks=None,
                    out=None,
                    show=True,
                    figsize=(10,4)):
    """
    arr: (n_leads, time)
    leads: list of indices or 'all'
    """
    n_leads, T = arr.shape
    t = np.arange(T) / float(fs)
    if leads is None:
        leads = [lead_idx]
    if isinstance(leads, str) and leads.lower() == 'all':
        leads = list(range(n_leads))

    if len(leads) == 1:
        li = int(leads[0])
        fig, ax = plt.subplots(1,1, figsize=figsize)
        ax.plot(t, arr[li], linewidth=1)
        if mark_peaks and peaks is not None:
            sel = [p for p in peaks if p < T]
            ax.scatter(np.array(sel)/fs, arr[li, sel], color='r', s=20)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Lead {li}")
        ax.set_title(os.path.basename(args.filepath))
        ax.grid(True)
    else:
        fig, ax = plt.subplots(1,1, figsize=(max(8, len(leads)*1.5), 6))
        # offsets by p2p
        offsets = []
        for i in leads:
            p2p = float(arr[i].ptp()) if arr.shape[1] > 0 else 1.0
            offsets.append(p2p*1.5 if p2p > 0 else 1.0)
        for idx, li in enumerate(leads):
            ax.plot(t, arr[li] + idx*offsets[idx], label=f"Lead {li}")
        if mark_peaks and peaks is not None:
            for p in peaks:
                if p < T:
                    ax.axvline(p/fs, color='r', linewidth=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Leads (offset)")
        ax.set_title(os.path.basename(args.filepath))
        ax.legend(loc='upper right', fontsize='small')
        ax.grid(True)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print(f"Saved figure to {out}")
    if show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the 1D time trace of an ECG beat (.mat/.csv)")
    parser.add_argument("filepath", type=str, help="Path to .mat or .csv file")
    parser.add_argument("--lead", type=int, default=0, help="Lead index to plot (0-based)")
    parser.add_argument("--leads", type=str, default=None, help="Comma-separated lead indices or 'all'")
    parser.add_argument("--fs", type=float, default=5000.0, help="Sampling freq of the file (Hz). Default 5000")
    parser.add_argument("--resample", type=int, default=None, help="Optional downsample to this Hz (e.g. 500)")
    parser.add_argument("--mark_peaks", action="store_true", help="Detect and mark R-peaks on the plot")
    parser.add_argument("--out", type=str, default=None, help="If set, save plot to this path")
    parser.add_argument("--show", action="store_true", help="Show interactive plot (default when --out not used)")
    args = parser.parse_args()

    arr = read_mat_or_csv(args.filepath)
    n_leads, T = arr.shape
    print(f"Loaded {args.filepath} -> shape (n_leads, time) = {arr.shape}")

    fs = float(args.fs)
    if args.resample is not None:
        to_hz = int(args.resample)
        print(f"Resampling from {fs} -> {to_hz} Hz")
        resampled = []
        for i in range(n_leads):
            resampled.append(decimate_lead(arr[i], int(fs), to_hz))
        arr = np.stack(resampled, axis=0)
        fs = float(to_hz)
        n_leads, T = arr.shape
        print("Resampled shape:", arr.shape)

    # parse leads arg
    if args.leads and args.leads.lower() != 'none':
        if args.leads.lower() == 'all':
            leads = 'all'
        else:
            leads = [int(x) for x in args.leads.split(',')]
    else:
        leads = [args.lead]

    peaks = None
    if args.mark_peaks:
        # detect on primary lead (or first lead)
        pick = leads[0] if isinstance(leads, list) else 0
        pick = int(pick)
        print(f"Detecting peaks on lead {pick} (fs={int(fs)}) ...")
        try:
            peaks = detect_r_peaks_simple(arr[pick], int(fs))
            print(f"Detected {len(peaks)} peaks (first 10):", peaks[:10])
        except Exception as e:
            print("Peak detection failed:", e)
            peaks = None

    show_plot = args.show or (args.out is None)
    plot_time_trace(arr, fs, lead_idx=args.lead, leads=leads, mark_peaks=args.mark_peaks, peaks=peaks, out=args.out, show=show_plot)
