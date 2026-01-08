#!/usr/bin/env python3
"""
visualize_beat.py

Visualise a single ECG beat file (.mat or .csv).

Features:
 - reads MATLAB .mat (tries 'sinyal' key first, otherwise selects the largest numeric array)
 - reads plain CSV/TXT (no header)
 - plot single lead or stacked leads (default: lead 0)
 - optional STFT spectrogram for the chosen lead
 - optional simple R-peak detection and overlay
 - save figure to file or show interactively

Example:
    python visualize_beat.py "/path/to/1_bi (1).mat" --lead 0 --fs 5000 --resample 500 --stft --mark_peaks --out beat.png
"""
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy import signal

try:
    import h5py
except Exception:
    h5py = None

def read_mat_or_csv(path):
    path = str(path)
    if path.lower().endswith('.mat'):
        # try scipy.loadmat
        try:
            mat = scipy.io.loadmat(path)
        except NotImplementedError:
            # v7.3 HDF5 mat
            if h5py is None:
                raise RuntimeError("v7.3 .mat file encountered but h5py is not installed.")
            with h5py.File(path, 'r') as f:
                # collect datasets
                candidates = {}
                def collect(name, obj):
                    try:
                        if hasattr(obj, 'shape'):
                            arr = np.array(obj)
                            candidates[name] = arr
                    except Exception:
                        pass
                f.visititems(collect)
                # prefer 'sinyal'
                if 'sinyal' in candidates:
                    arr = np.asarray(candidates['sinyal']).squeeze()
                else:
                    # choose largest numeric array
                    best = None
                    best_size = 0
                    for k,v in candidates.items():
                        if np.issubdtype(v.dtype, np.number):
                            size = v.size
                            if size > best_size:
                                best_size = size
                                best = v
                    if best is None:
                        raise ValueError("No numeric arrays found inside v7.3 .mat file")
                    arr = np.asarray(best).squeeze()
        else:
            # scipy loaded dict
            if isinstance(mat, dict) and 'sinyal' in mat:
                arr = np.asarray(mat['sinyal']).squeeze()
            else:
                # pick the largest numeric array present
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
                # choose largest by size
                arr = max(candidates, key=lambda x: x.size)
    elif path.lower().endswith(('.csv', '.txt')):
        import pandas as pd
        df = pd.read_csv(path, header=None)
        arr = np.asarray(df.values).squeeze()
    else:
        raise ValueError("Unsupported file type (supported: .mat, .csv, .txt)")

    arr = np.asarray(arr)
    # normalize to shape (n_leads, time)
    if arr.ndim == 1:
        # single lead
        arr = arr.reshape((1, arr.size))
    elif arr.ndim == 2:
        r,c = arr.shape
        # many files are (time, 12) -> convert to (12, time)
        if r > c and c == 12:
            arr = arr.T
        elif r == 12:
            pass
        elif c == 12:
            arr = arr.T
        # else leave as is (n_leads, time) or (time, n_leads) ambiguous
    else:
        # flatten last two axes into (n_leads, time)
        s = arr.shape
        flat = arr.reshape((s[0], -1))
        arr = flat

    return arr.astype(float)

# simple R-peak detector (envelope + find_peaks with fallback)
def detect_r_peaks_simple(lead, fs):
    # bandpass 5-40 Hz
    ny = fs/2.0
    low = 5.0/ny
    high = 40.0/ny
    b,a = signal.butter(3, [low, high], btype='band')
    try:
        filt = signal.filtfilt(b,a,lead)
    except Exception:
        filt = signal.lfilter(b,a,lead)
    diff = np.ediff1d(filt, to_begin=0)
    sq = diff**2
    window = max(3, int(0.120 * fs))
    ma = np.convolve(sq, np.ones(window)/window, mode='same')
    min_dist = int(0.25 * fs)
    # thresholds to try
    for perc in (90,80,70,60,50):
        height = np.percentile(ma, perc)
        peaks, props = signal.find_peaks(ma, distance=min_dist, height=height)
        if len(peaks) > 0:
            return peaks
    peaks, props = signal.find_peaks(ma, distance=min_dist, prominence=np.max(ma)*0.02)
    return peaks

def downsample_lead(lead, from_hz, to_hz):
    if from_hz == to_hz:
        return lead
    if from_hz % to_hz == 0:
        factor = int(from_hz // to_hz)
        return signal.decimate(lead, factor, ftype='iir', zero_phase=True)
    # otherwise use resample
    new_len = int(round(lead.size * (to_hz / from_hz)))
    return signal.resample(lead, new_len)

def plot_ecg(arr, fs, lead_idx=0, leads=None, mark_peaks=False, peaks=None, out=None, show=True, figsize=(10,6)):
    """
    arr: (n_leads, time)
    leads: list of lead indices to show (default single lead_idx), or 'all' for every lead stacked
    """
    n_leads, T = arr.shape
    t = np.arange(T) / float(fs)
    if leads is None:
        leads = [lead_idx]
    if leads == 'all':
        leads = list(range(n_leads))

    if len(leads) == 1:
        li = leads[0]
        fig,ax = plt.subplots(1,1, figsize=figsize)
        ax.plot(t, arr[li], linewidth=1)
        if mark_peaks and peaks is not None:
            # peaks are sample indices
            psel = [p for p in peaks if p < T]
            ax.scatter(np.array(psel)/fs, arr[li, psel], color='r', s=20)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Lead {li} (a.u.)")
        ax.set_title(os.path.basename(args.filepath))
        ax.grid(True)
    else:
        # stacked plot with offsets
        fig,ax = plt.subplots(1,1, figsize=figsize)
        # compute offsets based on peak-to-peak of each lead
        offsets = []
        for i in leads:
            p2p = arr[i].ptp()
            offsets.append(p2p*1.5 if p2p>0 else 1.0)
        for i,li in enumerate(leads):
            ax.plot(t, arr[li] + i*offsets[i], label=f"Lead {li}")
        if mark_peaks and peaks is not None:
            for p in peaks:
                if p < T:
                    ax.axvline(p/fs, color='r', linewidth=0.4)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Leads (offset)")
        ax.set_title(os.path.basename(args.filepath))
        ax.legend(loc='upper right', fontsize='small', ncol=2)
        ax.grid(True)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print("Saved figure to", out)
    if show:
        plt.show()
    plt.close(fig)

def plot_spectrogram(lead, fs, nperseg=64, noverlap=32, out=None, show=True, cmap='viridis', figsize=(8,4)):
    f,t,Zxx = signal.stft(lead, fs=fs, nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    S = np.abs(Zxx)
    S = np.log1p(S)
    fig,ax = plt.subplots(1,1, figsize=figsize)
    im = ax.pcolormesh(t, f, S, shading='gouraud')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (s)')
    ax.set_title('STFT Spectrogram')
    fig.colorbar(im, ax=ax, format='%+2.0f dB')
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print("Saved spectrogram to", out)
    if show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualise a single ECG beat (.mat/.csv)")
    parser.add_argument("filepath", type=str, help="Path to .mat or .csv file")
    parser.add_argument("--lead", type=int, default=0, help="Lead index to plot (0-based).")
    parser.add_argument("--leads", type=str, default=None, help="Comma-separated lead indices or 'all' to plot all leads stacked.")
    parser.add_argument("--fs", type=float, default=5000.0, help="Sampling frequency of input file (Hz). Default 5000 for device used in dataset.")
    parser.add_argument("--resample", type=int, default=None, help="Optionally downsample before plotting (e.g. 500).")
    parser.add_argument("--stft", action="store_true", help="Also plot STFT spectrogram for the chosen lead.")
    parser.add_argument("--stft_nperseg", type=int, default=64)
    parser.add_argument("--stft_noverlap", type=int, default=32)
    parser.add_argument("--mark_peaks", action="store_true", help="Attempt to detect R-peaks and mark them on the trace.")
    parser.add_argument("--out", type=str, default=None, help="If provided, save the plot to this path instead of (or in addition to) showing it.")
    parser.add_argument("--show", action="store_true", help="Show interactive plot (default False when out is provided).")
    args = parser.parse_args()

    arr = read_mat_or_csv(args.filepath)
    n_leads, T = arr.shape
    print(f"Loaded {args.filepath} -> shape (n_leads, time) = {arr.shape}")

    # resample if requested
    fs = float(args.fs)
    if args.resample:
        to_hz = int(args.resample)
        print(f"Resampling from {fs} -> {to_hz} Hz (per-lead decimation/resample)")
        # apply per-lead
        resampled = []
        for i in range(n_leads):
            resampled.append(downsample_lead(arr[i], int(fs), to_hz))
        arr = np.stack(resampled, axis=0)
        fs = float(to_hz)
        n_leads, T = arr.shape
        print("Resampled shape:", arr.shape)

    # choose leads to plot
    if args.leads and args.leads.lower() != 'none':
        if args.leads.lower() == 'all':
            leads = 'all'
        else:
            leads = [int(x) for x in args.leads.split(',')]
    else:
        leads = [args.lead]

    # detect peaks if asked (use chosen lead index if single, else use first lead)
    peaks = None
    if args.mark_peaks:
        lead_for_peaks = leads[0] if isinstance(leads, list) else 0
        lead_for_peaks = int(lead_for_peaks)
        print(f"Running simple R-peak detection on lead {lead_for_peaks} (fs={fs}) ...")
        try:
            peaks = detect_r_peaks_simple(arr[lead_for_peaks], int(fs))
            print(f"Detected {len(peaks)} peaks (first 10):", peaks[:10])
        except Exception as e:
            print("Peak detection failed:", e)
            peaks = None

    # plotting
    savepath = args.out
    show_plot = args.show or (savepath is None)
    # main ECG plot
    plot_ecg(arr, fs, lead_idx=args.lead, leads=leads, mark_peaks=args.mark_peaks, peaks=peaks, out=savepath if not args.stft else None, show=show_plot)
    # optional spectrogram for chosen lead (if requested)
    if args.stft:
        lead_idx = leads[0] if isinstance(leads, list) else args.lead
        spec_out = None
        if savepath:
            # create a sidecar filename
            base, ext = os.path.splitext(savepath)
            spec_out = f"{base}_spec{ext or '.png'}"
        plot_spectrogram(arr[int(lead_idx)], fs, nperseg=args.stft_nperseg, noverlap=args.stft_noverlap, out=spec_out, show=show_plot)
