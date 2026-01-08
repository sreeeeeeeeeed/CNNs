import os
import glob
import warnings
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import decimate
import scipy.io

# optional imports
try:
    import h5py
except Exception:
    h5py = None

try:
    import pyodbc
except Exception:
    pyodbc = None

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

try:
    from utils import LABEL_MAP
except Exception:
    LABEL_MAP = {
        "bipolar": 0,
        "depression": 1,
        "schizophrenia": 2,
        "control": 3,
    }

INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}




def read_access_to_csv(access_path: str, out_dir: str) -> str:

    if pyodbc is None:
        raise RuntimeError("pyodbc error")
    conn_str = f"DRIVER={{Microsoft Access Driver (*.mdb, *.accdb)}};DBQ={access_path};"
    cnxn = pyodbc.connect(conn_str)
    cursor = cnxn.cursor()
    tables = [t.table_name for t in cursor.tables(tableType='TABLE')]
    os.makedirs(out_dir, exist_ok=True)
    for t in tables:
        df = pd.read_sql(f"SELECT * FROM [{t}]", cnxn)
        outpath = os.path.join(out_dir, f"{t}.csv")
        df.to_csv(outpath, index=False)
    cursor.close()
    cnxn.close()
    return out_dir


# ----------------------------- MAT / CSV readers --------------------------------------


def _read_ecg_from_mat(path: str) -> np.ndarray:
   
    try:
        mat = scipy.io.loadmat(path)
    except NotImplementedError:
        if h5py is None:
            raise RuntimeError("h5py is not installed.")
        with h5py.File(path, 'r') as f:
            candidates = {}

            def collect(name, obj):
                if hasattr(obj, 'shape'):
                    try:
                        candidates[name] = np.array(obj)
                    except Exception:
                        pass

            f.visititems(collect)
            mat = candidates
    except Exception as e:
        raise RuntimeError(f"Failed to load mat file {path}: {e}")

    if isinstance(mat, dict) and 'sinyal' in mat:
        arr = np.asarray(mat['sinyal']).squeeze()
        # dataset provides (time, 12) -> transpose to (12, time)
        if arr.ndim == 2 and arr.shape[1] == 12:
            return arr.T.astype(float)
        if arr.ndim == 2 and arr.shape[0] == 12:
            return arr.astype(float)

    # scan for candidate arrays
    candidates = []
    if isinstance(mat, dict):
        for k, v in mat.items():
            if k.startswith('__'):
                continue
            try:
                arr = np.asarray(v).squeeze()
            except Exception:
                continue
            if not np.issubdtype(arr.dtype, np.number):
                continue
            candidates.append((k, arr))
    else:
        arr = np.asarray(mat).squeeze()
        candidates.append(('mat', arr))

    if len(candidates) == 0:
        raise ValueError(f"No numeric arrays found in {path}")

    def score_array(arr: np.ndarray) -> int:
        if arr.ndim == 1:
            if arr.size == 12:
                return 100
            if arr.size % 12 == 0:
                return 80
            return 1
        if arr.ndim == 2:
            r, c = arr.shape
            if r == 12 and c >= 1:
                return 200 + c
            if c == 12 and r >= 1:
                return 190 + r
            if max(r, c) >= 12:
                return 10 + max(r, c)
        return 0

    best = None
    best_score = -1
    for name, arr in candidates:
        s = score_array(arr)
        if s > best_score:
            best_score = s
            best = (name, arr)

    if best is None:
        raise ValueError(f"Couldn't find a candidate array in {path}")

    _, arr = best
    arr = np.asarray(arr).squeeze()

    if arr.ndim == 1:
        if arr.size == 12:
            return arr.reshape((12, 1)).astype(float)
        if arr.size % 12 == 0:
            return arr.reshape((12, arr.size // 12)).astype(float)
        return arr.reshape((1, arr.size)).astype(float)

    if arr.ndim == 2:
        r, c = arr.shape
        if r == 12:
            return arr.astype(float)
        if c == 12:
            return arr.T.astype(float)
        flat = arr.flatten()
        if flat.size % 12 == 0:
            return flat.reshape((12, flat.size // 12)).astype(float)
        warnings.warn(f"Returning array with shape {arr.shape} for {path} (didn't match 12-lead heuristics)")
        return arr.astype(float)

    raise ValueError(f"Unhandled array shape {arr.shape} in {path}")


def _read_ecg_from_csv(path: str) -> np.ndarray:

    df = pd.read_csv(path, header=None)
    arr = np.asarray(df.values).squeeze()
    if arr.ndim == 1:
        if arr.size == 12:
            return arr.reshape((12, 1)).astype(float)
        if arr.size % 12 == 0:
            return arr.reshape((12, arr.size // 12)).astype(float)
        return arr.reshape((1, arr.size)).astype(float)
    if arr.ndim == 2:
        r, c = arr.shape
        if r == 12:
            return arr.astype(float)
        if c == 12:
            return arr.T.astype(float)
        flat = arr.flatten()
        if flat.size % 12 == 0:
            return flat.reshape((12, flat.size // 12)).astype(float)
        raise ValueError(f"Cannot interpret CSV {path} as 12-lead ECG (shape {arr.shape})")


# ----------------------------- Downsampling helper ----------------------------------


def _maybe_downsample(arr: np.ndarray, from_hz: Optional[int], to_hz: Optional[int]) -> np.ndarray:
 
    if from_hz is None or to_hz is None:
        return arr
    if from_hz == to_hz:
        return arr
    if from_hz % to_hz != 0:
        warnings.warn(f"Requested downsample {from_hz}->{to_hz} is not an integer factor.")
        return arr
    factor = from_hz // to_hz
    if factor <= 1:
        return arr

    try:
        if arr.ndim == 1:
            out = decimate(arr, factor, ftype='iir', zero_phase=True)
            return out.reshape((1, out.size))
        elif arr.ndim == 2:
            out_leads = []
            for lead in arr:
                out_leads.append(decimate(lead, factor, ftype='iir', zero_phase=True))
            return np.stack(out_leads, axis=0)
        else:
            # try to apply decimation along the last axis for higher-rank arrays
            shp = arr.shape
            flat = arr.reshape((-1, shp[-1]))
            out_list = [decimate(r, factor, ftype='iir', zero_phase=True) for r in flat]
            out = np.stack(out_list, axis=0)
            new_time = out.shape[-1]
            return out.reshape((*shp[:-1], new_time))
    except Exception as e:
        warnings.warn(f"Downsampling failed: {e}. Returning original array.")
        return arr


# ----------------------------- Dataset loader ---------------------------------------


def load_dataset_from_folder(base_dir: str,
                             classes: Optional[List[str]] = None) -> Tuple[List[np.ndarray], List[int]]:
 
    SRC_HZ = 5000
    TGT_HZ = 500

    classes = classes or list(LABEL_MAP.keys())
    samples = []
    labels = []

    for cls in classes:
        cls_key = cls  # keep original label name
        cls_lower = cls.lower()
        mapped = None
        # find matching key in LABEL_MAP ignoring case
        for k in LABEL_MAP.keys():
            if k.lower() == cls_lower:
                mapped = LABEL_MAP[k]
                break
        if mapped is None:
            raise KeyError(f"Class '{cls}' not present in LABEL_MAP")

        apply_downsample_for_class = (cls_lower != 'control')

        folder = os.path.join(base_dir, cls)
        if os.path.isdir(folder):
            # search for .mat, .csv, .txt
            patterns = ["*.mat", "*.csv", "*.txt"]
            files = []
            for p in patterns:
                files.extend(sorted(glob.glob(os.path.join(folder, p))))
            if len(files) == 0:
                warnings.warn(f"No files found in {folder}")
            for f in files:
                try:
                    if f.lower().endswith('.mat'):
                        arr = _read_ecg_from_mat(f)
                    else:
                        arr = _read_ecg_from_csv(f)
                    # automatic downsample for non-control classes
                    if apply_downsample_for_class:
                        arr = _maybe_downsample(arr, SRC_HZ, TGT_HZ)
                    samples.append(arr)
                    labels.append(mapped)
                except Exception as e:
                    warnings.warn(f"Failed to read {f}: {e}")
        else:
            single = os.path.join(base_dir, f"{cls}.csv")
            if os.path.exists(single):
                try:
                    df = pd.read_csv(single, header=None)
                    for _, row in df.iterrows():
                        vals = row.values.astype(float)
                        if vals.size == 12:
                            arr = vals.reshape((12, 1))
                            # downsample if this is non-control
                            if apply_downsample_for_class:
                                arr = _maybe_downsample(arr, SRC_HZ, TGT_HZ)
                            samples.append(arr)
                            labels.append(mapped)
                        else:
                            arr = _read_ecg_from_csv(single)
                            # automatic downsample for non-control classes
                            if apply_downsample_for_class:
                                arr = _maybe_downsample(arr, SRC_HZ, TGT_HZ)
                            samples.append(arr)
                            labels.append(mapped)
                            break
                except Exception as e:
                    warnings.warn(f"Failed to read single-class csv {single}: {e}")
            else:
                warnings.warn(f"Neither folder nor {single} found for class '{cls}'")

    return samples, labels


# ----------------------------- PyTorch Dataset --------------------------------------


class ECGDataset(Dataset):
    def __init__(self,
                 samples: List[np.ndarray],
                 labels: List[int],
                 mode: str = '1d',
                 stft_params: Optional[Dict] = None,
                 channels: int = 12,
                 target_length: Optional[int] = None,
                 target_length_2d: Optional[int] = None,
                 resample_to: Optional[int] = None,
                 normalize: bool = True):
        assert mode in ('1d', '2d')
        self.samples = samples
        self.labels = labels
        self.mode = mode
        self.stft_params = stft_params or {'fs': 250, 'nperseg': 64, 'noverlap': 32}
        self.channels = channels
        self.target_length = target_length
        self.resample_to = resample_to
        self.normalize = normalize
        self.target_length_2d = target_length_2d

    def __len__(self):
        return len(self.samples)

    def _pad_or_trim(self, arr: np.ndarray, desired: Optional[int]) -> np.ndarray:
        L = arr.shape[-1]
        if desired is None:
            return arr
        if L == desired:
            return arr
        if L > desired:
            return arr[..., :desired]
        pad = desired - L
        return np.pad(arr, ((0,0),(0,pad)) if arr.ndim==2 else (0,pad), mode='constant')

    def _resample_lead(self, lead: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
        if orig_fs == target_fs:
            return lead
        # compute number of samples after resampling
        duration = lead.size / float(orig_fs)
        new_len = int(np.round(duration * target_fs))
        if new_len <= 0:
            return lead
        return signal.resample(lead, new_len)

    def _to_1d_tensor(self, arr: np.ndarray) -> torch.Tensor:
        # arr: (n_leads, time)
        n_leads = min(self.channels, arr.shape[0])
        out = arr[:n_leads, :].astype(float)
        if self.target_length is not None:
            # pad/trim each lead to target_length
            out2 = np.zeros((n_leads, self.target_length), dtype=float)
            for i in range(n_leads):
                v = out[i]
                if v.size < self.target_length:
                    out2[i, :v.size] = v
                else:
                    out2[i, :] = v[:self.target_length]
            out = out2
        # normalize per-lead
        if self.normalize:
            mean = out.mean(axis=1, keepdims=True)
            std = out.std(axis=1, keepdims=True) + 1e-8
            out = (out - mean) / std
        return torch.from_numpy(out).float()



    # modified _to_2d_tensor with deterministic resampling and normalization

    def _to_2d_tensor(self, arr: np.ndarray) -> torch.Tensor:
        # determine STFT sampling frequency
        fs = self.stft_params.get('fs', None)
        if fs is None and not hasattr(self, 'orig_fs'):
            raise RuntimeError("STFT sampling freq not specified: set stft_params['fs'] or dataset.orig_fs")
        # prefer explicit stft fs but allow orig_fs fallback
        fs = fs or getattr(self, 'orig_fs', None)
        target_fs = self.resample_to or fs

        chs = []
        n_leads = min(self.channels, arr.shape[0])
        for i in range(n_leads):
            lead = arr[i, :].astype(float)

            # if orig_fs is present and resampling requested, do it first
            if hasattr(self, 'orig_fs') and getattr(self, 'orig_fs') is not None and target_fs != getattr(self, 'orig_fs'):
                if self.resample_to is not None:
                    lead = self._resample_lead(lead, self.orig_fs, target_fs)

            if self.target_length_2d is not None:
                L = lead.shape[0]
                if L < self.target_length_2d:
                    pad = np.zeros(self.target_length_2d - L, dtype=lead.dtype)
                    lead = np.concatenate([lead, pad], axis=0)
                elif L > self.target_length_2d:
                    lead = lead[:self.target_length_2d]

            # normalize raw waveform per-lead (same semantics as _to_1d_tensor)
            if self.normalize:
                mean = lead.mean()
                std = lead.std() + 1e-8
                lead = (lead - mean) / std

            # compute STFT
            f, t, Zxx = signal.stft(lead,
                                    fs=target_fs,
                                    nperseg=self.stft_params.get('nperseg', 64),
                                    noverlap=self.stft_params.get('noverlap', 32),
                                    boundary=None,
                                    padded=False)
            S = np.abs(Zxx)
            S = np.log1p(S)
            chs.append(S)

        chs = np.stack(chs, axis=0)  # (n_leads, freq_bins, time_frames)

        if self.normalize:
            mean = chs.mean(axis=(1, 2), keepdims=True)
            std = chs.std(axis=(1, 2), keepdims=True) + 1e-8
            chs = (chs - mean) / std

        return torch.from_numpy(chs).float()
    
    def __getitem__(self, idx: int):
        arr = self.samples[idx]
        label = int(self.labels[idx])
        arr = np.asarray(arr)
        # ensure shape (n_leads, time)
        if arr.ndim == 1:
            arr = arr.reshape((1, arr.size))
        if self.mode == '1d':
            x = self._to_1d_tensor(arr)
        else:
            x = self._to_2d_tensor(arr)
        return x, label


# ----------------------------- collate helpers --------------------------------------


def pad_collate_1d(batch):

    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    # find max time
    max_t = max(x.shape[1] for x in xs)
    c = xs[0].shape[0]
    batch_x = torch.zeros((len(xs), c, max_t), dtype=xs[0].dtype)
    for i, x in enumerate(xs):
        batch_x[i, :, :x.shape[1]] = x
    batch_y = torch.tensor(ys, dtype=torch.long)
    return batch_x, batch_y


def pad_collate_2d(batch):

    xs = [b[0] for b in batch]
    ys = [b[1] for b in batch]
    # determine max sizes
    channels = xs[0].shape[0]
    freqs = [x.shape[1] for x in xs]
    times = [x.shape[2] for x in xs]
    max_f = max(freqs)
    max_t = max(times)

    # create batch tensor
    batch_x = torch.zeros((len(xs), channels, max_f, max_t), dtype=xs[0].dtype)
    for i, x in enumerate(xs):
        c, f, t = x.shape
        batch_x[i, :c, :f, :t] = x

    batch_y = torch.tensor(ys, dtype=torch.long)
    return batch_x, batch_y


# ----------------------------- util functions --------------------------------------


def make_splits(samples: List[np.ndarray], labels: List[int], test_size: float = 0.2, random_state: int = 42):
    """
    Stratified train/test split returning (train_samples, train_labels, test_samples, test_labels)
    """
    idx = list(range(len(samples)))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=labels, random_state=random_state)
    train_samples = [samples[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    test_samples = [samples[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]
    return train_samples, train_labels, test_samples, test_labels


def inspect_mat_file(path: str, top_n: int = 8):
    try:
        mat = scipy.io.loadmat(path)
        keys = [k for k in mat.keys() if not k.startswith('__')]
        print(f"Keys found (scipy): {keys[:top_n]}")
        for k in keys[:top_n]:
            try:
                v = np.asarray(mat[k])
                print(k, '->', v.shape)
            except Exception:
                print(k, '-> (unreadable)')
    except NotImplementedError:
        if h5py is None:
            print("v7.3 .mat file and h5py not installed")
            return
        with h5py.File(path, 'r') as f:
            def show(name, obj):
                if hasattr(obj, 'shape'):
                    print(name, '->', obj.shape)
            f.visititems(show)
