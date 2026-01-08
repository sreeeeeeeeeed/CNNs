#!/usr/bin/env python3
"""
gradcam_2d.py

Compute Grad-CAM for a 2D CNN that takes spectrograms as input, then map the CAM
back to the original 1D waveform (so you get a time-domain heatmap over the raw signal).

Usage example:
  python gradcam_2d.py \
    --data_dir "archive/Psychiatry ECG" \
    --checkpoint models/cnn2d.pth \
    --sample_idx 3 \
    --out out_cam2d.png \
    --stft_nperseg 128 --stft_noverlap 64 --channels 12

    
    python .\gradcam_2d.py `
  --data_dir 'archive\Psychiatry ECG' `
  --checkpoint 'models\cnn2d.pth' `
  --sample_idx 10 `
  --out 'out_cam2d_wave.png' `
  --channels 12 `
  --stft_fs 500 `
  --stft_nperseg 64 `
  --stft_noverlap 32 `
  --target_length_2d 354 `
  --target_class 3 `

Notes:
 - script assumes your ECGDataset(..., mode='2d', stft_params=...) returns x shaped (channels, freq_bins, time_frames)
 - The script maps spectrogram frames to waveform samples by simple interpolation (frame centers -> waveform indices).
   This is robust even when exact STFT center offsets differ slightly.
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Project imports (best-effort; prints a warning if they fail)
try:
    from data_utils import load_dataset_from_folder, make_splits, ECGDataset
    from models import CNN2D
except ImportError:
    print("Warning: Could not import project modules (data_utils, models). Ensure they're on PYTHONPATH.")
    # allow syntax checking to continue if running standalone
    pass

def find_last_conv2d(model):
    last = None
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            last = (name, m)
    return last

class GradCAM2D:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None

        def forward_hook(module, inp, out):
            # out: (batch, channels, H, W)
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            # grad_out[0]: (batch, channels, H, W)
            self.gradients = grad_out[0].detach()

        # Register forward hook
        target_layer.register_forward_hook(forward_hook)
        # Register backward hook with fallback
        if hasattr(target_layer, "register_full_backward_hook"):
            target_layer.register_full_backward_hook(backward_hook)
        else:
            target_layer.register_backward_hook(backward_hook)

    def __call__(self, input_tensor, class_idx=None):
        # input_tensor: (1, C, H, W)
        output = self.model(input_tensor)  # logits expected
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())
        score = output[0, class_idx]

        # zero grads and backprop
        self.model.zero_grad()
        score.backward(retain_graph=True)

        # safety checks
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks didn't capture activations/gradients. "
                               "Verify the target_layer and that the forward/backward runs with grad enabled.")

        grads = self.gradients[0]   # (C, Hf, Wf)
        acts  = self.activations[0] # (C, Hf, Wf)
        # channel weights by global average pooling over spatial dims
        weights = grads.view(grads.size(0), -1).mean(dim=1)  # (C,)
        cam = (weights.view(-1,1,1) * acts).sum(dim=0)       # (Hf, Wf)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_idx

def upsample_2d_to_spect(cam_feat, target_shape):
    """
    Upsample CAM (Hf, Wf) to spectrogram shape (H, W).
    """
    cam_t = torch.from_numpy(cam_feat[None, None, :, :]).float()
    cam_up = F.interpolate(cam_t, size=target_shape, mode='bilinear', align_corners=False)
    cam_up = cam_up.squeeze().numpy()
    cam_up = cam_up - cam_up.min()
    if cam_up.max() > 0:
        cam_up = cam_up / (cam_up.max() + 1e-8)
    return cam_up

def map_spectrogram_cam_to_time(cam_2d, spectrogram, waveform_len):
    """
    Convert a 2D CAM (freq_bins x time_frames) into a 1D time CAM aligned with waveform samples.

    Strategy:
      - Optionally weight CAM by spectrogram magnitude (so CAM emphasis where spectral energy exists).
      - Collapse frequency axis into per-frame importance (weighted average over freq).
      - Interpolate per-frame importance onto waveform sample indices [0..waveform_len-1].

    Inputs:
      - cam_2d: np.array (H, W) normalized 0-1
      - spectrogram: np.array (C, H, W) or (H, W). We'll use the first channel if multiple.
      - waveform_len: integer number of samples to map to.

    Returns:
      - cam_time: 1D np.array length waveform_len normalized 0-1
    """
    # choose spectrogram for weighting (use channel 0 if channel dimension exists)
    if spectrogram.ndim == 3:
        spec = np.abs(spectrogram[0])
    else:
        spec = np.abs(spectrogram)

    H, W = cam_2d.shape

    # weight cam by spectrogram magnitude per frequency/time
    weighted = cam_2d * spec
    # sum across frequency -> per-frame score
    frame_scores = weighted.sum(axis=0)
    denom = spec.sum(axis=0)
    # avoid division by zero
    eps = 1e-8
    frame_scores = frame_scores / (denom + eps)

    # normalize frame_scores to 0-1
    frame_scores = frame_scores - frame_scores.min()
    if frame_scores.max() > 0:
        frame_scores = frame_scores / (frame_scores.max() + 1e-8)

    # Map frame indices [0..W-1] to sample indices [0..waveform_len-1] by linear interpolation
    frame_positions = np.linspace(0, waveform_len - 1, num=W)
    sample_positions = np.arange(waveform_len)
    cam_time = np.interp(sample_positions, frame_positions, frame_scores)

    # final normalization
    cam_time = cam_time - cam_time.min()
    if cam_time.max() > 0:
        cam_time = cam_time / (cam_time.max() + 1e-8)
    return cam_time

def visualize_waveform_with_cam(waveform, cam_time, out_path, sample_name=None):
    """
    Overlay cam_time (length = waveform samples) on waveform (channels, time).
    """
    lead = 0
    sig = waveform[lead].astype(float)
    T = sig.size
    if cam_time.size != T:
        # safety - resample cam_time to exact length
        cam_time = np.interp(np.arange(T), np.linspace(0, T-1, num=cam_time.size), cam_time)

    t = np.arange(T)
    plt.figure(figsize=(12,4))
    plt.plot(t, sig, linewidth=1, color='black', label='ECG Signal')

    # heat overlay - tile cam to height 50 for imshow and set extent aligned to samples
    extent = (t[0], t[-1], sig.min() - 0.1*(sig.max()-sig.min()), sig.max() + 0.1*(sig.max()-sig.min()))
    heat = np.tile(cam_time[np.newaxis, :], (50, 1))
    plt.imshow(heat, aspect='auto', extent=extent, origin='lower', cmap='jet', alpha=0.5)

    title_text = "Grad-CAM mapped to waveform (Lead {})".format(lead)
    if sample_name:
        title_text += f" - {sample_name}"
    plt.title(title_text)
    plt.xlabel("Time (samples)")
    plt.ylabel("Amplitude")
    plt.colorbar(label='Activation Intensity', orientation='vertical', fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    p = argparse.ArgumentParser(description="Grad-CAM for spectrogram models, mapped back to waveform")
    p.add_argument("--data_dir", required=True, help="Path to dataset folder")
    p.add_argument("--checkpoint", required=True, help="Path to model .pth file")
    p.add_argument("--sample_idx", type=int, default=0, help="Index in test split to visualize")
    p.add_argument("--out", default="cam2d_mapped.png", help="Output image filename (PNG) and .npy will be saved with same basename")
    p.add_argument("--target_class", type=int, default=None, help="Force visualization for a specific class index")
    p.add_argument("--channels", type=int, default=12, help="Number of input channels / leads")
    p.add_argument("--target_layer", type=str, default=None, help="Name of the specific layer to visualize; else auto-last Conv2d")
    # STFT params (passed to ECGDataset)
    p.add_argument("--stft_fs", type=int, default=500)
    p.add_argument("--stft_nperseg", type=int, default=64)
    p.add_argument("--stft_noverlap", type=int, default=32)
    p.add_argument("--target_length_2d", type=int, default=None, help="Optional target time length used by dataset (frames)")
    args = p.parse_args()

    # 1. Load data
    samples, labels = load_dataset_from_folder(args.data_dir)
    if len(samples) == 0:
        raise RuntimeError("No samples found in data_dir")

    _, _, test_s, test_l = make_splits(samples, labels, test_size=0.2, random_state=42)
    stft_params = {'fs': args.stft_fs, 'nperseg': args.stft_nperseg, 'noverlap': args.stft_noverlap}
    test_ds = ECGDataset(test_s, test_l, mode='2d', stft_params=stft_params,
                         channels=args.channels, target_length_2d=args.target_length_2d)

    if args.sample_idx < 0 or args.sample_idx >= len(test_ds):
        raise IndexError(f"sample_idx {args.sample_idx} out of range for test set size {len(test_ds)}")

    # 2. Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(set(labels))
    print(f"Loading model on {device} with {num_classes} classes...")
    model = CNN2D(in_channels=args.channels, n_classes=num_classes).to(device)

    # robust checkpoint loading (handles {'state_dict': ...} and DataParallel 'module.' prefixes)
    state = torch.load(args.checkpoint, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    # strip 'module.' prefixes
    try:
        from collections import OrderedDict
        new_state = OrderedDict()
        for k, v in state.items():
            name = k.replace('module.', '') if k.startswith('module.') else k
            new_state[name] = v
        model.load_state_dict(new_state)
    except Exception:
        # fallback: try loading state directly (may raise clearer error)
        model.load_state_dict(state)

    # 3. pick target layer
    target_module = None
    if args.target_layer:
        found = False
        for name, module in model.named_modules():
            if name == args.target_layer:
                target_module = module
                print(f"Targeting specific layer: '{name}'")
                found = True
                break
        if not found:
            print(f"\nError: Layer '{args.target_layer}' not found. Available layers:")
            for n, _ in model.named_modules():
                print(f" - {n}")
            raise ValueError(f"Could not find layer '{args.target_layer}'")
    else:
        last = find_last_conv2d(model)
        if last is None:
            raise RuntimeError("No Conv2d layer found in model.")
        last_name, target_module = last
        print(f"Targeting last Conv2d layer (auto-detected): '{last_name}'")

    # 4. init gradcam
    gradcam = GradCAM2D(model, target_module)

    # 5. prepare input sample
    x, y = test_ds[args.sample_idx]  # x: tensor (channels, freq, time)
    spect = x.cpu().numpy()          # (C, H, W) or (H, W) if single channel
    raw_arr = test_s[args.sample_idx]  # raw waveform array as stored by dataset

    # Raw arr shape handling
    if raw_arr.ndim == 1:
        raw_arr = raw_arr.reshape((1, raw_arr.size))
    raw_arr = raw_arr[:args.channels, :x.shape[2]* ( ( (x.shape[2] * 1) // 1) )]  # safe trim to match channel count / samples
    # Note: x.shape = (C, H, W); waveform length might not exactly equal H*W etc. We'll later use its actual length

    inp = x.unsqueeze(0).to(device)  # (1, C, H, W)
    print(f"Running Grad-CAM for sample {args.sample_idx}...")

    cam_feat, predicted = gradcam(inp, class_idx=args.target_class)
    # upsample CAM to spectrogram resolution (H, W)
    # spect shape may be (C, H, W) or (H, W)
    if spect.ndim == 3:
        target_shape = (spect.shape[1], spect.shape[2])
    elif spect.ndim == 2:
        target_shape = (spect.shape[0], spect.shape[1])
    else:
        raise RuntimeError(f"Unexpected spectrogram shape: {spect.shape}")

    cam_2d = upsample_2d_to_spect(cam_feat, target_shape=target_shape)  # (H, W)

    # 6. Map CAM back to waveform samples
    # Get waveform length from raw_arr: prefer the original raw sample length
    waveform_len = raw_arr.shape[1]
    cam_time = map_spectrogram_cam_to_time(cam_2d, spect, waveform_len)

    # 7. Save outputs
    base, _ = os.path.splitext(args.out)
    np.save(base + ".npy", cam_time)

    visualize_waveform_with_cam(raw_arr, cam_time, args.out, sample_name=f"Idx {args.sample_idx} | Pred {predicted}")

    print(f"Saved visualization to: {args.out}")
    print(f"Saved time-CAM numpy array to: {base}.npy")

if __name__ == "__main__":
    main()
