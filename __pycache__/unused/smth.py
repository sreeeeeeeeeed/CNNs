#!/usr/bin/env python3
"""
Grad-CAM for 1D CNN (time traces).
Usage example:
python smth.py `
  --data_dir 'archive/Psychiatry ECG' `
  --checkpoint 'models/cnn1d.pth' `
  --sample_idx 16 `
  --out 'out_cam1d_feat8.png' `
  --target_layer 'features.8'
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Ensure these imports match your project structure
# You might need to adjust paths if running standalone
try:
    from data_utils import load_dataset_from_folder, make_splits, ECGDataset
    from models import CNN1D 
except ImportError:
    print("Warning: Could not import project modules (data_utils, models). Ensure they are in the python path.")
    # Dummy classes for standalone syntax checking if needed
    pass

def find_last_conv1d(model):
    """
    Finds the last Conv1d module in the model automatically.
    Returns (name, module) or None.
    """
    last = None
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv1d):
            last = (name, m)
    return last

class GradCAM1D:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None

        # Hooks to capture feature maps and gradients
        def forward_hook(module, inp, out):
            # out shape: (batch, channels, spatial)
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            # grad_out[0] shape: (batch, channels, spatial)
            self.gradients = grad_out[0].detach()

        # Register hooks on the specific target layer
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def __call__(self, input_tensor, class_idx=None):
        # input_tensor shape: (1, channels, time)
        output = self.model(input_tensor)  # logits
        
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())
        
        score = output[0, class_idx]
        
        self.model.zero_grad()
        score.backward(retain_graph=True)

        grads = self.gradients[0]        # (C, L_feat)
        acts  = self.activations[0]      # (C, L_feat)
        
        # global average pool grads over spatial dim -> weights (C,)
        weights = grads.mean(dim=1)      # (C,)
        
        # Weighted combination of feature maps
        cam = (weights.unsqueeze(1) * acts).sum(dim=0)  # (L_feat,)
        cam = torch.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / (cam.max() + 1e-8)
        
        cam = cam.cpu().numpy()  # resolution = L_feat
        return cam, class_idx

def upsample_1d(cam_feat, target_len):
    # cam_feat: 1D numpy array (L_feat,)
    # use linear interpolation to upsample to target_len
    x_old = np.linspace(0.0, 1.0, num=cam_feat.size)
    x_new = np.linspace(0.0, 1.0, num=target_len)
    
    cam_up = np.interp(x_new, x_old, cam_feat)
    
    # normalize to 0-1 again after interpolation
    cam_up = cam_up - cam_up.min()
    if cam_up.max() > 0:
        cam_up = cam_up / (cam_up.max() + 1e-8)
    return cam_up

def visualize_and_save(waveform, cam, out_path, sample_name=None):
    # waveform: (channels, time)
    # cam: (time,)
    
    # Plot lead 0 by default
    lead = 0
    sig = waveform[lead].astype(float)
    t = np.arange(sig.size)

    plt.figure(figsize=(12, 4))
    plt.plot(t, sig, linewidth=1, color='black', label='ECG Signal')
    
    # Create the heatmap overlay
    # Extent defines the image bounds: (left, right, bottom, top)
    extent = (t[0], t[-1], sig.min() - 0.1*(sig.max()-sig.min()), sig.max() + 0.1*(sig.max()-sig.min()))
    
    # Tile the 1D CAM array to make a 2D image (height 50) for imshow
    heat = np.tile(cam[np.newaxis, :], (50, 1))
    
    plt.imshow(heat, aspect='auto', extent=extent, origin='lower', cmap='jet', alpha=0.5)
    
    title_text = f"Grad-CAM (Lead {lead})"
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
    p = argparse.ArgumentParser(description="Generate Grad-CAM for 1D ECG models")
    p.add_argument("--data_dir", required=True, help="Path to dataset folder")
    p.add_argument("--checkpoint", required=True, help="Path to model .pth file")
    p.add_argument("--sample_idx", type=int, default=0, help="Index in test split to visualize")
    p.add_argument("--out", default="cam1d.png", help="Output image filename")
    p.add_argument("--target_class", type=int, default=None, help="Force visualization for a specific class index")
    p.add_argument("--channels", type=int, default=12, help="Number of input channels")
    p.add_argument("--target_length", type=int, default=None, help="Target length for resizing input")
    
    # --- NEW ARGUMENT ---
    p.add_argument("--target_layer", type=str, default=None, 
                   help="Name of the specific layer to visualize (e.g., 'conv1', 'features.0'). "
                        "If not provided, uses the last Conv1d layer.")
    
    args = p.parse_args()

    # 1. Load Data
    samples, labels = load_dataset_from_folder(args.data_dir)
    if len(samples) == 0:
        raise RuntimeError("No samples found")

    _, _, test_s, test_l = make_splits(samples, labels, test_size=0.2, random_state=42)
    test_ds = ECGDataset(test_s, test_l, mode='1d', channels=args.channels, target_length=args.target_length)
    
    if args.sample_idx < 0 or args.sample_idx >= len(test_ds):
        raise IndexError(f"sample_idx {args.sample_idx} is out of range for test set size {len(test_ds)}")

    # 2. Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(set(labels))
    print(f"Loading model on {device} with {num_classes} classes...")
    
    model = CNN1D(in_channels=args.channels, n_classes=num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    # 3. Select Target Layer
    target_module = None
    
    if args.target_layer:
        # User specified a layer name
        found = False
        for name, module in model.named_modules():
            if name == args.target_layer:
                target_module = module
                print(f"Targeting specific layer: '{name}'")
                found = True
                break
        
        if not found:
            # Print available layers to help debug
            print(f"\nError: Layer '{args.target_layer}' not found.")
            print("Available layers:")
            for n, _ in model.named_modules():
                print(f" - {n}")
            raise ValueError(f"Could not find layer '{args.target_layer}'")
            
    else:
        # Default: Find last Conv1d
        last = find_last_conv1d(model)
        if last is None:
            raise RuntimeError("No Conv1d layer found in model.")
        last_name, target_module = last
        print(f"Targeting last Conv1d layer (auto-detected): '{last_name}'")

    # 4. Initialize Grad-CAM
    gradcam = GradCAM1D(model, target_module)

    # 5. Prepare Input
    x, y = test_ds[args.sample_idx]  # x: tensor (channels, time)
    
    # Retrieve raw array for plotting (to avoid normalization artifacts in visual)
    raw_arr = test_s[args.sample_idx]
    
    # Handle dimension mismatches for raw_arr
    if raw_arr.ndim == 1:
        raw_arr = raw_arr.reshape((1, raw_arr.size))
    # Ensure channels match
    raw_arr = raw_arr[:args.channels, :x.shape[1]]
    
    inp = x.unsqueeze(0).to(device)  # (1, C, T)

    # 6. Run Grad-CAM
    print(f"Running Grad-CAM for sample {args.sample_idx}...")
    cam_feat, predicted = gradcam(inp, class_idx=args.target_class)
    
    # Upsample CAM to match input length
    cam_up = upsample_1d(cam_feat, target_len=inp.shape[2])

    # 7. Save Results
    base, _ = os.path.splitext(args.out)
    np.save(base + ".npy", cam_up)
    
    visualize_and_save(raw_arr, cam_up, args.out, sample_name=f"Idx {args.sample_idx} | Pred Class {predicted}")

    print(f"Success! Saved visualization to: {args.out}")
    print(f"Saved raw CAM numpy array to: {base}.npy")

if __name__ == "__main__":
    main()