import os
import argparse
import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

from data_utils import load_dataset_from_folder, make_splits, ECGDataset
from models import CNN2D
from utils import INV_LABEL_MAP, set_seed

from sklearn.metrics import confusion_matrix, classification_report

def plot_confusion_matrix(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(6,6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels,
           ylabel='True label', xlabel='Predicted label', title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved confusion matrix to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels", type=int, default=12)
    parser.add_argument("--target_length", type=int, default=None)
    parser.add_argument("--out", type=str, default="cm_2d.png")
    parser.add_argument("--stft_fs", type=int, default=5000)
    parser.add_argument("--stft_nperseg", type=int, default=64)
    parser.add_argument("--stft_noverlap", type=int, default=32)
    args = parser.parse_args()
    set_seed(args.seed)

    # load dataset and split
    samples, labels = load_dataset_from_folder(args.data_dir)
    train_s, train_l, test_s, test_l = make_splits(samples, labels, test_size=0.2, random_state=args.seed)

    stft_params = {'fs': args.stft_fs, 'nperseg': args.stft_nperseg, 'noverlap': args.stft_noverlap}
    test_ds = ECGDataset(test_s, test_l, mode='2d', channels=args.channels,
                         stft_params=stft_params, target_length_2d=args.target_length, resample_to=None)
    test_ds.orig_fs = args.stft_fs

    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN2D(in_channels=args.channels, n_classes=4).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x,y in test_loader:
            x = x.to(device)
            out = model(x)
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(y.numpy().tolist())

    labels_names = [INV_LABEL_MAP[i] for i in range(4)]
    cm = confusion_matrix(all_targets, all_preds)
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(all_targets, all_preds, target_names=labels_names, digits=4))
    plot_confusion_matrix(cm, labels_names, args.out)

if __name__ == "__main__":
    main()

