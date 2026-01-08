import os
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from utils import set_seed
from data_utils import load_dataset_from_folder, make_splits, ECGDataset
from models import CNN2D

from sklearn.metrics import accuracy_score

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    all_preds = []
    all_targets = []
    for x,y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        preds = outputs.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(y.detach().cpu().numpy())
    acc = accuracy_score(all_targets, all_preds)
    return sum(losses)/len(losses), acc

def eval_epoch(model, loader, criterion, device):
    model.eval()
    losses = []
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            y = y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            losses.append(loss.item())
            preds = outputs.argmax(dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y.detach().cpu().numpy())
    acc = accuracy_score(all_targets, all_preds)
    return sum(losses)/len(losses), acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_out", type=str, default="models/cnn2d.pth")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels", type=int, default=12)
    parser.add_argument("--target_length", type=int, default=None)
    parser.add_argument("--stft_fs", type=int, default=5000)
    parser.add_argument("--stft_nperseg", type=int, default=64)
    parser.add_argument("--stft_noverlap", type=int, default=32)
    args = parser.parse_args()

    set_seed(args.seed)

    samples, labels = load_dataset_from_folder(args.data_dir)
    if len(samples) == 0:
        raise RuntimeError("No samples found.")

    train_s, train_l, val_s, val_l = make_splits(samples, labels, test_size=0.2, random_state=args.seed)

    stft_params = {'fs': args.stft_fs, 'nperseg': args.stft_nperseg, 'noverlap': args.stft_noverlap}
    train_ds = ECGDataset(train_s, train_l, mode='2d', stft_params=stft_params,
                          channels=args.channels, target_length_2d=args.target_length, resample_to=None)
    val_ds   = ECGDataset(val_s, val_l, mode='2d', stft_params=stft_params,
                          channels=args.channels, target_length_2d=args.target_length, resample_to=None)

    train_ds.orig_fs = args.stft_fs
    val_ds.orig_fs = args.stft_fs

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=False)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN2D(in_channels=args.channels, n_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs+1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs} | Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.model_out)
            print(f"Saved best model to {args.model_out}")

if __name__ == "__main__":
    main()
