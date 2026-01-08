import argparse
from collections import defaultdict
from data_utils import load_dataset_from_folder, make_splits
from utils import INV_LABEL_MAP

def main():
    parser = argparse.ArgumentParser(description="Check true labels for ECG test indices")
    parser.add_argument("--data_dir", required=True, help="Path to dataset folder")
    parser.add_argument("--sample_idx", type=int, default=None, help="Specific index to check")
    parser.add_argument("--seed", type=int, default=42, help="Must match the seed used in training/gradcam (default: 42)")
    args = parser.parse_args()

    print(f"Loading data from: {args.data_dir}")
    samples, labels = load_dataset_from_folder(args.data_dir)
    
    # We must reproduce the exact Test Split used by your other scripts
    # to ensure the indices (0, 1, 2...) point to the exact same patients.
    _, _, test_s, test_l = make_splits(samples, labels, test_size=0.2, random_state=args.seed)

    print(f"Test set size: {len(test_l)} samples")

    # --- Part 1: Check the specific index provided ---
    if args.sample_idx is not None:
        if 0 <= args.sample_idx < len(test_l):
            true_int = test_l[args.sample_idx]
            true_str = INV_LABEL_MAP[true_int]
            print("\n" + "#"*40)
            print(f"  Sample Index {args.sample_idx} is: {true_str.upper()} (Class {true_int})")
            print("#"*40)
        else:
            print(f"\n[Error] Index {args.sample_idx} is out of bounds (Max: {len(test_l)-1})")

    # --- Part 2: Print a Cheat Sheet for all classes ---
    print("\n" + "="*45)
    print("      QUICK INDEX LOOKUP (TEST SET)")
    print("="*45)
    
    # Group all indices by their class
    class_indices = defaultdict(list)
    for idx, label in enumerate(test_l):
        class_indices[label].append(idx)
        
    for label_int in sorted(class_indices.keys()):
        label_name = INV_LABEL_MAP[label_int]
        indices = class_indices[label_int]
        
        print(f"Class {label_int}: {label_name.upper()}")
        print(f"  Available Indices (first 10): {indices[:10]}")
        print(f"  Total count: {len(indices)}")
        print("-" * 45)

if __name__ == "__main__":
    main()