from pathlib import Path
import os
import kagglehub


def main():
    path = kagglehub.dataset_download("lyly99/logodet3k")
    dataset_path = Path(path)

    print(f"\nDataset downloaded to:\n{dataset_path}\n")

    print("Top-level contents:")
    for item in dataset_path.iterdir():
        print(f" - {item.name}")

    print("\nSample nested structure:")
    shown = 0
    for root, dirs, files in os.walk(dataset_path):
        print(f"\n{root}")
        if files:
            print("  sample files:", files[:5])
        shown += 1
        if shown >= 8:
            break


if __name__ == "__main__":
    main()