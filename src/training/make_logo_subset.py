from pathlib import Path
import random
import shutil


def copy_subset(src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir, n_samples, seed=42):
    random.seed(seed)

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_files = list(src_img_dir.glob("*.*"))
    image_files = [p for p in image_files if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]]

    random.shuffle(image_files)
    selected = image_files[:n_samples]

    copied = 0
    for img_path in selected:
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        shutil.copy2(img_path, dst_img_dir / img_path.name)
        shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
        copied += 1

    return copied


def main():
    src_root = Path("data/processed/logo_bootstrap")
    dst_root = Path("data/processed/logo_bootstrap_subset")

    train_img_src = src_root / "images" / "train"
    train_lbl_src = src_root / "labels" / "train"
    val_img_src = src_root / "images" / "val"
    val_lbl_src = src_root / "labels" / "val"

    train_img_dst = dst_root / "images" / "train"
    train_lbl_dst = dst_root / "labels" / "train"
    val_img_dst = dst_root / "images" / "val"
    val_lbl_dst = dst_root / "labels" / "val"

    copied_train = copy_subset(train_img_src, train_lbl_src, train_img_dst, train_lbl_dst, n_samples=5000, seed=42)
    copied_val = copy_subset(val_img_src, val_lbl_src, val_img_dst, val_lbl_dst, n_samples=1000, seed=42)

    data_yaml = dst_root / "data.yaml"
    data_yaml.write_text(
        "path: data/processed/logo_bootstrap_subset\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: logo_region\n",
        encoding="utf-8"
    )

    print(f"Subset created.")
    print(f"Train copied: {copied_train}")
    print(f"Val copied: {copied_val}")
    print(f"data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()