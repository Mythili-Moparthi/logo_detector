from pathlib import Path
import xml.etree.ElementTree as ET
import shutil
import random
import kagglehub


def convert_box(img_w, img_h, xmin, xmax, ymin, ymax):
    x_center = ((xmin + xmax) / 2.0) / img_w
    y_center = ((ymin + ymax) / 2.0) / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height


def main():
    random.seed(42)

    dataset_path = Path(kagglehub.dataset_download("lyly99/logodet3k"))
    root = dataset_path / "LogoDet-3K"

    if not root.exists():
        raise FileNotFoundError(f"Could not find LogoDet-3K folder at: {root}")

    output_root = Path("data/processed/logo_bootstrap")
    train_img_dir = output_root / "images" / "train"
    val_img_dir = output_root / "images" / "val"
    train_lbl_dir = output_root / "labels" / "train"
    val_lbl_dir = output_root / "labels" / "val"

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Collect all XML files recursively. Each XML should have a same-stem image nearby.
    xml_files = list(root.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotation files found under: {root}")

    random.shuffle(xml_files)
    split_idx = int(len(xml_files) * 0.8)
    train_xmls = xml_files[:split_idx]
    val_xmls = xml_files[split_idx:]

    def find_image_for_xml(xml_path: Path):
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            candidate = xml_path.with_suffix(ext)
            if candidate.exists():
                return candidate
        return None

    def process_split(xml_list, out_img_dir, out_lbl_dir, split_name):
        converted = 0
        skipped = 0

        for xml_path in xml_list:
            img_path = find_image_for_xml(xml_path)
            if img_path is None:
                skipped += 1
                continue

            try:
                tree = ET.parse(xml_path)
                root_xml = tree.getroot()
            except Exception:
                skipped += 1
                continue

            size = root_xml.find("size")
            if size is None:
                skipped += 1
                continue

            try:
                img_w = int(float(size.find("width").text))
                img_h = int(float(size.find("height").text))
            except Exception:
                skipped += 1
                continue

            yolo_lines = []

            for obj in root_xml.findall("object"):
                bndbox = obj.find("bndbox")
                if bndbox is None:
                    continue

                try:
                    xmin = float(bndbox.find("xmin").text)
                    xmax = float(bndbox.find("xmax").text)
                    ymin = float(bndbox.find("ymin").text)
                    ymax = float(bndbox.find("ymax").text)
                except Exception:
                    continue

                # safety clamp
                xmin = max(0.0, min(xmin, img_w))
                xmax = max(0.0, min(xmax, img_w))
                ymin = max(0.0, min(ymin, img_h))
                ymax = max(0.0, min(ymax, img_h))

                if xmax <= xmin or ymax <= ymin:
                    continue

                x_center, y_center, width, height = convert_box(
                    img_w, img_h, xmin, xmax, ymin, ymax
                )

                # one class only: logo_region
                yolo_lines.append(
                    f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )

            if not yolo_lines:
                skipped += 1
                continue

            # keep filenames unique by using relative path parts
            rel = xml_path.relative_to(root).with_suffix("")
            safe_name = "__".join(rel.parts)

            target_img = out_img_dir / f"{safe_name}{img_path.suffix.lower()}"
            target_lbl = out_lbl_dir / f"{safe_name}.txt"

            shutil.copy2(img_path, target_img)
            target_lbl.write_text("\n".join(yolo_lines), encoding="utf-8")
            converted += 1

        print(f"{split_name}: converted={converted}, skipped={skipped}")

    process_split(train_xmls, train_img_dir, train_lbl_dir, "train")
    process_split(val_xmls, val_img_dir, val_lbl_dir, "val")

    train_count = len(list(train_img_dir.glob("*.*")))
    val_count = len(list(val_img_dir.glob("*.*")))
    print(f"Final image counts -> train: {train_count}, val: {val_count}")
    print(f"YOLO dataset ready at: {output_root}")


if __name__ == "__main__":
    main()