from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common_utils import (
    clean_cub_class_name,
    ensure_dir,
    infer_parent_group_from_leaf_name,
    parse_cub_attribute_name,
    read_whitespace_pairs,
    write_csv,
    write_json,
)


def _read_numeric_table(path: Path, cols: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=cols, engine="python")


def _read_image_attribute_labels(path: Path) -> pd.DataFrame:
    """
    CUB's image_attribute_labels.txt is documented as 5 columns, but some releases
    contain a small number of malformed 6-token rows like:
        image_id attribute_id is_present certainty_id 0 time
    We keep the first 4 tokens and the final token as time, ignoring any extra token(s)
    in the middle so the parser is robust across mirrors/releases.
    """
    rows = []
    malformed_rows = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            if len(parts) != 5:
                malformed_rows += 1
            rows.append({
                'image_id': int(parts[0]),
                'attribute_id': int(parts[1]),
                'is_present': int(parts[2]),
                'certainty_id': int(parts[3]),
                'time': float(parts[-1]),
            })
    df = pd.DataFrame(rows)
    df.attrs['malformed_rows'] = malformed_rows
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cub-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-attribute-certainty", type=int, default=2)
    args = parser.parse_args()

    root = Path(args.cub_root)
    out = ensure_dir(args.output_dir)

    classes_path = root / "classes.txt"
    images_path = root / "images.txt"
    image_class_path = root / "image_class_labels.txt"
    split_path = root / "train_test_split.txt"
    bbox_path = root / "bounding_boxes.txt"
    attrs_dir = root / "attributes"
    candidate_attr_vocab_paths = [
        attrs_dir / "attributes.txt",
        root / "attributes.txt",
        root.parent / "attributes.txt",
    ]
    attr_vocab_path = next((p0 for p0 in candidate_attr_vocab_paths if p0.exists()), candidate_attr_vocab_paths[0])
    image_attr_path = attrs_dir / "image_attribute_labels.txt"
    parts_dir = root / "parts"
    part_locs_path = parts_dir / "part_locs.txt"
    parts_path = parts_dir / "parts.txt"

    required = [classes_path, images_path, image_class_path, split_path, bbox_path, attr_vocab_path, image_attr_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required CUB files: {missing}")

    classes = read_whitespace_pairs(classes_path, text_col="raw_class_name")
    classes["category_id"] = classes["id"].astype(int)
    classes["category_name"] = classes["raw_class_name"].apply(clean_cub_class_name)
    classes["parent_category_name"] = classes["category_name"].apply(infer_parent_group_from_leaf_name)
    classes["supercategory"] = "bird"
    categories = classes[["category_id", "category_name", "parent_category_name", "supercategory", "raw_class_name"]].copy()

    attr_vocab = read_whitespace_pairs(attr_vocab_path, text_col="raw_attribute_name")
    attr_vocab["attribute_id"] = attr_vocab["id"].astype(int)
    parsed = attr_vocab["raw_attribute_name"].apply(parse_cub_attribute_name)
    attr_vocab["attribute_group_name"] = parsed.apply(lambda x: x[0])
    attr_vocab["attribute_value_name"] = parsed.apply(lambda x: x[1])
    attr_vocab["attribute_name"] = parsed.apply(lambda x: x[2])
    attributes = attr_vocab[[
        "attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "raw_attribute_name"
    ]].copy()

    images = read_whitespace_pairs(images_path, text_col="file_name").rename(columns={"id": "image_id"})
    image_class = _read_numeric_table(image_class_path, ["image_id", "category_id"])
    split = _read_numeric_table(split_path, ["image_id", "is_train"])
    bboxes = _read_numeric_table(bbox_path, ["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"])

    images = images.merge(image_class, on="image_id", how="left")
    images = images.merge(split, on="image_id", how="left")
    images = images.merge(bboxes, on="image_id", how="left")
    images = images.merge(categories[["category_id", "category_name", "parent_category_name", "supercategory"]], on="category_id", how="left")
    images["split"] = images["is_train"].map({1: "train", 0: "val"}).fillna("val")
    images["image_path"] = images["file_name"].apply(lambda x: str((root / "images" / str(x)).resolve()))

    image_attr = _read_image_attribute_labels(image_attr_path)
    image_attr = image_attr[(image_attr["is_present"] == 1) & (image_attr["certainty_id"] >= args.min_attribute_certainty)].copy()
    attr_lists = image_attr.groupby("image_id")["attribute_id"].apply(lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))).reset_index(name="attribute_ids")

    annotations = images[[
        "image_id", "category_id", "split", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name"
    ]].copy()
    annotations["annotation_id"] = annotations["image_id"]
    annotations = annotations.merge(attr_lists, on="image_id", how="left")
    annotations["attribute_ids"] = annotations["attribute_ids"].fillna("[]")
    annotations = annotations[[
        "annotation_id", "image_id", "category_id", "attribute_ids", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name", "split"
    ]]

    parts_written = []
    if part_locs_path.exists() and parts_path.exists():
        parts = read_whitespace_pairs(parts_path, text_col="part_name").rename(columns={"id": "part_id"})
        part_locs = _read_numeric_table(part_locs_path, ["image_id", "part_id", "part_x", "part_y", "visible"])
        part_locs = part_locs.merge(parts, on="part_id", how="left")
        part_locs = part_locs.merge(images[["image_id", "split"]], on="image_id", how="left")
        write_csv(part_locs[part_locs["split"] == "train"], out / "parts_train_instances.csv")
        write_csv(part_locs[part_locs["split"] == "val"], out / "parts_val_instances.csv")
        parts_written = ["parts_train_instances.csv", "parts_val_instances.csv"]

    write_csv(categories.rename(columns={"parent_category_name": "super_parent_name"}), out / "categories.csv")
    write_csv(attributes.rename(columns={"attribute_group_name": "supercategory"}), out / "attributes.csv")
    write_csv(images[images["split"] == "train"], out / "images_train_instances.csv")
    write_csv(images[images["split"] == "val"], out / "images_val_instances.csv")
    write_csv(annotations[annotations["split"] == "train"], out / "annotations_train_instances.csv")
    write_csv(annotations[annotations["split"] == "val"], out / "annotations_val_instances.csv")

    summary = {
        "cub_root": str(root),
        "output_dir": str(out),
        "min_attribute_certainty": int(args.min_attribute_certainty),
        "counts": {
            "categories": int(len(categories)),
            "attributes": int(len(attributes)),
            "train_images": int((images["split"] == "train").sum()),
            "val_images": int((images["split"] == "val").sum()),
            "train_annotations": int((annotations["split"] == "train").sum()),
            "val_annotations": int((annotations["split"] == "val").sum()),
            "parent_groups": int(categories["parent_category_name"].nunique()),
        },
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
        "optional_files_written": parts_written,
        "image_attribute_malformed_rows_ignored": int(image_attr.attrs.get("malformed_rows", 0)),
    }
    write_json(summary, out / "step01_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
