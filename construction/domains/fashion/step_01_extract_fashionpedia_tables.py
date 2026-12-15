from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common_utils import ensure_dir, read_json, write_csv, write_json


def _extract_instance_tables(json_path: Path, split: str):
    data = read_json(json_path)
    categories = pd.DataFrame(data.get("categories", []))
    attributes = pd.DataFrame(data.get("attributes", []))
    images = pd.DataFrame(data.get("images", []))
    annotations = pd.DataFrame(data.get("annotations", []))

    if not images.empty:
        images = images.rename(columns={"id": "image_id"})
        images["split"] = split
    if not annotations.empty:
        annotations = annotations.rename(columns={"id": "annotation_id"})
        annotations["split"] = split
        if "bbox" in annotations.columns:
            annotations["bbox_x"] = annotations["bbox"].apply(lambda x: x[0] if isinstance(x, list) and len(x) == 4 else None)
            annotations["bbox_y"] = annotations["bbox"].apply(lambda x: x[1] if isinstance(x, list) and len(x) == 4 else None)
            annotations["bbox_w"] = annotations["bbox"].apply(lambda x: x[2] if isinstance(x, list) and len(x) == 4 else None)
            annotations["bbox_h"] = annotations["bbox"].apply(lambda x: x[3] if isinstance(x, list) and len(x) == 4 else None)
        if "attribute_ids" in annotations.columns:
            annotations["attribute_ids"] = annotations["attribute_ids"].apply(lambda x: str(x) if isinstance(x, list) else x)
    return categories, attributes, images, annotations


def _extract_global_tables(json_path: Path, split: str):
    data = read_json(json_path)
    images = pd.DataFrame(data.get("images", []))
    annotations = pd.DataFrame(data.get("annotations", []))
    if not images.empty:
        images = images.rename(columns={"id": "image_id"})
        images["split"] = split
    if not annotations.empty:
        annotations["split"] = split
        if "attribute_ids" in annotations.columns:
            annotations["attribute_ids"] = annotations["attribute_ids"].apply(lambda x: str(x) if isinstance(x, list) else x)
    return images, annotations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fashionpedia-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    root = Path(args.fashionpedia_root)
    ann = root / "annotations"
    out = ensure_dir(args.output_dir)

    train_inst = ann / "instances_attributes_train.json"
    val_inst = ann / "instances_attributes_val.json"
    train_global = ann / "attributes_train.json"
    val_global = ann / "attributes_val.json"
    test_info = ann / "test_images_info.json"

    cats_train, attrs_train, img_train, ann_train = _extract_instance_tables(train_inst, "train")
    cats_val, attrs_val, img_val, ann_val = _extract_instance_tables(val_inst, "val")
    gimg_train, gann_train = _extract_global_tables(train_global, "train")
    gimg_val, gann_val = _extract_global_tables(val_global, "val")
    test_data = read_json(test_info)
    test_images = pd.DataFrame(test_data.get("images", []))
    if not test_images.empty:
        test_images = test_images.rename(columns={"id": "image_id"})
        test_images["split"] = "test"

    categories = pd.concat([cats_train, cats_val], ignore_index=True).drop_duplicates(subset=["id"]).sort_values("id")
    attributes = pd.concat([attrs_train, attrs_val], ignore_index=True).drop_duplicates(subset=["id"]).sort_values("id")

    write_csv(categories, out / "categories.csv")
    write_csv(attributes, out / "attributes.csv")
    write_csv(img_train, out / "images_train_instances.csv")
    write_csv(img_val, out / "images_val_instances.csv")
    write_csv(test_images, out / "images_test_info.csv")
    write_csv(ann_train, out / "annotations_train_instances.csv")
    write_csv(ann_val, out / "annotations_val_instances.csv")
    write_csv(gimg_train, out / "images_train_global.csv")
    write_csv(gimg_val, out / "images_val_global.csv")
    write_csv(gann_train, out / "annotations_train_global.csv")
    write_csv(gann_val, out / "annotations_val_global.csv")

    summary = {
        "fashionpedia_root": str(root),
        "annotations_dir": str(ann),
        "output_dir": str(out),
        "files_written": sorted([p.name for p in out.glob("*.csv")]),
        "counts": {
            "categories": int(len(categories)),
            "attributes": int(len(attributes)),
            "train_images": int(len(img_train)),
            "val_images": int(len(img_val)),
            "train_annotations": int(len(ann_train)),
            "val_annotations": int(len(ann_val)),
            "global_train_annotations": int(len(gann_train)),
            "global_val_annotations": int(len(gann_val)),
        },
    }
    write_json(summary, out / "step01_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
