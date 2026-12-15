from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from common_utils import (
    ensure_dir,
    iter_jsonl,
    make_rng,
    normalize_breed_name,
    normalize_text,
    safe_json_loads,
    sample_without_replacement,
    stable_hash,
    write_csv,
    write_json,
    write_jsonl,
)


def read_csv_loose(path: Path) -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "latin1", "cp1252"]:
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, low_memory=False)
        except Exception:
            pass
    return pd.read_csv(path, dtype=str, low_memory=False)


def parse_stanford(stanford_images_root: Path, stanford_ann_root: Path) -> pd.DataFrame:
    rows = []
    image_root = stanford_images_root / "Images"
    ann_root = stanford_ann_root / "Annotation"
    for breed_dir in sorted(image_root.glob("*")):
        if not breed_dir.is_dir():
            continue
        folder = breed_dir.name
        folder_breed = folder.split("-", 1)[1] if "-" in folder else folder
        folder_breed = folder_breed.replace("_", " ").strip()
        xml_dir = ann_root / folder
        for img in sorted(breed_dir.glob("*.jpg")):
            stem = img.stem
            xml_path = xml_dir / stem
            breed_name = folder_breed
            bbox = {"xmin": "", "ymin": "", "xmax": "", "ymax": ""}
            width = ""
            height = ""
            if xml_path.exists():
                try:
                    root = ET.parse(xml_path).getroot()
                    size = root.find("size")
                    if size is not None:
                        width = size.findtext("width", default="")
                        height = size.findtext("height", default="")
                    obj = root.find("object")
                    if obj is not None:
                        xml_name = obj.findtext("name", default="").strip()
                        if xml_name:
                            breed_name = xml_name
                        bb = obj.find("bndbox")
                        if bb is not None:
                            for k in bbox:
                                bbox[k] = bb.findtext(k, default="")
                except Exception:
                    pass
            rows.append({
                "dataset_source": "stanford_dogs",
                "image_path": str(img),
                "file_name": img.name,
                "file_stem": stem,
                "breed_name": breed_name,
                "breed_norm": normalize_breed_name(breed_name),
                "class_id_raw": folder,
                "bbox_xmin": bbox["xmin"],
                "bbox_ymin": bbox["ymin"],
                "bbox_xmax": bbox["xmax"],
                "bbox_ymax": bbox["ymax"],
                "width": width,
                "height": height,
                "raw_split": "",
            })
    return pd.DataFrame(rows)


def read_oxford_list(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            if len(toks) < 4:
                continue
            rows.append({
                "image_stem": toks[0],
                "class_id": toks[1],
                "species_id": toks[2],
                "breed_id": toks[3],
            })
    return pd.DataFrame(rows)


def parse_oxford(oxford_images_root: Path, oxford_ann_root: Path) -> pd.DataFrame:
    list_df = read_oxford_list(oxford_ann_root / "list.txt")
    trainval_df = read_oxford_list(oxford_ann_root / "trainval.txt")
    test_df = read_oxford_list(oxford_ann_root / "test.txt")
    split_map = {r["image_stem"]: "trainval" for _, r in trainval_df.iterrows()}
    split_map.update({r["image_stem"]: "test" for _, r in test_df.iterrows()})

    rows = []
    xml_root = oxford_ann_root / "xmls"
    for _, r in list_df.iterrows():
        stem = str(r["image_stem"])
        species_id = str(r["species_id"])
        if species_id != "2":
            continue
        breed_name = re.sub(r"_\d+$", "", stem).replace("_", " ").strip()
        img_path = oxford_images_root / f"{stem}.jpg"
        xml_path = xml_root / f"{stem}.xml"
        bbox = {"xmin": "", "ymin": "", "xmax": "", "ymax": ""}
        width = ""
        height = ""
        animal_name = "dog"
        if xml_path.exists():
            try:
                root = ET.parse(xml_path).getroot()
                size = root.find("size")
                if size is not None:
                    width = size.findtext("width", default="")
                    height = size.findtext("height", default="")
                obj = root.find("object")
                if obj is not None:
                    animal_name = obj.findtext("name", default="dog").strip()
                    bb = obj.find("bndbox")
                    if bb is not None:
                        for k in bbox:
                            bbox[k] = bb.findtext(k, default="")
            except Exception:
                pass
        if animal_name.lower() == "cat":
            continue
        rows.append({
            "dataset_source": "oxford_iiit_pet",
            "image_path": str(img_path),
            "file_name": img_path.name,
            "file_stem": stem,
            "breed_name": breed_name,
            "breed_norm": normalize_breed_name(breed_name),
            "class_id_raw": str(r["class_id"]),
            "bbox_xmin": bbox["xmin"],
            "bbox_ymin": bbox["ymin"],
            "bbox_xmax": bbox["xmax"],
            "bbox_ymax": bbox["ymax"],
            "width": width,
            "height": height,
            "raw_split": split_map.get(stem, ""),
        })
    return pd.DataFrame(rows)


def safe_float(x):
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return None


def bucket_size(min_h, max_h, min_w, max_w) -> str:
    hs = [safe_float(min_h), safe_float(max_h)]
    ws = [safe_float(min_w), safe_float(max_w)]
    hs = [x for x in hs if x is not None]
    ws = [x for x in ws if x is not None]
    if not hs and not ws:
        return ""
    h = sum(hs) / len(hs) if hs else None
    w = sum(ws) / len(ws) if ws else None
    if (h is not None and h < 30) or (w is not None and w < 10):
        return "small body size"
    if (h is not None and h > 55) or (w is not None and w > 25):
        return "large body size"
    return "medium body size"


def bucket_lifespan(min_e, max_e) -> str:
    vals = [safe_float(min_e), safe_float(max_e)]
    vals = [x for x in vals if x is not None]
    if not vals:
        return ""
    x = sum(vals) / len(vals)
    if x < 11:
        return "short lifespan"
    if x < 14:
        return "medium lifespan"
    return "long lifespan"


def temperament_keywords(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    parts = [x.strip() for x in text.split(",") if x.strip()]
    out = []
    for part in parts[:3]:
        s = normalize_text(part)
        if s:
            out.append(s)
    return out


def choose_item(records, used_item_ids: set[str], rng):
    candidates = [r for r in records if r.get("item_id") not in used_item_ids]
    if not candidates:
        candidates = list(records)
    return rng.choice(candidates)


def build_step00(args, out_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    step00 = ensure_dir(out_root / "step00_prepared")
    stanford = parse_stanford(Path(args.stanford_images_root), Path(args.stanford_annotations_root))
    oxford = parse_oxford(Path(args.oxford_images_root), Path(args.oxford_annotations_root))
    images = pd.concat([stanford, oxford], ignore_index=True)

    akc = read_csv_loose(Path(args.akc_csv))
    akc.columns = [str(c).strip() for c in akc.columns]
    akc["breed_name"] = akc["name"].astype(str).str.strip()
    akc["breed_norm"] = akc["breed_name"].map(normalize_breed_name)
    akc["group_name"] = akc["group"].fillna("").astype(str).str.strip()
    akc["group_norm"] = akc["group_name"].map(normalize_text)
    for col in [
        "temperament",
        "grooming_frequency_category",
        "shedding_category",
        "energy_level_category",
        "trainability_category",
        "demeanor_category",
        "min_height",
        "max_height",
        "min_weight",
        "max_weight",
        "min_expectancy",
        "max_expectancy",
    ]:
        if col not in akc.columns:
            akc[col] = ""
        akc[col] = akc[col].fillna("").astype(str).str.strip()
    akc["size_bucket"] = akc.apply(lambda r: bucket_size(r["min_height"], r["max_height"], r["min_weight"], r["max_weight"]), axis=1)
    akc["lifespan_bucket"] = akc.apply(lambda r: bucket_lifespan(r["min_expectancy"], r["max_expectancy"]), axis=1)

    images = images.merge(
        akc[
            [
                "breed_name",
                "breed_norm",
                "group_name",
                "group_norm",
                "temperament",
                "grooming_frequency_category",
                "shedding_category",
                "energy_level_category",
                "trainability_category",
                "demeanor_category",
                "size_bucket",
                "lifespan_bucket",
            ]
        ].drop_duplicates(subset=["breed_norm"]),
        on="breed_norm",
        how="left",
        suffixes=("", "_akc"),
    )

    write_csv(images, step00 / "dog_image_inventory.csv")
    write_csv(akc, step00 / "akc_clean.csv")
    write_json(
        {
            "stanford_rows": int(len(stanford)),
            "oxford_dog_rows": int(len(oxford)),
            "all_image_rows": int(len(images)),
            "all_unique_breeds": int(images["breed_norm"].nunique()),
            "akc_rows": int(len(akc)),
            "akc_exact_breed_overlap": int(images["breed_norm"].isin(set(akc["breed_norm"])).sum()),
        },
        step00 / "step00_summary.json",
    )
    print("[0/10] Prepare Dog reference tables")
    print(json.dumps(json.loads((step00 / "step00_summary.json").read_text(encoding="utf-8")), ensure_ascii=False))
    return images, akc


def build_step01(images: pd.DataFrame, out_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    step01 = ensure_dir(out_root / "step01_raw")
    counts = images.groupby("breed_norm")["file_name"].nunique().reset_index(name="num_images")
    images = images.merge(counts, on="breed_norm", how="left")
    images = images[(images["num_images"] >= 12) & (images["breed_norm"] != "")].copy()

    images["group_name"] = images["group_name"].fillna("").astype(str)
    images["group_name"] = images.apply(
        lambda r: r["group_name"] if normalize_text(r["group_name"]) else "Unknown Group",
        axis=1,
    )

    categories = images[["breed_name", "breed_norm", "group_name"]].drop_duplicates().copy()
    categories = categories.sort_values(["group_name", "breed_name"]).reset_index(drop=True)
    categories["category_id"] = range(1, len(categories) + 1)
    categories["category_name"] = categories["breed_name"]
    categories["parent_category_name"] = categories["group_name"]
    categories["supercategory"] = "dog"
    categories["raw_class_name"] = categories["breed_name"]

    images = images.merge(categories[["category_id", "breed_norm", "category_name"]], on="breed_norm", how="left")

    attr_rows = []
    breed_meta = images.drop_duplicates(subset=["breed_norm"])
    for _, rec in breed_meta.iterrows():
        cid = int(rec["category_id"])
        size_attr = rec.get("size_bucket", "")
        if isinstance(size_attr, str) and size_attr.strip():
            attr_rows.append({
                "category_id": cid,
                "attribute_name": size_attr.strip(),
                "attribute_group_name": "visual morphology",
                "attribute_value_name": size_attr.strip(),
                "attribute_source": "akc",
                "is_image_groundable": 1,
            })
        for col in [
            "lifespan_bucket",
            "grooming_frequency_category",
            "shedding_category",
            "energy_level_category",
            "trainability_category",
            "demeanor_category",
        ]:
            raw = normalize_text(rec.get(col, ""))
            if raw:
                attr_rows.append({
                    "category_id": cid,
                    "attribute_name": raw,
                    "attribute_group_name": "breed metadata",
                    "attribute_value_name": raw,
                    "attribute_source": "akc",
                    "is_image_groundable": 0,
                })
        for kw in temperament_keywords(rec.get("temperament", "")):
            attr_rows.append({
                "category_id": cid,
                "attribute_name": kw,
                "attribute_group_name": "breed metadata",
                "attribute_value_name": kw,
                "attribute_source": "akc_temperament",
                "is_image_groundable": 0,
            })

    species_trait_assignments = pd.DataFrame(attr_rows).drop_duplicates()
    if species_trait_assignments.empty:
        species_trait_assignments = pd.DataFrame(columns=[
            "category_id",
            "attribute_name",
            "attribute_group_name",
            "attribute_value_name",
            "attribute_source",
            "is_image_groundable",
        ])
    species_trait_assignments = species_trait_assignments.merge(categories[["category_id", "category_name"]], on="category_id", how="left")
    attr_vocab = species_trait_assignments[
        ["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]
    ].drop_duplicates().reset_index(drop=True)
    attr_vocab["attribute_id"] = range(1, len(attr_vocab) + 1)
    species_trait_assignments = species_trait_assignments.merge(
        attr_vocab,
        on=["attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"],
        how="left",
    )
    attributes = attr_vocab[
        ["attribute_id", "attribute_name", "attribute_group_name", "attribute_value_name", "attribute_source", "is_image_groundable"]
    ].rename(columns={"attribute_group_name": "supercategory"})

    images["image_id"] = images.apply(lambda r: stable_hash(f"{r['dataset_source']}::{r['file_name']}"), axis=1)
    images = images.sort_values(["category_id", "dataset_source", "file_name"]).reset_index(drop=True)
    images["rank_in_class"] = images.groupby("category_id").cumcount()
    images["class_count"] = images.groupby("category_id")["file_name"].transform("count")
    images["split"] = images.apply(
        lambda r: "val" if r["rank_in_class"] >= max(1, int(round(0.8 * float(r["class_count"])))) else "train",
        axis=1,
    )

    images_tbl = images[
        [
            "image_id",
            "file_name",
            "image_path",
            "dataset_source",
            "category_id",
            "category_name",
            "breed_name",
            "group_name",
            "bbox_xmin",
            "bbox_ymin",
            "bbox_xmax",
            "bbox_ymax",
            "split",
        ]
    ].copy()
    images_tbl["parent_category_name"] = images_tbl["group_name"]
    images_tbl["supercategory"] = "dog"
    images_tbl["bbox_x"] = pd.to_numeric(images_tbl["bbox_xmin"], errors="coerce")
    images_tbl["bbox_y"] = pd.to_numeric(images_tbl["bbox_ymin"], errors="coerce")
    xmax = pd.to_numeric(images_tbl["bbox_xmax"], errors="coerce")
    ymax = pd.to_numeric(images_tbl["bbox_ymax"], errors="coerce")
    images_tbl["bbox_w"] = xmax - images_tbl["bbox_x"]
    images_tbl["bbox_h"] = ymax - images_tbl["bbox_y"]

    attr_list = species_trait_assignments.groupby("category_id")["attribute_id"].apply(
        lambda s: json.dumps(sorted(set(int(x) for x in s.tolist())))
    ).reset_index(name="attribute_ids")
    annotations = images_tbl[["image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "file_name", "split"]].copy()
    annotations["annotation_id"] = annotations["image_id"]
    annotations = annotations.merge(attr_list, on="category_id", how="left")
    annotations["attribute_ids"] = annotations["attribute_ids"].fillna("[]")

    write_csv(categories[["category_id", "category_name", "parent_category_name", "supercategory", "raw_class_name"]], step01 / "categories.csv")
    write_csv(attributes, step01 / "attributes.csv")
    write_csv(images_tbl[images_tbl["split"] == "train"], step01 / "images_train_instances.csv")
    write_csv(images_tbl[images_tbl["split"] == "val"], step01 / "images_val_instances.csv")
    write_csv(annotations[annotations["split"] == "train"], step01 / "annotations_train_instances.csv")
    write_csv(annotations[annotations["split"] == "val"], step01 / "annotations_val_instances.csv")
    write_csv(
        species_trait_assignments[
            [
                "category_id",
                "category_name",
                "attribute_id",
                "attribute_name",
                "attribute_group_name",
                "attribute_value_name",
                "attribute_source",
                "is_image_groundable",
            ]
        ],
        step01 / "species_trait_assignments.csv",
    )
    summary = {
        "leaf_categories": int(len(categories)),
        "parent_groups": int(categories["parent_category_name"].nunique()),
        "attributes": int(len(attributes)),
        "train_images": int((images_tbl["split"] == "train").sum()),
        "val_images": int((images_tbl["split"] == "val").sum()),
        "trait_rows": int(len(species_trait_assignments)),
    }
    write_json(summary, step01 / "step01_summary.json")
    print("[1/10] Extract Dog tables")
    print(json.dumps(summary, ensure_ascii=False))
    return categories, attributes, images_tbl, species_trait_assignments


def build_step02(categories: pd.DataFrame, attributes: pd.DataFrame, out_root: Path) -> None:
    step02 = ensure_dir(out_root / "step02_ontology")
    nodes = []
    edges = []
    domain_id = "domain::dog"
    root_id = "supercat::dog"
    nodes.append({"node_id": domain_id, "node_type": "domain", "node_name": "dog"})
    nodes.append({"node_id": root_id, "node_type": "supercategory", "node_name": "dog"})
    edges.append({"src_node_id": domain_id, "dst_node_id": root_id, "edge_type": "has_supercategory"})
    parent_map = {}
    for parent in sorted(categories["parent_category_name"].dropna().astype(str).unique()):
        pid = f"parent::{normalize_text(parent)}"
        parent_map[parent] = pid
        nodes.append({"node_id": pid, "node_type": "parent_category", "node_name": parent})
        edges.append({"src_node_id": root_id, "dst_node_id": pid, "edge_type": "has_parent_category"})
    for rec in categories.to_dict("records"):
        cid = f"leaf::{normalize_text(rec['category_name'])}"
        nodes.append({"node_id": cid, "node_type": "leaf_category", "node_name": rec["category_name"], "category_id": rec["category_id"]})
        edges.append({"src_node_id": parent_map[rec["parent_category_name"]], "dst_node_id": cid, "edge_type": "has_leaf_category"})
    group_map = {}
    for grp in sorted(attributes["supercategory"].dropna().astype(str).unique()):
        gid = f"attrgroup::{normalize_text(grp)}"
        group_map[grp] = gid
        nodes.append({"node_id": gid, "node_type": "attribute_group", "node_name": grp})
        edges.append({"src_node_id": root_id, "dst_node_id": gid, "edge_type": "has_attribute_group"})
    for rec in attributes.to_dict("records"):
        aid = f"attr::{normalize_text(rec['attribute_name'])}"
        nodes.append({"node_id": aid, "node_type": "attribute", "node_name": rec["attribute_name"], "attribute_id": rec["attribute_id"], "is_image_groundable": rec.get("is_image_groundable", 0)})
        edges.append({"src_node_id": group_map[rec["supercategory"]], "dst_node_id": aid, "edge_type": "has_attribute"})
    nodes_df = pd.DataFrame(nodes).drop_duplicates(subset=["node_id"])
    edges_df = pd.DataFrame(edges).drop_duplicates()
    write_csv(nodes_df, step02 / "ontology_nodes.csv")
    write_csv(edges_df, step02 / "ontology_edges.csv")
    summary = {
        "domain_node_id": domain_id,
        "root_supercategory_node_id": root_id,
        "num_parent_groups": int(categories["parent_category_name"].nunique()),
        "num_categories": int(len(categories)),
        "num_attribute_groups": int(attributes["supercategory"].nunique()),
        "num_attributes": int(len(attributes)),
        "num_nodes": int(len(nodes_df)),
        "num_edges": int(len(edges_df)),
    }
    write_json(summary, step02 / "step02_summary.json")
    print("[2/10] Build ontology vocabulary")
    print(json.dumps(summary, ensure_ascii=False))


def build_step03(categories: pd.DataFrame, traits: pd.DataFrame, out_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    step03 = ensure_dir(out_root / "step03_stats")
    parent_sizes = categories.groupby("parent_category_name")["category_id"].nunique().reset_index(name="num_leafs_in_parent")
    leaf_stats = traits.groupby(
        [
            "category_id",
            "category_name",
            "attribute_id",
            "attribute_name",
            "attribute_group_name",
            "attribute_value_name",
            "attribute_source",
            "is_image_groundable",
        ]
    ).size().reset_index(name="support_count")
    merged = traits.merge(categories[["category_id", "parent_category_name"]], on="category_id", how="left")
    parent_stats = merged.groupby(
        [
            "parent_category_name",
            "attribute_id",
            "attribute_name",
            "attribute_group_name",
            "attribute_value_name",
            "attribute_source",
            "is_image_groundable",
        ]
    ).agg(support_leafs=("category_id", "nunique")).reset_index()
    parent_stats = parent_stats.merge(parent_sizes, on="parent_category_name", how="left")
    parent_stats["parent_prevalence"] = parent_stats["support_leafs"] / parent_stats["num_leafs_in_parent"]
    write_csv(parent_stats, step03 / "parent_attribute_stats.csv")
    write_csv(leaf_stats, step03 / "leaf_attribute_stats.csv")
    summary = {
        "num_parent_attribute_rows": int(len(parent_stats)),
        "num_leaf_attribute_rows": int(len(leaf_stats)),
        "num_leafs": int(categories["category_id"].nunique()),
    }
    write_json(summary, step03 / "step03_summary.json")
    print("[3/10] Compute attribute statistics")
    print(json.dumps(summary, ensure_ascii=False))
    return parent_stats, leaf_stats


def build_step04(parent_stats: pd.DataFrame, leaf_stats: pd.DataFrame, out_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    step04 = ensure_dir(out_root / "step04_selection")
    shared = parent_stats[
        (parent_stats["support_leafs"] >= 2)
        & (parent_stats["parent_prevalence"] >= 0.45)
        & ((parent_stats["support_leafs"] / parent_stats["num_leafs_in_parent"]) >= 0.35)
        & (parent_stats["is_image_groundable"] == 0)
    ].copy()
    shared = shared.sort_values(["parent_category_name", "parent_prevalence", "support_leafs"], ascending=[True, False, False])
    shared["rank_in_parent"] = shared.groupby("parent_category_name").cumcount() + 1
    shared = shared[shared["rank_in_parent"] <= 2].copy()
    visual = leaf_stats[(leaf_stats["is_image_groundable"] == 1) & (leaf_stats["support_count"] >= 1)].copy()
    selected_leaves = leaf_stats[["category_id", "category_name"]].drop_duplicates()
    write_csv(shared, step04 / "selected_shared_properties.csv")
    write_csv(visual, step04 / "selected_visual_clues.csv")
    write_csv(selected_leaves, step04 / "selected_leaves.csv")
    summary = {
        "num_parent_categories": int(shared["parent_category_name"].nunique()),
        "num_shared_properties": int(len(shared)),
        "num_selected_leaves": int(selected_leaves["category_id"].nunique()),
        "num_selected_visual_clues": int(len(visual)),
    }
    write_json(summary, step04 / "step04_summary.json")
    print("[4/10] Select reasoning signals")
    print(json.dumps(summary, ensure_ascii=False))
    return shared, visual


def build_step05(categories: pd.DataFrame, images_tbl: pd.DataFrame, shared: pd.DataFrame, visual: pd.DataFrame, out_root: Path) -> tuple[list[dict], pd.DataFrame]:
    step05 = ensure_dir(out_root / "step05_world_model")
    visual = visual.merge(categories[["category_id", "parent_category_name", "category_name"]], on=["category_id", "category_name"], how="left")
    parent_prev = shared[["parent_category_name", "attribute_name", "parent_prevalence"]] if len(shared) else pd.DataFrame(columns=["parent_category_name", "attribute_name", "parent_prevalence"])
    if len(parent_prev):
        visual = visual.merge(parent_prev, on=["parent_category_name", "attribute_name"], how="left")
        visual["parent_prevalence"] = visual["parent_prevalence"].fillna(0.0)
        visual = visual[visual["parent_prevalence"] <= 0.80].copy()

    selected_parents = set(shared["parent_category_name"].unique())
    cats_sel = categories[categories["parent_category_name"].isin(selected_parents)].copy()

    leaf_visual_map = defaultdict(list)
    for rec in visual.sort_values(["category_id", "support_count"], ascending=[True, False]).to_dict("records"):
        if len(leaf_visual_map[int(rec["category_id"])]) < 2:
            leaf_visual_map[int(rec["category_id"])].append({
                "attribute_name": rec["attribute_name"],
                "attribute_node_id": f"attr::{normalize_text(rec['attribute_name'])}",
                "is_image_groundable": 1,
            })

    shared_map = defaultdict(list)
    for rec in shared.to_dict("records"):
        shared_map[rec["parent_category_name"]].append({
            "attribute_name": rec["attribute_name"],
            "attribute_node_id": f"attr::{normalize_text(rec['attribute_name'])}",
            "attribute_group_name": rec["attribute_group_name"],
        })

    parent_worlds = []
    for parent, g in cats_sel.groupby("parent_category_name"):
        leaves = []
        for rec in g.to_dict("records"):
            leaves.append({
                "leaf_node_id": f"leaf::{normalize_text(rec['category_name'])}",
                "leaf_name": rec["category_name"],
                "category_id": int(rec["category_id"]),
                "model_family": rec["category_name"],
                "type_name": parent,
                "visual_clues": leaf_visual_map.get(int(rec["category_id"]), []),
            })
        parent_worlds.append({
            "parent_category_name": parent,
            "root_supercategory_name": "dog",
            "shared_properties": shared_map.get(parent, []),
            "leaves": leaves,
        })

    merged_images = images_tbl.merge(cats_sel[["category_id", "category_name", "parent_category_name"]], on=["category_id", "category_name"], how="inner", suffixes=("", "_cat"))
    species_to_visual = {rec["category_name"]: [x["attribute_name"] for x in leaf_visual_map.get(int(rec["category_id"]), [])] for rec in cats_sel.to_dict("records")}
    bindings = []
    for rec in merged_images.to_dict("records"):
        bbox = []
        vals = [rec.get("bbox_x"), rec.get("bbox_y"), rec.get("bbox_w"), rec.get("bbox_h")]
        good = True
        for v in vals:
            try:
                if pd.isna(v):
                    good = False
            except Exception:
                pass
            if str(v).strip() == "":
                good = False
        if good:
            bbox = vals
        bindings.append({
            "item_id": rec["image_id"],
            "leaf_node_id": f"leaf::{normalize_text(rec['category_name'])}",
            "leaf_name": rec["category_name"],
            "parent_category_name": rec.get("parent_category_name_cat", rec.get("parent_category_name", "")),
            "image_path": rec["image_path"],
            "bbox": json.dumps(bbox),
            "viewpoint_name": "",
            "visual_clue_attribute_names": json.dumps(species_to_visual.get(rec["category_name"], [])),
        })

    bind_df = pd.DataFrame(bindings)
    write_jsonl(parent_worlds, step05 / "parent_worlds.jsonl")
    write_csv(bind_df, step05 / "leaf_instance_bindings.csv")
    summary = {
        "num_nodes": int(len(parent_worlds)),
        "num_edges": int(sum(len(x["leaves"]) for x in parent_worlds)),
        "num_attributes": int(shared["attribute_name"].nunique()),
        "num_rules": int(sum(1 + len(x["leaves"]) + len(x["shared_properties"]) for x in parent_worlds)),
        "num_leaf_instance_bindings": int(len(bind_df)),
    }
    write_json(summary, step05 / "step05_summary.json")
    print("[5/10] Build reasoning world model")
    print(json.dumps(summary, ensure_ascii=False))
    return parent_worlds, bind_df


def build_step06(parent_worlds: list[dict], bind_df: pd.DataFrame, out_root: Path) -> list[dict]:
    step06 = ensure_dir(out_root / "step06_erlou")
    leaf_img_counts = bind_df.groupby("leaf_name")["item_id"].nunique().to_dict()
    erlous = []
    for pw in parent_worlds:
        leaves = [x for x in pw["leaves"] if leaf_img_counts.get(x["leaf_name"], 0) >= 8]
        if len(leaves) < 3:
            continue
        leaves = leaves[:8]
        clue_counter = Counter()
        for leaf in leaves:
            for c in leaf.get("visual_clues", []):
                if c.get("attribute_name"):
                    clue_counter[c["attribute_name"]] += 1
        anchor = clue_counter.most_common(1)[0][0] if clue_counter else ""
        erlous.append({
            "erlou_id": f"erlou::{normalize_text(pw['parent_category_name'])}",
            "domain": "dog",
            "parent_category_name": pw["parent_category_name"],
            "root_supercategory_name": pw["root_supercategory_name"],
            "local_group_name": pw["parent_category_name"],
            "anchor_visual_clue": anchor,
            "shared_properties": pw.get("shared_properties", []),
            "leaves": leaves,
        })
    write_jsonl(erlous, step06 / "erlous.jsonl")
    summary = {"num_erlous": int(len(erlous))}
    write_json(summary, step06 / "step06_summary.json")
    print("[6/10] Build local units")
    print(json.dumps(summary, ensure_ascii=False))
    return erlous


def build_step07(erlous: list[dict], bind_df: pd.DataFrame, seed: int, out_root: Path) -> list[dict]:
    step07 = ensure_dir(out_root / "step07_episodes")
    rng = make_rng(seed)
    by_leaf = defaultdict(list)
    for rec in bind_df.to_dict("records"):
        rec["bbox"] = safe_json_loads(rec["bbox"], [])
        rec["visual_clue_attribute_names"] = safe_json_loads(rec["visual_clue_attribute_names"], [])
        by_leaf[rec["leaf_node_id"]].append(rec)

    episodes = []
    rows = []
    for erlou in erlous:
        leaves = [l for l in erlou["leaves"] if len(by_leaf.get(l["leaf_node_id"], [])) >= 2]
        if len(leaves) < 3:
            continue

        leaf_name_norms = {normalize_text(x["leaf_name"]) for x in leaves}
        shared_names = []
        for x in erlou.get("shared_properties", []):
            s = str(x.get("attribute_name", "")).strip()
            if s and normalize_text(s) not in leaf_name_norms:
                shared_names.append(s)
        anchor_visual_clue = str(erlou.get("anchor_visual_clue", "")).strip()

        for epi_idx in range(22):
            chosen = sample_without_replacement(leaves, 3, rng)
            support_leaves = chosen[:2]
            query_leaves = chosen[2:]
            used = set()
            support_cases = []
            query_cases = []
            chosen_shared = shared_names[:2]

            for leaf in support_leaves:
                item = choose_item(by_leaf[leaf["leaf_node_id"]], used, rng)
                used.add(item["item_id"])
                support_cases.append({
                    "item_id": item["item_id"],
                    "image_path": item["image_path"],
                    "bbox": item["bbox"],
                    "visible_text_facts": [f"This item belongs to {erlou['parent_category_name']}."] + [f"This item has {sp}." for sp in chosen_shared[:1]],
                    "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                    "gold_leaf": leaf["leaf_name"],
                    "gold_parent": erlou["parent_category_name"],
                    "model_family": leaf["model_family"],
                    "viewpoint_name": "",
                })

            for leaf in query_leaves:
                item = choose_item(by_leaf[leaf["leaf_node_id"]], used, rng)
                used.add(item["item_id"])
                query_cases.append({
                    "item_id": item["item_id"],
                    "image_path": item["image_path"],
                    "bbox": item["bbox"],
                    "visible_text_facts": [f"This item belongs to the same local world as the support cases.", f"This item belongs to {erlou['parent_category_name']}."] + [f"This item has {sp}." for sp in chosen_shared[:1]],
                    "hidden_visual_clue_attributes": item["visual_clue_attribute_names"],
                    "gold_leaf": leaf["leaf_name"],
                    "gold_parent": erlou["parent_category_name"],
                    "model_family": leaf["model_family"],
                    "viewpoint_name": "",
                })

            world_model_text = " ".join(
                [f"All {erlou['parent_category_name']} are dog."]
                + [f"{leaf['leaf_name']} belongs to {erlou['parent_category_name']}." for leaf in leaves]
                + ([f"{support_leaves[0]['leaf_name']} is associated with {anchor_visual_clue}."] if anchor_visual_clue else [])
            )

            ep = {
                "episode_id": f"{erlou['erlou_id']}::epi::{epi_idx}",
                "world_model_id": erlou["erlou_id"],
                "domain": erlou["domain"],
                "parent_category_name": erlou["parent_category_name"],
                "world_model_text": world_model_text,
                "world_model_structured": {
                    "root_supercategory_name": erlou["root_supercategory_name"],
                    "parent_category_name": erlou["parent_category_name"],
                    "local_group_name": erlou["local_group_name"],
                    "anchor_visual_clue": anchor_visual_clue,
                    "shared_property_hypotheses": shared_names,
                    "leaves": [{"leaf_name": x["leaf_name"], "model_family": x["model_family"], "type_name": x.get("type_name", "")} for x in leaves],
                },
                "support_cases": support_cases,
                "query_cases": query_cases,
                "multimodal_pattern": "text_missing_visual_clue_attribute",
            }
            episodes.append(ep)
            rows.append({
                "episode_id": ep["episode_id"],
                "parent_category_name": erlou["parent_category_name"],
                "num_support": len(support_cases),
                "num_query": len(query_cases),
                "num_shared_properties": len(shared_names),
                "num_leaves": len(leaves),
            })

    write_jsonl(episodes, step07 / "episodes.jsonl")
    write_csv(pd.DataFrame(rows), step07 / "episode_summary.csv")
    summary = {"num_episodes": int(len(episodes))}
    write_json(summary, step07 / "step07_summary.json")
    print("[7/10] Sample base episodes")
    print(json.dumps(summary, ensure_ascii=False))
    return episodes


def build_step08(episodes: list[dict], out_root: Path) -> list[dict]:
    step08 = ensure_dir(out_root / "step08_instantiated")
    instantiated = []
    counter = 1
    for ep in episodes:
        support = []
        query = []
        obs_parts = []
        for case in ep["support_cases"]:
            ent = f"Entity{counter:04d}"
            counter += 1
            c = dict(case)
            c["entity_name"] = ent
            c["visible_text_facts_named"] = [x.replace("This item", ent) for x in c["visible_text_facts"]]
            obs_parts.extend(c["visible_text_facts_named"])
            support.append(c)
        for case in ep["query_cases"]:
            ent = f"Entity{counter:04d}"
            counter += 1
            c = dict(case)
            c["entity_name"] = ent
            c["visible_text_facts_named"] = [x.replace("This item", ent) for x in c["visible_text_facts"]]
            obs_parts.extend(c["visible_text_facts_named"])
            query.append(c)
        ep2 = dict(ep)
        ep2["support_cases"] = support
        ep2["query_cases"] = query
        ep2["observation_text"] = " ".join(obs_parts)
        ep2["observation_structured"] = {"support_cases": support, "query_cases": query}
        instantiated.append(ep2)
    write_jsonl(instantiated, step08 / "instantiated_episodes.jsonl")
    summary = {"num_instantiated_episodes": int(len(instantiated))}
    write_json(summary, step08 / "step08_summary.json")
    print("[8/10] Instantiate local worlds")
    print(json.dumps(summary, ensure_ascii=False))
    return instantiated


def build_step09(instantiated: list[dict], seed: int, out_root: Path) -> list[dict]:
    step09 = ensure_dir(out_root / "step09_tasks")
    rng = make_rng(seed)
    all_shared = []
    for ep in instantiated:
        for sp in ep.get("world_model_structured", {}).get("shared_property_hypotheses", []):
            all_shared.append((ep["parent_category_name"], sp))
    all_shared = list(dict.fromkeys(all_shared))

    stage_a = []
    stage_b = []
    stage_c = []
    combined = []

    for ep in instantiated:
        parent = ep["parent_category_name"]
        leaves = [x["leaf_name"] for x in ep["world_model_structured"]["leaves"]]
        shared_props = ep["world_model_structured"].get("shared_property_hypotheses", [])
        support_cases = ep["support_cases"]
        query_cases = ep["query_cases"]
        distractors = [f"Members of {p} tend to have {sp}." for p, sp in all_shared if p != parent][: max(2, len(shared_props))]

        cand_a = []
        gold_a = []
        for case in support_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand_a.append(f"{ent} is {leaf}.")
            gold_a.append(f"{ent} is {case['gold_leaf']}.")
        cand_a = list(dict.fromkeys(cand_a))
        stage_a.append({
            "sample_id": f"{ep['episode_id']}::stage_a",
            "episode_id": ep["episode_id"],
            "stage": "stage_a",
            "parent_category_name": parent,
            "world_model_text": ep["world_model_text"],
            "observation_text": ep["observation_text"],
            "observation_structured": ep["observation_structured"],
            "support_image_inputs": [{"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]} for x in support_cases],
            "query_image_inputs": [],
            "requires_image": True,
            "candidate_hypotheses": cand_a,
            "gold_hypotheses": gold_a,
            "gold_indices": [cand_a.index(x) for x in gold_a],
        })

        cand_b = list(dict.fromkeys([f"Members of {parent} tend to have {sp}." for sp in shared_props] + distractors))
        gold_b = [f"Members of {parent} tend to have {sp}." for sp in shared_props]
        stage_b.append({
            "sample_id": f"{ep['episode_id']}::stage_b",
            "episode_id": ep["episode_id"],
            "stage": "stage_b",
            "parent_category_name": parent,
            "world_model_text": ep["world_model_text"],
            "observation_text": ep["observation_text"],
            "observation_structured": ep["observation_structured"],
            "support_image_inputs": [{"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]} for x in support_cases],
            "query_image_inputs": [],
            "requires_image": True,
            "candidate_hypotheses": cand_b,
            "gold_hypotheses": gold_b,
            "gold_indices": [cand_b.index(x) for x in gold_b],
        })

        cand_c = []
        gold_c = []
        for case in query_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand_c.append(f"{ent} is {leaf}.")
            gold_c.append(f"{ent} is {case['gold_leaf']}.")
        cand_c = list(dict.fromkeys(cand_c))
        stage_c.append({
            "sample_id": f"{ep['episode_id']}::stage_c",
            "episode_id": ep["episode_id"],
            "stage": "stage_c",
            "parent_category_name": parent,
            "world_model_text": ep["world_model_text"],
            "observation_text": ep["observation_text"],
            "observation_structured": ep["observation_structured"],
            "support_image_inputs": [{"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]} for x in support_cases],
            "query_image_inputs": [{"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]} for x in query_cases],
            "requires_image": True,
            "candidate_hypotheses": cand_c,
            "gold_hypotheses": gold_c,
            "gold_indices": [cand_c.index(x) for x in gold_c],
        })

        cand = []
        gold = []
        for case in support_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand.append(f"{ent} is {leaf}.")
            gold.append(f"{ent} is {case['gold_leaf']}.")
        for sp in shared_props:
            cand.append(f"Members of {parent} tend to have {sp}.")
            gold.append(f"Members of {parent} tend to have {sp}.")
        cand.extend(distractors[:2])
        for case in query_cases:
            ent = case["entity_name"]
            for leaf in leaves:
                cand.append(f"{ent} is {leaf}.")
            gold.append(f"{ent} is {case['gold_leaf']}.")
        cand = list(dict.fromkeys(cand))
        rng.shuffle(cand)
        combined.append({
            "sample_id": f"{ep['episode_id']}::combined",
            "episode_id": ep["episode_id"],
            "stage": "combined",
            "parent_category_name": parent,
            "world_model_text": ep["world_model_text"],
            "world_model_structured": ep["world_model_structured"],
            "observation_text": ep["observation_text"],
            "observation_structured": ep["observation_structured"],
            "support_image_inputs": [{"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]} for x in support_cases],
            "query_image_inputs": [{"entity_name": x["entity_name"], "item_id": x["item_id"], "image_path": x["image_path"], "bbox": x["bbox"]} for x in query_cases],
            "requires_image": True,
            "candidate_hypotheses": cand,
            "gold_hypotheses": gold,
            "gold_indices": [cand.index(x) for x in gold],
        })

    write_jsonl(stage_a, step09 / "stage_a_hypothesis_tasks.jsonl")
    write_jsonl(stage_b, step09 / "stage_b_hypothesis_tasks.jsonl")
    write_jsonl(stage_c, step09 / "stage_c_hypothesis_tasks.jsonl")
    write_jsonl(combined, step09 / "combined_hypothesis_tasks.jsonl")
    summary = {
        "num_stage_a": len(stage_a),
        "num_stage_b": len(stage_b),
        "num_stage_c": len(stage_c),
        "num_combined": len(combined),
    }
    write_json(summary, step09 / "step09_summary.json")
    print("[9/10] Generate multimodal hypothesis tasks")
    print(json.dumps(summary, ensure_ascii=False))
    return combined


def build_step10(combined: list[dict], out_root: Path) -> None:
    step10 = ensure_dir(out_root / "step10_audit")
    text_leak_ids = []
    image_attr_leak_ids = []
    missing_image_ids = []
    bad_gold_ids = []
    for rec in combined:
        obs = normalize_text(rec.get("observation_text", ""))
        if rec.get("requires_image") and (not rec.get("support_image_inputs") or not rec.get("query_image_inputs")):
            missing_image_ids.append(rec["sample_id"])

        for hyp in rec.get("gold_hypotheses", []):
            if " is " in hyp:
                leaf = hyp.split(" is ", 1)[1].rstrip(".")
                if normalize_text(leaf) in obs:
                    text_leak_ids.append(rec["sample_id"])
                    break

        hidden = []
        for c in rec.get("observation_structured", {}).get("support_cases", []) + rec.get("observation_structured", {}).get("query_cases", []):
            hidden.extend(c.get("hidden_visual_clue_attributes", []))
        for attr in hidden:
            if normalize_text(attr) and normalize_text(attr) in obs:
                image_attr_leak_ids.append(rec["sample_id"])
                break

        cands = rec.get("candidate_hypotheses", [])
        gold = rec.get("gold_hypotheses", [])
        idxs = rec.get("gold_indices", [])
        try:
            ok = all(cands[i] == g for i, g in zip(idxs, gold))
        except Exception:
            ok = False
        if not ok:
            bad_gold_ids.append(rec["sample_id"])

    write_json(text_leak_ids, step10 / "text_leak_sample_ids.json")
    write_json(image_attr_leak_ids, step10 / "image_attr_leak_sample_ids.json")
    write_json(missing_image_ids, step10 / "missing_image_sample_ids.json")
    write_json(bad_gold_ids, step10 / "bad_gold_alignment_sample_ids.json")

    summary = {
        "num_samples": len(combined),
        "num_text_leaks": len(text_leak_ids),
        "num_image_attr_name_leaks": len(image_attr_leak_ids),
        "num_requires_image_missing_inputs": len(missing_image_ids),
        "num_bad_gold_alignment": len(bad_gold_ids),
    }
    write_json(summary, step10 / "step10_summary.json")
    print("[10/10] Audit dataset quality")
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stanford-images-root", required=True)
    parser.add_argument("--stanford-annotations-root", required=True)
    parser.add_argument("--oxford-images-root", required=True)
    parser.add_argument("--oxford-annotations-root", required=True)
    parser.add_argument("--akc-csv", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=20260424)
    args = parser.parse_args()

    out_root = ensure_dir(args.output_root)
    images, akc = build_step00(args, out_root)
    categories, attributes, images_tbl, traits = build_step01(images, out_root)
    build_step02(categories, attributes, out_root)
    parent_stats, leaf_stats = build_step03(categories, traits, out_root)
    shared, visual = build_step04(parent_stats, leaf_stats, out_root)
    parent_worlds, bind_df = build_step05(categories, images_tbl, shared, visual, out_root)
    erlous = build_step06(parent_worlds, bind_df, out_root)
    episodes = build_step07(erlous, bind_df, args.seed, out_root)
    instantiated = build_step08(episodes, out_root)
    combined = build_step09(instantiated, args.seed, out_root)
    build_step10(combined, out_root)
    print(f"Done. Outputs written to: {out_root}")


if __name__ == "__main__":
    main()
