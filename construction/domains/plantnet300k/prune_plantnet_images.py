#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Iterable


def iter_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_image_paths_from_task_record(rec: dict) -> set[str]:
    paths: set[str] = set()
    for field in ['support_image_inputs', 'query_image_inputs']:
        for item in rec.get(field, []) or []:
            p = item.get('image_path')
            if p:
                paths.add(str(p))
    obs = rec.get('observation_structured')
    if isinstance(obs, dict):
        p = obs.get('image_path')
        if p:
            paths.add(str(p))
    return paths


def extract_image_paths_from_episodes(root: Path) -> set[str]:
    """Fallback: use instantiated episodes if final tasks are unavailable."""
    paths: set[str] = set()
    ep_path = root / 'step08_instantiated' / 'instantiated_episodes.jsonl'
    if not ep_path.exists():
        return paths
    for rec in iter_jsonl(ep_path):
        obs_list = rec.get('observations_structured') or []
        for obs in obs_list:
            p = obs.get('image_path')
            if p:
                paths.add(str(p))
    return paths


def collect_used_image_paths(processed_root: Path, stage: str = 'combined') -> set[str]:
    task_dir = processed_root / 'step09_tasks'
    stage_to_file = {
        'combined': task_dir / 'combined_hypothesis_tasks.jsonl',
        'a': task_dir / 'stage_a_samples.jsonl',
        'b': task_dir / 'stage_b_samples.jsonl',
        'c': task_dir / 'stage_c_samples.jsonl',
        'all_stages': None,
    }
    if stage not in stage_to_file:
        raise ValueError(f'Unsupported stage: {stage}')

    paths: set[str] = set()

    if stage == 'all_stages':
        files = [
            task_dir / 'combined_hypothesis_tasks.jsonl',
            task_dir / 'stage_a_samples.jsonl',
            task_dir / 'stage_b_samples.jsonl',
            task_dir / 'stage_c_samples.jsonl',
        ]
    else:
        files = [stage_to_file[stage]]

    for fp in files:
        if fp is None or not fp.exists():
            continue
        for rec in iter_jsonl(fp):
            paths |= extract_image_paths_from_task_record(rec)

    if not paths:
        paths = extract_image_paths_from_episodes(processed_root)

    return paths


def collect_species_groups_from_paths(paths: Iterable[str], images_root: Path) -> set[Path]:
    groups: set[Path] = set()
    img_root_resolved = images_root.resolve()
    for p in paths:
        try:
            rp = Path(p).resolve()
            rel = rp.relative_to(img_root_resolved)
        except Exception:
            continue
        # Expect images/<split>/<species_id>/<hash>.jpg beneath images_root
        parts = rel.parts
        if len(parts) >= 2:
            groups.add(img_root_resolved / parts[0] / parts[1])
    return groups


def safe_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'copy':
        shutil.copy2(src, dst)
    elif mode == 'symlink':
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)
    else:
        raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser(description='Keep only images used by the generated benchmark tasks.')
    parser.add_argument('--processed-root', required=True, help='Processed benchmark root, e.g. .../plantnet300k_processed_mm_v1')
    parser.add_argument('--images-root', required=True, help='Original image root, e.g. .../plantnet_300k_v2/images')
    parser.add_argument('--output-root', required=True, help='Output directory for pruned image set')
    parser.add_argument('--stage', default='combined', choices=['combined', 'a', 'b', 'c', 'all_stages'], help='Which final task file(s) to scan')
    parser.add_argument('--keep-mode', default='files', choices=['files', 'groups'], help='Keep exact image files or whole species groups/folders')
    parser.add_argument('--link-mode', default='symlink', choices=['copy', 'symlink'], help='Copy files/folders or create symlinks')
    parser.add_argument('--write-manifest', action='store_true', help='Also write a manifest of kept paths')
    args = parser.parse_args()

    processed_root = Path(args.processed_root)
    images_root = Path(args.images_root).resolve()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    used_paths = collect_used_image_paths(processed_root, stage=args.stage)
    if not used_paths:
        raise FileNotFoundError('No used image paths were found in final tasks or instantiated episodes.')

    kept_files = 0
    kept_groups = 0
    manifest_lines: list[str] = []

    if args.keep_mode == 'files':
        for p in sorted(used_paths):
            src = Path(p).resolve()
            if not src.exists():
                continue
            try:
                rel = src.relative_to(images_root)
            except Exception:
                # If image_path is absolute but outside images_root, keep relative fallback by basename only.
                rel = Path(src.name)
            dst = output_root / rel
            safe_copy(src, dst, args.link_mode)
            kept_files += 1
            manifest_lines.append(str(src))
    else:
        groups = collect_species_groups_from_paths(used_paths, images_root)
        for group_src in sorted(groups):
            if not group_src.exists():
                continue
            rel = group_src.relative_to(images_root)
            group_dst = output_root / rel
            group_dst.parent.mkdir(parents=True, exist_ok=True)
            if args.link_mode == 'copy':
                if group_dst.exists():
                    shutil.rmtree(group_dst)
                shutil.copytree(group_src, group_dst)
            else:
                if group_dst.exists() or group_dst.is_symlink():
                    if group_dst.is_symlink() or group_dst.is_file():
                        group_dst.unlink()
                    else:
                        shutil.rmtree(group_dst)
                os.symlink(group_src, group_dst)
            kept_groups += 1
            manifest_lines.append(str(group_src))

    if args.write_manifest:
        manifest_path = output_root / 'kept_paths_manifest.txt'
        manifest_path.write_text('\n'.join(manifest_lines), encoding='utf-8')

    summary = {
        'processed_root': str(processed_root),
        'images_root': str(images_root),
        'output_root': str(output_root),
        'stage': args.stage,
        'keep_mode': args.keep_mode,
        'link_mode': args.link_mode,
        'num_used_image_paths_found': len(used_paths),
        'num_files_kept': kept_files,
        'num_groups_kept': kept_groups,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
