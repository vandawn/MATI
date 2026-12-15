
from __future__ import annotations

import argparse
import pandas as pd
from common_utils import write_csv

DEFAULT_ALIASES = [
    ('Barn Owl', 'American Barn Owl'),
    ('Cattle Egret', 'Western Cattle Egret'),
    ('Dark-eyed Junco', 'Dark-eyed Junco'),
    ('Dark-eyed Junco (Oregon)', 'Dark-eyed Junco'),
    ('Dark-eyed Junco (Pink-sided)', 'Dark-eyed Junco'),
    ('Dark-eyed Junco (Slate-colored)', 'Dark-eyed Junco'),
    ('Dark-eyed Junco (White-winged)', 'Dark-eyed Junco'),
    ('Fox Sparrow', 'Fox Sparrow'),
    ('Fox Sparrow (Red)', 'Fox Sparrow'),
    ('Fox Sparrow (Sooty)', 'Fox Sparrow'),
    ('Fox Sparrow (Thick-billed/Slate-colored)', 'Fox Sparrow'),
    ('Gray Jay', 'Canada Jay'),
    ('Herring Gull', 'American Herring Gull'),
    ('House Wren', 'Northern House Wren'),
    ('Northern Flicker (Red-shafted)', 'Northern Flicker'),
    ('Northern Flicker (Yellow-shafted)', 'Northern Flicker'),
    ('Pacific-slope Flycatcher', 'Western Flycatcher'),
    ('Cordilleran Flycatcher', 'Western Flycatcher'),
    ('Red-tailed Hawk (Dark morph)', 'Red-tailed Hawk'),
    ('Reddish Egret (Dark morph)', 'Reddish Egret'),
    ('Reddish Egret (White morph)', 'Reddish Egret'),
    ('Rough-legged Hawk (Dark morph)', 'Rough-legged Hawk'),
    ('Rough-legged Hawk (Light morph)', 'Rough-legged Hawk'),
    ('Snow Goose (Blue morph)', 'Snow Goose'),
    ('Snow Goose (White morph)', 'Snow Goose'),
    ("Swainson's Hawk (Dark morph )", "Swainson's Hawk"),
    ("Swainson's Hawk (Light morph )", "Swainson's Hawk"),
    ('White-throated Sparrow (White-striped)', 'White-throated Sparrow'),
    ('Yellow Warbler', 'American Yellow Warbler'),
]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-csv', required=True)
    args = parser.parse_args()
    df = pd.DataFrame(DEFAULT_ALIASES, columns=['nabirds_name', 'external_common_name'])
    write_csv(df, args.output_csv)
    print({'num_rows': int(len(df)), 'output_csv': args.output_csv})

if __name__ == '__main__':
    main()
