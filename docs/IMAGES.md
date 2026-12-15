# Rebuilding the image folder

MATI does not redistribute images. The records refer to `image/<file>.jpg`, and `data/image_manifest.jsonl` lists
for every image:
- the source dataset;
- the path inside the official package (`source_path`);
- the SHA-256 of the original file.

`scripts/rebuild_images.py` copies (or links) each file from the datasets you have downloaded into `image/`. It
checks every file against the manifest and never changes the source files.

## 1. Download the source datasets

Download each dataset from its official site under its own terms. MATI-Full uses 18,767 images from 12 datasets;
MATI-1K uses 2,320 of them.

| `--source` key | Official name | Official page | Folder to pass as `--source` | Terms of use |
|---|---|---|---|---|
| `aircraft` | FGVC-Aircraft (fgvc-aircraft-2013b) | https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/ | `fgvc-aircraft-2013b/` (contains `data/images/`) | non-commercial research use; see the official page |
| `butterfly200` | Butterfly-200 | https://cse.sysu.edu.cn/hcp/node/145 | the folder that contains `images_small/` | no license stated; see the official page |
| `car1000` | Car-1000 | https://github.com/toggle1995/Car-1000 | the folder that contains `all_images/` | no license stated; see the official page |
| `compcars` | CompCars (web-nature data) | http://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/ | the folder that contains `image/` | non-commercial research use; agreement on the official page |
| `cub` | CUB-200-2011 | https://www.vision.caltech.edu/datasets/cub_200_2011/ | `CUB_200_2011/` (contains `images/`) | non-commercial research use; see the official page |
| `oxford_pet` | Oxford-IIIT Pet | https://www.robots.ox.ac.uk/~vgg/data/pets/ | the folder that contains `images/` | see the official page (images from Flickr and other sites) |
| `stanford_dogs` | Stanford Dogs | http://vision.stanford.edu/aditya86/ImageNetDogs/ | the folder that contains `Images/` | ImageNet terms of access (non-commercial research) |
| `fashionpedia` | Fashionpedia | https://fashionpedia.github.io/home/ | the folder(s) in which the paths `train/...` and `test/...` exist; give one `--source` per folder if they are in different places | annotations CC BY 4.0; images keep their own licenses |
| `fishvista` | Fish-Vista | https://huggingface.co/datasets/imageomics/fish-vista | the folder that contains `Images/` | per-image Creative Commons licenses; see the dataset card |
| `leafsnap` | Leafsnap | http://leafsnap.com/dataset/ | `leafsnap-dataset/` (contains `dataset/`) | no license stated; see the official page |
| `nabirds` | NABirds | https://dl.allaboutbirds.org/nabirds | the folder that contains `images/` | non-commercial research use; terms on the download page |
| `plantnet300k` | Pl@ntNet-300K | https://zenodo.org/records/5645731 | the folder that contains `images/` | per-image Creative Commons licenses; see the record |

**Notes**
- `python scripts/rebuild_images.py --list-sources` prints the folders and path roots. If a dataset is distributed
  in a different layout, pass the folder in which the manifest's `source_path` values exist.
- The terms on each dataset's official page apply.
- For the license summary used in the paper (Table 5), see `docs/sources.md`.

## 2. Rebuild

From the repository root:

```bash
# keys and the way each dataset's paths begin
python scripts/rebuild_images.py --list-sources

# check the downloads without writing anything
python scripts/rebuild_images.py --check-only \
    --source aircraft=/path/to/fgvc-aircraft-2013b --source cub=/path/to/CUB_200_2011 ...

# rebuild image/ (all 18,767 images); add --subset MATI-1K for the 2,320 images of MATI-1K
python scripts/rebuild_images.py \
    --source aircraft=/path/to/fgvc-aircraft-2013b \
    --source butterfly200=/path/to/Butterfly200 \
    --source car1000=/path/to/Car-1000 \
    --source compcars=/path/to/CompCars \
    --source cub=/path/to/CUB_200_2011 \
    --source oxford_pet=/path/to/oxford-iiit-pet \
    --source stanford_dogs=/path/to/stanford-dogs \
    --source fashionpedia=/path/to/fashionpedia \
    --source fishvista=/path/to/fish-vista \
    --source leafsnap=/path/to/leafsnap-dataset \
    --source nabirds=/path/to/nabirds \
    --source plantnet300k=/path/to/plantnet_300K
```

The folder names above are examples. Each `--source` must point to the folder in which that dataset's `source_path`
values exist, as described in the table.

**Options**
- `--sources-file FILE`: give the folders as a JSON object (`{"cub": "/path", ...}`) instead of `--source` flags.
- `--mode symlink` or `--mode hardlink`: link the files instead of copying them.
- `--only KEY`: rebuild a single dataset.
- `--out DIR`: write somewhere other than `image/`.
- `--report FILE`: write a JSON report.

**Behavior**
- A file is accepted only if its SHA-256 matches the manifest.
- Files already present and correct are left alone, so the script can be rerun.
- Exit code 0 means every requested image is in place. Exit code 1 lists what is missing or does not match.

## 3. Use the images

```bash
python evaluation/prepare_prompts.py --image-root image --output outputs/mati1k_requests.jsonl
```

**Never show a file name or path to a model:** some file names contain the class label. The prompts refer to images
only as "Image 1", "Image 2", and so on.

`image/` is listed in `.gitignore`, so the rebuilt images are not committed by accident.
