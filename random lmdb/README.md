# LMDB Dataset README

## What is in this repo?
- [`colearning_dataset.py`](colearning_dataset.py)
  - Builds an index of synchronized **RGB + Depth + Lowlight** samples from the original on-disk dataset layout
  - Supports **random SH angle selection** (reproducible) where the **same** `sh#` angle is used for **bright / dim / dark / very-dark** versions of the same base image
- [`prepare_lmdb.py`](prepare_lmdb.py)
  - Converts the on-disk dataset (lots of small `.jpg` / `.npy` files) into two LMDBs:
    - `train.lmdb`
    - `val.lmdb`
  - Writes each sample as a pickled dictionary (JPEG-compressed RGB/Lowlight + float32 Depth)


## What is the LMDB dataset?
This LMDB dataset is a **packed version** of our co-learning data, built to improve training I/O speed by avoiding millions of tiny file reads.

We needed to create this format due to Google Colab not being able to import the giant dataset .zips.

Each LMDB entry corresponds to **one illumination condition** for a given base image:
- RGB (normal lighting, from UMDFaces)
- Depth (from the depth .npy)
- Lowlight (synthetic lighting, from DPR)
- Identity label (subject ID mapped to 0..N-1)
- Illumination class (bright/dim/dark/very-dark mapped to 0, 1, 2, 3)

Even though RGB + Depth are the “same base image” across the 4 illumination conditions, the current LMDB format stores RGB + Depth **once per entry** (so those bytes are duplicated 4× per base image).


## Source dataset layout (on disk)
This is the directory structure that [`colearning_dataset.py`](colearning_dataset.py) expects:

```
<data_root>/
├── RGB/{subject_id}/{image_id}.jpg
├── Depth/{subject_id}/{subject_id}_{image_id}.npy
└── Lowlight/{condition}/{subject_id}/{subject_id}_{image_id}_sh{angle}.jpg
```

Where:
- `condition` is one of:
  - `bright`
  - `dim`
  - `dark`
  - `very-dark`

Notes:
- Depth can be split across multiple folders/parts (multiple “depth roots” are supported).
- Lowlight angle is controlled by `lowlight_angle`:
  - `"random"` → choose one random `sh0..sh5` per `(subject_id, image_id)`, shared across all conditions
  - `"sh3"` (or any single angle) → fixed
  - list (e.g. `["sh0", "sh3"]`) → enumerate a subset
  - `use_all_angles=True` → enumerate `sh0..sh9`


## Train/Val split
The split is performed at the **identity level**:
- A random permutation of subject folders is created from the seed
- The first val_split fraction goes to validation, the rest to training

This prevents identity leakage between train/val.


## LMDB output layout
When [`prepare_lmdb.py`](prepare_lmdb.py) runs, it creates:

```
<output_dir>/
├── train.lmdb/
│   ├── data.mdb
│   └── lock.mdb
├── val.lmdb/
│   ├── data.mdb
│   └── lock.mdb
├── train_metadata.pkl
└── val_metadata.pkl
```

### Keys
Sample keys are **8-digit zero-padded integers** as ASCII bytes:

b"00000000", b"00000001", ...

### Values
Each sample value is a **pickled dict** with:

- `rgb` (bytes): JPEG-encoded RGB image (stored as bytes)
- `lowlight` (bytes): JPEG-encoded lowlight image (stored as bytes)
- `depth` (bytes): raw float32 bytes for the normalized depth map
- `depth_shape` (tuple): always `(112, 112)`
- `label` (int): identity index after remapping
- `illum_class` (int): illumination class ID

Illumination class IDs (current mapping):
- `0` → bright
- `1` → dim
- `2` → dark
- `3` → very-dark

## How the random SH angle works
When lowlight_angle="random":
- For each (subject_id, image_id) pair, we choose one sh# in sh0..sh6
- That same sh# is used for **all 4 illumination conditions**

So for one base image (same RGB+Depth), the lowlight paths look like:

```
Lowlight/bright/{subject}/{subject}_{image}_shK.jpg
Lowlight/dim/{subject}/{subject}_{image}_shK.jpg
Lowlight/dark/{subject}/{subject}_{image}_shK.jpg
Lowlight/very-dark/{subject}/{subject}_{image}_shK.jpg
```

Only the **lighting level** changes, not the SH angle.
