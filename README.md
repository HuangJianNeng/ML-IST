# ML-IST

**ML-IST** builds an inner sphere tree (IST) from a triangle mesh for collision detection. Given an OBJ file, the model uses a signed distance field (SDF) to predict sphere centers and radii. A native tree builder then groups the spheres into a hierarchy.

This repository accompanies *Fast Construction of Inner Sphere Trees Using Machine Learning*.

> **Before you start**  
> You can prepare meshes without model weights. Fine-tuning requires an existing set of four weight files. Prediction and evaluation also require a Windows DLL. See [Required runtime files](#required-runtime-files) for the exact filenames.

## Highlights

- Predict an IST directly from one OBJ file with a budget of 64, 128, 256, or 512 leaf spheres.
- Compute signed distances on the GPU or with multiple CPU threads.
- Fine-tune the sphere correction modules while keeping the encoder and prediction head fixed.
- Compare ML-IST with a greedy IST on the same test meshes and voxel grids.
- Export tree arrays, per-model metrics, and side-by-side images.

## Repository Structure

The [Python script](ml_ist.py) contains all five commands. The layout below shows where to place the runtime files when using the default paths.

```text
ML-IST/
├── ml_ist.py
├── README.md
├── LICENSE
├── .gitignore
├── cpp/
│   ├── review_fast.dll         # Tree construction for predict and test
│   └── istbench_fast.dll       # Additional library for test --compare-ist
├── initial_weights/            # Starting weights for train
└── weights/                    # Inference weights for predict and test
```

### Required runtime files

Supply the files for the commands you plan to run. The script does not download weights or build the DLLs.

| Command | Model weights | Native libraries in `cpp/` |
|---|---|---|
| `prepare` | None | None |
| `train` | Initial weights | None |
| `predict`, `test` | Inference weights | `review_fast.dll` |
| `test --compare-ist` | Inference weights | `review_fast.dll` and `istbench_fast.dll` |
| `plot` | None | None |

Each weight directory must contain a compatible set of all four files.

```text
encoder.pt
calibrated.pt
contact.pt
compact_balanced_fused.pt
```

Pass a **directory** to `--weights`. The script resolves its default weight directories and `cpp/` relative to `ml_ist.py`. Paths supplied on the command line are relative to the current working directory unless absolute.

## Installation

The full workflow targets **64-bit Windows** with an NVIDIA GPU. The example below uses Python 3.11, an installed CUDA 13.x Toolkit, and a compatible NVIDIA driver. Run the commands from the repository root in Anaconda Prompt or Windows Command Prompt.

```bat
conda create -n ml-ist python=3.11 pip -y
conda activate ml-ist
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install "cupy-cuda13x>=14,<15" warp-lang numpy trimesh scipy Pillow
```

For a different CUDA toolkit, choose matching [PyTorch](https://pytorch.org/get-started/previous-versions/) and [CuPy](https://docs.cupy.dev/en/stable/install.html) packages. ML-IST uses [CuPy's external stream interface](https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html) to launch kernels on the current PyTorch stream. Check that both packages support this operation.

```bat
python -c "import torch, cupy as cp; print(torch.cuda.get_device_name(0)); print(cp.cuda.Stream.from_external(torch.cuda.current_stream()))"
python ml_ist.py --help
```

The script imports PyTorch, CuPy, NVIDIA Warp, NumPy, and trimesh at startup. `plot` also uses Pillow and the Arial font (`arial.ttf`).

## Configuration and Reproducibility

| Option | Default | Applies to | Meaning |
|---|---|---|---|
| `--k` | `256` | `train`, `test`, `predict` | Target number of leaf spheres. The script discards predictions with nonpositive radii, so the final count can be lower. |
| `--backend` | `gpu` | `prepare`, `predict` | Select `gpu` or `cpu` for voxelization. Training and inference still require CUDA. |
| `--workers` | Up to 8 CPU threads | `prepare`, `predict` | Number of threads for CPU voxelization. Defaults to the smaller of 8 and the available CPU count. |
| `--epochs` | `2` | `train` | Number of passes over the training split. |
| `--blend` | `0.25` | `train` | Fraction of the learned parameter update to keep before radius calibration. Valid range is `0 < blend <= 1`. |

The encoder receives a `96 × 96 × 96` grid. One channel stores the interior mask and the other stores the clipped, scaled signed distance. The model uses the original SDF grid for geometric queries.

Keep `index.jsonl`, the initial weights, `training.json`, and the exact commands with your results. Set `--k` explicitly when evaluating a particular budget. Both `test` and `predict` default to 256 even if `training.json` records another value. With `--compare-ist`, both methods receive the same budget.

## Quick Start

**One mesh** — Follow [step 1](#1-predict-a-tree-from-one-mesh) and [step 2](#2-visualize-the-prediction) with inference weights and `cpp/review_fast.dll`. You can skip dataset preparation.

**Dataset** — Start at [step 3](#3-prepare-a-dataset). If you already have inference weights, skip fine-tuning and use `--weights weights` in [step 5](#5-evaluate-the-test-split).

Choose a new `--out` path for each run. `prepare`, `train`, and `test` require a directory that does not yet exist. `predict` requires a new file. `plot` can overwrite an existing image.

### 1. Predict a tree from one mesh

Replace `data/test/hand.obj` with the path to your mesh. A closed, watertight mesh gives the voxelizer a well-defined interior.

```bat
python ml_ist.py predict ^
  --obj data/test/hand.obj ^
  --weights weights ^
  --k 256 ^
  --backend gpu ^
  --out runs/hand.npz
```

The command prints the number of retained leaf spheres and writes the complete tree to `runs/hand.npz`.

### 2. Visualize the prediction

```bat
python ml_ist.py plot ^
  --tree runs/hand.npz ^
  --azimuth -60 ^
  --elevation 20 ^
  --out runs/hand.png
```

The image shows the input mesh and the ML-IST spheres from the same viewpoint. Both angles are in degrees. If the original mesh has moved, pass its new path with `--obj`.

### 3. Prepare a dataset

Place OBJ files in two nonempty splits. The script searches subdirectories recursively.

```text
data/
├── train/
│   ├── chair.obj
│   └── animals/
│       └── bunny.obj
└── test/
    └── hand.obj
```

Alternatively, create `data/manifest.jsonl`. When present, this file takes precedence over directory scanning. Each line is one JSON object with an ID, a path relative to the dataset root, and a split.

```jsonl
{"id":"chair","path":"train/chair.obj","split":"train"}
{"id":"animals/bunny","path":"train/animals/bunny.obj","split":"train"}
{"id":"hand","path":"test/hand.obj","split":"test"}
```

IDs must be unique within each split. Preparation rejects byte-identical OBJ files shared between the selected training and test meshes. An optional `sha256` field verifies the source file. Use `parent` to group variants of the same mesh for radius calibration.

```bat
python ml_ist.py prepare ^
  --data data ^
  --backend gpu ^
  --out runs/prepared
```

To check the dataset layout first, run a small CPU example. It processes the first mesh in each split and writes to a separate directory.

```bat
python ml_ist.py prepare --data data --backend cpu --workers 4 --limit-per-split 1 --out runs/check
```

Each run writes `index.jsonl` and one numbered `.npy` file per SDF. The index records the split, mesh ID, absolute OBJ path, checksum, grid origin, voxel size, shape, and backend.

### 4. Fine-tune ML-IST

```bat
python ml_ist.py train ^
  --data runs/prepared ^
  --weights initial_weights ^
  --k 256 ^
  --epochs 2 ^
  --blend 0.25 ^
  --out runs/weights-k256
```

The script generates reference predictions from the initial weights on the training split. It freezes the encoder and prediction head, then updates `ContactCredit` and `ExclusiveCredit` using a geometric objective that rewards sphere volume and penalizes overlap, leakage, and large changes from the reference.

| Fine-tuning setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate for `ContactCredit` | `1.5e-5` |
| Learning rate for `ExclusiveCredit` | `8e-5` |
| Weight decay | `1e-5` |
| Gradient accumulation | Up to 8 meshes per update |
| Maximum gradient norm | `0.5` |

After blending the updates, the script calibrates a radius bias on up to two training instances per parent. It writes all four weight files and `training.json` to `runs/weights-k256/`. The JSON file records the budget, epoch count, blend fraction, training sample count, and radius bias.

### 5. Evaluate the test split

```bat
python ml_ist.py test ^
  --data runs/prepared ^
  --weights runs/weights-k256 ^
  --k 256 ^
  --out runs/eval
```

To compare against greedy IST, provide `cpp/istbench_fast.dll` and run the following command.

```bat
python ml_ist.py test ^
  --data runs/prepared ^
  --weights runs/weights-k256 ^
  --k 256 ^
  --compare-ist ^
  --out runs/compare
```

### 6. Compare the sphere sets visually

Choose matching archives from the `ml/` and `ist/` directories. This example renders the first test mesh, its greedy IST spheres, and its ML-IST spheres.

```bat
python ml_ist.py plot ^
  --tree runs/compare/ml/00000.npz ^
  --ist runs/compare/ist/00000.npz ^
  --out runs/compare/00000.png
```

## Command Reference

| Command | Required arguments | Optional arguments |
|---|---|---|
| `prepare` | `--data`, `--out` | `--backend`, `--workers`, `--limit-per-split` |
| `train` | `--data`, `--out` | `--weights`, `--k`, `--epochs`, `--blend` |
| `test` | `--data`, `--out` | `--weights`, `--k`, `--compare-ist` |
| `predict` | `--obj`, `--out` | `--weights`, `--k`, `--backend`, `--workers` |
| `plot` | `--tree`, `--out` | `--ist`, `--obj`, `--azimuth`, `--elevation` |

Append `--help` to any command to inspect its options, for example `python ml_ist.py test --help`.

## Output Files

### Tree archives

Each ML-IST `.npz` archive contains `balls`, `nodes`, `children`, `ranges`, `ids`, `obj`, and `model`. Each row of `balls` stores `(x, y, z, radius)` in the original mesh coordinates and units. The greedy archives also contain `secondary` and `assigned`.

```python
import numpy as np

with np.load("runs/hand.npz", allow_pickle=False) as tree:
    balls = tree["balls"]
    print("Model", tree["model"].item())
    print("Leaf count", len(balls))
    print("First five spheres", balls[:5])
```

### Evaluation results

```text
runs/compare/
├── ml/00000.npz
├── ist/00000.npz
├── per_model.csv
└── summary.json
```

`per_model.csv` maps each model and method to its tree file and metrics. `summary.json` gives the model count and the mean of each available metric per method. Each model has equal weight. Undefined percentages are excluded from the corresponding mean.

| Metric | Definition |
|---|---|
| `leaves` | Number of leaf spheres in the exported tree |
| `coverage` | Percentage of interior voxels covered by at least one sphere |
| `leakage` | Percentage of covered voxels outside the mesh interior |
| `duplicate` | Percentage of covered voxels contained in at least two spheres |

## License

The source code is available under the [MIT License](LICENSE).
