# AR-GCN

[![Hugging Face Papers](https://huggingface.co/datasets/huggingface/badges/resolve/main/paper-page-md.svg)](https://huggingface.co/papers/2612.02972) [![Dataset on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md.svg)](https://huggingface.co/datasets/HamJewel/AR-GCN-VRP)

Official implementation of **Revisiting Autoregressive GCNs for Vehicle Routing Problems**. AR-GCN uses a graph convolutional network to select the next node in symmetric and asymmetric routing problems. [arXiv](https://arxiv.org/abs/2612.02972) · [NeurIPS 2026 Poster](https://neurips.cc/virtual/2026/loc/sydney/poster/152174)

## Quickstart

Use Python 3.10–3.12 on Linux or Windows and an NVIDIA GPU. Install a CUDA-enabled PyTorch build using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then run these commands from the repository root in Bash or PowerShell:

```console
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'"
python data_factory/download_dataset.py --subset quickstart
```

The quickstart downloads four Uniform-100 files for a small training and evaluation run. Evaluate two STSP instances with the included checkpoint on GPU `0`:

```console
python -u AR_GCN/test/main.py --data_dirs dataset/SVRP_test/uniform/100 --data_sizes 2 --batch_sizes 1 --n_rollouts 8 --threads 0 --cuda_id 0 --output_dir output/test/quickstart --ckpt_path output/train/STSP-128-6-50-3-mean/ckpts/epoch-3.pth --cfg_path output/train/STSP-128-6-50-3-mean/configs.json
```

## Download the dataset

The [Hugging Face dataset](https://huggingface.co/datasets/HamJewel/AR-GCN-VRP) provides the original NumPy arrays and benchmark files, plus Parquet for row-based access. The full raw download is about 9.12 GB. It includes CVRPLIB Sets X and XL and excludes Set XXL, perturbation sets, and TMAT-50 training data.

| Goal | Method |
| --- | --- |
| Run this project's training or evaluation code | [Project downloader](#install-data-for-the-pipeline) |
| Fetch an original file or folder | [Hugging Face CLI](#download-raw-files-with-the-hugging-face-cli) |
| Read instances in Python | [Hugging Face Datasets](#read-instances-in-python) |

### Install data for the pipeline

If you only need the data, install `huggingface_hub` with `python -m pip install -U huggingface_hub`. From the repository root, run `python data_factory/download_dataset.py` for the full release. To download specific subsets, use `--include`:

```console
python data_factory/download_dataset.py --include SVRP_test/uniform/100 --include ATSPLIB
```

The downloader maps `raw/<path>` to `dataset/<path>`, verifies file sizes and SHA-256 checksums, and reuses verified files when rerun.

- Repeat `--include` with dataset-relative file or folder paths to select subsets.
- Use `--dataset-root` to change the destination and `--revision` to pin a Hub commit.
- Use `--verify-only` to check local files against the published manifest. Use `--overwrite` to replace a local file that fails verification.

### Download raw files with the Hugging Face CLI

With a current `huggingface_hub` installation, use `hf download` to fetch a file or folder:

```console
hf download HamJewel/AR-GCN-VRP raw/SVRP_test/uniform/100/nodes.npy --type dataset --local-dir .local/hf-dataset
hf download HamJewel/AR-GCN-VRP --type dataset --include "raw/SVRP_test/uniform/100/*" --local-dir .local/hf-dataset
```

Use `--include "raw/**"` for all original files. The CLI preserves the `raw/` prefix, so set the pipeline's dataset root to `.local/hf-dataset/raw` for these downloads.

### Read instances in Python

Install `datasets` with `python -m pip install datasets`. The configurations are `symmetric` (default), `asymmetric`, `stsplib`, `atsplib`, and `scvrplib`. Use streaming to read the asymmetric training split without downloading the entire split first.

```python
from datasets import load_dataset

test = load_dataset("HamJewel/AR-GCN-VRP", split="test")
train = load_dataset("HamJewel/AR-GCN-VRP", "asymmetric", split="train", streaming=True)
```

For mirror access, run `export HF_ENDPOINT=https://hf-mirror.com` in Bash or `$env:HF_ENDPOINT = 'https://hf-mirror.com'` in PowerShell before downloading or starting Python.

## Evaluation

The Bash presets use `SVRP_test` and `AVRP_test` for synthetic benchmarks, and `STSPLIB`, `ATSPLIB`, `SCVRPLIB/X`, and `SCVRPLIB/XL` for library benchmarks. Download the relevant directories before running a suite.

```bash
bash scripts/test.sh 0 small STSP-128-6-50-3-mean 16  # 16 Uniform-100 instances
bash scripts/test.sh 0 synthetic                     # All synthetic benchmarks
bash scripts/test.sh 0 lib                           # TSPLIB and CVRPLIB X/XL
```

Arguments are GPU index, suite, model, synthetic instance limit, and dataset root. The default dataset root is `dataset`. Use `CKPT_ROOT` and `OUTPUT_DIR` to override `output/train/` and `output/test/`. Synthetic TSP presets use LKH reference lengths, and synthetic CVRP presets use HGS reference lengths.

## Training

Download `SVRP_train` for symmetric presets and `AVRP_train` for asymmetric presets. Both use 100-node instances and LKH labels. Run one preset or all six in Bash:

```bash
bash scripts/train.sh 0 STSP-128-6-50-3-mean dataset output/retrain
bash scripts/train.sh 0 all dataset output/retrain
```

Preset names follow `problem-hidden_dim-layers-k-epochs-aggregation`. Use [`scripts/train.sh`](scripts/train.sh) to see the available presets and parameter overrides.

For a small training run, use the data from [Quickstart](#quickstart) and train on two STSP instances for one epoch. The example uses Bash line continuations. In PowerShell, put the command on one line and omit the trailing backslashes.

```bash
python -u AR_GCN/train/main.py \
  --problem TSP --symmetric --d_model 16 --n_encoders 1 --max_k 8 \
  --n_epoch 1 --batch_size 2 --data_dir dataset/SVRP_train/uniform/100 \
  --data_size 2 --threads 0 --cuda_id 0 \
  --output_dir output/retrain --save_name quickstart-stsp --log_steps 1
```

The run writes `output/retrain/quickstart-stsp/ckpts/epoch-1.pth`. Run `python AR_GCN/train/main.py --help` for model and training options.

## Data generation

The Hub release includes the labels used by the training and evaluation presets. See [Data generation and solver labels](docs/data-generation.md) to regenerate datasets, run LKH or HGS, or repair CVRP tours.

## Citation

```bibtex
@inproceedings{AR-GCN,
    title = {Revisiting Autoregressive {GCN}s for Vehicle Routing Problems},
    author = {Zhipeng Zhong and Junquan Huang and Yu Huang and Boyuan Zheng and Jungang Li and Zihao Dongfang and Song Dai and Xuming Hu and Zong-Gan Chen},
    booktitle = {Advances in Neural Information Processing Systems},
    year = {2026},
    url = {https://neurips.cc/virtual/2026/loc/sydney/poster/152174}
}
```
