# AR-GCN

This is the official repository for **Revisiting Autoregressive GCNs for Vehicle Routing Problems** ([NeurIPS 2026 Poster](https://neurips.cc/virtual/2026/loc/sydney/poster/152174)).

## Installation

Use Linux, Python 3.10 or later, and PyTorch with NVIDIA CUDA support. From the repository root:

```bash
pip install -r requirements.txt
```

## Data Generation

`dataset/` already contains the released synthetic test sets, the TSPLIB/CVRPLIB sets and their labels, so evaluation runs out of the box. The scripts below regenerate that data, or produce training sets in the same format.

Synthetic test sets, written under `$DATASET_ROOT` (default `./dataset_generated`):

```bash
bash scripts/generator_SVRP_test.sh   # uniform / clustered / explosion / implosion, n = 100 ... 10000
bash scripts/generator_AVRP_test.sh   # TMAT distance matrices, n = 50 ... 1000
```

Every generator call takes the same `--distribution` flag: `uniform`, `clustered`, `explosion` and `implosion` write node coordinates as `nodes.npy`, while `tmat` writes a distance matrix as `edges.npy`.

Training sets, written to `dataset/SVRP_train/` and `dataset/AVRP_train/` (200k instances of 100 nodes):

```bash
bash scripts/generator_SVRP_train.sh
bash scripts/generator_AVRP_train.sh
```

### Solver labels

The training presets use LKH labels. Each run generates labels for one problem:

```bash
PROBLEM=TSP bash scripts/lkh_solver_train.sh              # ATSP
bash scripts/lkh_solver_train.sh                          # ACVRP (default)
SYMMETRIC=1 PROBLEM=TSP bash scripts/lkh_solver_train.sh  # STSP
SYMMETRIC=1 bash scripts/lkh_solver_train.sh              # SCVRP
```

The test-label scripts work with the generated sets in `./dataset_generated` by default:

```bash
bash scripts/lkh_solver_test.sh svrp  # STSP and SCVRP
bash scripts/lkh_solver_test.sh avrp  # ATSP and ACVRP
bash scripts/hgs_solver_test.sh all  # SCVRP and ACVRP
```

Set `DATASET_ROOT=dataset` to write labels into the released test sets. Both test-label scripts accept `all`, `svrp`, or `avrp`. For LKH, `PROBLEM=TSP` or `PROBLEM=CVRP` limits a run to one problem type. For CVRP, set `VEHICLES` to specify the count passed to LKH. The default is `ceil(total demand / vehicle capacity)` for each instance. Capacity repair can add routes after solving.

The scripts save `tours_<PROBLEM>_<solver>.npy` and `lengths_<PROBLEM>_<solver>.npy` alongside the input data, with `<solver>` set to `lkh` or `hgs`. Direct calls to the Python solvers save labels with `--save_solution`.

### CVRP capacity repair

The HGS test script and the LKH training and test scripts call the standalone repair tool after a successful CVRP solve. It preserves customer order and existing route breaks, adding a depot return before serving a customer whose demand would exceed the remaining vehicle capacity. When repairs are needed, it replaces the original tour and length files at the same paths. It recomputes lengths for changed tours using the original Euclidean coordinates (SCVRP) or directed distances (ACVRP).

The report gives the number and share of tours that needed repair, the mean saved length before and after, and the absolute and percentage change. Invalid customer sequences or demands that exceed full vehicle capacity cause the repair to stop before replacing either file.

To repair existing labels, pass their paths directly:

```bash
python data_factory/repair_cvrp_tours.py \
  --tours path/to/tours_CVRP_hgs.npy --lengths path/to/lengths_CVRP_hgs.npy \
  --demands path/to/demands.npy --edges path/to/edges.npy
```

For SCVRP, pass `--nodes path/to/nodes.npy` in place of `--edges`. Each CVRP tour has shape `(N + 1, 2)` for `N` customers. The first row is `[0, 0]` for the depot. The remaining rows pair each customer ID with a `0` or `1` flag that marks whether the vehicle returns to the depot after that customer. The first column of `demands.npy` stores the vehicle capacity for each instance.

### Solver setup

Set `PYTHON` to choose the interpreter used by the shell scripts. The scripts list their supported overrides near the top of each file. HGS uses `SCALE=10000` by default because `hygese` can abort when the scaled distances exceed `1e5`.

`lkh_solver*.sh` run the prebuilt Linux binary `data_factory/LKH-3.0.13/LKH`, so they need Linux. If that binary does not run on your machine, first check that it is executable (`chmod +x data_factory/LKH-3.0.13/LKH`); if it still fails, rebuild it from source following `data_factory/LKH-3.0.13/README.txt`:

```bash
cd data_factory/LKH-3.0.13
make                        # produces ./LKH
./LKH pr2392.par            # sanity check, solves a 2392-node instance and writes ./route
rm -f route
```

`make` needs a C compiler such as `gcc`; run `make clean` before rebuilding after you edit `SRC/Makefile` (for example to switch to the three-level tour tree). The rebuilt `LKH` replaces the shipped binary in place, and `lkh_solver.py` picks it up through `--lkh_file`, which defaults to that path.

## Evaluation

```bash
bash scripts/test.sh 0 small STSP-128-6-50-3-mean 16  # Try 16 Uniform-100 instances
bash scripts/test.sh 0 synthetic                     # All synthetic benchmarks
bash scripts/test.sh 0 lib                           # STSPLIB, ATSPLIB, and CVRPLIB X/XL
```

`0` is the GPU index. For synthetic tests, the optional fourth argument limits the number of instances. The synthetic presets use LKH reference lengths for STSP and ATSP, and HGS reference lengths for SCVRP and ACVRP. Checkpoints are read from `output/train/` (override with `CKPT_ROOT=...`), logs are written to `output/test/` (`OUTPUT_DIR=...`).

## Training

The presets use Uniform-100 or TMAT-100 instances with LKH labels; see [Data Generation](#data-generation) for producing them. Then choose one command:

```bash
bash scripts/train.sh 0 STSP-128-6-50-3-mean dataset output/retrain  # One preset
bash scripts/train.sh 0 all dataset output/retrain                   # All six presets
```

Preset names follow `problem-hidden_dim-layers-k-epochs-aggregation`. To select another preset, use its directory name under `output/train/`. New checkpoints go to `output/retrain/`.

## Custom Training

For example, train a symmetric TSP model with hidden dimension 256, six encoder layers, KNN with `k=50`, mean aggregation, and five epochs:

```bash
python -u AR_GCN/train/main.py \
  --problem TSP --symmetric \
  --d_model 256 --n_encoders 6 --max_k 50 --aggregation mean \
  --n_epoch 5 --batch_size 100 --learning_rate 5e-4 \
  --baseline lkh --data_dir dataset/SVRP_train/uniform/100 \
  --data_size 200000 --cuda_id 0 \
  --output_dir output/retrain --save_name STSP-256-6-50-5-mean
```

Change the flags to set the model and training parameters. `--data_size` sets the number of labeled instances, and `--save_name` sets the run directory name.

## Citation

We hope this repository is helpful for your work. We would be delighted if you give this repository a star and cite our paper:

```bibtex
@inproceedings{AR-GCN,
    title = {Revisiting Autoregressive {GCN}s for Vehicle Routing Problems},
    author = {Zhipeng Zhong and Junquan Huang and Yu Huang and Boyuan Zheng and Jungang Li and Zihao Dongfang and Song Dai and Xuming Hu and Zong-Gan Chen},
    booktitle = {Advances in Neural Information Processing Systems},
    year = {2026},
    url = {https://neurips.cc/virtual/2026/loc/sydney/poster/152174}
}
```
