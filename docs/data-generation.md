# Data generation and solver labels

Run the commands below from the repository root. You can use the [released data](../README.md#download-the-dataset) to run the training and evaluation presets. This guide covers regenerating synthetic instances and solver labels locally.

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
