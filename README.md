# Distributed Matrix Multiplication Using MPI

**Student Name:** Akash Ranjan Saikia  
**Roll Number:** 230710007003  
**Project:** Distributed Systems Assignment

Terminal-only Python program that multiplies large matrices by splitting them into blocks and computing those blocks in parallel with MPI.

## How it works

1. Rank 0 generates two random square matrices **A** and **B**.
2. The matrices are split into a 2-D grid of blocks.
3. MPI processes are arranged in a process grid (for 4 processes: 2 × 2).
4. Each process receives the A block-rows and B block-columns it needs (`MPI_Scatter`).
5. Each process computes its assigned output blocks of **C = A × B**.
6. Rank 0 collects the blocks (`MPI_Gather`), rebuilds C, and checks it against a sequential NumPy result.

Example with 1000 × 1000 matrices, 100 × 100 blocks, and 4 processes:

- 10 × 10 = 100 output blocks
- each rank computes 25 blocks
- A is sent by process-grid row, B by process-grid column

MPI collectives used:

| Operation | Purpose |
|---|---|
| `MPI_Barrier` | Sync ranks before scatter / compute |
| `MPI_Scatter` | Send each rank its input blocks |
| `MPI_Gather` | Collect output blocks and timings at rank 0 |

The MPI ranks run as separate processes (often on one machine). They are not four physical computers.

## Requirements

- Python 3
- Open MPI (`mpiexec`)
- `numpy` and `mpi4py`

On Ubuntu:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-dev build-essential openmpi-bin libopenmpi-dev
```

Then:

```bash
chmod +x setup_ubuntu.sh
./setup_ubuntu.sh
source .venv/bin/activate
```

## Run

Interactive prompts (matrix size and process count):

```bash
python main.py
```

Skip prompts:

```bash
python main.py --size 1000 --processes 4
```

The terminal prints:

- configuration
- execution trace (scatter, barrier, per-rank completion, gather)
- speedup and parallel efficiency
- per-process workload
- a small preview of C

Results are saved under `results/run_<timestamp>/`:

- `report.json` — timings and verification
- `result_matrix.npy` — full result matrix

## Tests

```bash
python -m unittest discover -s tests -v
```

## Supported sizes

| Matrix | Block | Output blocks |
|---:|---:|---:|
| 50 × 50 | 10 × 10 | 25 |
| 100 × 100 | 25 × 25 | 16 |
| 250 × 250 | 25 × 25 | 100 |
| 500 × 500 | 50 × 50 | 100 |
| 1000 × 1000 | 100 × 100 | 100 |

MPI process counts: `1`, `2`, `4`, `8`.

## Project layout

```text
main.py                 # terminal entry point
config.py               # matrix sizes and process options
src/cli.py              # prompts, MPI launch, printed report
src/matrix_operations.py
src/mpi_communication.py
src/mpi_worker.py       # MPI ranks: scatter, compute, gather
src/performance.py
tests/test_matrix.py
```

## Performance

```text
Speedup    = T_sequential / T_distributed
Efficiency = Speedup / number_of_processes × 100
```

Timings vary with machine load. Verification against sequential NumPy must pass for a successful run.
