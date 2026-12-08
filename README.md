# Distributed Matrix Multiplication

**Student Name:** Akash Ranjan Saikia  
**Roll Number:** 230710007003  


Terminal-only Python program that multiplies large matrices by splitting them into blocks and computing those blocks in parallel with MPI.

## How it works

One process is the **main process**. It starts the job and collects the answer. The other processes only do their share of the multiply.

1. The main process creates two random square matrices, **A** and **B**.
2. Those matrices are cut into smaller blocks.
3. The processes are arranged in a grid. With 4 processes, the grid is 2 × 2.
4. The main process sends each process only the blocks it needs.
5. Every process multiplies its own blocks. Together they build **C = A × B**.
6. The main process collects the pieces, puts **C** back together, and checks it against a normal NumPy multiply.

Example: 1000 × 1000 matrices, 100 × 100 blocks, and 4 processes.

- The result is split into 10 × 10 = 100 pieces.
- Each process computes 25 of those pieces.
- Blocks of **A** are shared along a grid row. Blocks of **B** are shared along a grid column.

MPI calls used:

| Call | What it does |
|---|---|
| `MPI_Barrier` | Waits until every process is ready |
| `MPI_Scatter` | Sends each process its input blocks |
| `MPI_Gather` | Sends the finished blocks back to the main process |

These processes usually run on one computer. They are separate programs, not four different machines.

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
