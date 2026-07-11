# Parallel N-Body Simulation

A gravitational **N-body simulation** implemented with two parallelization strategies — shared-memory **C++ threads** and distributed-memory **MPI** — built for the Parallel and Distributed Programming course (FMI, UBB).

The simulation computes the gravitational interaction between `N` particles in 3D space over a series of discrete time steps using a direct particle-particle algorithm (`O(N²)` per step) and Euler integration.

## Physics

For each pair of particles `(i, j)`, the gravitational force is computed via Newton's law of universal gravitation:

```
F = G · (mᵢ · mⱼ) / r²
```

Velocities and positions are advanced each step using explicit Euler integration:

```
a       = F / mᵢ
v_new   = v_old + a · dt
p_new   = p_old + v_new · dt
```

## Implementations

### Threads (`nbody_threads.cpp`)
- **Decomposition:** data parallelism — each thread owns a contiguous chunk of particles.
- **Synchronization:** a `std::barrier` synchronizes all threads after the force-computation phase and again after the position-update phase, every step.
- **Critical section:** a `std::mutex` guards aggregation of the system's total kinetic energy into a shared accumulator.

### MPI (`nbody_mpi.cpp`)
- **Decomposition:** block decomposition — each process owns `N / P` particles (`N` must be divisible by the number of processes).
- **Communication:** `MPI_Allgather` redistributes updated positions to every process at the end of each step.
- **Fault tolerance:** rank 0 checkpoints the full state to `checkpoint.bin` every 20 steps. `MPI_ERRORS_RETURN` is set on `MPI_COMM_WORLD` so a failed `MPI_Bcast`/`MPI_Allgather` is caught and reported instead of the job dying silently. `run_mpi_fault_tolerant.sh` supervises the job: if a rank crashes and `mpirun` exits non-zero, it automatically relaunches, and the run resumes from the last checkpoint rather than a human having to notice and restart it manually.

## Build & Run

Requires a C++20 compiler (`g++`) and an MPI implementation (e.g. OpenMPI / `mpic++`).

### Threads
```bash
g++ -std=c++20 -O3 -pthread nbody_threads.cpp -o nbody_threads
./nbody_threads [bodies] [steps] [threads]      # defaults: 1000 100 4
```

### MPI
```bash
mpic++ -O3 nbody_mpi.cpp -o nbody_mpi
mpirun -np 4 ./nbody_mpi [bodies] [steps]       # defaults: 1000 100
```

### Fault tolerance

`run_mpi_fault_tolerant.sh` runs the MPI version under a supervisor loop that automatically restarts it from the last checkpoint if a rank crashes:

```bash
chmod +x run_mpi_fault_tolerant.sh
./run_mpi_fault_tolerant.sh [bodies] [steps] [processes]      # defaults: 1000 100 4
```

To exercise the recovery path, set `NBODY_INJECT_FAULT=<step>` so one rank deliberately exits at that step:

```bash
NBODY_INJECT_FAULT=30 ./run_mpi_fault_tolerant.sh 4000 100 4
```

The supervisor will detect the failed run, relaunch `mpirun`, and the simulation resumes from the last checkpoint instead of restarting from scratch. It retries up to 5 times before giving up.

## Benchmarks

A helper script compiles both versions and runs them for `N = 1000, 2000, 4000` bodies:

```bash
chmod +x benchmark.sh
./benchmark.sh
```

## Results

Threads implementation, measured on a 20-core CPU (`g++ -O3 -std=c++20`, fixed seed `42`).
The position checksum is **identical across all thread counts** (`5.07354e+11` for N=4000),
confirming the parallelization is correct regardless of thread count.

**N = 2000 bodies, 100 steps**

| Threads | Time (s) | Speedup |
| ------: | -------: | ------: |
| 1 | 2.973 | 1.00× |
| 2 | 1.475 | 2.02× |
| 4 | 0.788 | 3.77× |
| 8 | 0.646 | 4.60× |

**N = 4000 bodies, 100 steps**

| Threads | Time (s) | Speedup |
| ------: | -------: | ------: |
| 1 | 11.996 | 1.00× |
| 2 | 5.978 | 2.01× |
| 4 | 3.264 | 3.68× |
| 8 | 2.454 | 4.89× |

`benchmark.sh` runs the threaded version at 8 threads (matching the config above), so the ~5x
headline speedup reflects what the script actually measures. Speedup is near-linear up to 4
threads; beyond that it tapers off for these problem sizes, as the `O(N²)` workload becomes small
relative to the synchronization overhead of the per-step barriers — larger `N` continues to scale
further.

`benchmark.sh` also times the MPI version at 8 processes for the same `N` values (`grep "Time:"`
output) — run it on a machine with an MPI implementation installed (e.g. OpenMPI via WSL) to get
distributed-version numbers alongside the threaded ones above.

## Project Structure

| File | Description |
| --- | --- |
| `nbody_threads.cpp` | Shared-memory implementation using `std::thread` + `std::barrier` |
| `nbody_mpi.cpp` | Distributed implementation using MPI with checkpoint/restart |
| `run_mpi_fault_tolerant.sh` | Supervisor script that auto-restarts the MPI run from the last checkpoint if a rank crashes |
| `benchmark.sh` | Compiles both versions and runs a sweep over body counts |
| `documentation.tex` / `documentation.pdf` | Full project report (algorithms, design, performance analysis) |

## Notes

Each run prints the wall-clock time and a position checksum, which is used to verify that the parallel implementations produce consistent results for the same input (seeded RNG, fixed seed `42`).
