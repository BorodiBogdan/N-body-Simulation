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
- **Fault tolerance:** Rank 0 checkpoints the full state to `checkpoint.bin` every 20 steps. On startup, if a checkpoint exists it is loaded and broadcast to all ranks, so an interrupted run resumes from the last checkpoint instead of restarting.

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

To test fault tolerance: interrupt the MPI run mid-execution (`Ctrl+C`), then launch it again — it will resume from the last checkpoint.

## Benchmarks

A helper script compiles both versions and runs them for `N = 1000, 2000, 4000` bodies:

```bash
chmod +x benchmark.sh
./benchmark.sh
```

## Results

Threads implementation, measured on a 20-core CPU (`g++ -O3 -std=c++20`, fixed seed `42`).
The position checksum is **identical across all thread counts** (`3.16083e+11`), confirming the
parallelization is correct regardless of thread count.

**N = 2000 bodies, 100 steps**

| Threads | Time (s) | Speedup |
| ------: | -------: | ------: |
| 1 | 3.004 | 1.00× |
| 2 | 1.486 | 2.02× |
| 4 | 0.794 | 3.78× |
| 8 | 0.661 | 4.55× |

**N = 4000 bodies, 100 steps**

| Threads | Time (s) | Speedup |
| ------: | -------: | ------: |
| 1 | 12.305 | 1.00× |
| 2 | 6.674 | 1.84× |
| 4 | 3.071 | 4.01× |
| 8 | 2.486 | 4.95× |

Speedup is near-linear up to 4 threads. Beyond that it tapers off for these problem sizes, as the
`O(N²)` workload becomes small relative to the synchronization overhead of the per-step barriers;
larger `N` continues to scale further.

## Project Structure

| File | Description |
| --- | --- |
| `nbody_threads.cpp` | Shared-memory implementation using `std::thread` + `std::barrier` |
| `nbody_mpi.cpp` | Distributed implementation using MPI with checkpoint/restart |
| `benchmark.sh` | Compiles both versions and runs a sweep over body counts |
| `documentation.tex` / `documentation.pdf` | Full project report (algorithms, design, performance analysis) |

## Notes

Each run prints the wall-clock time and a position checksum, which is used to verify that the parallel implementations produce consistent results for the same input (seeded RNG, fixed seed `42`).
