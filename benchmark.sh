#!/bin/bash

g++ -std=c++20 -O3 -pthread nbody_threads.cpp -o nbody_threads
mpic++ -O3 nbody_mpi.cpp -o nbody_mpi

echo "Compilation done"
echo "Starting benchmarks"

BODIES_LIST="1000 2000 4000"
STEPS=100
THREADS=8
PROCS=8

for N in $BODIES_LIST; do
    echo "Running for N = $N bodies, Steps = $STEPS"

    echo "Running Threads with 1 thread (baseline)"
    ./nbody_threads $N $STEPS 1 | grep "Time:"

    echo "Running Threads with $THREADS threads"
    ./nbody_threads $N $STEPS $THREADS | grep "Time:"

    echo "Running MPI with $PROCS processes"
    mpirun --oversubscribe -np $PROCS ./nbody_mpi $N $STEPS | grep "Time:"

    echo ""
done
