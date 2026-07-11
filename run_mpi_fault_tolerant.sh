#!/bin/bash

N=${1:-1000}
STEPS=${2:-100}
PROCS=${3:-4}
MAX_RETRIES=5

attempt=0
while [ $attempt -le $MAX_RETRIES ]; do
    attempt=$((attempt + 1))
    echo "[supervisor] attempt $attempt/$((MAX_RETRIES + 1)): mpirun -np $PROCS ./nbody_mpi $N $STEPS"
    mpirun --oversubscribe -np $PROCS ./nbody_mpi $N $STEPS
    rc=$?

    if [ $rc -eq 0 ]; then
        echo "[supervisor] run completed successfully."
        rm -f checkpoint.bin
        exit 0
    fi

    echo "[supervisor] run failed with exit code $rc."
    if [ -f checkpoint.bin ]; then
        echo "[supervisor] checkpoint.bin found, retrying from last checkpoint..."
    else
        echo "[supervisor] no checkpoint found, retrying from scratch..."
    fi
done

echo "[supervisor] giving up after $((MAX_RETRIES + 1)) attempts."
exit 1
