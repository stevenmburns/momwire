#!/bin/bash
# akrun.sh SCRIPT ARGS: antennaknobs' source and dependencies, this clone's momwire
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MOMWIRE_SOMM_CACHE_DIR=${MOMWIRE_SOMM_CACHE_DIR:-/tmp/claude-1000/s/710833826140/scratchpad/somm}
export PYTHONPATH=/home/smburns/sh-20/src:/home/smburns/antennas/antennaknobs/src:/home/smburns/sh-20/scratch/2407-gap-width
exec systemd-run --user --scope -q -p MemoryMax=6G /home/smburns/antennas/antennaknobs/.venv/bin/python "$@"
