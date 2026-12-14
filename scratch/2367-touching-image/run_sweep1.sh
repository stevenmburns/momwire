#!/bin/bash
cd "$(dirname "$0")/../.."
flock -s ~/timing.lock xargs -P 8 -a scratch/2367-touching-image/decks.txt -I{} scratch/2367-touching-image/sweep1.sh {} > scratch/2367-touching-image/sweep1.log 2>&1
echo done >> scratch/2367-touching-image/sweep1.log
