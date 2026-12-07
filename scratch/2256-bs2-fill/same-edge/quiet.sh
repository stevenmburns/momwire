#!/bin/bash
cd ~/rv2256-work/se
until awk "{exit !(\$1 < 1.0)}" /proc/loadavg; do sleep 15; done
./shim.sh shim.txt 3
./timing.sh timing.txt 5
echo QUIETDONE >> timing.txt
