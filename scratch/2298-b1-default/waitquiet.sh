#!/bin/bash
# block until load1 < 1
while [ "$(awk "{print (\$1<1.0)}" /proc/loadavg)" != 1 ]; do sleep 20; done
