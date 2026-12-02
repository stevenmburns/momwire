"""momwire#2214 side finding: is the 28 MHz grazing-row error an R-axis
RESOLUTION failure (it should fall ~16x per halving of Δln R under cubic
Lagrange) rather than a null or a contour fault? python probe_rstep.py DLNR"""

import sys

import probe_accuracy
import probe_axis
from momwire import _sommerfeld_transmitted as trans

trans._R_STEP_LOG = float(sys.argv[1])
probe_accuracy.CELLS[:] = [c for c in probe_accuracy.CELLS if c[1] > 2e7]
probe_axis.CELLS[:] = probe_accuracy.CELLS
probe_axis.DTH = 1.5
probe_axis.main()
