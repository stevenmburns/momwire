momwire#2440 - a load on razor2p's grounded base segment, held against
licensed NEC-5 at the same segmentation (Steve, 2026-12-18: "Razor2p should
follow nec5 on answers, not always on methods").

Invented decks, written for this issue; no user's deck. 299.7925 MHz,
radius 0.5 mm, a current source EX 4, over perfect ground (GE 1, GN 1)
unless named somm_*. n = 11, 21 and 41 segments.

  n{n}_{feed}_{case}   a 0.25 m vertical of n segments. feed fB: at the
                       ground node (EX 4,1,-1); fM: at node round(2n/3).
                       case, the load:
                         B3   LD 3, 1e5 ohm/m, on the base segment only
                         B2   LD 2, 2e4 ohm/m + 5 uH/m, base segment only
                         B5   LD 5, 100 S/m, base segment only
                         BN3  LD 3, 1e5 ohm/m, on the base and next segments
                         W2   LD 2 as B2, the whole wire
                         W5   LD 5, 1000 S/m, the whole wire
                       A load on part of the vertical splits it into wires
                       at that knot (tag 1 the loaded base run), because the
                       dialect's distributed LD names a whole wire.
  down_n{n}_W3         the vertical written top to ground (end 2 grounded),
                       all of it LD 3 1e5, fed at node n-2
  invl_n{n}_V3         an inverted L: a 0.2 m grounded vertical (LD 3 1e5)
                       and a 0.15 m top wire, base-fed
  slant_n{n}_W5        a 0.25 m wire tilted 30 degrees, LD 5 1000 S/m, fed
                       at node n/3
  pair_n{n}_both3      two grounded verticals 0.1 m apart, both LD 3 1e5,
                       the first base-fed
  mix_n{n}_B3Lg        base segment LD 3 1e5 AND an LD 4 300+j200 at the
                       ground node, fed at tag 2 node n/2
  somm_n{n}_fB_{B3,u}  B3 and its unloaded twin over GN 2 (eps 13,
                       5 mS/m), n = 11 and 21: the control that the
                       halving is the PEC plane's only

The N5_*.out printouts are licensed NEC-5's: nec5-ripplefix on Haswell
(sha256 4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b),
run as `nec5-ripplefix m.nec m.out` with OMP_NUM_THREADS=1 under
`flock -s ~/timing.lock`, each deck copied to m.nec in a fresh directory.
Run 2026-12-18, black box, numbers only. The generators and the full probe
(427 decks over PEC, 102 over GN 2) are scratch/razor2p-grounded-base-load/.

The rule: over the PEC plane the grounded tent's ROW takes half its
Galerkin load, (h/6, h/12) where image theory gives (h/3, h/6); every
other row as it was. A one-segment vertical reads it directly (the
increment over Z_s*h is 0.166665 on the printout), and a free fit of the
four base-block coefficients returns (2, 1, 2, 4)/12 at 2, 3, 11 and 21
segments. Lumped loads at the ground node are NEC-5's at full value, as
before. Over GN 2 NEC-5 keeps the whole real half (the loading increment
reads the image weighting to 0.07 % / 0.05 %, the halved row 26 % / 25 %).

Drive impedance (ohms): licensed NEC-5, razor2p before (image theory, the
#2416 weights) and after, relative gap to NEC-5:

  deck               licensed NEC-5         before                 gap        after                  gap
  n11_fB_B3          1386.3 - j614.18       1884.7 - j736.32        33.843 %  1386.3 - j614.19        0.001 %
  n11_fB_B2          413.59 + j139.09       533.12 + j185.65        29.398 %  413.59 + j139.08        0.002 %
  n11_fB_B5          256.83 + j1.6074       329 - j1.0065           28.118 %  256.83 + j1.6054        0.001 %
  n11_fB_BN3         972.16 - j1269.8       1378.4 - j1348          25.869 %  972.13 - j1269.8        0.002 %
  n11_fB_W2          626.78 - j549.23       732.04 - j516.88        13.214 %  626.76 - j549.22        0.003 %
  n11_fB_W5          195.5 - j22.536        202.71 - j22.316         3.665 %  195.5 - j22.544         0.004 %
  n11_fM_B3          97.016 - j614.52       78.482 - j609.24         3.098 %  97.012 - j614.51        0.002 %
  n11_fM_B2          394.67 - j612.68       296.14 - j645.98        14.271 %  394.65 - j612.67        0.003 %
  n11_fM_B5          383.21 - j362.26       344.84 - j442.93        16.940 %  383.19 - j362.26        0.004 %
  n11_fM_BN3         64.246 - j665.11       62.942 - j661.23         0.613 %  64.243 - j665.1         0.002 %
  n11_fM_W2          1378.9 - j872.18       1388.6 - j866.87         0.678 %  1378.9 - j872.17        0.001 %
  n11_fM_W5          552.38 - j166.63       559.81 - j185.93         3.584 %  552.36 - j166.64        0.004 %
  n21_fB_B3          908.85 - j134.46       1201.1 - j163.52        31.967 %  908.85 - j134.46        0.000 %
  n21_fB_B2          227.94 + j97.274       288.78 + j124.05        26.822 %  227.94 + j97.271        0.001 %
  n21_fB_B5          155.6 + j17.398        193.56 + j17            24.246 %  155.6 + j17.396         0.001 %
  n21_fB_BN3         1361.2 - j923.51       1618.5 - j974.45        15.946 %  1361.1 - j923.52        0.006 %
  n21_fB_W2          640.72 - j553.65       697.84 - j533.09         7.169 %  640.7 - j553.64         0.003 %
  n21_fB_W5          200.29 - j23.577       204.07 - j23.411         1.876 %  200.28 - j23.584        0.006 %
  n21_fM_B3          141.96 - j589.84       112.49 - j592.18         4.873 %  141.96 - j589.83        0.002 %
  n21_fM_B2          534.98 - j449.48       448.32 - j556.7         19.730 %  534.96 - j449.48        0.003 %
  n21_fM_B5          398.93 - j212.63       397.59 - j300.84        19.515 %  398.91 - j212.63        0.004 %
  n21_fM_BN3         77.199 - j621.53       70.734 - j619.12         1.102 %  77.195 - j621.52        0.002 %
  n21_fM_W2          1292.8 - j898.73       1297 - j898.16           0.269 %  1292.8 - j898.72        0.001 %
  n21_fM_W5          597.66 - j248.79       599.25 - j260.19         1.778 %  597.63 - j248.8         0.005 %
  n41_fB_B3          499.48 - j9.959        651.77 - j15.671        30.505 %  499.48 - j9.9593        0.000 %
  n41_fB_B2          135.16 + j63.45        165.95 + j77.546        22.680 %  135.16 + j63.448        0.001 %
  n41_fB_B5          100.14 + j21.426       119.59 + j21.41         18.993 %  100.14 + j21.425        0.001 %
  n41_fB_BN3         1039.8 - j249.98       1188.4 - j264.26        13.959 %  1039.8 - j249.98        0.000 %
  n41_fB_W2          640.12 - j553.51       669.85 - j541.72         3.779 %  640.12 - j553.5         0.001 %
  n41_fB_W5          202.71 - j24.617       204.64 - j24.519         0.946 %  202.7 - j24.625         0.006 %
  n41_fM_B3          228.93 - j520.03       183.55 - j541            8.798 %  228.92 - j520.02        0.002 %
  n41_fM_B2          515.84 - j119.86       548.09 - j247.44        24.848 %  515.83 - j119.87        0.003 %
  n41_fM_B5          324 - j50.466          355.45 - j104.72        19.124 %  323.99 - j50.471        0.003 %
  n41_fM_BN3         121.48 - j574.45       109.25 - j575.09         2.086 %  121.47 - j574.44        0.002 %
  n41_fM_W2          1266.1 - j920.74       1268.2 - j920.48         0.135 %  1266.1 - j920.73        0.001 %
  n41_fM_W5          583.65 - j237.1        584.52 - j242.77         0.911 %  583.62 - j237.12        0.006 %
  down_n11_W3        2779.5 - j2567.6       2676.9 - j2552           2.743 %  2779.4 - j2567.6        0.003 %
  invl_n11_V3        880.46 - j1185.2       1231.5 - j1237.4        24.037 %  880.45 - j1185.2        0.001 %
  slant_n11_W5       226.4 + j10.462        235.11 + j9.381          3.873 %  226.4 + j10.451         0.005 %
  pair_n11_both3     880.66 - j1157.2       1301.6 - j1223.8        29.307 %  880.64 - j1157.2        0.001 %
  mix_n11_B3Lg       99.833 - j581.23       83.525 - j572.93         3.103 %  99.829 - j581.21        0.003 %
  down_n21_W3        2696.6 - j2039.1       2696.4 - j2214.7         5.194 %  2696.6 - j2039.1        0.000 %
  invl_n21_V3        887.48 - j1222.6       1089.2 - j1245.1        13.435 %  887.47 - j1222.6        0.001 %
  slant_n21_W5       253.93 + j9.2266       258.86 + j8.0577         1.994 %  253.92 + j9.2127        0.007 %
  pair_n21_both3     885.71 - j1215.3       1131.1 - j1245.9        16.444 %  885.7 - j1215.3         0.001 %
  mix_n21_B3Lg       143.05 - j532.39       118.49 - j528.61         4.508 %  143.05 - j532.38        0.002 %
  down_n41_W3        2070.1 - j1531.5       2168.7 - j1604.2         4.757 %  2070.1 - j1531.5        0.000 %
  invl_n41_V3        878.82 - j1224.5       988.14 - j1233.2         7.276 %  878.85 - j1224.5        0.002 %
  slant_n41_W5       250.45 + j9.0203       252.92 + j8.4582         1.011 %  250.45 + j9.0044        0.006 %
  pair_n41_both3     884.33 - j1226.4       1018.9 - j1238.3         8.935 %  884.33 - j1226.4        0.000 %
  mix_n41_B3Lg       201.78 - j500.13       171.6 - j499.92          5.596 %  201.77 - j500.13        0.002 %

tests/test_razor2p_grounded_base_load_2440.py holds them (the executable's
C++ stencil too, when MOMWIRE_RAZOR2P_STANDALONE_EXE names a razor2p build).
