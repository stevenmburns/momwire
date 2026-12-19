"""The g* decks: gen2's card orders with every EX 0 a 1e-10 V probe, the
mixed shape the NEC-5 seam serves (it refuses an EX 0 generator beside an
EX 4), each probe at a loaded node."""

HDR = """CM 2274 probe: {name}
CE
GW 1,19,0.,-4.6,9.,0.,4.6,9.,.0015
GW 2,19,2.5,-4.6,9.,2.5,4.6,9.,.0015
GE 0,-1
"""
TAIL = "PQ 0\nXQ 0\nEN\n"
TL = "TL 1,7,2,13,50.,3.5,0.,0.,0.,0.\n"
NT = "NT 1,7,2,13,.004,-.012,-.002,.009,.003,-.006\n"
F = "LD 4,1,7,0,40.,15.\nLD 4,2,4,0,30.,-10.\nFR 0,1,0,0,15.2\nGN -1\n"
PE = "EX 0,1,7,0,1.E-10,0.\n"  # probe at network end
PO = "EX 0,2,4,0,1.E-10,0.\n"  # probe off network
E4A = "EX 4,2,10,0,.02,0.\n"  # current off network
E4B = "EX 4,1,15,0,0.,.01\n"  # current off network, other wire
E4N = "EX 4,2,13,0,.01,.01\n"  # current at the other network end
decks = {
    "g01_e4off_pend_e4off": E4B + PE + E4A,
    "g02_pend_e4off_poff_e4off": PE + E4A + PO + E4B,
    "g03_pend_e4netend": PE + E4N,
    "g04_e4netend_pend": E4N + PE,
    "g05_poff_pend_e4off": PO + PE + E4A,
    "g06_pend_poff_e4off": PE + PO + E4A,
}
for net, NW in (("tl", TL), ("nt", NT)):
    for k, v in decks.items():
        name = k.replace("_", "_" + net + "_", 1)
        with open(name + ".nec", "w") as f:
            f.write(HDR.format(name=name) + F + v + NW + TAIL)
