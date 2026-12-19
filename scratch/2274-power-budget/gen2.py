HDR = """CM 2274 probe: {name}
CE
GW 1,19,0.,-4.6,9.,0.,4.6,9.,.0015
GW 2,19,2.5,-4.6,9.,2.5,4.6,9.,.0015
GE 0,-1
"""
TAIL = "PQ 0\nXQ 0\nEN\n"
TL = "TL 1,7,2,13,50.,3.5,0.,0.,0.,0.\n"
NT = "NT 1,7,2,13,.004,-.012,-.002,.009,.003,-.006\n"
F = "FR 0,1,0,0,15.2\nGN -1\n"
E0E = "EX 0,1,7,0,.5,.1\n"  # voltage at network end
E0O = "EX 0,2,4,0,.3,-.2\n"  # voltage off network
E4A = "EX 4,2,10,0,.02,0.\n"  # current off network
E4B = "EX 4,1,15,0,0.,.01\n"  # current off network, other wire
E4N = "EX 4,2,13,0,.01,.01\n"  # current at the other network end
decks = {
    "f01_e0end_e0off_e4off": E0E + E0O + E4A,
    "f02_e0off_e0end_e4off": E0O + E0E + E4A,
    "f03_e0end_e4off_e4off": E0E + E4A + E4B,
    "f04_e0end_e4netend": E0E + E4N,
    "f05_e4off_e0end_e4off": E4B + E0E + E4A,
    "f06_e0end_e4off_e0off_e4off": E0E + E4A + E0O + E4B,
    "f07_e4netend_e0end": E4N + E0E,
    "f08_e0off_e4off": E0O + E4A,
    "f09_e4off_only": E4A,
    "f10_e0end_e4off_lone": E0E + E4A,
}
for net, NW in (("tl", TL), ("nt", NT)):
    for k, v in decks.items():
        name = k.replace("_", "_" + net + "_", 1)
        open(name + ".nec", "w").write(HDR.format(name=name) + F + v + NW + TAIL)
