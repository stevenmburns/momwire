HDR = """CM 2274 probe: {name}
CE
GW 1,19,0.,-4.6,9.,0.,4.6,9.,.0015
GW 2,19,2.5,-4.6,9.,2.5,4.6,9.,.0015
GE 0,-1
"""
TAIL = "PQ 0\nXQ 0\nEN\n"
TL = "TL 1,7,2,13,50.,3.5,0.,0.,0.,0.\n"
TLY = "TL 1,7,2,13,50.,3.5,.002,.001,.003,-.002\n"
NT = "NT 1,7,2,13,.004,-.012,-.002,.009,.003,-.006\n"
F = "FR 0,1,0,0,15.2\nGN -1\n"
decks = {
    # card order / source kind around a TL-end probe with an off-network drive
    "a01_tl_probe_then_ex4": "LD 4,1,7,0,40.,15.\n"
    + F
    + "EX 0,1,7,0,1.E-10,0.\nEX 4,2,10,0,1.,0.\n"
    + TL,
    "a02_tl_ex4_then_probe": "LD 4,1,7,0,40.,15.\n"
    + F
    + "EX 4,2,10,0,1.,0.\nEX 0,1,7,0,1.E-10,0.\n"
    + TL,
    "a03_tl_probe_then_ex0": "LD 4,1,7,0,40.,15.\n"
    + F
    + "EX 0,1,7,0,1.E-10,0.\nEX 0,2,10,0,1.,0.\n"
    + TL,
    "a04_tl_ex0_then_probe": "LD 4,1,7,0,40.,15.\n"
    + F
    + "EX 0,2,10,0,1.,0.\nEX 0,1,7,0,1.E-10,0.\n"
    + TL,
    "a05_tl_noload_probe_then_ex0": F
    + "EX 0,1,7,0,1.E-10,0.\nEX 0,2,10,0,1.,0.\n"
    + TL,
    "a06_tl_noload_ex0_then_probe": F
    + "EX 0,2,10,0,1.,0.\nEX 0,1,7,0,1.E-10,0.\n"
    + TL,
    "a07_tl_end_1v_plus_off_1v": F + "EX 0,1,7,0,1.,0.\nEX 0,2,10,0,1.,0.\n" + TL,
    "a08_tl_off_1v_plus_end_1v": F + "EX 0,2,10,0,1.,0.\nEX 0,1,7,0,1.,0.\n" + TL,
    # NT variants
    "b01_nt_probe_then_ex4": "LD 4,1,7,0,40.,15.\n"
    + F
    + "EX 0,1,7,0,1.E-10,0.\nEX 4,2,10,0,1.,0.\n"
    + NT,
    "b02_nt_ex4_then_probe": "LD 4,1,7,0,40.,15.\n"
    + F
    + "EX 4,2,10,0,1.,0.\nEX 0,1,7,0,1.E-10,0.\n"
    + NT,
    "b03_nt_end_1v_plus_off_1v": F + "EX 0,1,7,0,1.,0.\nEX 0,2,10,0,1.,0.\n" + NT,
    "b04_nt_off_1v_plus_end_1v": F + "EX 0,2,10,0,1.,0.\nEX 0,1,7,0,1.,0.\n" + NT,
    "b05_nt_end_1v_only": F + "EX 0,1,7,0,1.,0.\n" + NT,
    "b06_nt_end2_1v_only": F + "EX 0,2,13,0,1.,0.\n" + NT,
    "b07_nt_off_1v_only": F + "EX 0,2,10,0,1.,0.\n" + NT,
    "b08_nt_off_ex4_only": F + "EX 4,2,10,0,1.,0.\n" + NT,
    # lossy TL (shunt admittances)
    "c01_tly_end_1v_only": F + "EX 0,1,7,0,1.,0.\n" + TLY,
    "c02_tly_off_1v_only": F + "EX 0,2,10,0,1.,0.\n" + TLY,
    "c03_tly_end_1v_plus_off_1v": F + "EX 0,1,7,0,1.,0.\nEX 0,2,10,0,1.,0.\n" + TLY,
    "c04_tl_end_1v_only": F + "EX 0,1,7,0,1.,0.\n" + TL,
    "c05_tl_end_1v_loaded": "LD 4,1,7,0,40.,15.\n" + F + "EX 0,1,7,0,1.,0.\n" + TL,
    "c06_tl_end_1v_loaded_far": "LD 4,2,13,0,40.,15.\n" + F + "EX 0,1,7,0,1.,0.\n" + TL,
    # current source at a network end
    "d01_tl_end_ex4": F + "EX 4,1,7,0,1.,0.\n" + TL,
    "d02_nt_end_ex4": F + "EX 4,1,7,0,1.,0.\n" + NT,
    "d03_tl_end_ex4_plus_off_ex0": F + "EX 4,1,7,0,1.,0.\nEX 0,2,10,0,1.,0.\n" + TL,
    # wire loss (LD 5) with a TL-end source
    "e01_tl_end_1v_ld5": "LD 5,0,0,0,3.7E7\n" + F + "EX 0,1,7,0,1.,0.\n" + TL,
    "e02_tl_off_1v_ld5": "LD 5,0,0,0,3.7E7\n" + F + "EX 0,2,10,0,1.,0.\n" + TL,
}
for k, v in decks.items():
    open(k + ".nec", "w").write(HDR.format(name=k) + v + TAIL)
