momwire#2412 - an `EX 0` card with zero voltage drives at 1 V, on every slot.

Invented decks, not EZNEC sessions: a 0.47 m wire of 11 segments at
299.7925 MHz in free space, 0.001 m radius, one RP 0 card.

decks/
  single_zero       EX 0 1 6 0 0 0       one source at 0 V
  single_one        EX 0 1 6 0 1 0       the same source at 1 V (the control)
  two_sources       EX 0 1 3 0 0 0 and EX 0 1 9 0 1.5 0.5
                    one source at 0 V, the other driving at 1.5 + j0.5 V
  two_sources_one   the same with the first source at 1 V (the control)
  tl_zero           a second parallel wire 0.1 m away, joined to the first by
                    TL 1 6 2 6 50 0 0 0 0 0; EX 0 1 6 0 0 0 drives a
                    network port at 0 V
  tl_one            the same with the port driven at 1 V (the control)

Each engine printed the ANTENNA INPUT PARAMETERS row of a zero-volt deck
equal to its control's, V = 1.0 + j0, and the two-source deck's first row at
V = 1.0 with the second row at the 1.5 + j0.5 V the card wrote. All three
accepted the network port at 0 V.

Engines, each deck run as a black box (deck in, printout out):
- nec2c/   nec2c 1.3.1 (/usr/bin/nec2c, sha256
           16d9dc32d8c2428f44122a69c34db9112eb9e5a84a3aac658515916220caa907),
           run as `nec2c -i m.nec -o m.out`.
- nec42/   licensed NEC-4.2, the release build `nec42-release` (sha256
           5fc0d508e4cd0926b5e32d6e6701efcb61fff372967b31464c7f4f2eea64e680)
           on Haswell, run as `nec42-release m.nec m.out` with
           OMP_NUM_THREADS=1, each deck in a fresh directory.
- nec5/    licensed NEC-5, `nec5-ripplefix` (sha256
           4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b)
           on Haswell, run the same way (the README of ld_end_code_1891).
Run 2026-12-17, numbers only.

tests/test_ex0_zero_volts_2412.py holds them.
