# momwire#2135: licensed NEC-4.2 across its first fine-mesh step

`decks/` holds two invented decks: a 5 m centre-fed dipole of 0.5 mm wire
at 28.47 MHz in free space, meshed with 235 and with 239 segments.
`nec42/<deck>.out.gz` is licensed NEC-4.2's printout of each, gzipped with
`gzip -n -9`, run as a black box: deck in, printout out.

- Engine: licensed NEC-4.2, the release build `nec42-release` (sha256
  `5fc0d508e4cd0926b5e32d6e6701efcb61fff372967b31464c7f4f2eea64e680`), on
  Haswell (`~/stevenmburns/bench-nec42/exe/`).
- Protocol: each deck copied as `m.nec` into a fresh directory and run as
  `nec42-release m.nec m.out` with `OMP_NUM_THREADS=1`; `m.out` kept as
  `nec42/<deck>.out`.
- Run 2026-12-17 for momwire#2135.

Input impedance from each printout's ANTENNA INPUT PARAMETERS row:

    dipole_n235   67.422 - j31.050
    dipole_n239   67.433 - j30.856   (X +0.194 ohm)

The two meshes sit either side of the point where five segment lengths
first fall under 0.01 wavelength (5 x 5 m / 237 = 0.01 x 10.530 m).
`tests/test_nec42_fine_mesh_2135.py` reads both rows and holds
`momwire-nec42-sinusoidal` to the coarser one and to its own smoothness
across the pair.

Regenerating a deck changes nothing here unless its text changes; a changed
deck needs a fresh NEC-4.2 run before its printout is replaced.
