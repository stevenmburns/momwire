momwire-nec5-razor2p-linux: momwire's nec5-razor2p engine as one native
Linux program, with no Python in it (momwire#1512).

It answers a NEC-5 deck the way the Python command `momwire-nec5-razor2p`
does, byte for byte, without installing Python or momwire:

    ./momwire-nec5-razor2p-linux DECK.nec PRINTOUT.out   (EZNEC's and SimNEC's form)
    ./momwire-nec5-razor2p-linux - -                     (SimNEC's streaming form)
    ./momwire-nec5-razor2p-linux -version

The -version line is the Python command's with "-standalone" and the build
that answered added to the name, e.g.

    NEC5 momwire-nec5-razor2p-standalone-avx2 [sb] 0.87.1

so SimNEC (and the "CM version" card it puts on each deck) shows which one
ran. The nec5-bs2 and NEC-4.2 programs below do the same.

To use it from SimNEC, point the NEC-5 engine setting at
momwire-nec5-razor2p-linux in this folder. It is ONE program carrying two
builds of the engine (momwire#2228): when it starts it picks the avx2 build
on a processor with AVX2 and FMA, and the sse2 build on any other 64-bit x86
processor. Line 2 of each printout, and the -version line, name the one that
ran. MOMWIRE_FORCE_VARIANT=sse2 (or avx2) overrides the pick.

Up to 0.101.1 each engine came as three files: the command (a script that
picked), and a -avx2 and a -sse2 build beside it. This release still carries
the old -avx2 and -sse2 names, as hard links to the same program, so an
engine setting that names one keeps working: a program run under such a
name runs the build its name names, and line 2 of its printout ends in
"(renamed from momwire-nec5-razor2p-linux-sse2)", say. Switch the setting
to the plain name; a later release drops the old ones.

Needs: 64-bit x86 Linux with glibc 2.28 or newer (2018 onwards: RHEL/Alma 8,
Debian 10, Ubuntu 18.10 and later). Everything else is built in.

What it does not serve yet is refused in the printout, by name ("not served
by this build: ..."); the Python command serves those decks.

momwire-nec5-bs2-linux is the same kind of program for momwire's default
B-spline formulation (nec5-bs2): it answers a deck as the Python command
`momwire-nec5-bs2` does, byte for byte, and takes the same three forms
and the same picking (and the old -avx2 / -sse2 names beside it). It
serves free space, wire loading, networks, the extended kernel, wires above
a perfect or Sommerfeld ground, a structure wholly below a Sommerfeld
ground, and wires on both sides of it (joined through a crossing junction,
or a raised antenna over a separate buried counterpoise).

PREVIEW: momwire-nec42-sinusoidal-linux is the same kind of program for
EZNEC's and SimNEC's NEC-4.2 slot (momwire#1607). It answers a NEC-4.2
deck as the Python command `momwire-nec42-sinusoidal` does, byte for byte
apart from the two lines that report measured time (FILL= ... SEC. and
RUN TIME =), and takes the same three forms and the same picking (and
the old -avx2 / -sse2 names beside it). Point the NEC-4.2
engine setting at it; `nec42` in the name is what makes SimNEC write it
NEC-4.2 decks. It is a preview: it serves free space, a perfect ground
(GN 1), a Sommerfeld ground (GN 2 / GN 3) with every wire above it,
buried wires (wholly below it, joined to the wires above through a
crossing junction, or beside them with no junction, as a raised antenna
over a separate buried counterpoise is), a GD far-field ground (the second
medium's cliff), wire loading, networks (TL / NT), helices and near
fields, and it still refuses by name, for now:
    - buried wires beside raised ones with no crossing junction when the
      wires carry more than one radius (momwire#1718 S12);
    - an insulated wire (an IS card, momwire#1607 B5b).
The Python command serves those decks.

PREVIEW: momwire-nec42-linux is the same kind of program for the NEC-4.2
slot's default engine, momwire's nec42-bs2 formulation (the B-spline basis,
momwire#1607 Phase C): the native twin of the Python command
`momwire-nec42`. It answers a NEC-4.2 deck as that command does, byte for
byte apart from the two lines that report measured time, and takes the
same three forms and the same picking (and the old -avx2 / -sse2 names
beside it). It serves
free space, a perfect ground (GN 1), a Sommerfeld ground (GN 2 / GN 3),
buried wires (wholly below it, joined to the wires above through crossing
junctions, or beside raised ones with no junction between them), wire
loading, networks (TL / NT), the extended and exact kernels, and still
refuses by name, for now:
    - a near field (NE / NH) over a buried wire (the Python command
      refuses it too);
    - an insulated wire (an IS card).
The Python command serves the insulated wire.
