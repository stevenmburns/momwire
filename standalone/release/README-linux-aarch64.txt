momwire-nec5-razor2p-linux and momwire-nec5-bs2-linux (64-bit ARM): momwire's
two NEC-5 engines as native Linux programs for aarch64, with no Python in
them. A ONE-OFF BUILD, not a supported platform: 64-bit ARM Linux is no
momwire support level, and these programs are not attached to a release.

Each answers a NEC-5 deck the way its Python command does
(`momwire-nec5-razor2p`, `momwire-nec5-bs2`), without installing Python or
momwire:

    ./momwire-nec5-razor2p-linux DECK.nec PRINTOUT.out   (EZNEC's and SimNEC's form)
    ./momwire-nec5-razor2p-linux - -                     (SimNEC's streaming form)
    ./momwire-nec5-razor2p-linux -version

The -version line is the Python command's with "-standalone" and the build
that answered added to the name:

    NEC5 momwire-nec5-razor2p-standalone-legacy [sb] 0.101.1

`legacy` is the one build there is on ARM (no AVX2 to choose between), the
same name the Python package's own ARM build reports. To use one from
SimNEC, point the NEC-5 engine setting at it.

Needs: 64-bit ARM Linux (aarch64) with glibc 2.28 or newer (RHEL/Alma 8,
Debian 10, Ubuntu 18.10 and later). Everything else is built in.

What a program does not serve yet is refused in the printout, by name
("not served by this build: ..."); the Python command serves those decks.
momwire-nec5-bs2-linux serves free space, wire loading, networks, the
extended kernel, wires above a perfect or Sommerfeld ground, a structure
wholly below a Sommerfeld ground, and wires on both sides of it.
