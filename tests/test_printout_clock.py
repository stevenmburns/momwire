"""`printout_clock.mask_clocks`: a printout's clock fields mask to the same
text whatever they read, padding included.

The stable-path tripwire used to keep each field's padding and mask only its
digits. FILL= is F9.3, so ``    9.999`` and ``   10.000`` are the same width
with one space traded for a digit: a fill that crossed 10 s on a loaded box
masked to ``FILL=   <clock>`` against the golden's ``FILL=    <clock>`` and
failed with nothing moved but time."""

from printout_clock import CLOCK_MASK, mask_clocks

FILL = "                        FILL={:9.3f} SEC.,  FACTOR={:9.3f} SEC."
RUN = " RUN TIME ={:10.3f}"
NEC2 = "                               FILL: {} msec  FACTOR: {} msec"


def test_a_field_masks_the_same_on_either_side_of_a_digit_boundary():
    for fast, slow in ((9.999, 10.0), (0.012, 123.456), (99.9, 100.0)):
        assert mask_clocks(FILL.format(fast, fast)) == mask_clocks(
            FILL.format(slow, slow)
        )
        assert mask_clocks(RUN.format(fast)) == mask_clocks(RUN.format(slow))
    assert mask_clocks(NEC2.format(2, 0)) == mask_clocks(NEC2.format(12345, 678))


def test_the_mask_takes_the_padding_and_leaves_the_layout_around_it():
    assert mask_clocks(FILL.format(0.012, 1.5)) == (
        f"                        FILL= {CLOCK_MASK} SEC.,  FACTOR= {CLOCK_MASK} SEC."
    )
    assert mask_clocks(RUN.format(0.25) + " SEC. (WALL CLOCK)") == (
        f" RUN TIME = {CLOCK_MASK} SEC. (WALL CLOCK)"
    )


def test_an_old_golden_masks_to_a_fresh_render_and_the_mask_is_idempotent():
    old_golden = f" RUN TIME =     {CLOCK_MASK}\n" + (
        f"                        FILL=    {CLOCK_MASK} SEC.,  FACTOR=    {CLOCK_MASK} SEC."
    )
    fresh = RUN.format(10.5) + "\n" + FILL.format(12.0, 0.0)
    assert mask_clocks(old_golden) == mask_clocks(fresh)
    assert mask_clocks(mask_clocks(fresh)) == mask_clocks(fresh)


def test_bytes_mask_as_text_does():
    text = RUN.format(3.25) + "\r\n" + FILL.format(10.0, 0.001) + "\r\n"
    assert mask_clocks(text.encode("latin-1")) == mask_clocks(text).encode("latin-1")


def test_nothing_but_the_clock_fields_moves():
    text = "  0.12345E+02 FILL\n FACTOR 3.0\n RUN TIME\n"
    assert mask_clocks(text) == text
