"""The smoothed time-left figure: settles before it speaks, steps down a
minute at a time, and never creeps upward over a wobble."""

from hebrewscribe.ui.eta import EtaSmoother


class TestTheWarmup:
    def test_silent_through_the_warmup(self):
        s = EtaSmoother(warmup=20.0)
        assert s.update(0.0, 540.0) is None
        assert s.update(10.0, 520.0) is None

    def test_speaks_once_the_warmup_has_passed(self):
        s = EtaSmoother(warmup=20.0)
        s.update(0.0, 540.0)
        assert s.update(21.0, 300.0) == 300.0

    def test_no_warmup_speaks_at_once(self):
        s = EtaSmoother()
        assert s.update(0.0, 300.0) == 300.0

    def test_the_warmup_clock_starts_at_the_first_estimate(self):
        """Warm-up counts watched samples, not silence before them."""
        s = EtaSmoother(warmup=20.0)
        assert s.update(100.0, 540.0) is None
        assert s.update(115.0, 520.0) is None
        assert s.update(121.0, 500.0) is not None


class TestTheDisplayedFigureIsCalm:
    def _settled(self, value=540.0):
        s = EtaSmoother()
        s.update(0.0, value)
        return s

    def test_a_missing_estimate_leaves_the_promise_standing(self):
        s = self._settled()
        assert s.update(1.0, None) == 540.0

    def test_a_wobble_upward_is_absorbed(self):
        """The measured run published 3 minutes, then 4, then 3 again.
        A small rise is noise; the display holds."""
        s = self._settled(180.0)
        for t, eta in enumerate((190.0, 200.0, 210.0), start=1):
            assert s.update(float(t), eta) == 180.0

    def test_a_genuine_slip_is_published(self):
        s = self._settled(180.0)
        shown = 180.0
        for t in range(1, 60):
            shown = s.update(float(t), 400.0)
        assert shown > 180.0 * 1.25

    def test_a_fall_waits_for_a_decisive_crossing(self):
        """Dithering on a minute boundary must not flap the words."""
        s = self._settled(500.0)  # displays as "8 minutes"
        assert s.update(1.0, 470.0) == 500.0
        # Feed 470 until the average settles: still inside the margin.
        for t in range(2, 40):
            held = s.update(float(t), 470.0)
        assert held == 500.0

    def test_a_clear_fall_steps_down(self):
        s = self._settled(500.0)
        shown = 500.0
        for t in range(1, 40):
            shown = s.update(float(t), 430.0)
        assert shown < 450.0

    def test_the_last_minute_follows_the_estimate_down(self):
        """Below the floor the words are one reading, so there is nothing
        to protect."""
        s = self._settled(70.0)
        for t in range(1, 40):
            shown = s.update(float(t), 30.0)
        assert shown < 60.0


class TestTheCountdownAges:
    """With decay on, the published figure falls with the clock between
    samples — a countdown must not hold one number for minutes and then
    rush. Off by default: a throughput figure must not erode."""

    def test_without_decay_the_figure_holds(self):
        s = EtaSmoother()
        s.update(0.0, 300.0)
        assert s.update(60.0, None) == 300.0

    def test_with_decay_the_promise_ages(self):
        s = EtaSmoother(decay=True)
        s.update(0.0, 300.0)
        assert s.update(10.0, None) == 290.0

    def test_a_long_gap_is_capped(self):
        """A pause delivers no samples; resuming must not devour the
        promise for the time the run stood still."""
        s = EtaSmoother(decay=True)
        s.update(0.0, 300.0)
        assert s.update(120.0, None) == 285.0

    def test_decay_and_estimates_compose(self):
        s = EtaSmoother(decay=True)
        s.update(0.0, 300.0)
        # Steady estimates a little above the aged figure are absorbed by
        # the rise threshold; the display keeps easing down.
        shown = s.update(5.0, 300.0)
        assert shown == 295.0

    def test_aging_alone_never_rearms_a_rise(self):
        """The rise is judged against the last published promise: a
        frozen engine estimate over a long stretch of decay must tick
        the clock down, never snap it back up."""
        s = EtaSmoother(decay=True)
        s.update(0.0, 300.0)
        shown = 300.0
        for i in range(1, 13):
            now = shown_prev = shown
            shown = s.update(i * 10.0, 300.0)
            assert shown <= shown_prev
        # Two minutes of the same estimate: the display has aged well
        # below it and never once published a rise.
        assert shown < 200.0

    def test_decay_stops_at_the_last_minute_boundary(self):
        """The clock alone spends the promise only down to the last
        minute: while the engine still promises more, the display never
        says "less than a minute"."""
        s = EtaSmoother(decay=True)
        s.update(0.0, 300.0)
        for i in range(1, 400):
            shown = s.update(float(i), 300.0)
            assert shown >= 60.0
        assert shown == 60.0

    def test_below_the_floor_the_estimate_still_leads_down(self):
        """A sub-minute display published by the engine keeps aging to
        zero — down there the words are one reading either way."""
        s = EtaSmoother(decay=True)
        s.update(0.0, 45.0)
        assert s.update(10.0, None) == 35.0

    def test_a_genuine_slip_still_raises_the_promise(self):
        s = EtaSmoother(decay=True)
        s.update(0.0, 300.0)
        s.update(10.0, 300.0)
        # The engine reports a real slip past the rise threshold.
        for i in range(20):
            shown = s.update(20.0 + i, 600.0)
        assert shown > 300.0

    def test_a_fall_republishes_the_promise(self):
        """After a published fall, the next rise is judged against the
        new, lower promise — not the one from before the fall."""
        s = EtaSmoother(decay=True)
        s.update(0.0, 400.0)
        for i in range(30):
            s.update(1.0 + i * 0.1, 150.0)
        assert s.displayed < 250.0
        promise_after_fall = s.displayed
        for i in range(30):
            shown = s.update(10.0 + i * 0.1, promise_after_fall * 1.6)
        assert shown > promise_after_fall


class TestTheReset:
    def test_a_new_pass_starts_clean(self):
        s = EtaSmoother()
        s.update(0.0, 540.0)
        s.reset(warmup=20.0)
        assert s.displayed is None
        assert s.update(100.0, 300.0) is None
