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


class TestTheReset:
    def test_a_new_pass_starts_clean(self):
        s = EtaSmoother()
        s.update(0.0, 540.0)
        s.reset(warmup=20.0)
        assert s.displayed is None
        assert s.update(100.0, 300.0) is None
