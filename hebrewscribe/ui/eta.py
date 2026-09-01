"""One displayed time-left value per pass, smoothed and slow to change.

The engine posts a fresh estimate several times a second, and the early ones
are the worst: a cumulative speed sample opens far too high while the model
warms up, and minute-rounding then publishes every wobble. The card is a
promise, so the figure it shows must move like one — settle before it speaks,
step down a minute at a time, and never creep upward over a wobble.

Pure arithmetic, no tkinter: the app feeds it every engine estimate and
renders only what it returns.
"""

from typing import Optional

# Weight of each new sample against the running estimate.
_ALPHA = 0.25
# A fall publishes only once the estimate sits this far past the displayed
# minute's boundary, so a value dithering on the line cannot flap the words.
_FALL_MARGIN_SEC = 30.0
# A rise publishes only when the estimate has genuinely slipped, not when it
# wobbles: the smoothed value must exceed the displayed one by this fraction.
_RISE_THRESHOLD = 0.25
# Below the last minute the words are one reading ("less than a minute"),
# so the display simply follows the estimate down.
_FLOOR_SEC = 60.0
# A countdown ages by at most this much per sample. The cap is what keeps
# a pause — during which no samples arrive at all — from devouring the
# promise the moment the run resumes.
_DECAY_CAP_SEC = 15.0


class EtaSmoother:
    """The seconds-left figure the run card displays for one pass.

    With *decay* on, the published figure also ages with the clock between
    samples: a countdown that moves only when a new estimate crosses a
    threshold holds one number for minutes and then rushes, which reads as
    a broken clock. Decay is for countdowns only — a throughput figure
    must not erode with time.
    """

    def __init__(self, warmup: float = 0.0, decay: bool = False):
        self._decay = decay
        self.reset(warmup)

    def reset(self, warmup: float = 0.0) -> None:
        """Start a new pass: hold for *warmup* seconds of samples before
        the first figure, then publish by the stepping rules."""
        self._warmup = warmup
        self._first_sample = None
        self._smoothed = None
        self._displayed: Optional[float] = None
        # The last level actually published, unaged. The rise test reads
        # this rather than the decayed display: a figure lowered only by
        # the clock must not count as evidence the run slipped.
        self._promise: Optional[float] = None
        self._last_now: Optional[float] = None

    @property
    def displayed(self) -> Optional[float]:
        """What the card is currently showing, in seconds, or None."""
        return self._displayed

    def update(self, now: float, eta: Optional[float]) -> Optional[float]:
        """Feed one engine estimate; return the value to display.

        *now* is a monotonic clock reading. An estimate the engine cannot
        give leaves the display where it was — the figure is a promise, and
        a promise is not withdrawn over one silent event.
        """
        if (self._decay and self._displayed is not None
                and self._last_now is not None):
            aged = min(max(0.0, now - self._last_now), _DECAY_CAP_SEC)
            lowered = max(0.0, self._displayed - aged)
            # The clock alone spends the promise only down to the last
            # minute's boundary: "less than a minute" claims the pass is
            # ending, and only an engine estimate may say that.
            if self._displayed >= _FLOOR_SEC:
                lowered = max(_FLOOR_SEC, lowered)
            self._displayed = lowered
        self._last_now = now
        if eta is None or eta < 0:
            return self._displayed
        if self._first_sample is None:
            self._first_sample = now
        if now - self._first_sample < self._warmup:
            return self._displayed
        if self._smoothed is None:
            self._smoothed = float(eta)
        else:
            self._smoothed = (_ALPHA * float(eta)
                              + (1.0 - _ALPHA) * self._smoothed)
        value = self._smoothed
        if self._displayed is None:
            self._displayed = value
            self._promise = value
            return self._displayed
        if value >= self._displayed:
            # Judged against the promise, not the aged display: decay
            # walking the figure down must never re-arm the rise.
            if value > self._promise * (1.0 + _RISE_THRESHOLD):
                self._displayed = value
                self._promise = value
            return self._displayed
        if value < _FLOOR_SEC:
            self._displayed = value
            self._promise = value
            return self._displayed
        boundary = (self._displayed // 60.0) * 60.0
        if value <= boundary - _FALL_MARGIN_SEC:
            self._displayed = value
            self._promise = value
        return self._displayed
