"""FileQueue and TranscriptionSession: ordering, statuses, the claim race,
the run counters, the control flags, and the pause clock."""

import threading
import time

from unittest.mock import patch

from hebrewscribe.core.session import (
    DONE, FAILED, QUEUED, RUNNING, FileQueue, TranscriptionSession,
)


class TestMembership:
    def test_added_paths_queue_in_order(self):
        q = FileQueue()
        q.add("a")
        q.add("b")
        assert q.paths == ["a", "b"]
        assert q.status == {"a": QUEUED, "b": QUEUED}

    def test_remove_forgets_status_and_claim(self):
        q = FileQueue()
        for p in ("a", "b", "c"):
            q.add(p)
        q.next_file()  # claims a
        q.remove(["a", "c"])
        assert q.paths == ["b"]
        assert "a" not in q.status
        assert "a" not in q.claimed

    def test_clear_empties_everything(self):
        q = FileQueue()
        q.add("a")
        q.next_file()
        q.clear()
        assert q.paths == [] and q.status == {} and q.claimed == set()

    def test_reorder_replaces_the_order(self):
        q = FileQueue()
        for p in ("a", "b", "c"):
            q.add(p)
        q.reorder(["c", "a", "b"])
        assert q.paths == ["c", "a", "b"]

    def test_reorder_refuses_a_non_permutation(self):
        q = FileQueue()
        q.add("a")
        try:
            q.reorder(["a", "b"])
        except ValueError:
            assert q.paths == ["a"]
        else:
            raise AssertionError("a non-permutation was accepted")


class TestReorderingWhatIsStillQueued:
    """Reordering works during a run, for the files it has not reached.
    What the run has in hand keeps its place — and whether it has a file in
    hand is decided here, under the lock, not by whoever asked."""

    def _queue(self):
        q = FileQueue()
        for p in ("a", "b", "c", "d"):
            q.add(p)
        return q

    def test_queued_files_take_the_order_they_are_given(self):
        q = self._queue()
        assert q.reorder_queued(["d", "c", "b", "a"]) is True
        assert q.paths == ["d", "c", "b", "a"]

    def test_a_running_file_keeps_its_place(self):
        q = self._queue()
        q.set_status("b", RUNNING)
        assert q.reorder_queued(["b", "a", "c", "d"]) is False
        assert q.paths == ["a", "b", "c", "d"]

    def test_the_others_may_still_be_reordered_around_it(self):
        q = self._queue()
        q.set_status("b", RUNNING)
        assert q.reorder_queued(["d", "b", "c", "a"]) is True
        assert q.paths == ["d", "b", "c", "a"]

    def test_a_finished_file_keeps_its_place_too(self):
        q = self._queue()
        q.set_status("a", DONE)
        assert q.reorder_queued(["b", "a", "c", "d"]) is False

    def test_a_file_claimed_mid_decision_is_refused(self):
        """The worker takes a file while the drag is in flight. Its status
        still reads Waiting until the display catches up, so only the claim
        says it is no longer the caller's to move."""
        q = self._queue()
        assert q.next_file() == "a"          # claimed, status still queued
        assert q.status["a"] == QUEUED
        assert q.reorder_queued(["b", "a", "c", "d"]) is False
        assert q.paths == ["a", "b", "c", "d"]

    def test_a_released_claim_frees_the_file_again(self):
        q = self._queue()
        q.next_file()
        q.release_claim("a")
        assert q.reorder_queued(["b", "a", "c", "d"]) is True

    def test_a_non_permutation_is_still_refused(self):
        q = self._queue()
        try:
            q.reorder_queued(["a", "b", "c"])
        except ValueError:
            assert q.paths == ["a", "b", "c", "d"]
        else:
            raise AssertionError("a non-permutation was accepted")


class TestStatuses:
    def test_the_codes_are_engine_tokens_not_words(self):
        """The engine schedules on these; the words a user reads are
        composed in the ui layer from them."""
        from hebrewscribe.core.session import STATUS_CODES
        assert STATUS_CODES == ("queued", "running", "done", "failed",
                                "cancelled")

    def test_a_new_file_is_queued(self):
        q = FileQueue()
        q.add("a")
        assert q.status == {"a": "queued"}

    def test_set_status_records_one_file_s_own(self):
        q = FileQueue()
        q.add("a")
        q.add("b")
        q.set_status("a", "running")
        assert q.status == {"a": "running", "b": "queued"}

    def test_claimed_snapshot_is_a_copy(self):
        q = FileQueue()
        q.add("a")
        q.next_file()
        snap = q.claimed_snapshot()
        assert snap == {"a"}
        snap.add("stray")
        assert q.claimed == {"a"}

    def test_a_path_with_no_status_entry_counts_as_queued(self):
        """A path is runnable from the moment it is added — the display may
        not have recorded a status for it yet."""
        q = FileQueue()
        with q.lock:
            q.paths.append("bare")  # added the facade way, no status entry
        assert q.next_file() == "bare"


class TestTheClaimRace:
    def test_a_claimed_file_is_not_handed_out_twice(self):
        """The race the claim exists for: a file that fails in well under one
        display poll is asked for again while its status still reads queued —
        the claim, recorded at hand-out, is what refuses the second request."""
        q = FileQueue()
        q.add("a")
        q.add("b")
        assert q.next_file() == "a"
        # a's status is still queued: no display has caught up.
        assert q.status["a"] == QUEUED
        assert q.next_file() == "b"
        assert q.next_file() is None

    def test_release_makes_the_status_the_answer(self):
        q = FileQueue()
        q.add("a")
        assert q.next_file() == "a"
        q.set_status("a", FAILED)
        q.release_claim("a")
        assert q.next_file() is None  # failed, not queued
        q.set_status("a", QUEUED)
        assert q.next_file() == "a"

    def test_hammered_from_many_threads_each_path_is_handed_out_once(self):
        q = FileQueue()
        for i in range(200):
            q.add(f"p{i}")
        got, errors = [], []
        lock = threading.Lock()

        def puller():
            # Bounded, so a broken queue fails the assertions below instead
            # of hanging the suite on threads that never run out of work.
            try:
                for _ in range(400):
                    p = q.next_file()
                    if p is None:
                        return
                    with lock:
                        got.append(p)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=puller) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not errors
        assert len(got) == 200
        assert len(set(got)) == 200


class TestRunCounters:
    def test_run_total_counts_started_plus_queued(self):
        q = FileQueue()
        for p in ("a", "b", "c"):
            q.add(p)
        p = q.next_file()
        q.mark_started(p)
        q.set_status(p, RUNNING)
        assert q.run_total() == 3

    def test_a_retry_counts_once(self):
        q = FileQueue()
        q.add("a")
        q.mark_started("a")
        q.mark_started("a")
        q.set_status("a", RUNNING)
        assert q.run_total() == 1

    def test_a_status_less_path_counts_as_queued(self):
        """The queue-wide rule — no entry means queued — holds for the run
        denominator too, not only for next_file."""
        q = FileQueue()
        with q.lock:
            q.paths.append("bare")
        assert q.run_total() == 1
        q.add("b")
        assert q.run_total() == 2

    def test_never_less_than_one(self):
        assert FileQueue().run_total() == 1

    def test_reset_run_forgets_claims_and_starts(self):
        q = FileQueue()
        q.add("a")
        q.next_file()
        q.mark_started("a")
        q.reset_run()
        assert q.claimed == set() and q.run_started == set()
        assert q.next_file() == "a"

    def test_run_index_counts_the_files_begun(self):
        q = FileQueue()
        for p in ("a", "b", "c"):
            q.add(p)
        assert q.run_index() == 0
        for expected in (1, 2, 3):
            p = q.next_file()
            q.set_status(p, RUNNING)
            assert q.run_index() == expected

    def test_taking_a_file_is_what_starts_it(self):
        """No host has to record it. The terminal is not a queue display and
        never marked anything started, so a numerator that waited for one
        stayed at zero there."""
        q = FileQueue()
        q.add("a")
        assert q.next_file() == "a"
        assert q.run_started == {"a"}
        assert q.run_index() == 1

    def test_a_file_in_hand_is_counted_once(self):
        """It reads queued until the display catches up. Counting it as both
        started and queued made the total jump for as long as that lasted."""
        q = FileQueue()
        for p in ("a", "b"):
            q.add(p)
        q.next_file()
        assert q.run_total() == 2

    def test_run_index_counts_a_retry_once(self):
        """A file retried after model recovery starts twice. The run is still
        on its first file, and the numerator has to say so."""
        q = FileQueue()
        q.add("a")
        q.mark_started("a")
        q.mark_started("a")
        assert q.run_index() == 1

    def test_a_file_added_mid_run_grows_the_denominator_only(self):
        """Adding while a run is going is what the counters exist for: the
        file being worked on keeps its number and the total takes the new
        file in."""
        q = FileQueue()
        for p in ("a", "b"):
            q.add(p)
        p = q.next_file()
        q.set_status(p, RUNNING)
        assert (q.run_index(), q.run_total()) == (1, 2)
        q.add("c")
        assert (q.run_index(), q.run_total()) == (1, 3)

    def test_run_index_resets_with_the_run(self):
        q = FileQueue()
        q.add("a")
        q.mark_started("a")
        q.reset_run()
        assert q.run_index() == 0


def _session(events=None):
    q = FileQueue()
    sink = events if events is not None else []
    return TranscriptionSession(q, lambda k, pl: sink.append((k, pl))), sink


class TestSessionControls:
    def test_flags_start_clear_and_pause_released(self):
        s, _ = _session()
        assert not s.cancel_requested and not s.stop_requested
        assert s.pause_event.is_set()
        assert not s.is_running()

    def test_pause_and_resume_toggle_the_gate(self):
        s, _ = _session()
        s.pause()
        assert not s.pause_event.is_set()
        s.resume()
        assert s.pause_event.is_set()

    def test_cancel_releases_a_pause(self):
        """A paused worker is parked in wait_if_paused; cancel must free it
        or the run can never reach the cancel check."""
        s, _ = _session()
        s.pause()
        s.cancel()
        assert s.cancel_requested and s.pause_event.is_set()

    def test_stop_after_current_releases_a_pause(self):
        s, _ = _session()
        s.pause()
        s.stop_after_current()
        assert s.stop_requested and s.pause_event.is_set()


class TestSessionStart:
    def test_start_runs_the_worker_and_forwards_events(self):
        s, events = _session()
        ran = threading.Event()

        def fake_worker(host, opts):
            host.post_event("job_status", message="working")
            ran.set()

        with patch("hebrewscribe.core.worker.run_transcription_worker",
                   fake_worker):
            s.start(opts=object())
            assert ran.wait(10)
            s.thread.join(10)
        assert ("job_status", {"message": "working"}) in events
        assert not s.is_running()

    def test_start_resets_the_previous_runs_state(self):
        s, _ = _session()
        s.cancel()
        s.queue.add("a")
        s.queue.next_file()
        s.queue.mark_started("a")
        started = threading.Event()

        def fake_worker(host, opts):
            started.wait(10)

        with patch("hebrewscribe.core.worker.run_transcription_worker",
                   fake_worker):
            s.start(opts=object())
            try:
                assert not s.cancel_requested and not s.stop_requested
                assert s.queue.claimed == set()
                assert s.queue.run_started == set()
            finally:
                started.set()
                s.thread.join(10)

    def test_a_second_start_while_running_is_refused(self):
        s, _ = _session()
        gate = threading.Event()

        def fake_worker(host, opts):
            gate.wait(10)

        with patch("hebrewscribe.core.worker.run_transcription_worker",
                   fake_worker):
            s.start(opts=object())
            try:
                try:
                    s.start(opts=object())
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("second start was accepted")
            finally:
                gate.set()
                s.thread.join(10)

    def test_a_worker_crash_becomes_a_fatal_error_event(self):
        """A consumer that locked its controls at start needs something to
        release them; a crash must never be a silent dead run."""
        s, events = _session()

        def crashing_worker(host, opts):
            raise RuntimeError("boom")

        with patch("hebrewscribe.core.worker.run_transcription_worker",
                   crashing_worker):
            s.start(opts=object())
            s.thread.join(10)
        kinds = [k for k, _ in events]
        assert kinds == ["fatal_error"], kinds
        assert events[0][1]["code"] == "worker_crashed"


class TestThePauseClock:
    def test_paused_and_resumed_drive_the_clock(self):
        s, _ = _session()
        assert s.paused_now() == 0.0
        s.post_event("paused")
        time.sleep(0.05)
        mid = s.paused_now()
        assert mid > 0.0
        s.post_event("resumed")
        settled = s.paused_now()
        assert settled >= mid
        time.sleep(0.05)
        assert s.paused_now() == settled  # stopped accumulating

    def test_elapsed_subtracts_only_pauses_inside_the_interval(self):
        s, _ = _session()
        s.post_event("paused")
        time.sleep(0.05)
        s.post_event("resumed")
        baseline = s.paused_now()
        started = time.time()
        s.post_event("paused")
        time.sleep(0.1)
        s.post_event("resumed")
        elapsed = s.elapsed(started, paused_at_start=baseline)
        wall = time.time() - started
        assert elapsed < wall  # the in-interval pause came out
        assert elapsed >= 0.0

    def test_a_repeated_paused_does_not_restart_the_stopwatch(self):
        """wait_if_paused posts "paused" every loop turn; only the first one
        of a stretch may start the stopwatch."""
        s, _ = _session()
        s.post_event("paused")
        time.sleep(0.05)
        s.post_event("paused")
        s.post_event("resumed")
        assert s.paused_now() >= 0.04

    def test_the_stop_path_pairs_paused_with_resumed(self):
        """A pause that ends in "stop after current" must still post the
        resumed that restarts the consumer's clock — driven through the
        real wait_if_paused against a real session."""
        from hebrewscribe.core.hosts import wait_if_paused
        events = []
        s, _ = _session(events)
        s.pause()

        def stop_soon():
            time.sleep(0.3)
            s.stop_after_current()

        t = threading.Thread(target=stop_soon)
        t.start()
        blocked = wait_if_paused(s)
        t.join(10)
        kinds = [k for k, _ in events]
        assert "paused" in kinds
        assert kinds[-1] == "resumed", kinds
        assert blocked >= 0.2
        # The clock settled: the pause is closed and stops accumulating.
        settled = s.paused_now()
        time.sleep(0.05)
        assert s.paused_now() == settled

    def test_an_unpaused_run_pairs_too(self):
        from hebrewscribe.core.hosts import wait_if_paused
        events = []
        s, _ = _session(events)
        assert wait_if_paused(s) == 0.0
        assert [k for k, _ in events] == ["resumed"]
        assert s.paused_now() == 0.0
