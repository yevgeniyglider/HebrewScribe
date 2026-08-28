"""FileQueue: ordering, statuses, the claim race, and the run counters."""

import threading

from hebrewscribe.core.session import FileQueue


class TestMembership:
    def test_added_paths_queue_in_order(self):
        q = FileQueue()
        q.add("a")
        q.add("b")
        assert q.paths == ["a", "b"]
        assert q.snapshot() == {"a": "Queued", "b": "Queued"}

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


class TestStatuses:
    def test_counts_by_status(self):
        q = FileQueue()
        for p in ("a", "b", "c"):
            q.add(p)
        q.set_status("a", "Done")
        q.set_status("b", "Failed")
        assert q.counts_by_status() == {"Done": 1, "Failed": 1, "Queued": 1}

    def test_requeue_returns_the_changed_paths_in_order(self):
        q = FileQueue()
        for p in ("a", "b", "c", "d"):
            q.add(p)
        q.set_status("a", "Cancelled")
        q.set_status("c", "Failed")
        q.set_status("d", "Cancelled")
        assert q.requeue({"Cancelled"}) == ["a", "d"]
        assert q.status["a"] == "Queued" and q.status["c"] == "Failed"
        assert q.requeue({"Failed"}) == ["c"]

    def test_replace_statuses_adopts_the_mapping_wholesale(self):
        q = FileQueue()
        q.add("a")
        q.add("b")
        q.set_status("a", "Running")
        q.replace_statuses({"a": "Done", "b": "Failed"})
        assert q.status == {"a": "Done", "b": "Failed"}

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
        assert q.counts_by_status() == {"Queued": 1}


class TestTheClaimRace:
    def test_a_claimed_file_is_not_handed_out_twice(self):
        """The race the claim exists for: a file that fails in well under one
        display poll is asked for again while its status still reads Queued —
        the claim, recorded at hand-out, is what refuses the second request."""
        q = FileQueue()
        q.add("a")
        q.add("b")
        assert q.next_file() == "a"
        # a's status is still "Queued": no display has caught up.
        assert q.status["a"] == "Queued"
        assert q.next_file() == "b"
        assert q.next_file() is None

    def test_release_makes_the_status_the_answer(self):
        q = FileQueue()
        q.add("a")
        assert q.next_file() == "a"
        q.set_status("a", "Failed")
        q.release_claim("a")
        assert q.next_file() is None  # Failed, not Queued
        q.requeue({"Failed"})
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
        q.set_status(p, "Running")
        assert q.run_total() == 3

    def test_a_retry_counts_once(self):
        q = FileQueue()
        q.add("a")
        q.mark_started("a")
        q.mark_started("a")
        q.set_status("a", "Running")
        assert q.run_total() == 1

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
