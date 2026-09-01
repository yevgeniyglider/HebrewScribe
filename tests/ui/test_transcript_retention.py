"""Every file keeps its own transcript, so a finished row opens its text.

The lines are stored exactly as they were rendered and inserted once when a
row is opened. Nothing here joins or re-wraps a line that already exists: a
Text line rewritten as content arrives costs seconds on a long transcript,
and a lecture is one speaker turn for a whole file.
"""

import unittest
from pathlib import Path

from hebrewscribe.core.session import DONE, QUEUED
from hebrewscribe.ui import presenter
from hebrewscribe.ui.app import READING, TranscriberApp
from tests.helpers import (install_collapsed_reveal, install_file_queue,
                           install_row_images)
from tests.ui.test_app_reorder import MockTreeview


class _Text:
    """A Text widget that records every insert it is asked to make."""

    def __init__(self):
        self.inserts = []
        self.deletes = 0

    def insert(self, index, text, *tags):
        self.inserts.append((text, tags[0] if tags else None))

    def delete(self, *_a):
        self.deletes += 1
        self.inserts.clear()

    def see(self, _index):
        pass

    def configure(self, **_kw):
        pass

    def get(self, *_a):
        return "".join(t for t, _ in self.inserts)


class RetentionHarness:
    """The parts of TranscriberApp that keep and replay a transcript."""

    _append_preview = TranscriberApp._append_preview
    _update_copy_link = TranscriberApp._update_copy_link
    _remember_preview = TranscriberApp._remember_preview
    _note_speaker = TranscriberApp._note_speaker
    _open_transcript = TranscriberApp._open_transcript
    _reset_preview = TranscriberApp._reset_preview
    _stop_reading = TranscriberApp._stop_reading
    _bidi_display = staticmethod(TranscriberApp._bidi_display)
    _is_queued = TranscriberApp._is_queued
    _row_image = TranscriberApp._row_image
    _row_cells = TranscriberApp._row_cells
    _shown_status = TranscriberApp._shown_status
    _transcript_cell = TranscriberApp._transcript_cell
    _status_tag = staticmethod(TranscriberApp._status_tag)
    set_tree_row = TranscriberApp.set_tree_row
    _row_tags = TranscriberApp._row_tags

    def __init__(self, paths=("a.wav", "b.wav")):
        install_file_queue(self, list(paths), {p: DONE for p in paths})
        self.file_items = {}
        self.file_tree = MockTreeview()
        self.file_durations = {}
        self.file_errors = {}
        self.file_outputs = {p: [f"/out/{Path(p).stem}.txt"] for p in paths}
        self.file_previews = {}
        self.preview_text = _Text()
        self._preview_has_content = False
        self._preview_labeled = False
        self._current_file_path = None
        self._reading_path = None
        self._transcript_header_var = _Var()
        self._copy_row = _Row()
        install_row_images(self)
        install_collapsed_reveal(self)
        self._preview_container = object()
        for idx, path in enumerate(self.file_paths):
            self.file_items[path] = self.file_tree.insert(
                "", "end", text=path, values=("", "", ""))

    def _get_preview_text_tag(self):
        return "ltr"

    def _show_transcript_header(self, _path):
        pass

    def stream(self, path, lines, label=None):
        """Transcribe *path*, one segment per line."""
        self._current_file_path = path
        self._reset_preview()
        for idx, line in enumerate(lines):
            self._append_preview(line, speaker_label=label if idx == 0 else None,
                                 new_turn=idx == 0)

    def cell_status(self, path):
        return self.file_tree.item(self.file_items[path], "values")[1]


class _Row:
    """The strip along the panel's bottom edge, on screen or not."""

    def __init__(self):
        self.shown = False

    def pack(self, **_kw):
        self.shown = True

    def pack_forget(self):
        self.shown = False

    def winfo_manager(self):
        return "pack" if self.shown else ""


class _Var:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class TestEachFileKeepsItsOwnLines(unittest.TestCase):
    def test_streaming_records_what_it_rendered(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one", "two"])
        self.assertEqual([text for text, _ in h.file_previews["a.wav"]],
                         ["one\n", "two\n"])

    def test_a_second_file_keeps_its_own(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h.stream("b.wav", ["two"])
        self.assertEqual([t for t, _ in h.file_previews["a.wav"]], ["one\n"])
        self.assertEqual([t for t, _ in h.file_previews["b.wav"]], ["two\n"])

    def test_a_speaker_label_is_kept_as_its_own_line(self):
        h = RetentionHarness()
        h.stream("a.wav", ["hello"], label="דובר 1")
        texts = [t for t, _ in h.file_previews["a.wav"]]
        self.assertEqual(len(texts), 2)
        self.assertTrue(texts[0].endswith("\n"))
        self.assertEqual(texts[1], "hello\n")

    def test_text_arriving_with_no_file_in_hand_is_not_kept(self):
        h = RetentionHarness()
        h._current_file_path = None
        h._append_preview("stray")
        self.assertEqual(h.file_previews, {})


class TestOpeningAFilesTranscript(unittest.TestCase):
    def test_every_line_is_inserted_once(self):
        h = RetentionHarness()
        h.stream("a.wav", [f"segment {i}" for i in range(5)])
        h.stream("b.wav", ["elsewhere"])
        h._open_transcript("a.wav")
        self.assertEqual([t for t, _ in h.preview_text.inserts],
                         [f"segment {i}\n" for i in range(5)])

    def test_opening_it_replaces_what_the_pane_held(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h.stream("b.wav", ["two"])
        h._open_transcript("a.wav")
        self.assertEqual(h.preview_text.get(), "one\n")

    def test_a_long_transcript_costs_one_insert_per_line(self):
        # The cost has to stay flat in the number of segments: a rebuild
        # would show up here as more inserts than lines.
        h = RetentionHarness()
        h.stream("a.wav", [f"segment {i}" for i in range(500)])
        h._open_transcript("a.wav")
        self.assertEqual(len(h.preview_text.inserts), 500)

    def test_a_file_with_no_transcript_leaves_the_pane_alone(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        before = list(h.preview_text.inserts)
        h._open_transcript("b.wav")
        self.assertEqual(h.preview_text.inserts, before)


class TestCopyingWhatThePanelHolds(unittest.TestCase):
    """"Copy to clipboard" lives along the panel's bottom edge and appears
    once there is something to copy."""

    def test_an_empty_panel_offers_nothing(self):
        h = RetentionHarness()
        h._reset_preview()
        self.assertFalse(h._copy_row.shown)

    def test_text_arriving_offers_it(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        self.assertTrue(h._copy_row.shown)

    def test_opening_a_transcript_offers_it(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h._reset_preview()
        h._open_transcript("a.wav")
        self.assertTrue(h._copy_row.shown)

    def test_starting_the_next_file_takes_it_away_again(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h._current_file_path = "b.wav"
        h._reset_preview()
        self.assertFalse(h._copy_row.shown)


class TestTheRowBeingReadSaysSo(unittest.TestCase):
    def test_the_open_file_reads_Reading(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h._open_transcript("a.wav")
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(READING))

    def test_opening_another_hands_the_word_over(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h.stream("b.wav", ["two"])
        h._open_transcript("a.wav")
        h._open_transcript("b.wav")
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(DONE))
        self.assertEqual(h.cell_status("b.wav"),
                         presenter.status_text(READING))

    def test_a_row_that_is_not_finished_never_reads_Reading(self):
        h = RetentionHarness()
        h.file_status["a.wav"] = QUEUED
        h._reading_path = "a.wav"
        h.set_tree_row("a.wav")
        self.assertEqual(h.cell_status("a.wav"),
                         presenter.status_text(QUEUED))


class TestTheRunTakesThePanelBack(unittest.TestCase):
    """A finished row can be opened while the next file is still being
    transcribed. The two texts belong to different files, so the live one
    arrives in a pane of its own rather than under the one on screen."""

    def _reading_during_a_run(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h._open_transcript("a.wav")
        h._current_file_path = "b.wav"
        h._append_preview("two")
        return h

    def test_the_live_segment_has_the_pane_to_itself(self):
        self.assertEqual(self._reading_during_a_run().preview_text.get(),
                         "two\n")

    def test_the_row_stops_saying_its_text_is_on_screen(self):
        h = self._reading_during_a_run()
        self.assertIsNone(h._reading_path)
        self.assertEqual(h.cell_status("a.wav"), presenter.status_text(DONE))

    def test_each_file_still_keeps_its_own_lines(self):
        h = self._reading_during_a_run()
        self.assertEqual([t for t, _ in h.file_previews["a.wav"]], ["one\n"])
        self.assertEqual([t for t, _ in h.file_previews["b.wav"]], ["two\n"])


class TestClearingThePanelClearsTheRow(unittest.TestCase):
    """The word on the row is what the panel is showing, so whatever
    empties the panel has to reach the row that claimed it."""

    def test_the_next_file_takes_the_word_off_the_row(self):
        h = RetentionHarness()
        h.stream("a.wav", ["one"])
        h._open_transcript("a.wav")
        h._current_file_path = "b.wav"
        h._reset_preview()
        self.assertIsNone(h._reading_path)
        self.assertEqual(h.cell_status("a.wav"), presenter.status_text(DONE))


class _ClearHarness(RetentionHarness):
    """RetentionHarness, plus what "Clear session" reaches on its way out."""

    def _refresh_queue_subtitle(self, added=0):
        pass

    clear_files = TranscriberApp.clear_files
    _count_by_status = TranscriberApp._count_by_status

    def __init__(self, paths=("a.wav", "b.wav")):
        super().__init__(paths)
        self._session_run_count = 0
        self._session_audio_total = 0.0
        self._session_wall_total = 0.0
        self._session_done_count = 0
        self._session_failed_count = 0
        self._run_locked = False
        self.logged = []
        self.refreshed = 0

    def _run_active(self):
        return False

    def _hide_result_card(self):
        pass

    def refresh_file_tree(self):
        self.refreshed += 1
        for path in list(self.file_items):
            if path not in self.file_paths:
                self.file_tree.delete(self.file_items.pop(path))

    def update_overall_summary(self):
        pass

    def _update_contextual_banner(self):
        pass

    def _update_queue_button_state(self):
        pass

    def log(self, message):
        self.logged.append(message)


class _NeverPacked:
    @staticmethod
    def winfo_manager():
        return ""


class TestClearingTheSessionClearsThePanel(unittest.TestCase):
    """Clearing the session empties the queue, so it has to empty the panel
    too: the text on screen belongs to a file that is no longer here, and a
    reader has no way to tell that from a transcript still in the queue."""

    def _cleared(self):
        h = _ClearHarness()
        h._run_details_frame = _NeverPacked()
        h.stream("a.wav", ["one"])
        h._open_transcript("a.wav")
        assert h.preview_text.get("1.0", "end").strip()
        h.clear_files()
        return h

    def test_the_panel_is_emptied(self):
        h = self._cleared()
        self.assertEqual(h.preview_text.get("1.0", "end").strip(), "")

    def test_nothing_is_left_being_read(self):
        h = self._cleared()
        self.assertIsNone(h._reading_path)
        self.assertFalse(h._preview_has_content)

    def test_the_queue_goes_with_it(self):
        h = self._cleared()
        self.assertEqual(h.file_paths, [])


if __name__ == "__main__":
    unittest.main()
