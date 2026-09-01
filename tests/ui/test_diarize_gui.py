"""GUI-slice tests for the diarization feature: config keys, run options,
readiness gating, device display mapping, and event level passthrough.

Headless: harness classes carry only the attributes each unbound
TranscriberApp method reads (established pattern of test_app_incremental.py).
"""

import pytest

import hebrewscribe.ui.app as app_mod
from hebrewscribe.ui.app import TranscriberApp
from hebrewscribe.core.utils import load_json, save_json


class _FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


def _run_options_harness(**overrides):
    h = type("RunOptsHarness", (), {})()
    h.format_vars = {"txt": _FakeVar(True), "srt": _FakeVar(False),
                     "json": _FakeVar(False)}
    h.beam_size_var = _FakeVar("5")
    h.batch_size_var = _FakeVar("0")
    h.num_speakers_var = _FakeVar("0")
    h.backend_var = _FakeVar("faster-whisper")
    h.output_dir_var = _FakeVar("/tmp/out")
    h.language_var = _FakeVar("he")
    h.task_var = _FakeVar("transcribe")
    h.device_var = _FakeVar("cpu")
    h.compute_type_var = _FakeVar("int8")
    h.vad_var = _FakeVar(True)
    h.condition_on_previous_text_var = _FakeVar(False)
    h.diarize_var = _FakeVar(False)
    h.diarize_device_var = _FakeVar("auto")
    h.overwrite_outputs_var = _FakeVar(False)
    h.get_selected_model_spec = lambda: "tiny"
    for name, value in overrides.items():
        setattr(h, name, value)
    return h


class TestGetRunOptions:
    def _opts(self, harness):
        return TranscriberApp.get_run_options(harness)

    def test_defaults_off(self):
        opts = self._opts(_run_options_harness())
        assert opts.diarize is False
        assert opts.num_speakers == 0
        assert opts.diarize_device == "auto"

    def test_exact_count_passthrough(self):
        h = _run_options_harness(diarize_var=_FakeVar(True),
                                 num_speakers_var=_FakeVar("3"),
                                 diarize_device_var=_FakeVar("cpu"))
        opts = self._opts(h)
        assert opts.diarize is True
        assert opts.num_speakers == 3
        assert opts.diarize_device == "cpu"

    def test_zero_is_auto_not_error(self):
        opts = self._opts(_run_options_harness(
            diarize_var=_FakeVar(True), num_speakers_var=_FakeVar("0")))
        assert opts.num_speakers == 0

    def test_non_int_raises(self):
        with pytest.raises(ValueError, match="Number of speakers"):
            self._opts(_run_options_harness(num_speakers_var=_FakeVar("abc")))

    def test_negative_raises(self):
        with pytest.raises(ValueError, match=">= 0"):
            self._opts(_run_options_harness(num_speakers_var=_FakeVar("-1")))


class _ReadinessHarness:
    def __init__(self):
        self.worker_thread = None
        self._run_locked = False
        self.file_paths = ["/a/x.wav"]
        self.model_var = _FakeVar("Tiny")
        # The save persists the spec behind the selected label.
        self.model_map = {"Tiny": "Systran/faster-whisper-tiny"}
        self.output_dir_var = _FakeVar("/tmp/out")
        self.format_vars = {"txt": _FakeVar(True)}
        self.beam_size_var = _FakeVar("5")
        self.batch_size_var = _FakeVar("0")
        self.diarize_var = _FakeVar(False)
        self.num_speakers_var = _FakeVar("0")
        self.readiness_var = _FakeVar("")
        self.readiness_label = _FakeLabel()
        self.start_button = object()
        self.enabled_calls = []
        self._recording_locked = False
        self._recorder = None

    def _set_button_enabled(self, btn, enabled):
        self.enabled_calls.append(enabled)


class _FakeLabel:
    def __init__(self):
        self.configured = {}

    def configure(self, **kw):
        self.configured.update(kw)


_ReadinessHarness._check_readiness = TranscriberApp._check_readiness
# The check states the same answer on the plan card; the harness has no
# card, and the method returns on the widget it cannot find.
_ReadinessHarness._refresh_plan_card = TranscriberApp._refresh_plan_card
_ReadinessHarness._run_active = TranscriberApp._run_active
_ReadinessHarness._recording_active = TranscriberApp._recording_active


class TestReadiness:
    def test_clean_when_diarize_off(self):
        h = _ReadinessHarness()
        h._check_readiness()
        assert h.readiness_var.get() == ""
        assert h.enabled_calls[-1] is True

    def test_issue_when_pyannote_missing_and_on(self, monkeypatch):
        monkeypatch.setattr(app_mod, "_HAS_PYANNOTE", False)
        h = _ReadinessHarness()
        h.diarize_var = _FakeVar(True)
        h._check_readiness()
        assert "pyannote" in h.readiness_var.get()
        assert h.enabled_calls[-1] is False

    def test_clean_when_pyannote_present_and_on(self, monkeypatch):
        monkeypatch.setattr(app_mod, "_HAS_PYANNOTE", True)
        h = _ReadinessHarness()
        h.diarize_var = _FakeVar(True)
        h._check_readiness()
        assert h.readiness_var.get() == ""

    def test_dictation_lock_outranks_readiness(self):
        """Clearing "Identify speakers" for dictation fires the readiness
        trace. If readiness answered, it would re-enable the Start button that
        dictation had just frozen, and a batch could start over a live mic."""
        h = _ReadinessHarness()
        h._recording_locked = True
        h._check_readiness()
        assert h.enabled_calls == []

    def test_num_speakers_validation(self):
        h = _ReadinessHarness()
        h.num_speakers_var = _FakeVar("x")
        h._check_readiness()
        assert "must be an integer" in h.readiness_var.get()
        h2 = _ReadinessHarness()
        h2.num_speakers_var = _FakeVar("-2")
        h2._check_readiness()
        assert ">= 0" in h2.readiness_var.get()
        h3 = _ReadinessHarness()
        h3.num_speakers_var = _FakeVar("5")
        h3._check_readiness()
        assert h3.readiness_var.get() == ""


class TestInitialGating:
    def test_stale_saved_true_forced_off_when_engine_absent(self):
        assert TranscriberApp._diarize_enabled_initial(True, False) is False

    def test_saved_true_kept_when_engine_present(self):
        assert TranscriberApp._diarize_enabled_initial(True, True) is True

    def test_saved_false_stays_false(self):
        assert TranscriberApp._diarize_enabled_initial(False, True) is False

    def test_non_bool_config_coerced(self):
        assert TranscriberApp._diarize_enabled_initial("yes", True) is True
        assert TranscriberApp._diarize_enabled_initial(0, True) is False


class _ConfigHarness:
    def __init__(self):
        self.config_data = {}
        self.output_dir_var = _FakeVar("/tmp/out")
        self.backend_var = _FakeVar("faster-whisper")
        self.language_var = _FakeVar("he")
        self.model_var = _FakeVar("Tiny")
        # The save persists the spec behind the selected label.
        self.model_map = {"Tiny": "Systran/faster-whisper-tiny"}
        self.task_var = _FakeVar("transcribe")
        self.device_var = _FakeVar("auto")
        self.compute_type_var = _FakeVar("auto")
        self.beam_size_var = _FakeVar("5")
        self.vad_var = _FakeVar(True)
        self.condition_on_previous_text_var = _FakeVar(False)
        self.batch_size_var = _FakeVar("0")
        self.speed_preset_var = _FakeVar("quality")
        self.format_vars = {"txt": _FakeVar(True)}
        self.prevent_sleep_var = _FakeVar(True)
        self._experimental_recording_var = _FakeVar(False)
        self.overwrite_outputs_var = _FakeVar(False)
        self.diarize_var = _FakeVar(False)
        self.num_speakers_var = _FakeVar("0")
        self.diarize_device_var = _FakeVar("auto")
        self._diarize_before_recording = None
        self.saved = False

    def save_config(self):
        self.saved = True


_ConfigHarness.save_config_from_ui = TranscriberApp.save_config_from_ui
_ConfigHarness._set_recording_locked = TranscriberApp._set_recording_locked


class TestConfigPersistence:
    def test_round_trip_values(self):
        h = _ConfigHarness()
        h.diarize_var = _FakeVar(True)
        h.num_speakers_var = _FakeVar("4")
        h.diarize_device_var = _FakeVar("cpu")
        h.save_config_from_ui()
        assert h.config_data["last_diarize"] is True
        assert h.config_data["last_num_speakers"] == 4
        assert h.config_data["diarize_device"] == "cpu"
        assert h.saved

    def test_bad_num_speakers_keeps_previous(self):
        h = _ConfigHarness()
        h.config_data["last_num_speakers"] = 2
        h.num_speakers_var = _FakeVar("garbage")
        h.save_config_from_ui()
        assert h.config_data["last_num_speakers"] == 2

    def test_disk_round_trip_types(self, tmp_path):
        p = tmp_path / "cfg.json"
        save_json(p, {"last_diarize": True, "last_num_speakers": 3,
                      "diarize_device": "cpu"})
        loaded = load_json(p, {})
        assert loaded["last_diarize"] is True
        assert loaded["last_num_speakers"] == 3
        assert loaded["diarize_device"] == "cpu"


class TestDictationHoldsSpeakerIdentificationOff:
    """Live dictation has no speaker pass, so the plan must not claim one."""

    def _harness(self, ticked):
        h = _ConfigHarness()
        h.diarize_var = _FakeVar(ticked)
        h.start_button = object()
        h.start_enabled = []
        h._recording_locked = False
        h._recorder = None
        h._run_locked = False
        h.worker_thread = None
        h._set_button_enabled = lambda btn, on: h.start_enabled.append(on)
        h._check_readiness = lambda: h.start_enabled.append(True)
        return h

    def test_recording_clears_the_choice(self):
        h = self._harness(True)
        h._set_recording_locked(True)
        assert h.diarize_var.get() is False

    def test_one_owner_freezes_start_with_the_choice(self):
        """Both things dictation holds move together, through one call."""
        h = self._harness(True)
        h._set_recording_locked(True)
        assert h.start_enabled == [False]
        h._set_recording_locked(False)
        assert h.start_enabled == [False, True]

    def test_stopping_puts_the_setting_back(self):
        h = self._harness(True)
        h._set_recording_locked(True)
        h._set_recording_locked(False)
        assert h.diarize_var.get() is True

    def test_the_cleared_choice_is_never_persisted(self):
        """Quitting mid-dictation must not save what the app itself cleared."""
        h = self._harness(True)
        h._set_recording_locked(True)
        h.save_config_from_ui()
        assert h.config_data["last_diarize"] is True

    def test_the_preference_survives_a_repeated_lock(self):
        h = self._harness(True)
        h._set_recording_locked(True)
        h._set_recording_locked(True)
        h._set_recording_locked(False)
        assert h.diarize_var.get() is True

    def test_a_choice_already_off_comes_back_off(self):
        h = self._harness(False)
        h._set_recording_locked(True)
        h._set_recording_locked(False)
        assert h.diarize_var.get() is False


class TestDeviceDisplayMapping:
    def test_display_to_code(self):
        h = type("H", (), {})()
        h._DIARIZE_DEVICE_DISPLAY = TranscriberApp._DIARIZE_DEVICE_DISPLAY
        h._diarize_device_display_var = _FakeVar("CPU")
        h.diarize_device_var = _FakeVar("auto")
        TranscriberApp._on_diarize_device_display_changed(h)
        assert h.diarize_device_var.get() == "cpu"
        h._diarize_device_display_var = _FakeVar("Auto (MPS)")
        TranscriberApp._on_diarize_device_display_changed(h)
        assert h.diarize_device_var.get() == "auto"


class TestPresetOrthogonality:
    def test_detect_preset_ignores_diarize_vars(self):
        h = type("H", (), {"SPEED_PRESETS": TranscriberApp.SPEED_PRESETS})()
        h.beam_size_var = _FakeVar("5")
        h.vad_var = _FakeVar(True)
        h.condition_on_previous_text_var = _FakeVar(True)
        h.batch_size_var = _FakeVar("0")
        h.diarize_var = _FakeVar(True)          # must be invisible to presets
        h.num_speakers_var = _FakeVar("7")
        assert TranscriberApp._detect_preset_from_values(h) == "quality"


class _FakeText:
    """A tk.Text stand-in that keeps the buffer the handler builds.

    The preview handler appends each line once and never rewrites one, so the
    value of this fake is that `content` accumulates exactly what the pane would
    show and the recorded `calls` expose how it got there. It resolves the
    indices the handler passes: "end" and "line.column".
    """

    def __init__(self):
        self.calls = []
        self.content = ""

    def _offset(self, index):
        if index in ("end", "end-1c"):
            return len(self.content)
        line, col = (int(part) for part in index.split("."))
        offset = 0
        for _ in range(line - 1):
            offset = self.content.index("\n", offset) + 1
        return offset + col

    def delete(self, start, end):
        self.calls.append(("delete", start, end))
        lo, hi = self._offset(start), self._offset(end)
        self.content = self.content[:lo] + self.content[hi:]

    def insert(self, index, text, tag=None):
        self.calls.append(("insert", index, text, tag))
        offset = self._offset(index)
        self.content = self.content[:offset] + text + self.content[offset:]

    def see(self, index):
        self.calls.append(("see", index))

    def configure(self, **kw):
        self.calls.append(("configure", kw))


RLM = chr(0x200F)


class TestStreamedPreviewHandler:
    """The preview grows one paragraph per speaker as segments arrive."""

    class _Harness:
        _get_preview_text_tag = TranscriberApp._get_preview_text_tag
        _bidi_display = staticmethod(TranscriberApp._bidi_display)
        _append_preview = TranscriberApp._append_preview
        _update_copy_link = TranscriberApp._update_copy_link
        _remember_preview = TranscriberApp._remember_preview
        _note_speaker = TranscriberApp._note_speaker
        _set_preview_placeholder = TranscriberApp._set_preview_placeholder

        def _show_transcript_header(self, path_str=None):
            pass

        def __init__(self, lang="he"):
            from tests.helpers import install_collapsed_reveal
            self.language_var = _FakeVar(lang)
            self.preview_text = _FakeText()
            self._preview_has_content = False
            self._preview_labeled = False
            self.file_previews = {}
            self.file_speakers = {}
            self._current_file_path = None
            self._reading_path = None
            self._segments_done = 0
            self._words_transcribed = 0
            install_collapsed_reveal(self)

        def feed(self, text, speaker_label=None, new_turn=True,
                 segment_advance=True):
            TranscriberApp._handle_event(self, "preview", {
                "text": text, "speaker_label": speaker_label,
                "new_turn": new_turn, "segment_advance": segment_advance})

        def plain(self):
            """Pane text with the RTL direction marks stripped."""
            return self.preview_text.content.replace(RLM, "")

    def test_matches_the_written_transcript(self):
        """The pane must show the same paragraphs write_txt puts in the .txt.

        The pane keeps each segment on its own line where the file joins a
        turn into one run of text, so the comparison folds those line breaks
        back into spaces. Everything else — labels, turn order, blank-line
        separation — must match exactly.
        """
        from hebrewscribe.core.outputs import format_speaker_transcript

        segments = [
            {"start": 0.0, "end": 1.0, "text": "שלום", "speaker": "S0"},
            {"start": 1.0, "end": 2.0, "text": "מה נשמע", "speaker": "S0"},
            {"start": 2.0, "end": 3.0, "text": "בסדר", "speaker": "S1"},
        ]
        speakers = {"S0": "דובר 1", "S1": "דובר 2"}

        h = self._Harness()
        h.feed("שלום", "דובר 1", new_turn=True)
        h.feed("מה נשמע", "דובר 1", new_turn=False)
        h.feed("בסדר", "דובר 2", new_turn=True)

        def paragraphs(rendered):
            return [" ".join(block.splitlines())
                    for block in rendered.strip("\n").split("\n\n")]

        assert paragraphs(h.plain()) == paragraphs(
            format_speaker_transcript(segments, speakers))

    def test_same_speaker_continues_under_one_label(self):
        h = self._Harness()
        h.feed("shalom", "דובר 1", new_turn=True)
        h.feed("ma nishma", "דובר 1", new_turn=False)
        # One label, one paragraph, each segment on its own line — and no
        # blank line between them, which is what separates the next speaker.
        assert h.plain() == "דובר 1:\nshalom\nma nishma\n"

    def test_a_long_turn_never_rewrites_an_existing_line(self):
        """Cost per segment must not depend on how long the turn already is:
        a line that grows without bound costs seconds per update to re-lay-out,
        and one turn can span a whole lecture."""
        h = self._Harness()
        h.feed("first", "דובר 1", new_turn=True)
        h.feed("second", "דובר 1", new_turn=False)
        h.feed("third", "דובר 1", new_turn=False)
        assert [c[0] for c in h.preview_text.calls].count("delete") == 1
        assert h.plain() == "דובר 1:\nfirst\nsecond\nthird\n"

    def test_rtl_marks_wrap_the_whole_paragraph_once(self):
        """Each rendered line carries exactly one RLM pair. Appending
        pre-wrapped fragments mid-line would leave marks inside the text."""
        h = self._Harness()
        h.feed("shalom", "דובר 1", new_turn=True)
        h.feed("ma nishma", "דובר 1", new_turn=False)
        for line in h.preview_text.content.splitlines():
            assert line.count(RLM) == 2
            assert line.startswith(RLM) and line.endswith(RLM)

    def test_unlabeled_text_renders_without_a_label_line(self):
        h = self._Harness(lang="en")
        h.feed("hello there", None, new_turn=True)
        assert h.plain() == "hello there\n"
        tags = [c[3] for c in h.preview_text.calls if c[0] == "insert"]
        assert tags == ["ltr"]

    def test_a_run_without_speakers_stays_a_list_of_lines(self):
        """No speaker information means no turns, so no blank lines.

        Every segment of such a run opens its own paragraph, and a separator
        between them would double-space the whole pane.
        """
        h = self._Harness(lang="en")
        TranscriberApp._handle_event(h, "preview", {"text": "first segment"})
        TranscriberApp._handle_event(h, "preview", {"text": "second segment"})
        assert h.plain() == "first segment\nsecond segment\n"

    def test_a_speaker_turn_after_unlabeled_text_is_separated(self):
        """Diarized runs still get their blank line, labels or not."""
        h = self._Harness(lang="en")
        h.feed("unattributed", None, new_turn=True)
        h.feed("hello", "Speaker 1", new_turn=True)
        assert h.plain() == "unattributed\n\nSpeaker 1:\nhello\n"

    def test_split_segment_advances_the_counter_once(self):
        h = self._Harness()
        h.feed("shalom", "דובר 1", new_turn=True, segment_advance=True)
        h.feed("bye", "דובר 2", new_turn=True, segment_advance=False)
        assert h._segments_done == 1
        assert h._words_transcribed == 2

    def test_placeholder_is_replaced_by_the_first_segment(self):
        h = self._Harness()
        TranscriberApp._handle_event(h, "speakers_detected", {"count": 2})
        assert "2 speakers detected" in h.plain()
        h.feed("shalom", "דובר 1", new_turn=True)
        assert h.plain() == "דובר 1:\nshalom\n"

    def test_placeholder_never_overwrites_real_text(self):
        h = self._Harness()
        h.feed("shalom", "דובר 1", new_turn=True)
        TranscriberApp._handle_event(h, "speakers_detected", {"count": 2})
        assert h.plain() == "דובר 1:\nshalom\n"

    def test_empty_text_leaves_preview_untouched(self):
        h = self._Harness()
        TranscriberApp._handle_event(h, "preview", {"text": "  "})
        assert h.preview_text.content == ""
        assert h.preview_text.calls == []


class TestLogEventLevelPassthrough:
    class _Harness:
        def __init__(self):
            self.calls = []

        def log(self, message, level="info"):
            self.calls.append((message, level))

    def test_level_forwarded(self):
        h = self._Harness()
        TranscriberApp._handle_event(h, "log",
                                     {"message": "m", "level": "warning"})
        assert h.calls == [("m", "warning")]

    def test_missing_level_defaults_info(self):
        h = self._Harness()
        TranscriberApp._handle_event(h, "log", {"message": "m"})
        assert h.calls == [("m", "info")]


class TestASavedSpeakerCountSurvives:
    """An earlier version took this figure as free text and the pipeline
    accepts any count, so a saved 12 is a real setting. What was wrong was
    the menu ticking "Automatic" under a sentence that said twelve."""

    @staticmethod
    def _within(value):
        from hebrewscribe.ui.app import TranscriberApp
        return TranscriberApp._speakers_within_menu(value)

    def test_a_count_the_menu_lists_is_kept(self):
        assert self._within(3) == "3"
        assert self._within("3") == "3"

    def test_a_count_above_the_menu_is_kept_too(self):
        assert self._within(12) == "12"

    def test_nonsense_becomes_automatic(self):
        assert self._within("") == "0"
        assert self._within("many") == "0"
        assert self._within(None) == "0"

    def test_a_negative_becomes_automatic(self):
        assert self._within(-4) == "0"

    def test_zero_stays_automatic(self):
        assert self._within(0) == "0"

    def test_the_card_and_the_value_agree_out_of_range(self):
        """The chip says the number that was set, even where its menu has
        no row for it — the menu then ticks nothing rather than claiming
        a count the chip does not say."""
        from hebrewscribe.ui import presenter

        assert "12" in presenter.speakers_row(True, int(self._within(12)))
