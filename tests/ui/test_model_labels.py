"""Model labels are composed on the display side, from core metadata.

The exact strings are pinned here: the engine stores and hands over model
specs, and every word a person sees a model called comes from this module.
"""

import pytest

from hebrewscribe.core.models import RECOMMENDED_MODEL
from hebrewscribe.ui import model_labels
from hebrewscribe.ui.model_labels import friendly_label, parse_model_label


class TestFriendlyLabel:
    def test_the_hebrew_model_cached_locally(self):
        assert friendly_label("ivrit-ai/whisper-large-v3-turbo-ct2", "local") \
            == "★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB"

    def test_a_repo_id_and_its_directory_name_read_the_same(self):
        """A hub download and a hand-placed directory must look the same."""
        assert friendly_label("whisper-large-v3-turbo-ct2", "local") \
            == friendly_label("ivrit-ai/whisper-large-v3-turbo-ct2", "local")

    def test_the_english_model_still_to_download(self):
        assert friendly_label("Systran/faster-distil-whisper-large-v3", "hub") \
            == "★ distil-large-v3 [hub] — English · 1.5 GB"

    def test_the_multilingual_model(self):
        assert friendly_label("Systran/faster-whisper-large-v3", "hub") \
            == "★ whisper large-v3 [hub] — Multilingual · 3.1 GB"

    def test_a_superseded_model_keeps_its_name_but_not_the_star(self):
        assert friendly_label("ivrit-ai/whisper-large-v3-ct2", "local") \
            == "ivrit-ai large-v3 [local] — Hebrew · 3.1 GB"

    def test_every_recommended_model_carries_the_star(self):
        for lang, spec in RECOMMENDED_MODEL.items():
            assert friendly_label(spec, "hub").startswith("★ "), lang

    def test_an_openai_english_model(self):
        """A name outside the curated table still gets its language and
        size read off the metadata tables."""
        assert friendly_label("tiny.en", "local") \
            == "tiny.en [local] — English · 0.07 GB"

    def test_an_openai_multilingual_model(self):
        assert friendly_label("large", "hub") \
            == "large [hub] — Multilingual · 3.1 GB"

    def test_an_unknown_model_reads_as_its_own_name(self):
        assert friendly_label("my-custom-model", "local") \
            == "my-custom-model [local] — Multilingual"

    def test_an_uncurated_repository_reads_its_org_language(self):
        """The org segment carries the language for a community build."""
        assert friendly_label("ivrit-ai/some-community-build", "local") \
            == "ivrit-ai/some-community-build [local] — Hebrew"

    def test_a_folder_named_like_a_curated_model_is_not_starred(self):
        """The star marks the curated models themselves; a folder that
        merely borrows the display name stays plain."""
        assert friendly_label("distil-large-v3", "local") \
            == "distil-large-v3 [local] — English · 1.5 GB"

    def test_an_unknown_model_with_a_path_is_measured(self, monkeypatch):
        monkeypatch.setattr(model_labels, "dir_size_gb", lambda p: "2.0 GB")
        assert friendly_label("my-custom-model", "local", "/models/x") \
            == "my-custom-model [local] — Multilingual · 2.0 GB"

    def test_a_known_size_is_never_overridden_by_measurement(self, monkeypatch):
        """The table's figure names the download; a measured folder may
        differ (partial, converted) and must not replace it."""
        monkeypatch.setattr(model_labels, "dir_size_gb", lambda p: "9.9 GB")
        assert friendly_label("tiny", "local", "/models/tiny") \
            == "tiny [local] — Multilingual · 0.07 GB"


class TestParseModelLabel:
    def test_a_starred_local_label(self):
        assert parse_model_label("★ ivrit-ai turbo v3 [local] — Hebrew · 1.6 GB") \
            == ("ivrit-ai turbo v3", "Hebrew", "1.6 GB")

    def test_a_plain_hub_label(self):
        assert parse_model_label("distil-large-v3 [hub] — English · 1.5 GB") \
            == ("distil-large-v3", "English", "1.5 GB")

    def test_a_label_with_no_size(self):
        assert parse_model_label("my-custom-model [local] — Multilingual") \
            == ("my-custom-model", "Multilingual", "")

    def test_a_bare_name(self):
        assert parse_model_label("something") == ("something", "Multilingual", "")

    @pytest.mark.parametrize("raw,tag", [
        ("ivrit-ai/whisper-large-v3-turbo-ct2", "local"),
        ("Systran/faster-distil-whisper-large-v3", "hub"),
        ("Systran/faster-whisper-large-v3", "hub"),
        ("tiny.en", "local"),
        ("my-custom-model", "local"),
    ])
    def test_composition_round_trips(self, raw, tag):
        friendly, _lang, _size = parse_model_label(friendly_label(raw, tag))
        assert friendly
        assert "[" not in friendly and "★" not in friendly
