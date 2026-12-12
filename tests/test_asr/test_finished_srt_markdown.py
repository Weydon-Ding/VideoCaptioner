"""Finished SRT files remain usable without Markdown-specific upstream processing."""

import json
import socket
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from videocaptioner.cli.main import main
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleProcessData
from videocaptioner.core.translate.base import BaseTranslator


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Finished-SRT conversion must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


def convert_finished_srt(monkeypatch, source, destination):
    monkeypatch.setattr("videocaptioner.cli.main._load_config", lambda args: {
        "subtitle": {"optimize": False, "split": False, "translate": False},
        "output": {"format": "md"},
        # SRT stores display order, not original/translation track identities.
        # The reader treats its first line as original; retain that file order.
        "synthesize": {"layout": "source-above"},
    })
    before = source.read_bytes()
    assert main(["subtitle", str(source), "--format", "md", "--no-optimize",
                 "--no-split", "--no-translate", "-o", str(destination), "-q"]) == 0
    assert source.read_bytes() == before
    return destination.read_text(encoding="utf-8")


def test_srt_save_and_load_preserve_interior_spaces_and_tabs(tmp_path):
    texts = ["先看  模型\t然后比较细节", "Anima  in real V12 1.5"]
    data = ASRData([ASRDataSeg(text, i * 2000, i * 2000 + 1000)
                    for i, text in enumerate(texts)])
    source = tmp_path / "finished.srt"
    data.save(str(source))
    restored = ASRData.from_subtitle_file(str(source))
    assert [segment.text for segment in restored.segments] == texts


def test_word_segmentation_does_not_preserve_original_chinese_phrase_spaces():
    data = ASRData([ASRDataSeg("先看 模型", 0, 1000)])
    data.split_to_word_segments()
    assert [segment.text for segment in data.segments] == list("先看模型")


@pytest.mark.parametrize("spaces", [False, True])
@pytest.mark.parametrize("display_timing", [False, True])
def test_finished_srt_converts_with_or_without_phrase_spaces_and_raw_gaps(
        tmp_path, monkeypatch, spaces, display_timing):
    texts = ["先看 模型", "然后 比较细节"] if spaces else ["先看模型", "然后比较细节"]
    data = ASRData([ASRDataSeg(texts[0], 0, 1000), ASRDataSeg(texts[1], 1400, 2400)])
    if display_timing:
        data.optimize_timing()
        assert data.segments[0].end_time == data.segments[1].start_time
    data.remove_punctuation()
    source = tmp_path / "finished.srt"
    data.save(str(source))
    expected = "先看，模型，然后，比较细节。\n" if spaces else "先看模型，然后比较细节。\n"
    assert convert_finished_srt(monkeypatch, source, tmp_path / "article.md") == expected


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("layout", ["source-only", "source-above", "target-above", "target-only"])
def test_split_optimized_and_translated_srt_converts_after_standard_cli_pipeline(
        tmp_path, monkeypatch, optimize, layout):
    # Exercise real splitting, alignment, optimization validation, translation
    # application, punctuation cleanup and SRT serialization. Only model/service
    # responses are fixed; Markdown conversion must not rerun those stages.
    split_module = import_module("videocaptioner.core.split.split")
    optimize_module = import_module("videocaptioner.core.optimize.optimize")
    translate_module = import_module("videocaptioner.core.translate.base")
    phrases = ["先看模型", "然后比较细节"]
    split_response = MagicMock(return_value=phrases)
    monkeypatch.setattr(split_module, "split_by_llm", split_response)
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps({"1": phrases[0] + "，", "2": phrases[1] + "。"}, ensure_ascii=False)))])
    optimizer_response = MagicMock(return_value=response)
    monkeypatch.setattr(optimize_module, "call_llm", optimizer_response)
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr(translate_module, "get_translate_cache", lambda: cache)
    translations = ["First inspect the model carefully.", "Then compare the small details."]
    translated_chunks = []

    class FixedTranslator(BaseTranslator):
        def _translate_chunk(self, chunk):
            translated_chunks.append(chunk)
            return [SubtitleProcessData(index=item.index, original_text=item.original_text,
                    translated_text=translations[item.index - 1]) for item in chunk]

    def create_translator(**kwargs):
        return FixedTranslator(thread_num=1, batch_num=10, target_language=kwargs["target_language"],
                               update_callback=None)

    monkeypatch.setattr("videocaptioner.core.translate.factory.TranslatorFactory.create_translator",
                        create_translator)
    translate = layout != "source-only"
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-value")
    monkeypatch.setattr("videocaptioner.cli.main._load_config", lambda args: {
        "subtitle": {"optimize": optimize, "split": True, "translate": translate, "thread_num": 1},
        "llm": {"api_key": "offline-test-value", "model": "offline-test-model"},
        "translate": {"service": "bing", "target_language": "en"},
        "synthesize": {"layout": layout}, "output": {"format": "srt"},
    })
    raw = tmp_path / "word-level.srt"
    ASRData([ASRDataSeg(char, i * 100, (i + 1) * 100)
             for i, char in enumerate("".join(phrases))]).save(str(raw))
    finished = tmp_path / "finished.srt"
    assert main(["subtitle", str(raw), "-o", str(finished), "-q"]) == 0
    split_response.assert_called_once()
    assert optimizer_response.called == optimize
    assert bool(translated_chunks) == translate
    final_data = ASRData.from_subtitle_file(str(finished))
    assert len(final_data.segments) == 2
    if layout != "target-only":
        assert all(phrase in finished.read_text(encoding="utf-8") for phrase in phrases)
    before_calls = (split_response.call_count, optimizer_response.call_count, len(translated_chunks))
    markdown = convert_finished_srt(monkeypatch, finished, tmp_path / "article.md")
    assert before_calls == (split_response.call_count, optimizer_response.call_count, len(translated_chunks))
    if layout != "target-only":
        assert "先看模型，然后比较细节。" in markdown
    if translate:
        assert " ".join(translations) in markdown
    if layout == "target-above":
        assert markdown.index(translations[0]) < markdown.index(phrases[0])
    elif layout == "source-above":
        assert markdown.index(phrases[0]) < markdown.index(translations[0])


@pytest.mark.parametrize("relative", [
    "subtitle/sample_en_optimized.srt",
    "subtitle/sample_en_processed.srt",
    "subtitle/【字幕】ru_processed.srt",
    "subtitle/【字幕】ru-LLM 大模型翻译.srt",
    "audio/test_subtitle_processed.srt",
])
def test_existing_finished_srt_fixtures_keep_all_text_when_exported(
        tmp_path, monkeypatch, relative):
    source = Path(__file__).parents[1] / "fixtures" / relative
    data = ASRData.from_subtitle_file(str(source))
    assert data.segments
    markdown = convert_finished_srt(monkeypatch, source, tmp_path / "article.md")
    # Layout can group bilingual tracks, but must never drop or duplicate words.
    expected = Counter(char for segment in data.segments
                       for char in segment.text + segment.translated_text if char.isalnum())
    assert Counter(char for char in markdown if char.isalnum()) == expected
