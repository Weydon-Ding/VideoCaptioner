"""Markdown is an output format: rule-only prose, stable text, unchanged SRT/TXT."""

import copy
from importlib import import_module
from unittest.mock import MagicMock

import pytest

from videocaptioner.cli.main import build_parser, main
from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import (
    SubtitleLayoutEnum,
    TranscribeConfig,
    TranscribeModelEnum,
    TranscribeOutputFormatEnum,
)


def data_from(texts, gap=0):
    return ASRData([ASRDataSeg(text, index * (1000 + gap), index * (1000 + gap) + 1000)
                    for index, text in enumerate(texts)])


def test_rule_marks_and_repeated_output_without_mutating_subtitles(tmp_path):
    data = data_from(["甲" * 24, "乙" * 24, "丙" * 40, "丁"])
    before = copy.deepcopy([vars(segment) for segment in data.segments])
    expected = "甲" * 24 + "，" + "乙" * 24 + "，" + "丙" * 40 + "。丁。\n"
    assert data.to_md() == expected
    assert data.to_md() == expected
    target = tmp_path / "article.md"
    data.save(str(target))
    assert target.read_text(encoding="utf-8") == expected
    assert [vars(segment) for segment in data.segments] == before


def test_existing_punctuation_and_decimals_survive():
    assert data_from(['他说：“你好。”', "继续。", "结束？"]).to_md() == '他说：“你好。”继续。结束？\n'
    assert data_from(["Anima Turbo V12 1.5 0.35"]).to_md() == "Anima Turbo V12 1.5 0.35.\n"


def test_english_spaces_and_markdown_literals():
    assert data_from(["This is a complete first phrase", "and here is another phrase"]).to_md() == (
        "This is a complete first phrase and here is another phrase.\n")
    text = data_from(["*强调* [标签] <内容>"]).to_md()
    assert r"\*强调\*" in text
    assert r"\[标签\]" in text
    assert r"\<内容\>" in text


def test_zero_gaps_and_overlaps_still_produce_paragraphs_without_losing_text():
    for gap in [0, -100]:
        result = data_from(["甲" * 30] * 20, gap=gap).to_md()
        assert "\n\n" in result
        assert result.count("甲") == 600


def test_empty_and_indivisible_long_cue():
    assert ASRData([]).to_md() == ""
    assert data_from(["甲" * 500]).to_md() == "甲" * 500 + "。\n"


@pytest.mark.parametrize("layout, expected", [
    (SubtitleLayoutEnum.ONLY_ORIGINAL, "原文。\n"),
    (SubtitleLayoutEnum.ONLY_TRANSLATE, "Translation.\n"),
    (SubtitleLayoutEnum.ORIGINAL_ON_TOP, "原文。\n\nTranslation.\n"),
    (SubtitleLayoutEnum.TRANSLATE_ON_TOP, "Translation.\n\n原文。\n"),
])
def test_layouts(layout, expected):
    data = ASRData([ASRDataSeg("原文。", 0, 1000, "Translation.")])
    assert data.to_md(layout=layout) == expected


def test_existing_txt_srt_json_outputs_are_unchanged(tmp_path):
    data = data_from(["第一句。", "第二句"], gap=400)
    original_srt = data.to_srt()
    assert data.to_txt() == "第一句。\n第二句"
    data.to_md()
    assert data.to_srt() == original_srt
    for suffix in ["srt", "txt", "json"]:
        path = tmp_path / ("output." + suffix)
        data.save(str(path))
        assert path.is_file()
    assert data.segments[1].start_time - data.segments[0].end_time == 400


@pytest.mark.parametrize("command", ["transcribe", "subtitle", "process"])
def test_md_is_accepted_by_existing_format_option(command):
    args = build_parser().parse_args([command, "input.mp4", "--format", "md"])
    assert args.format == "md"


@pytest.mark.parametrize("markdown", [False, True])
def test_transcription_retains_raw_gaps_only_for_markdown(markdown, monkeypatch):
    module = import_module("videocaptioner.core.asr.transcribe")
    asr = MagicMock()
    asr.run.return_value = data_from(["完整的第一句话", "完整的第二句话"], gap=400)
    monkeypatch.setattr(module, "_create_asr_instance", lambda *args: asr)
    config = TranscribeConfig(
        transcribe_model=TranscribeModelEnum.BIJIAN, need_word_time_stamp=False,
        output_format=TranscribeOutputFormatEnum.MD if markdown else None)
    result = module.transcribe("unused.wav", config)
    assert result.segments[1].start_time - result.segments[0].end_time == (400 if markdown else 0)


def test_existing_subtitle_command_converts_offline(tmp_path, monkeypatch):
    import socket

    def forbidden(*args, **kwargs):
        raise AssertionError("Pure format conversion must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("videocaptioner.cli.main._load_config", lambda args: {
        "subtitle": {"optimize": False, "translate": False, "split": False},
        "output": {"format": "md"},
    })
    source, target = tmp_path / "input.srt", tmp_path / "output.md"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\n这是原文。\n\n"
                      "2\n00:00:01,500 --> 00:00:03,000\n这是后文\n", encoding="utf-8")
    original = source.read_bytes()
    assert main(["subtitle", str(source), "--format", "md", "-o", str(target),
                 "--no-optimize", "--no-split", "--no-translate"]) == 0
    assert target.read_text(encoding="utf-8") == "这是原文。这是后文。\n"
    assert source.read_bytes() == original


@pytest.mark.parametrize("explicit_path", [False, True])
def test_transcribe_cli_selects_markdown_by_format_or_filename(tmp_path, monkeypatch, explicit_path):
    module = import_module("videocaptioner.core.asr.transcribe")
    asr = MagicMock()
    asr.run.return_value = data_from(["这是第一段原始识别文字", "这是后续的文字"], gap=400)
    monkeypatch.setattr(module, "_create_asr_instance", lambda *args: asr)
    monkeypatch.setattr("videocaptioner.cli.main._load_config", lambda args: {
        "transcribe": {"asr": "bijian"}, "output": {"format": "srt" if explicit_path else "md"},
    })
    source = tmp_path / "input.wav"
    source.write_bytes(b"mock audio; ASR is stubbed")
    target = tmp_path / "article.md" if explicit_path else source.with_suffix(".md")
    arguments = ["-o", str(target)] if explicit_path else ["--format", "md"]
    assert main(["transcribe", str(source), *arguments]) == 0
    assert "这是第一段原始识别文字" in target.read_text(encoding="utf-8")
    assert asr.run.return_value.segments[1].start_time == 1400


def test_process_exports_markdown_instead_of_synthesizing_video(tmp_path, monkeypatch):
    from videocaptioner.cli.commands import transcribe

    monkeypatch.setattr("videocaptioner.cli.main._load_config", lambda args: {
        "subtitle": {"optimize": False, "translate": False, "split": False},
        "transcribe": {"asr": "bijian"}, "output": {"format": "md"},
    })
    monkeypatch.setattr("videocaptioner.cli.validators.validate_process", lambda *args, **kwargs: True)

    def stub(args, config):
        data_from(["正文内容"]).save(args.output)
        return 0

    monkeypatch.setattr(transcribe, "run", stub)
    source, target = tmp_path / "input.mp4", tmp_path / "article.md"
    source.write_bytes(b"mock video")
    assert main(["process", str(source), "--format", "md", "-o", str(target),
                 "--no-optimize", "--no-split", "--no-translate"]) == 0
    assert target.read_text(encoding="utf-8") == "正文内容。\n"


@pytest.mark.parametrize("text, expected", [
    ("我又来更新Anima叫什么 就在前几天", "我又来更新Anima叫什么，就在前几天。\n"),
    ("开头  继续 结尾", "开头，继续，结尾。\n"),
    ("Anima  Turbo V12 1.5 0.35", "Anima  Turbo V12 1.5 0.35.\n"),
    ("词语\t继续", "词语，继续。\n"),
    ("开头\n继续", "开头 继续。\n"),
])
def test_in_cue_whitespace_guides_punctuation_before_final_formatting(text, expected):
    assert data_from([text]).to_md() == expected


@pytest.mark.parametrize("text, expected", [
    ("ok 兄弟们 我又来更新Anima", "ok，兄弟们，我又来更新Anima。\n"),
    ("这个模型 Anima in real 很好", "这个模型，Anima in real，很好。\n"),
    ("第一句， 第二句。 第三句！ 结束", "第一句，第二句。第三句！结束。\n"),
    ("甲" * 80 + " 后续", "甲" * 80 + "。后续。\n"),
])
def test_original_chinese_spaces_add_marks_without_changing_english_or_existing_marks(text, expected):
    assert data_from([text]).to_md() == expected


@pytest.mark.parametrize("gap", [0, -100, 100])
def test_cue_boundaries_default_to_commas_even_for_short_clauses(gap):
    assert data_from(["句子开头", "继续说明"], gap=gap).to_md() == "句子开头，继续说明。\n"


@pytest.mark.parametrize("texts, expected", [
    (["开头 ", " 继续"], "开头，继续。\n"),
    (["开头\t", "继续"], "开头，继续。\n"),
    (["开头", "  继续"], "开头，继续。\n"),
])
def test_cue_whitespace_guides_punctuation_then_is_removed_after_chinese_marks(texts, expected):
    assert data_from(texts).to_md() == expected


def test_reported_zero_gap_boundary_before_anima_gets_a_comma():
    texts = ["一个是前九天和前五天的时候", "Anima移来的两次重大的更新"]
    expected = "一个是前九天和前五天的时候，Anima移来的两次重大的更新。\n"
    assert data_from(texts).to_md() == expected
    assert data_from([" ".join(texts)]).to_md() == expected


@pytest.mark.parametrize("texts", [["Anima Turbo V12 1.5"], ["Anima", "Turbo V12 1.5"]])
def test_english_word_spaces_survive_inside_and_between_cues(texts):
    assert data_from(texts).to_md() == "Anima Turbo V12 1.5.\n"


@pytest.mark.parametrize("mark", list("，。！？、；：…"))
def test_final_formatting_removes_whitespace_after_existing_chinese_marks(mark):
    assert data_from(["开头" + mark + " \t  后续"]).to_md() == "开头" + mark + "后续。\n"


def test_final_formatting_preserves_english_spacing_and_handles_closing_quotes():
    data = data_from(['他说：“你好。”  Anima in real，  Hello,  world. Next sentence!'])
    assert data.to_md() == '他说：“你好。”Anima in real，Hello,  world. Next sentence!\n'


def test_final_formatting_also_applies_to_chinese_translation():
    data = ASRData([ASRDataSeg("Hello,  world.", 0, 1000, "你好，  世界。")])
    assert data.to_md() == "Hello,  world.\n\n你好，世界。\n"


def test_sentence_length_promotes_the_same_boundary_to_a_period():
    texts = ["甲" * 40, "乙" * 40, "丙"]
    expected = "甲" * 40 + "，" + "乙" * 40 + "。丙。\n"
    assert data_from(texts).to_md() == expected
    assert data_from([" ".join(texts)]).to_md() == expected


def test_long_gap_promotes_the_boundary_to_a_period():
    cues = [ASRDataSeg("甲" * 24, 0, 1000),
            ASRDataSeg("乙", 1000, 2000),
            ASRDataSeg("丙", 2000, 3000),
            ASRDataSeg("丁", 5000, 6000),
            ASRDataSeg("戊", 6000, 7000)]
    assert ASRData(cues).to_md() == "甲" * 24 + "，乙，丙。丁，戊。\n"


def test_rule_sentences_are_built_before_paragraph_length_is_applied():
    # Eight cues produce four complete rule sentences. The 180-character
    # paragraph target groups two sentences, rather than slicing at cue length.
    sentence = "甲" * 40 + "，" + "甲" * 40 + "。"
    paragraph = sentence + sentence
    assert data_from(["甲" * 40] * 8).to_md() == paragraph + "\n\n" + paragraph + "\n"


def test_existing_sentences_within_one_cue_can_form_separate_paragraphs():
    sentences = [character * 150 + "。" for character in "甲乙丙"]
    assert data_from(["".join(sentences)]).to_md() == "\n\n".join(sentences) + "\n"


def test_paragraph_limit_never_slices_a_long_sentence():
    first, second = "甲" * 310 + "。", "乙" * 40 + "。"
    assert data_from([first + second]).to_md() == first + "\n\n" + second + "\n"


def test_original_pause_is_applied_at_the_completed_sentence_boundary():
    sentences = [character * 40 + "。" for character in "甲乙丙丁戊己"]
    cues, start = [], 0
    for index, text in enumerate(sentences):
        cues.append(ASRDataSeg(text, start, start + 1000))
        start += 3000 if index == 2 else 1000
    expected = "".join(sentences[:3]) + "\n\n" + "".join(sentences[3:]) + "\n"
    assert ASRData(cues).to_md() == expected


def test_bilingual_sentence_splitting_never_duplicates_a_cue_translation():
    source = "甲" * 150 + "。" + "乙" * 150 + "。" + "丙" * 150 + "。"
    data = ASRData([ASRDataSeg(source, 0, 1000, "Unique translation.")])
    result = data.to_md()
    assert result.count("Unique translation.") == 1
    assert result.count("甲") == result.count("乙") == result.count("丙") == 150
