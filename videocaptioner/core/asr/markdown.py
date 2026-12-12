"""Deterministic Markdown prose: keep boundaries, split sentences, group paragraphs."""

import re
import statistics
from dataclasses import dataclass

from videocaptioner.core.entities import SubtitleLayoutEnum

# Lengths exclude whitespace. Paragraph limits are soft: never cut a sentence.
MIN_PARAGRAPH, TARGET_PARAGRAPH, MAX_PARAGRAPH = 80, 180, 300
SENTENCE_LENGTH = 80
PUNCTUATION = "，、,:：。！？!?;；.…"
CLOSERS = '"\x27”’）)]}》」』'


@dataclass
class _Sentence:
    text: str
    first_cue: int
    last_cue: int
    following_gap: int = 0


def _size(text):
    return len("".join(text.split()))


def _threshold(gaps):
    if not gaps:
        return 0
    ordered = sorted(gaps)

    def quantile(fraction):
        position = (len(ordered) - 1) * fraction
        lo = int(position)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    q1, q3 = quantile(.25), quantile(.75)
    return (q3 + 1.5 * (q3 - q1) if q3 != q1 else
            statistics.mean(gaps) + statistics.pstdev(gaps))


def _cjk(character):
    return ("\u3400" <= character <= "\u9fff" or "\u3040" <= character <= "\u30ff" or
            "\uac00" <= character <= "\ud7af")


def _sentence_end(text, index):
    if text[index] in "。！？!?":
        return True
    # Decimal/version dots and dots inside names/URLs are not sentence ends.
    return text[index] == "." and (index + 1 == len(text) or
                                    text[index + 1].isspace() or text[index + 1] in CLOSERS)


def _sentences(cues, texts, threshold):
    """Carry every original space and every cue boundary through sentence splitting.

    Internal line wraps become spaces. Cue boundaries add a space if neither
    neighboring cue supplies one; original in-cue spaces are never discarded.
    All original characters and punctuation otherwise pass through unchanged.
    """
    chinese = any(_cjk(char) for text in texts for char in text)
    comma, period = ("，", "。") if chinese else (",", ".")
    result, pieces = [], []
    first_cue = last_cue = None
    sentence_length = 0

    def append(text, cue_index):
        nonlocal first_cue, last_cue, sentence_length
        pieces.append(text)
        if text.strip():
            if first_cue is None:
                first_cue = cue_index
            last_cue = cue_index
        for char in text:
            if char.isalnum():
                sentence_length += 1

    def flush(gap=0):
        nonlocal first_cue, last_cue, sentence_length
        if first_cue is not None:
            result.append(_Sentence("".join(pieces), first_cue, last_cue, gap))
            pieces.clear()
            first_cue = last_cue = None
            sentence_length = 0

    def boundary(separator, next_char, cue_index, gap=None, original_space=False):
        ending = "".join(pieces).rstrip().rstrip(CLOSERS)
        word_space = (ending and next_char and ending[-1].isalnum() and next_char.isalnum()
                      and not _cjk(ending[-1]) and not _cjk(next_char))
        eligible = (first_cue is not None and ending and next_char and
                    ending[-1] not in PUNCTUATION and next_char not in PUNCTUATION + CLOSERS)
        phrase_boundary = (gap is not None or
                           original_space and ending and next_char and
                           (_cjk(ending[-1]) or _cjk(next_char)))
        mark = None
        if eligible and phrase_boundary and not word_space:
            if sentence_length >= SENTENCE_LENGTH or (
                    gap is not None and gap > max(0, threshold) and sentence_length >= 24):
                mark = period
            else:
                mark = comma
        if mark:
            # Keep source boundary whitespace after the inserted punctuation,
            # even when the previous cue already ends in spaces or tabs.
            trailing = []
            while pieces and pieces[-1].isspace():
                trailing.append(pieces.pop())
            append(mark, last_cue)
            if mark == period:
                flush(gap if gap is not None else 0)
            for whitespace in reversed(trailing):
                append(whitespace, cue_index)
        elif first_cue is None and result and gap is not None:
            # An existing full stop immediately before a cue boundary already
            # closed the sentence. Attach the real cue gap to that sentence.
            result[-1].following_gap = gap
        append(separator, cue_index)

    previous_cue = None
    for cue_index, text in enumerate(texts):
        if not text.strip():
            continue
        if previous_cue is not None:
            gap = cues[cue_index].start_time - cues[previous_cue].end_time
            preceding = "".join(pieces) if pieces else result[-1].text if result else ""
            separator = "" if preceding[-1:].isspace() or text[:1].isspace() else " "
            boundary(separator, text.lstrip()[0], cue_index, gap)
        index = 0
        while index < len(text):
            if text[index].isspace():
                end = index + 1
                while end < len(text) and text[end].isspace():
                    end += 1
                separator = text[index:end].replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
                # In-cue CJK spaces are ASR phrase boundaries even for short
                # clauses. English word spacing and display line wraps are not.
                original_space = (index > 0 and end < len(text) and
                                  not any(char in "\r\n" for char in text[index:end]))
                boundary(separator, text[end:end + 1], cue_index, original_space=original_space)
                index = end
            else:
                end = index
                complete = False
                while end < len(text) and not text[end].isspace():
                    if _sentence_end(text, end):
                        end += 1
                        while end < len(text) and (text[end] in "。！？!?." or text[end] in CLOSERS):
                            end += 1
                        complete = True
                        break
                    end += 1
                append(text[index:end], cue_index)
                if complete:
                    flush()
                index = end
        previous_cue = cue_index
    if first_cue is not None:
        ending = "".join(pieces).rstrip().rstrip(CLOSERS)
        if ending and ending[-1] not in PUNCTUATION:
            append(period, last_cue)
        flush()
    return result


def _ranges(sentences, threshold):
    lengths = [_size(sentence.text) for sentence in sentences]
    result, start = [], 0
    while start < len(sentences):
        size, candidates, stop = 0, [], None
        for end in range(start, len(sentences)):
            size += lengths[end]
            if end == len(sentences) - 1:
                if size <= MAX_PARAGRAPH or not candidates:
                    stop = end + 1
                break
            if size > MAX_PARAGRAPH:
                break
            gap = sentences[end].following_gap
            candidates.append((end + 1, size, gap))
            if size >= MIN_PARAGRAPH and gap > max(0, threshold):
                stop = end + 1
                break
        if stop is None:
            eligible = [item for item in candidates if item[1] >= MIN_PARAGRAPH] or candidates
            stop = (max(eligible, key=lambda item: (
                item[2] > 0, max(item[2], 0), -abs(item[1] - TARGET_PARAGRAPH)))[0]
                if eligible else start + 1)
        result.append((start, stop))
        start = stop
    if len(result) > 1:
        first, last = result[-1]
        previous, _ = result[-2]
        if sum(lengths[first:last]) < MIN_PARAGRAPH and sum(lengths[previous:last]) <= MAX_PARAGRAPH:
            result[-2:] = [(previous, last)]
    return result


def _escape(text):
    # Format only after sentence and paragraph decisions have used the original
    # whitespace. Keep English word spacing and paragraph breaks intact.
    text = re.sub(r"([，。！？、；：…][”’」』》）]*)[^\S\r\n]+", r"\1", text.strip())
    return re.sub(r'([\\\x60*_\[\]<>#])', r'\\\1', text.strip())


def render_markdown(cues, layout):
    """Keep boundary clues until sentences are complete, then group sentences.

    Subtitle gaps are not measured audio silence. Existing display-timing
    adjustments cannot be undone. No semantic titles or wording are generated.
    """
    if not cues:
        return ""
    source = [cue.text for cue in cues]
    translated = [cue.translated_text for cue in cues]
    if layout == SubtitleLayoutEnum.ONLY_TRANSLATE:
        source = [translation or original for original, translation in zip(source, translated)]
    gaps = [b.start_time - a.end_time for a, b in zip(cues, cues[1:])]
    threshold = _threshold(gaps)
    sentences = _sentences(cues, source, threshold)
    ranges = _ranges(sentences, threshold)
    bilingual = layout in {SubtitleLayoutEnum.ORIGINAL_ON_TOP, SubtitleLayoutEnum.TRANSLATE_ON_TOP}
    if bilingual and any(translated):
        # A translation is aligned to cues, not source sentences. Keep paragraphs
        # sharing a cue together, so its translation is never duplicated.
        aligned = []
        for first, last in ranges:
            if aligned and sentences[aligned[-1][1] - 1].last_cue >= sentences[first].first_cue:
                aligned[-1] = (aligned[-1][0], last)
            else:
                aligned.append((first, last))
        ranges = aligned
    paragraphs = []
    for first, last in ranges:
        original = _escape("".join(sentence.text for sentence in sentences[first:last]))
        if not bilingual or not any(translated):
            paragraphs.append(original)
            continue
        cue_first, cue_last = sentences[first].first_cue, sentences[last - 1].last_cue + 1
        translation = _escape("".join(sentence.text for sentence in _sentences(
            cues[cue_first:cue_last], translated[cue_first:cue_last], threshold)))
        blocks = ([translation, original] if layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP
                  else [original, translation])
        paragraphs.extend(block for block in blocks if block)
    return "\n\n".join(paragraphs) + "\n" if paragraphs else ""
