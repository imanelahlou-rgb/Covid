"""
Question-level span preparation for KGQA candidate retrieval.

This module is intentionally upstream-only:
- preprocess the user question
- generate broad candidate spans
- apply light deterministic filtering

It does not perform retrieval, linking, reranking, or KG validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable

from dictionnaire.shared_normalize import normalize_text


WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"\w+(?:[-_]\w+)*|[^\w\s]", flags=re.UNICODE)
PUNCT_ONLY_RE = re.compile(r"^[^\w]+$", flags=re.UNICODE)
NUMBER_ONLY_RE = re.compile(r"^\d+(?:\.\d+)?$")
WORD_RE = re.compile(r"^[a-z][a-z'-]*$")

# Spans that contain any digit must be short and end in a numeric token (or be pure numeric).
_MAX_CONTENT_TOKENS_IF_DIGIT = 3
TERMINAL_PUNCT_RE = re.compile(r"[?!.,;:]+$")

# Keep this list small and explicit to avoid over-filtering.
STOPWORDS = {
    "a",
    "an",
    "the",
    "for",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "from",
    "with",
    "and",
    "or",
}

QUESTION_WORDS = {
    "what",
    "which",
    "who",
    "when",
    "where",
    "is",
    "are",
    "did",
    "does",
    "do",
    "how",
}

GENERIC_NOISE_SINGLE_TOKENS = {
    "many",
    "much",
    "had",
    "have",
    "has",
    "was",
    "were",
}

FUNCTIONAL_BOUNDARY_TOKENS = {
    "had",
    "have",
    "has",
    "was",
    "were",
    "is",
    "are",
    "do",
    "did",
    "does",
    "for",
    "after",
    "before",
    "a",
    "an",
    "the",
    "many",
    "who",
    "which",
    "what",
    "how",
    "when",
    "where",
}

FUNCTIONAL_GLUE_TOKENS = FUNCTIONAL_BOUNDARY_TOKENS | {
    "had",
    "have",
    "has",
    "was",
    "were",
}

LABEL_PREFIX_TOKENS = {
    "family",
    "household",
    "record",
    "visit",
    "state",
    "health",
    "test",
    "person",
    "symptom",
    "contact",
}

NON_NAME_TOKENS = LABEL_PREFIX_TOKENS | {
    "last",
    "first",
    "records",
    "created",
    "recorded",
}

# Words just before a numeric token that indicate an ID/code (not a date/constraint literal).
NUMERIC_ID_LEFT_ANCHOR_TOKENS = LABEL_PREFIX_TOKENS | {
    "course",
}

MONTH_NAMES = (
    "january|february|march|april|may|june|july|august|"
    "september|october|november|december"
)


@dataclass(slots=True)
class ConstraintSpan:
    start_char: int
    end_char: int
    text: str
    normalized_text: str
    constraint_type: str
    metadata: dict[str, str | int | float]


@dataclass(slots=True)
class CandidateSpan:
    text: str
    normalized_text: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    gram_size: int
    extraction_pattern: str
    dropped_reasons: list[str] = field(default_factory=list)
    kept: bool = True


@dataclass(slots=True)
class PreprocessResult:
    original_text: str
    normalized_text: str
    tokens: list[str]
    token_offsets: list[tuple[int, int]]
    constraint_spans: list[ConstraintSpan]
    exclusion_char_ranges: list[tuple[int, int]]


@dataclass(slots=True)
class SpanExtractionResult:
    all_spans: list[CandidateSpan]
    kept_spans: list[CandidateSpan]
    dropped_spans: list[CandidateSpan]


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Tokenize deterministically while preserving token char offsets."""
    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    for match in TOKEN_RE.finditer(text):
        tokens.append(match.group(0))
        offsets.append((match.start(), match.end()))
    return tokens, offsets


def _iter_constraint_patterns() -> Iterable[tuple[str, re.Pattern[str]]]:
    comparator_value = (
        r"\b(?:after|before|greater than|less than|more than|under|over)\s+"
        r"(?:\d{1,4}(?:\.\d+)?|\d{4}-\d{2}-\d{2})\b"
    )
    date_iso = r"\b\d{4}-\d{2}-\d{2}\b"
    date_slash = r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    date_month_name = rf"\b(?:{MONTH_NAMES})\s+\d{{1,2}},?\s+\d{{4}}\b"
    isolated_year = r"\b(?:19|20)\d{2}\b"
    isolated_number = r"\b\d+(?:\.\d+)?\b"
    yield "comparator_expression", re.compile(comparator_value, flags=re.IGNORECASE)
    yield "date_iso", re.compile(date_iso)
    yield "date_slash", re.compile(date_slash)
    yield "date_month_name", re.compile(date_month_name, flags=re.IGNORECASE)
    yield "isolated_year", re.compile(isolated_year)
    yield "isolated_number", re.compile(isolated_number)


def is_part_of_identifier_mention(text: str, start: int, end: int) -> bool:
    """
    Return True when a numeric token appears to be part of a label+ID mention.

    Uses only local left context to avoid semantic guessing.
    """
    if not NUMBER_ONLY_RE.fullmatch(text[start:end]):
        return False
    prefix_window = text[max(0, start - 50) : start]
    left_tokens = [t.lower() for t in re.findall(r"[A-Za-z]+", prefix_window)]
    if not left_tokens:
        return False
    near = left_tokens[-3:]
    if not any(tok in NUMERIC_ID_LEFT_ANCHOR_TOKENS for tok in near):
        return False
    # Avoid contexts that look like numeric constraints.
    constraint_markers = {"after", "before", "under", "over", "than", "greater", "less", "more"}
    if any(tok in constraint_markers for tok in near):
        return False
    return True


def detect_constraint_spans(text: str) -> list[ConstraintSpan]:
    """Detect obvious literal/constraint spans to exclude from entity extraction."""
    spans: list[ConstraintSpan] = []
    seen: set[tuple[int, int, str]] = set()

    for constraint_type, pattern in _iter_constraint_patterns():
        for match in pattern.finditer(text):
            start_char = match.start()
            end_char = match.end()
            raw = match.group(0)
            if constraint_type == "isolated_number" and is_part_of_identifier_mention(
                text=text, start=start_char, end=end_char
            ):
                continue
            key = (start_char, end_char, constraint_type)
            if key in seen:
                continue
            seen.add(key)
            spans.append(
                ConstraintSpan(
                    start_char=start_char,
                    end_char=end_char,
                    text=raw,
                    normalized_text=normalize_text(raw),
                    constraint_type=constraint_type,
                    metadata={"pattern": pattern.pattern},
                )
            )

    spans.sort(key=lambda s: (s.start_char, s.end_char, s.constraint_type))
    return spans


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ranges.sort()
    merged = [ranges[0]]
    for start, end in ranges[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def build_preprocess_result(text: str) -> PreprocessResult:
    """Build normalized text, token offsets, constraints, and exclusion ranges."""
    tokens, token_offsets = tokenize_with_offsets(text)
    constraint_spans = detect_constraint_spans(text)
    exclusion_ranges = _merge_ranges(
        [(span.start_char, span.end_char) for span in constraint_spans]
    )
    return PreprocessResult(
        original_text=text,
        normalized_text=normalize_text(text),
        tokens=tokens,
        token_offsets=token_offsets,
        constraint_spans=constraint_spans,
        exclusion_char_ranges=exclusion_ranges,
    )


def _looks_like_name(tokens: list[str]) -> bool:
    if len(tokens) not in {2, 3}:
        return False
    lowered = [tok.lower() for tok in tokens]
    if any(tok in FUNCTIONAL_GLUE_TOKENS for tok in lowered):
        return False
    if any(tok in NON_NAME_TOKENS for tok in lowered):
        return False
    return all(WORD_RE.fullmatch(tok) is not None for tok in lowered)


def _is_label_prefix(tokens: list[str]) -> bool:
    lowered = [t.lower() for t in tokens]
    if not lowered:
        return False
    if any(tok in FUNCTIONAL_GLUE_TOKENS for tok in lowered):
        return False
    return any(tok in LABEL_PREFIX_TOKENS for tok in lowered)


def _span_has_bad_boundary_tokens(tokens: list[str]) -> bool:
    lowered = [t.lower() for t in tokens]
    if not lowered:
        return True
    if len(lowered) == 1:
        return False
    # Allow stable noun phrases and ID labels to pass.
    protected = {
        "last contact",
        "first contact",
        "contact person",
        "person records",
    }
    joined = " ".join(lowered)
    if joined in protected:
        return False
    # Reject spans starting or ending with glue.
    if lowered[0] in FUNCTIONAL_BOUNDARY_TOKENS or lowered[-1] in FUNCTIONAL_BOUNDARY_TOKENS:
        return True
    # Reject spans containing boundary glue in the middle.
    if any(tok in FUNCTIONAL_BOUNDARY_TOKENS for tok in lowered):
        return True
    # Reject long spans containing too much glue.
    glue_count = sum(1 for tok in lowered if tok in FUNCTIONAL_BOUNDARY_TOKENS)
    return glue_count >= 2


def _content_tokens_contain_digit(content_tokens: list[str]) -> bool:
    return any(ch.isdigit() for tok in content_tokens for ch in tok)


def _digit_tail_span_allowed(content_tokens: list[str]) -> bool:
    """Keep only pure-numeric or ... word(s) + final numeric ID; cap length when digits appear."""
    if not _content_tokens_contain_digit(content_tokens):
        return True
    lowered = [t.lower() for t in content_tokens]
    if len(lowered) > _MAX_CONTENT_TOKENS_IF_DIGIT:
        return False
    if len(lowered) == 1:
        return bool(NUMBER_ONLY_RE.fullmatch(lowered[0]))
    return bool(NUMBER_ONLY_RE.fullmatch(lowered[-1]))


def _classify_pattern(raw_tokens: list[str], normalized_text: str) -> str:
    content_tokens = [t for t in raw_tokens if not PUNCT_ONLY_RE.fullmatch(t)]
    lowered = [t.lower() for t in content_tokens]
    if not lowered:
        return "ngram"
    has_number = any(NUMBER_ONLY_RE.fullmatch(tok) for tok in lowered)

    if _looks_like_name(lowered):
        return "person_name_like"
    if has_number and NUMBER_ONLY_RE.fullmatch(lowered[-1]) and _is_label_prefix(lowered[:-1]):
        return "label_with_id"
    if has_number and len(lowered) >= 2:
        return "word_number"
    if len(lowered) > 1:
        return "multiword"
    return "ngram"


def _trim_terminal_punctuation(
    text: str, char_start: int, char_end: int
) -> tuple[str, int, int]:
    """Trim terminal punctuation and trailing spaces while preserving offsets."""
    if char_start >= char_end:
        return "", char_start, char_end
    local = text[char_start:char_end]
    stripped_right = local.rstrip()
    right_trim = len(local) - len(stripped_right)
    new_end = char_end - right_trim
    stripped_punct = TERMINAL_PUNCT_RE.sub("", text[char_start:new_end])
    punct_trim = (new_end - char_start) - len(stripped_punct)
    new_end = new_end - punct_trim
    final = text[char_start:new_end].rstrip()
    if not final:
        return "", char_start, char_start
    new_end = char_start + len(final)
    return final, char_start, new_end


def generate_candidate_spans(
    pre: PreprocessResult, min_n: int = 1, max_n: int = 6
) -> list[CandidateSpan]:
    """Generate contiguous token n-gram spans with char and token offsets."""
    spans: list[CandidateSpan] = []
    n_tokens = len(pre.tokens)
    if n_tokens == 0:
        return spans

    min_n = max(1, min_n)
    max_n = max(min_n, max_n)
    upper_n = min(max_n, n_tokens)

    for token_start in range(n_tokens):
        for gram_size in range(min_n, upper_n + 1):
            token_end = token_start + gram_size - 1
            if token_end >= n_tokens:
                break

            start_char = pre.token_offsets[token_start][0]
            end_char = pre.token_offsets[token_end][1]
            raw_tokens = pre.tokens[token_start : token_end + 1]
            content_tokens = [t for t in raw_tokens if not PUNCT_ONLY_RE.fullmatch(t)]
            if _span_has_bad_boundary_tokens(content_tokens):
                continue
            text, start_char, end_char = _trim_terminal_punctuation(
                pre.original_text, start_char, end_char
            )
            if not text:
                continue
            normalized = normalize_text(text)
            if not _digit_tail_span_allowed(content_tokens):
                continue
            pattern = _classify_pattern(raw_tokens=raw_tokens, normalized_text=normalized)

            spans.append(
                CandidateSpan(
                    text=text,
                    normalized_text=normalized,
                    token_start=token_start,
                    token_end=token_end,
                    char_start=start_char,
                    char_end=end_char,
                    gram_size=gram_size,
                    extraction_pattern=pattern,
                )
            )
    return spans


def _is_fully_within_exclusion(
    start_char: int, end_char: int, ranges: list[tuple[int, int]]
) -> bool:
    return any(start_char >= rs and end_char <= re_ for rs, re_ in ranges)


def _mark_drop(span: CandidateSpan, reason: str) -> None:
    span.kept = False
    if reason not in span.dropped_reasons:
        span.dropped_reasons.append(reason)


def _deduplicate_spans(spans: list[CandidateSpan]) -> list[CandidateSpan]:
    seen: set[tuple[str, int, int]] = set()
    deduped: list[CandidateSpan] = []
    for span in spans:
        key = (span.normalized_text, span.char_start, span.char_end)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(span)
    return deduped


def filter_candidate_spans(
    spans: list[CandidateSpan], pre: PreprocessResult
) -> SpanExtractionResult:
    """Apply light deterministic filtering and return kept/dropped partitions."""
    all_spans = _deduplicate_spans(spans)

    for span in all_spans:
        normalized = span.normalized_text
        tokens = normalized.split()

        if _is_fully_within_exclusion(
            span.char_start, span.char_end, pre.exclusion_char_ranges
        ):
            _mark_drop(span, "inside_exclusion_range")
        if not normalized:
            _mark_drop(span, "empty_normalized_text")
        if PUNCT_ONLY_RE.fullmatch(span.text.strip() or ""):
            _mark_drop(span, "punctuation_only")
        if NUMBER_ONLY_RE.fullmatch(normalized):
            digit_run = "".join(ch for ch in normalized if ch.isdigit())
            if len(digit_run) < 3:
                _mark_drop(span, "number_only_too_short")
        elif _content_tokens_contain_digit(tokens) and not _digit_tail_span_allowed(tokens):
            _mark_drop(span, "digit_span_not_tail_id")
        if tokens and all(tok in STOPWORDS for tok in tokens):
            _mark_drop(span, "stopwords_only")
        if len(tokens) == 1 and normalized in QUESTION_WORDS:
            _mark_drop(span, "isolated_question_word")
        if len(tokens) == 1 and normalized in GENERIC_NOISE_SINGLE_TOKENS:
            _mark_drop(span, "generic_single_token_noise")
        if len(tokens) > 1 and all(tok in FUNCTIONAL_GLUE_TOKENS for tok in tokens):
            _mark_drop(span, "syntactic_glue_only")
        if len(tokens) > 1 and (
            tokens[0] in FUNCTIONAL_BOUNDARY_TOKENS
            or tokens[-1] in FUNCTIONAL_BOUNDARY_TOKENS
        ):
            preserved = {
                "last contact",
                "first contact",
                "contact person",
                "person records",
            }
            if normalized not in preserved:
                _mark_drop(span, "bad_boundary_glue")
        if len(tokens) >= 2:
            bad_pairs = {
                "had a",
                "is the",
                "a last",
                "for health",
                "was before",
                "many person",
                "were created",
            }
            if normalized in bad_pairs:
                _mark_drop(span, "explicit_syntactic_noise")

    kept_spans = [span for span in all_spans if span.kept]
    dropped_spans = [span for span in all_spans if not span.kept]
    return SpanExtractionResult(
        all_spans=all_spans,
        kept_spans=kept_spans,
        dropped_spans=dropped_spans,
    )


def extract_candidate_spans_from_question(
    text: str, min_n: int = 1, max_n: int = 6
) -> SpanExtractionResult:
    """End-to-end span preparation: preprocess -> generate -> light filter."""
    pre = build_preprocess_result(text)
    all_spans = generate_candidate_spans(pre, min_n=min_n, max_n=max_n)
    return filter_candidate_spans(all_spans, pre)


def pretty_print_span_extraction(text: str) -> None:
    """Print a readable debug report for one question."""
    pre = build_preprocess_result(text)
    result = filter_candidate_spans(
        generate_candidate_spans(pre, min_n=1, max_n=6),
        pre,
    )

    print("=" * 72)
    print(f"Question: {text}")
    print(f"Normalized: {pre.normalized_text}")
    print("Constraint spans:")
    if not pre.constraint_spans:
        print("  - none")
    else:
        for c in pre.constraint_spans:
            print(
                f"  - [{c.start_char}:{c.end_char}] {c.text!r}"
                f" -> type={c.constraint_type}"
            )

    print("Kept spans:")
    for span in result.kept_spans:
        print(
            f"  - [{span.char_start}:{span.char_end}] {span.text!r}"
            f" | pattern={span.extraction_pattern}"
        )

    print("Dropped spans:")
    for span in result.dropped_spans:
        print(
            f"  - [{span.char_start}:{span.char_end}] {span.text!r}"
            f" | reasons={span.dropped_reasons}"
        )


if __name__ == "__main__":
    examples = [
        "Which household family 0001 had a last contact after 2021?",
        "Who is the contact person for health state record 005?",
        "Which test visit 012 was before 2020?",
        "Did adam filali have a first contact before 2021?",
        "Which symptom was recorded for household 0042?",
        "How many person records were created after 2022?",
    ]
    for q in examples:
        pretty_print_span_extraction(q)
