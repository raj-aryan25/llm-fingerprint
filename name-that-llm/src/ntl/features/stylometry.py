"""Hand-built stylometric features: how a passage is written, independent of what it is about.

Roughly 230 numbers per passage covering typography (dash and quote variants), formatting,
rhythm (sentence and word length statistics), lexical richness, function-word profile,
discourse habits (hedges, boosters, connectives, "not X but Y"), and opening/closing moves.
Nothing here is fitted, so the extractor is identical at training and inference time.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from joblib import Parallel, delayed

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z0-9])")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")

# character-level marks, counted per 100 words
CHAR_MARKS = {
    "comma": ",", "period": ".", "semicolon": ";", "colon": ":", "question": "?",
    "exclaim": "!", "em_dash": "—", "en_dash": "–", "horizontal_bar": "―",
    "lparen": "(", "lbracket": "[", "lbrace": "{", "straight_dquote": '"',
    "curly_dquote_open": "“", "curly_dquote_close": "”", "straight_apos": "'",
    "curly_apos": "’", "curly_squote_open": "‘", "ellipsis_char": "…", "slash": "/",
    "backslash": "\\", "ampersand": "&", "percent": "%", "asterisk": "*", "underscore": "_",
    "backtick": "`", "hash": "#", "dollar": "$", "tilde": "~", "equals": "=", "plus": "+",
    "less": "<", "greater": ">", "pipe": "|", "caret": "^", "bullet": "•", "arrow": "→",
    "times": "×", "minus_sign": "−", "degree": "°", "approx": "≈", "nbsp": " ",
    "narrow_nbsp": " ", "thin_space": " ", "zero_width": "​", "tab": "\t",
}

# multi-character patterns, counted per 100 words
PATTERNS = {
    "three_dots": r"\.\.\.",
    "double_hyphen": r"--",
    "spaced_hyphen": r"\s-\s",
    "hyphen_compound": r"\w-\w",
    "spaced_em_dash": r"\s—\s",
    "tight_em_dash": r"\S—\S",
    "spaced_en_dash": r"\s–\s",
    "comma_and": r",\s+and\b",
    "comma_but": r",\s+but\b",
    "comma_or": r",\s+or\b",
    "comma_which": r",\s+which\b",
    "semicolon_clause": r";\s+[a-z]",
    "colon_clause": r":\s+[a-z]",
    "colon_capital": r":\s+[A-Z]",
    "paren_aside": r"\([^)]{3,}\)",
    "dash_pair": r"—[^—\n]{3,80}—",
    "quoted_span": r"[\"“][^\"“”\n]{2,80}[\"”]",
    "inner_question": r"\?\s+[A-Za-z]",
    "triad": r"\b\w+, \w+(?: \w+)?,? and \w+",
    "not_but": r"\bnot\b[^.;:!?]{1,60}\bbut\b",
    "not_just": r"\bnot (?:just|merely|only|simply)\b",
    "isnt_just": r"\b(?:isn['’]t|aren['’]t|wasn['’]t) (?:just|merely|only|simply)\b",
    "rather_than": r"\brather than\b",
    "it_is": r"\bit (?:is|was)\b",
    "there_is": r"\bthere (?:is|are|was|were)\b",
    "this_is": r"\bthis (?:is|means|suggests|implies)\b",
    "what_cleft": r"\bwhat (?:\w+ ){1,5}(?:is|was)\b",
    "in_other_words": r"\bin other words\b",
    "for_example": r"\bfor (?:example|instance)\b",
    "that_is": r"\bthat is,",
    "in_short": r"\bin (?:short|essence|effect|practice|principle|fact)\b",
    "like_a": r"\blike an? \b",
    "as_if": r"\bas (?:if|though)\b",
    "the_way": r"\bthe way\b",
    "a_kind_of": r"\ba (?:kind|sort|form|type) of\b",
    "at_its_core": r"\bat (?:its|their|the) (?:core|heart)\b",
    "more_than": r"\bmore than\b",
    "number_digit": r"\b\d[\d,.]*\b",
    "number_word": r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b",
    "contraction_nt": r"\b\w+n['’]t\b",
    "contraction_s": r"\b(?:it|that|there|here|what|he|she|let)['’]s\b",
    "contraction_other": r"\b\w+['’](?:re|ve|ll|d|m)\b",
    "possessive": r"\b[A-Za-z]{3,}['’]s\b",
    "ly_adverb": r"\b\w{3,}ly\b",
    "ing_word": r"\b\w{3,}ing\b",
    "tion_word": r"\b\w{3,}(?:tion|sion|ment|ness|ity)\b",
    "passive_proxy": r"\b(?:is|are|was|were|been|be|being) \w+(?:ed|en)\b",
    "latex_inline": r"\\\(|\\\[|\$[^$\n]{1,60}\$",
    "latex_command": r"\\[a-zA-Z]{2,}",
    "md_bold": r"\*\*[^*\n]+\*\*",
    "md_italic": r"(?<![*\w])[*_][^*_\n]{1,60}[*_](?![*\w])",
    "inline_code": r"`[^`\n]+`",
    "math_symbol": r"[=<>≤≥≠±∑∫√∞∈→←↔∝]",
    "caps_word": r"\b[A-Z]{2,}\b",
    "double_space": r"[^\n] {2,}\S",
}

LINE_PATTERNS = {
    "md_header_line": r"^#{1,6} ",
    "bullet_line": r"^\s*[-*•]\s+",
    "numbered_line": r"^\s*\d+[.)]\s+",
}

FUNCTION_WORDS = (
    "the of and to a in that is it for as with was on be by this which or but not are from at an "
    "its their can we you one they more than has have what when there if so these such into only "
    "while yet even just also rather itself whether how why who where each every any some most "
    "much many no nor both either between through across within without against toward upon about "
    "because though although still very quite simply merely often always never sometimes then "
    "thus therefore however instead might may would could must should will shall do does did "
    "i my our us your his her he she them those all other another same own"
).split()

LEXICONS = {
    "hedge": "perhaps maybe might may arguably somewhat roughly likely seems seem appears appear "
             "suggests suggest tends tend possibly presumably apparently largely generally typically "
             "often sometimes almost nearly approximately relatively fairly",
    "booster": "clearly indeed certainly fundamentally profoundly precisely truly deeply entirely "
               "utterly absolutely essentially inevitably undoubtedly remarkably strikingly exactly "
               "genuinely really actually obviously simply",
    "connective": "however moreover furthermore thus therefore consequently nevertheless nonetheless "
                  "instead rather yet ultimately meanwhile similarly likewise conversely hence "
                  "accordingly additionally still otherwise",
    "llm_ism": "delve delves tapestry testament intricate nuanced crucial pivotal realm landscape "
               "myriad underscore underscores foster fosters leverage robust seamless multifaceted "
               "navigate navigating embark beacon interplay vibrant profound elegant elegance "
               "intricacies paramount comprehensive holistic synergy transformative showcase "
               "showcasing unveil enduring resonate resonates illuminates illuminate",
    "poetic": "hum whisper whispers quiet quietly dance dances weave weaves woven echo echoes "
              "shimmer gentle soft silence silent shadow shadows light glow breath breathe fragile "
              "tender ache memory memories dust stillness",
    "abstract_noun": "nature sense structure system process pattern relationship idea notion concept "
                     "question problem tension distinction difference possibility reality meaning "
                     "experience understanding knowledge truth",
    "first_person": "i me my mine we us our ours myself ourselves",
    "second_person": "you your yours yourself",
    "third_person": "he she they him her them his their one",
    "demonstrative": "this that these those",
    "modal": "can could may might must shall should will would",
    "negation": "not no never neither nor nothing none cannot",
    "quantifier": "all every each some many most few several any both much little",
    "intensifier": "very quite rather extremely highly incredibly particularly especially so too",
    "causal": "because since therefore thus hence so consequently due",
    "contrast": "but yet however although though whereas while despite",
    "temporal": "when then now before after once until while during eventually finally first",
    "vague": "thing things something anything everything stuff way ways kind sort",
}

SENTENCE_STARTERS = (
    "but and yet so this it the in when if consider imagine what there to for as while think "
    "here that at we you i one every each most some perhaps still however these those a an by "
    "on with because without from they its not no even only just now then thus rather"
).split()

_PATTERNS = {k: re.compile(v, re.I if k not in {"colon_capital", "caps_word", "semicolon_clause", "colon_clause"} else 0)
             for k, v in PATTERNS.items()}
_LINE_PATTERNS = {k: re.compile(v, re.M) for k, v in LINE_PATTERNS.items()}
_LEXICONS = {k: frozenset(v.split()) for k, v in LEXICONS.items()}


def _syllables(word: str) -> int:
    word = word.lower()
    n = len(VOWEL_GROUP_RE.findall(word))
    if word.endswith("e") and not word.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def _stats(values: list[int] | np.ndarray) -> tuple[float, float, float, float]:
    if len(values) == 0:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std()), float(arr.min()), float(arr.max())


def _autocorr(values: list[int]) -> float:
    if len(values) < 3:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    a, b = arr[:-1] - arr[:-1].mean(), arr[1:] - arr[1:].mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def extract_one(text: str) -> dict[str, float]:
    """All stylometric features for one passage. Keys are always the same set, in the same order."""
    f: dict[str, float] = {}
    n_chars = max(len(text), 1)
    words = WORD_RE.findall(text)
    lower = [w.lower() for w in words]
    n_words = max(len(words), 1)
    per100 = 100.0 / n_words
    sents = [s for s in SENT_SPLIT_RE.split(text) if s.strip()] or [text]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents]
    n_sents = max(len(sents), 1)
    lines = text.split("\n")
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]

    # ---- size --------------------------------------------------------
    f["n_chars"] = float(len(text))
    f["n_words"] = float(len(words))
    f["n_sents"] = float(len(sents))
    f["n_lines"] = float(len(lines))
    f["n_paragraphs"] = float(len(paragraphs))
    f["log_n_words"] = math.log1p(len(words))
    f["chars_per_word"] = n_chars / n_words

    # ---- rhythm --------------------------------------------------------
    mean, std, lo, hi = _stats(sent_lens)
    f["sent_len_mean"], f["sent_len_std"], f["sent_len_min"], f["sent_len_max"] = mean, std, lo, hi
    f["sent_len_cv"] = std / mean if mean > 0 else 0.0
    f["sent_len_range"] = hi - lo
    f["sent_short_share"] = sum(l < 8 for l in sent_lens) / n_sents
    f["sent_long_share"] = sum(l > 30 for l in sent_lens) / n_sents
    f["sent_first_len"] = float(sent_lens[0])
    f["sent_last_len"] = float(sent_lens[-1])
    f["sent_last_vs_mean"] = sent_lens[-1] / mean if mean > 0 else 0.0
    f["sent_len_autocorr"] = _autocorr(sent_lens)
    f["sent_len_mean_abs_delta"] = (
        float(np.abs(np.diff(sent_lens)).mean()) if len(sent_lens) > 1 else 0.0
    )

    word_lens = [len(w) for w in words]
    mean, std, _, hi = _stats(word_lens)
    f["word_len_mean"], f["word_len_std"], f["word_len_max"] = mean, std, hi
    f["long_word_rate"] = sum(l >= 7 for l in word_lens) / n_words
    f["very_long_word_rate"] = sum(l >= 11 for l in word_lens) / n_words
    f["short_word_rate"] = sum(l <= 3 for l in word_lens) / n_words

    syll = [_syllables(w) for w in words if w[0].isalpha()]
    syll_per_word = (sum(syll) / len(syll)) if syll else 0.0
    f["syllables_per_word"] = syll_per_word
    f["polysyllable_rate"] = (sum(s >= 3 for s in syll) / len(syll)) if syll else 0.0
    f["flesch_reading_ease"] = 206.835 - 1.015 * (n_words / n_sents) - 84.6 * syll_per_word
    f["flesch_kincaid_grade"] = 0.39 * (n_words / n_sents) + 11.8 * syll_per_word - 15.59

    # ---- lexical richness ------------------------------------------------
    counts = Counter(lower)
    n_types = max(len(counts), 1)
    freq_of_freq = Counter(counts.values())
    f["ttr"] = n_types / n_words
    f["root_ttr"] = n_types / math.sqrt(n_words)
    f["log_ttr"] = math.log(n_types) / math.log(n_words) if n_words > 1 else 0.0
    f["hapax_rate"] = freq_of_freq.get(1, 0) / n_words
    f["dis_rate"] = freq_of_freq.get(2, 0) / n_words
    f["yule_k"] = 1e4 * (sum(i * i * v for i, v in freq_of_freq.items()) - n_words) / (n_words * n_words)
    window = 25
    if len(lower) >= window:
        f["mattr25"] = float(
            np.mean([len(set(lower[i:i + window])) / window for i in range(0, len(lower) - window + 1, 5)])
        )
    else:
        f["mattr25"] = f["ttr"]
    f["top_word_share"] = counts.most_common(1)[0][1] / n_words if counts else 0.0
    bigrams = list(zip(lower, lower[1:]))
    f["bigram_repeat_rate"] = 1.0 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0

    # ---- character classes -------------------------------------------------
    f["upper_ratio"] = sum(c.isupper() for c in text) / n_chars
    f["digit_ratio"] = sum(c.isdigit() for c in text) / n_chars
    f["space_ratio"] = sum(c.isspace() for c in text) / n_chars
    f["non_ascii_ratio"] = sum(ord(c) > 127 for c in text) / n_chars
    f["punct_ratio"] = sum((not c.isalnum()) and (not c.isspace()) for c in text) / n_chars
    f["newline_rate"] = text.count("\n") * per100
    f["blank_line_rate"] = text.count("\n\n") * per100

    # ---- marks and patterns -------------------------------------------------
    for name, ch in CHAR_MARKS.items():
        f[f"c_{name}"] = text.count(ch) * per100
    for name, pat in _PATTERNS.items():
        f[f"p_{name}"] = len(pat.findall(text)) * per100
    for name, pat in _LINE_PATTERNS.items():
        f[f"l_{name}"] = len(pat.findall(text)) / len(lines)

    straight_apos, curly_apos = text.count("'"), text.count("’")
    straight_q, curly_q = text.count('"'), text.count("“") + text.count("”")
    em, en = text.count("—"), text.count("–")
    f["curly_apos_share"] = curly_apos / (curly_apos + straight_apos) if curly_apos + straight_apos else 0.5
    f["curly_quote_share"] = curly_q / (curly_q + straight_q) if curly_q + straight_q else 0.5
    f["has_apos"] = float(curly_apos + straight_apos > 0)
    f["has_quote"] = float(curly_q + straight_q > 0)
    f["has_em_dash"] = float(em > 0)
    f["has_en_dash"] = float(en > 0)
    f["has_semicolon"] = float(";" in text)
    f["has_colon"] = float(":" in text)
    f["has_paren"] = float("(" in text)
    f["has_question"] = float("?" in text)
    f["has_exclaim"] = float("!" in text)
    f["em_dash_spaced_share"] = f["p_spaced_em_dash"] / (em * per100) if em else 0.5
    f["em_dash_per_sent"] = em / n_sents
    f["comma_per_sent"] = text.count(",") / n_sents
    f["oxford_comma_share"] = (
        len(re.findall(r"\w+, \w+(?: \w+)?, (?:and|or) ", text))
        / max(len(re.findall(r"\w+, \w+(?: \w+)?,? (?:and|or) ", text)), 1)
    )

    # ---- capitalisation ---------------------------------------------------
    sentence_initial = {s.strip().split(" ", 1)[0] for s in sents if s.strip()}
    mid_caps = sum(1 for w in words if w[0].isupper() and w not in sentence_initial)
    f["mid_sentence_capital_rate"] = mid_caps / n_words

    # ---- function words and lexicons -----------------------------------------
    for w in FUNCTION_WORDS:
        f[f"fw_{w}"] = counts.get(w, 0) * per100
    for name, vocab in _LEXICONS.items():
        f[f"lex_{name}"] = sum(counts.get(w, 0) for w in vocab) * per100
    f["function_word_share"] = sum(counts.get(w, 0) for w in FUNCTION_WORDS) / n_words

    # ---- sentence openings and endings ------------------------------------------
    starts = []
    for s in sents:
        m = WORD_RE.search(s)
        starts.append(m.group(0).lower() if m else "")
    start_counts = Counter(starts)
    for w in SENTENCE_STARTERS:
        f[f"start_{w}"] = start_counts.get(w, 0) / n_sents
    f["start_ing"] = sum(s.endswith("ing") and len(s) > 4 for s in starts) / n_sents
    f["start_ly"] = sum(s.endswith("ly") and len(s) > 3 for s in starts) / n_sents
    f["start_distinct_share"] = len(set(starts)) / n_sents
    f["start_repeat_adjacent"] = (
        sum(a == b and a != "" for a, b in zip(starts, starts[1:])) / (n_sents - 1) if n_sents > 1 else 0.0
    )

    ends = [s.rstrip().rstrip("\"”’)]*_")[-1:] for s in sents]
    f["end_question_share"] = sum(e == "?" for e in ends) / n_sents
    f["end_exclaim_share"] = sum(e == "!" for e in ends) / n_sents
    f["end_colon_share"] = sum(e == ":" for e in ends) / n_sents

    stripped = text.strip()
    last = stripped[-1:] if stripped else ""
    first = stripped[:1] if stripped else ""
    f["text_ends_period"] = float(last == ".")
    f["text_ends_question"] = float(last == "?")
    f["text_ends_quote"] = float(last in "\"”’")
    f["text_ends_other"] = float(last not in ".?!\"”’")
    f["text_starts_quote"] = float(first in "\"“‘'")
    f["text_starts_upper"] = float(first.isupper())
    f["text_starts_digit_or_mark"] = float(bool(first) and not first.isalpha())
    f["first_word_len"] = float(len(words[0])) if words else 0.0
    f["last_word_len"] = float(len(words[-1])) if words else 0.0
    return f


def _extract_chunk(texts: list[str]) -> np.ndarray:
    return np.asarray([list(extract_one(t).values()) for t in texts], dtype=np.float32)


FEATURE_NAMES: list[str] = list(extract_one("A short probe sentence. And another one!").keys())


def extract(texts: list[str], n_jobs: int = 1, chunk: int = 2000) -> np.ndarray:
    """[N, F] float32 stylometric matrix; columns are `FEATURE_NAMES`."""
    texts = [str(t) for t in texts]
    if not texts:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    if n_jobs == 1 or len(chunks) == 1:
        parts = [_extract_chunk(c) for c in chunks]
    else:
        parts = Parallel(n_jobs=n_jobs)(delayed(_extract_chunk)(c) for c in chunks)
    out = np.concatenate(parts, axis=0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
