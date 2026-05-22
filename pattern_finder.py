#!/usr/bin/env python3
"""
pattern_detector.py v2.0 - CLI tool to detect repeating patterns in text files.

100% ALGORITHMIC — NO HARDCODED PATTERNS OR WORD LISTS.
Works with ANY language: English, German, Chinese, Japanese, Indonesian, etc.

Key algorithms:
  1. Adaptive tokenization (auto-detects CJK vs Latin script)
  2. Automatic function-word detection via TF-IDF (no hardcoded stopword lists)
  3. Suffix Array + LCP for longest repeated substring detection
  4. N-gram frequency analysis with statistical significance
  5. PMI (Pointwise Mutual Information) for collocation extraction
  6. Skipgram-style phrase template discovery
  7. Rhetorical device detection (anaphora/epistrophe) — structural, not lexical
  8. Cross-file analysis

Usage:
    python pattern_detector.py <file1> [file2] [file3] ...
    python pattern_detector.py file.txt --context    (show context around patterns)
    python pattern_detector.py file.txt --min-count 3  (minimum repetition count)
"""

import sys
import re
import os
import math
import unicodedata
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Set, Optional
import argparse
import textwrap


# ═══════════════════════════════════════════════════════
# 1. UNICODE SCRIPT DETECTION (for adaptive tokenization)
# ═══════════════════════════════════════════════════════

# Unicode ranges for CJK scripts — this is NOT a word list,
# it's character range classification (like detecting digits vs letters)
CJK_RANGES = [
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs (Chinese/Japanese Kanji)
    (0x3400, 0x4DBF),    # CJK Unified Ideographs Extension A
    (0x3000, 0x303F),    # CJK Symbols and Punctuation
    (0x3040, 0x309F),    # Hiragana
    (0x30A0, 0x30FF),    # Katakana
    (0xAC00, 0xD7AF),    # Hangul Syllables (Korean)
    (0xFF00, 0xFFEF),    # Halfwidth and Fullwidth Forms
]

def is_cjk_char(ch: str) -> bool:
    """Check if a character belongs to CJK script family."""
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in CJK_RANGES)

def detect_script_ratio(text: str) -> float:
    """Return ratio of CJK characters in the text. 1.0 = all CJK, 0.0 = no CJK."""
    if not text:
        return 0.0
    cjk_count = sum(1 for ch in text if is_cjk_char(ch))
    alpha_count = sum(1 for ch in text if ch.isalpha() or is_cjk_char(ch))
    return cjk_count / max(alpha_count, 1)


# ═══════════════════════════════════════════════════════
# 2. ADAPTIVE TOKENIZATION
# ═══════════════════════════════════════════════════════

def tokenize_latin(text: str) -> List[str]:
    """Tokenize space-separated languages. Handles contractions."""
    tokens = re.findall(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+(?:'[A-Za-z]+)*", text)
    return [t.lower() for t in tokens]


def tokenize_cjk(text: str) -> List[str]:
    """
    Tokenize CJK text using character-level unigrams.
    For phrase detection, we treat each CJK character as a token.
    Punctuation is separated naturally.
    """
    tokens = []
    for ch in text:
        if is_cjk_char(ch) or ch.isalpha():
            tokens.append(ch.lower() if ch.isalpha() else ch)
    return tokens


def tokenize_auto(text: str) -> List[str]:
    """Auto-detect script type and tokenize accordingly."""
    cjk_ratio = detect_script_ratio(text)
    if cjk_ratio > 0.3:
        # Mixed or primarily CJK: use character-level for CJK parts
        return tokenize_mixed(text)
    else:
        return tokenize_latin(text)


def tokenize_mixed(text: str) -> List[str]:
    """
    Handle mixed CJK + Latin text.
    CJK segments → character tokens; Latin segments → word tokens.
    """
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if is_cjk_char(ch):
            tokens.append(ch)
            i += 1
        elif ch.isalpha():
            # Collect Latin word
            j = i
            while j < len(text) and (text[j].isalpha() or text[j] == "'"):
                j += 1
            word = text[i:j]
            tokens.append(word.lower())
            i = j
        else:
            i += 1
    return tokens


# ═══════════════════════════════════════════════════════
# 3. AUTOMATIC FUNCTION-WORD DETECTION (NO HARDCODED LISTS)
# ═══════════════════════════════════════════════════════

class AutoFunctionWordDetector:
    """
    Detect function words purely from statistics — no hardcoded lists.

    Algorithm: Split text into N sections. For each word, compute:
      - Document Frequency (DF): in how many sections it appears
      - Inverse Document Frequency (IDF): log(N / DF)
      - Average Term Frequency (TF)

    Words with very high DF (appear in most sections) AND low information
    content (low IDF) are classified as function words.

    This works for ANY language because it's based on distribution,
    not lexical knowledge.
    """

    def __init__(self, n_sections: int = 10, df_threshold: float = 0.8,
                 min_length: int = 1):
        self.n_sections = n_sections
        self.df_threshold = df_threshold
        self.min_length = min_length
        self.function_words: Set[str] = set()

    def fit(self, tokens: List[str]) -> 'AutoFunctionWordDetector':
        """Analyze tokens to identify function words statistically."""
        if len(tokens) < 20:
            return self

        n = min(self.n_sections, len(tokens))
        section_size = len(tokens) // n

        # Count in how many sections each word appears
        section_presence: Dict[str, Set[int]] = defaultdict(set)
        section_tf: Dict[str, List[int]] = defaultdict(list)

        for s in range(n):
            start = s * section_size
            end = start + section_size if s < n - 1 else len(tokens)
            section_tokens = tokens[start:end]
            token_counts = Counter(section_tokens)

            for token, count in token_counts.items():
                section_presence[token].add(s)
                section_tf[token].append(count)

        total_sections = n

        for token, sections in section_presence.items():
            if len(token) < self.min_length:
                continue

            df = len(sections) / total_sections

            # Function word criteria:
            # 1. Appears in a high fraction of sections (ubiquitous)
            # 2. Relatively short (function words tend to be short)
            # 3. High frequency relative to its length
            avg_tf = sum(section_tf[token]) / len(section_tf[token])

            # Words that appear in >= df_threshold of sections
            # AND have relatively high frequency are likely function words
            if df >= self.df_threshold and len(token) <= 5:
                self.function_words.add(token)
            # Also catch very short high-DF words
            elif df >= 0.9 and len(token) <= 3:
                self.function_words.add(token)

        return self

    def is_function_word(self, word: str) -> bool:
        return word.lower() in self.function_words

    def content_score(self, phrase_tokens: List[str]) -> float:
        """Fraction of tokens that are content words (not function words)."""
        if not phrase_tokens:
            return 0.0
        content_count = sum(1 for t in phrase_tokens if not self.is_function_word(t))
        return content_count / len(phrase_tokens)


# ═══════════════════════════════════════════════════════
# 4. SUFFIX ARRAY + LCP FOR REPEATED SUBSTRING DETECTION
# ═══════════════════════════════════════════════════════

def build_suffix_array(text: str) -> List[int]:
    """Build suffix array using O(n log^2 n) algorithm."""
    n = len(text)
    if n == 0:
        return []

    # Initial ranking by character
    sa = list(range(n))
    rank = [ord(c) for c in text]
    tmp = [0] * n
    k = 1

    while k < n:
        def cmp_key(i):
            primary = rank[i]
            secondary = rank[i + k] if i + k < n else -1
            return (primary, secondary)

        sa.sort(key=cmp_key)

        tmp[sa[0]] = 0
        for i in range(1, n):
            tmp[sa[i]] = tmp[sa[i-1]]
            if cmp_key(sa[i]) != cmp_key(sa[i-1]):
                tmp[sa[i]] += 1

        rank = tmp[:]
        if rank[sa[-1]] == n - 1:
            break
        k *= 2

    return sa


def build_lcp_array(text: str, sa: List[int]) -> List[int]:
    """Build LCP array using Kasai's algorithm in O(n)."""
    n = len(text)
    if n == 0:
        return []

    rank = [0] * n
    for i, si in enumerate(sa):
        rank[si] = i

    lcp = [0] * n
    h = 0
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and text[i + h] == text[j + h]:
                h += 1
            lcp[rank[i]] = h
            if h > 0:
                h -= 1

    return lcp


def find_repeated_substrings(text: str, min_len: int = 6, min_count: int = 2,
                              max_results: int = 30) -> List[Tuple[int, int, str]]:
    """
    Find all repeated substrings using Suffix Array + LCP.

    Returns list of (count, length, substring) tuples.
    Only returns non-overlapping, significant repeats.
    Filters out noise: substrings must start/end on word/character boundaries.
    """
    if len(text) < min_len:
        return []

    sa = build_suffix_array(text)
    lcp = build_lcp_array(text, sa)
    n = len(text)

    # For each LCP value, group consecutive entries with LCP >= min_len
    # and find the substring that repeats
    results: Dict[str, List[int]] = defaultdict(list)

    # Use a sliding window approach on LCP array
    i = 1
    while i < n:
        if lcp[i] >= min_len:
            # Find the extent of this group
            group_min_lcp = lcp[i]
            group_start = i - 1
            group_end = i

            while group_end < n and lcp[group_end] >= min_len:
                group_min_lcp = min(group_min_lcp, lcp[group_end])
                group_end += 1

            # Try multiple substring lengths from the group
            # Start with the longest common, then try progressively shorter
            for target_len in range(lcp[i], min_len - 1, -1):
                # Count positions where substring of target_len is valid
                positions = []
                for j in range(group_start, group_end + 1):
                    if j < n and sa[j] + target_len <= n:
                        substr = text[sa[j]:sa[j] + target_len]
                        # Boundary check: must start at word/char boundary
                        if sa[j] > 0 and not _is_boundary(text, sa[j]):
                            continue
                        # Must end at word/char boundary
                        if sa[j] + target_len < n and not _is_boundary(text, sa[j] + target_len):
                            continue
                        # Must contain at least one letter/CJK char
                        if not re.search(r'[\w]', substr):
                            continue
                        positions.append(sa[j])

                if len(positions) >= min_count:
                    substr = text[positions[0]:positions[0] + target_len].strip()
                    if substr and len(substr) >= min_len:
                        cleaned = substr.strip()
                        if cleaned not in results or len(positions) > len(results[cleaned]):
                            results[cleaned] = positions

            i = group_end
        else:
            i += 1

    # Deduplicate: remove substrings that are part of longer ones
    final_results = []
    seen = set()

    for substr, positions in sorted(results.items(), key=lambda x: (-len(x[1]), -len(x[0]))):
        count = len(positions)
        if count >= min_count and substr not in seen:
            # Skip substrings that are trivially part of a longer one
            is_sub = False
            for existing in seen:
                if substr in existing and len(substr) < len(existing) and count <= 2:
                    is_sub = True
                    break
            if not is_sub:
                final_results.append((count, len(substr), substr))
                seen.add(substr)

    final_results.sort(key=lambda x: (-x[0], -x[1]))
    return final_results[:max_results]


def _is_boundary(text: str, pos: int) -> bool:
    """Check if position is a word/character boundary.
    Boundaries: spaces, punctuation, CJK char edges, string start/end."""
    if pos <= 0 or pos >= len(text):
        return True
    # Space or newline
    if text[pos] in ' \t\n\r' or text[pos-1] in ' \t\n\r':
        return True
    # Punctuation
    if not text[pos].isalnum() or not text[pos-1].isalnum():
        return True
    # CJK boundary (transition between CJK and non-CJK)
    if is_cjk_char(text[pos]) != is_cjk_char(text[pos-1]):
        return True
    return False


# ═══════════════════════════════════════════════════════
# 5. N-GRAM FREQUENCY ANALYSIS
# ═══════════════════════════════════════════════════════

def compute_ngram_frequencies(tokens: List[str], n: int,
                               min_count: int = 2) -> Counter:
    """Compute n-gram frequencies from token list."""
    if len(tokens) < n:
        return Counter()
    ngrams = Counter()
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i + n])
        ngrams[ngram] += 1
    return Counter({ng: c for ng, c in ngrams.items() if c >= min_count})


def compute_expected_frequency(ngram: tuple, unigram_freq: Counter,
                                total_tokens: int) -> float:
    """
    Compute expected frequency of an n-gram assuming independence.
    E(ng) = product of P(each token) * total possible positions.
    """
    if total_tokens == 0:
        return 0.0
    prob = 1.0
    for token in ngram:
        prob *= unigram_freq.get(token, 0) / total_tokens
    return prob * (total_tokens - len(ngram) + 1)


def find_significant_ngrams(tokens: List[str], func_detector: AutoFunctionWordDetector,
                             min_words: int = 2, max_words: int = 10,
                             min_count: int = 2,
                             significance_threshold: float = 2.0,
                             max_results: int = 30) -> List[Tuple[float, int, str]]:
    """
    Find n-grams whose actual frequency significantly exceeds expected frequency.

    Significance = actual_count / expected_count.
    Higher = more surprising/meaningful.
    """
    total = len(tokens)
    if total < min_words:
        return []

    unigram_freq = Counter(tokens)
    results = []

    for n in range(min_words, min(max_words + 1, total + 1)):
        ngram_freq = compute_ngram_frequencies(tokens, n, min_count)

        for ngram, count in ngram_freq.items():
            # Check content score — must have at least 1 content word
            content = func_detector.content_score(list(ngram))
            if content == 0 and n >= 2:
                continue

            expected = compute_expected_frequency(ngram, unigram_freq, total)
            if expected < 0.01:
                expected = 0.01  # Avoid division by zero

            significance = count / expected

            if significance >= significance_threshold:
                phrase = ' '.join(ngram)
                results.append((significance, count, phrase))

    # Deduplicate: remove substrings contained in longer phrases with similar count
    results.sort(key=lambda x: (-x[0], -len(x[2].split())))
    deduped = []
    for sig, count, phrase in results:
        is_sub = False
        p_words = phrase.split()
        for _, seen_count, seen_phrase in deduped:
            s_words = seen_phrase.split()
            if len(p_words) < len(s_words) and phrase in seen_phrase:
                if seen_count >= count * 0.5:
                    is_sub = True
                    break
        if not is_sub:
            deduped.append((sig, count, phrase))

    deduped.sort(key=lambda x: (-x[0],))
    return deduped[:max_results]


# ═══════════════════════════════════════════════════════
# 6. PMI (POINTWISE MUTUAL INFORMATION) COLLOCATION
# ═══════════════════════════════════════════════════════

def compute_pmi(bigram: tuple, bigram_freq: Counter,
                unigram_freq: Counter, total_bigrams: int,
                total_unigrams: int) -> float:
    """
    Compute Pointwise Mutual Information for a bigram.

    PMI(x,y) = log2(P(x,y) / (P(x) * P(y)))

    Higher PMI = stronger association (collocation).
    """
    p_xy = bigram_freq[bigram] / max(total_bigrams, 1)
    p_x = unigram_freq[bigram[0]] / max(total_unigrams, 1)
    p_y = unigram_freq[bigram[1]] / max(total_unigrams, 1)

    if p_xy == 0 or p_x == 0 or p_y == 0:
        return 0.0

    return math.log2(p_xy / (p_x * p_y))


def find_collocations(tokens: List[str], func_detector: AutoFunctionWordDetector,
                       min_count: int = 2, min_pmi: float = 1.0,
                       max_results: int = 25) -> List[Tuple[float, int, str]]:
    """
    Find significant collocations using PMI.
    Works for any language — measures statistical association.
    """
    unigram_freq = Counter(tokens)
    bigram_freq = Counter()
    for i in range(len(tokens) - 1):
        bigram_freq[(tokens[i], tokens[i+1])] += 1

    total_unigrams = len(tokens)
    total_bigrams = max(len(tokens) - 1, 1)

    results = []
    for bigram, count in bigram_freq.items():
        if count < min_count:
            continue
        # At least one content word
        if func_detector.is_function_word(bigram[0]) and func_detector.is_function_word(bigram[1]):
            continue

        pmi = compute_pmi(bigram, bigram_freq, unigram_freq,
                          total_bigrams, total_unigrams)

        if pmi >= min_pmi:
            phrase = ' '.join(bigram)
            results.append((pmi, count, phrase))

    results.sort(key=lambda x: (-x[0],))
    return results[:max_results]


# ═══════════════════════════════════════════════════════
# 7. PHRASE TEMPLATE DISCOVERY (Skipgram-style)
# ═══════════════════════════════════════════════════════

def discover_phrase_templates(tokens: List[str], func_detector: AutoFunctionWordDetector,
                               window_sizes: List[int] = None,
                               min_count: int = 2,
                               max_results: int = 20
                               ) -> List[Tuple[int, str, List[str]]]:
    """
    Discover phrase templates — patterns where some tokens are fixed
    and others vary. Uses function/content word classification (from
    auto-detected function words) to create structural templates.

    Example: "the ___ of ___" or "不 ___ 也 ___" (Chinese)

    This is NOT hardcoded — the function word detection is purely statistical.
    """
    if window_sizes is None:
        window_sizes = [3, 4, 5, 6]

    templates: Dict[str, List[str]] = defaultdict(list)

    for window_size in window_sizes:
        if len(tokens) < window_size:
            continue

        for i in range(len(tokens) - window_size + 1):
            window = tokens[i:i + window_size]

            # Create template: replace content words with █
            template_parts = []
            content_parts = []
            for w in window:
                if func_detector.is_function_word(w):
                    template_parts.append(w)
                else:
                    template_parts.append('█')
                    content_parts.append(w)

            # Need at least 2 structural (function) positions and 1 slot
            func_count = sum(1 for p in template_parts if p != '█')
            slot_count = sum(1 for p in template_parts if p == '█')

            if func_count >= 2 and slot_count >= 1:
                template = ' '.join(template_parts)
                original = ' '.join(window)
                templates[template].append(original)

    # Filter and format
    results = []
    for template, examples in templates.items():
        unique_examples = list(dict.fromkeys(examples))
        if len(unique_examples) >= min_count:
            display = template.replace('█', '___')
            results.append((len(unique_examples), display, unique_examples[:5]))

    results.sort(key=lambda x: -x[0])

    # Deduplicate: remove templates contained in longer ones
    deduped = []
    for count, template, examples in results:
        is_sub = False
        for seen_count, seen_template, _ in deduped:
            t_clean = template.replace('___', '').strip()
            s_clean = seen_template.replace('___', '').strip()
            if t_clean in s_clean and seen_count >= count:
                is_sub = True
                break
        if not is_sub:
            deduped.append((count, template, examples))

    return deduped[:max_results]


# ═══════════════════════════════════════════════════════
# 8. RHETORICAL DEVICE DETECTION (structural, not lexical)
# ═══════════════════════════════════════════════════════

def split_sentences_auto(text: str) -> List[str]:
    """
    Split text into sentences. Works for multiple languages.
    Handles: .!? and CJK punctuation 。
    """
    # Split on sentence-ending punctuation followed by space or newline
    parts = re.split(
        r'(?<=[.!?。！？])\s+(?=[A-Z\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af"\u201c*])'
        r'|\n\n+',
        text.strip()
    )
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 5]


def find_anaphora(sentences: List[str], tokens: List[str],
                   func_detector: AutoFunctionWordDetector,
                   min_count: int = 2) -> List[Tuple[int, str, List[str]]]:
    """
    Detect anaphora: same opening words across multiple sentences.
    This is purely structural — no hardcoded patterns.
    """
    opening_groups: Dict[str, List[str]] = defaultdict(list)

    for s in sentences:
        words = s.split()
        for n in [2, 3]:
            if len(words) >= n:
                opening_words = [w.lower().rstrip('.,;:!?。！？') for w in words[:n]]
                opening = ' '.join(opening_words)
                opening_groups[opening].append(s)

    results = []
    for opening, sents in opening_groups.items():
        if len(sents) >= min_count:
            results.append((len(sents), opening, sents[:5]))

    results.sort(key=lambda x: -x[0])
    return results[:15]


def find_epistrophe(sentences: List[str], min_count: int = 2
                     ) -> List[Tuple[int, str, List[str]]]:
    """
    Detect epistrophe: same closing words across multiple sentences.
    """
    closing_groups: Dict[str, List[str]] = defaultdict(list)

    for s in sentences:
        words = s.split()
        for n in [2, 3]:
            if len(words) >= n:
                closing_words = [w.lower().rstrip('.,;:!?。！？') for w in words[-n:]]
                closing = ' '.join(closing_words)
                closing_groups[closing].append(s)

    results = []
    for closing, sents in closing_groups.items():
        if len(sents) >= min_count:
            results.append((len(sents), closing, sents[:5]))

    results.sort(key=lambda x: -x[0])
    return results[:15]


# ═══════════════════════════════════════════════════════
# 9. STRUCTURAL PATTERN DETECTION
# ═══════════════════════════════════════════════════════

def find_structural_patterns(text: str, min_count: int = 2) -> List[Tuple[int, str]]:
    """Detect structural patterns like short lines, section breaks, etc."""
    lines = text.split('\n')
    patterns = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Short lines (1-3 words, not headings)
        word_count = len(stripped.split())
        if word_count <= 2 and not stripped.startswith('#'):
            clean = stripped.lower().rstrip('.,;:!?。！？')
            if len(clean) >= 1:
                patterns.append(('SHORT_LINE', clean))

        # Section breaks (dashes, equals, asterisks)
        if re.match(r'^[-=*_]{3,}$', stripped):
            patterns.append(('SECTION_BREAK', stripped[:10]))

        # Lines starting with emphasis markers
        if stripped.startswith('*') and stripped.endswith('*') and len(stripped) > 2:
            patterns.append(('ITALIC_EMPHASIS', None))

    counter = Counter(patterns)
    results = [(count, f"[{ptype}] {pval}" if pval else f"[{ptype}]")
               for (ptype, pval), count in counter.items() if count >= min_count]
    results.sort(key=lambda x: -x[0])
    return results


# ═══════════════════════════════════════════════════════
# 10. WORD DISTRIBUTION ANALYSIS (motif clustering)
# ═══════════════════════════════════════════════════════

def find_clustered_words(tokens: List[str], func_detector: AutoFunctionWordDetector,
                          n_sections: int = 5, cluster_threshold: float = 0.4,
                          min_count: int = 3, max_results: int = 20
                          ) -> List[Tuple[int, str, str]]:
    """
    Find words that cluster in specific sections (motif-like behavior).
    A word appearing in 40%+ of its occurrences in one section suggests
    a thematic motif.
    """
    section_size = len(tokens) // max(n_sections, 1)
    if section_size == 0:
        return []

    # Count per section
    word_section_counts: Dict[str, List[int]] = defaultdict(lambda: [0] * n_sections)
    for i, token in enumerate(tokens):
        section = min(i // section_size, n_sections - 1)
        word_section_counts[token][section] += 1

    results = []
    for word, section_counts in word_section_counts.items():
        total = sum(section_counts)
        if total < min_count or func_detector.is_function_word(word):
            continue
        if len(word) < 2 and not is_cjk_char(word[0]):
            continue

        max_section = max(section_counts)
        if max_section > total * cluster_threshold:
            max_idx = section_counts.index(max_section)
            results.append((total, word, f"集中于第{max_idx+1}段 ({max_section}/{total})"))

    results.sort(key=lambda x: -x[0])
    return results[:max_results]


# ═══════════════════════════════════════════════════════
# 11. HIGH-FREQUENCY CONTENT WORDS
# ═══════════════════════════════════════════════════════

def find_high_freq_content_words(tokens: List[str],
                                  func_detector: AutoFunctionWordDetector,
                                  min_count: int = 3, max_results: int = 25
                                  ) -> List[Tuple[int, str]]:
    """Find frequently occurring content words."""
    counter = Counter(tokens)
    results = [(count, word) for word, count in counter.items()
               if count >= min_count
               and not func_detector.is_function_word(word)
               and (len(word) >= 2 or any(is_cjk_char(c) for c in word))]
    results.sort(key=lambda x: -x[0])
    return results[:max_results]


# ═══════════════════════════════════════════════════════
# 12. DIALOGUE PATTERN DETECTION
# ═══════════════════════════════════════════════════════

def find_dialogue_patterns(text: str, func_detector: AutoFunctionWordDetector,
                            min_count: int = 2) -> List[Tuple[int, str]]:
    """Find repeated phrases within dialogue (quoted text)."""
    quotes = re.findall(r'["\u201c\u300c](.*?)["\u201d\u300d]', text)
    if not quotes:
        return []

    # Tokenize all quotes
    all_quote_tokens = []
    for q in quotes:
        toks = tokenize_auto(q)
        all_quote_tokens.append(toks)

    # Find repeated bigrams/trigrams in dialogue
    phrase_counter = Counter()
    for toks in all_quote_tokens:
        for n in [2, 3]:
            for i in range(len(toks) - n + 1):
                phrase = ' '.join(toks[i:i + n])
                content = func_detector.content_score(toks[i:i + n])
                if content > 0:
                    phrase_counter[phrase] += 1

    results = [(count, phrase) for phrase, count in phrase_counter.items()
               if count >= min_count]
    results.sort(key=lambda x: (-x[0], -len(x[1].split())))

    # Deduplicate
    deduped = []
    for count, phrase in results:
        is_sub = any(phrase in sp and sp != phrase and sc >= count
                     for sc, sp in deduped)
        if not is_sub:
            deduped.append((count, phrase))

    return deduped[:20]


# ═══════════════════════════════════════════════════════
# 13. MAIN ANALYSIS ENGINE
# ═══════════════════════════════════════════════════════

def read_file(filepath: str) -> str:
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()


def analyze_file(filepath: str, min_count: int = 2) -> dict:
    """Run all pattern detection on a single file."""
    text = read_file(filepath)
    filename = os.path.basename(filepath)

    # Step 1: Tokenize
    tokens = tokenize_auto(text)
    sentences = split_sentences_auto(text)
    cjk_ratio = detect_script_ratio(text)

    # Step 2: Auto-detect function words
    func_detector = AutoFunctionWordDetector(n_sections=max(5, len(tokens) // 100))
    func_detector.fit(tokens)

    # Step 3: Run all detectors
    results = {
        'filename': filename,
        'filepath': filepath,
        'text': text,
        'char_count': len(text),
        'token_count': len(tokens),
        'sentence_count': len(sentences),
        'cjk_ratio': cjk_ratio,
        'is_cjk': cjk_ratio > 0.3,
        'detected_function_words': sorted(func_detector.function_words),
        'func_word_count': len(func_detector.function_words),

        # Pattern results
        'repeated_substrings': find_repeated_substrings(text, min_len=6 if cjk_ratio <= 0.3 else 4, min_count=min_count),
        'significant_ngrams': find_significant_ngrams(tokens, func_detector, min_count=min_count),
        'collocations': find_collocations(tokens, func_detector, min_count=min_count),
        'phrase_templates': discover_phrase_templates(tokens, func_detector, min_count=min_count),
        'anaphora': find_anaphora(sentences, tokens, func_detector, min_count=min_count),
        'epistrophe': find_epistrophe(sentences, min_count=min_count),
        'structural_patterns': find_structural_patterns(text, min_count=min_count),
        'clustered_words': find_clustered_words(tokens, func_detector, min_count=min_count),
        'dialogue_patterns': find_dialogue_patterns(text, func_detector, min_count=min_count),
        'high_freq_words': find_high_freq_content_words(tokens, func_detector, min_count=min_count),
    }

    return results


# ═══════════════════════════════════════════════════════
# 14. REPORTING
# ═══════════════════════════════════════════════════════

def print_sep(title: str, width: int = 72):
    print(f"\n{'═' * width}")
    print(f"  {title}")
    print(f"{'═' * width}")


def print_sub(title: str):
    print(f"\n  ── {title} ──\n")


def format_context(text: str, phrase: str, ctx: int = 50) -> List[str]:
    """Show context around a phrase occurrence."""
    contexts = []
    lower_text = text.lower()
    lower_phrase = phrase.lower()
    start = 0
    while len(contexts) < 3:
        idx = lower_text.find(lower_phrase, start)
        if idx == -1:
            break
        cs = max(0, idx - ctx)
        ce = min(len(text), idx + len(phrase) + ctx)
        context = text[cs:ce].replace('\n', ' ')
        pre = "..." if cs > 0 else ""
        suf = "..." if ce < len(text) else ""
        contexts.append(f"      {pre}{context}{suf}")
        start = idx + 1
    return contexts


def cjk_display(phrase: str, is_cjk: bool) -> str:
    """Format phrase for display. For CJK, remove spaces between single chars."""
    if not is_cjk:
        return phrase
    # For CJK text, tokens are single characters separated by spaces.
    # Remove spaces between CJK characters for readability.
    tokens = phrase.split()
    result = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # If it's a single CJK char, merge with adjacent CJK chars
        if len(tok) == 1 and is_cjk_char(tok):
            merged = tok
            while i + 1 < len(tokens) and len(tokens[i+1]) == 1 and is_cjk_char(tokens[i+1]):
                i += 1
                merged += tokens[i]
            result.append(merged)
        else:
            result.append(tok)
        i += 1
    return ''.join(result)


def print_results(results: dict, show_context: bool = False, max_items: int = 25):
    """Print analysis results for a single file."""
    cjk_pct = results['cjk_ratio'] * 100
    is_cjk = results.get('is_cjk', results['cjk_ratio'] > 0.3)
    script_type = "CJK" if is_cjk else "Latin/Mixed"

    print_sep(f"📄 {results['filename']}")
    print(f"  Path: {results['filepath']}")
    print(f"  Chars: {results['char_count']:,}  |  Tokens: {results['token_count']:,}  |  "
          f"Sentences: {results['sentence_count']:,}")
    print(f"  Script: {script_type} (CJK: {cjk_pct:.0f}%)")
    print(f"  Auto-detected function words: {results['func_word_count']}")

    # Show a sample of detected function words
    fw = results['detected_function_words']
    if fw:
        sample = ', '.join(f'"{w}"' for w in fw[:20])
        if len(fw) > 20:
            sample += f", ... (+{len(fw)-20} more)"
        print(f"  Function words sample: {sample}")

    # ── 1. Repeated Substrings (Suffix Array) ──
    print_sub(f"🔗 Repeated Substrings (Suffix Array + LCP) — Top {max_items}")
    substrings = results['repeated_substrings'][:max_items]
    if substrings:
        for count, length, substr in substrings:
            display = substr[:70] + ("..." if len(substr) > 70 else "")
            print(f"    [{count}x, len={length}] \"{display}\"")
            if show_context:
                for c in format_context(results['text'], substr)[:1]:
                    print(c)
    else:
        print("    (none found)")

    # ── 2. Significant N-grams ──
    print_sub(f"📊 Significant N-grams (Observed/Expected Ratio) — Top {max_items}")
    ngrams = results['significant_ngrams'][:max_items]
    if ngrams:
        for sig, count, phrase in ngrams:
            disp = cjk_display(phrase, is_cjk)
            print(f"    [{count}x, sig={sig:.1f}x] \"{disp}\"")
            if show_context:
                search_phrase = phrase if not is_cjk else phrase.replace(' ', '')
                for c in format_context(results['text'], search_phrase)[:1]:
                    print(c)
    else:
        print("    (none found)")

    # ── 3. Collocations (PMI) ──
    print_sub(f"🔗 Collocations (PMI — Pointwise Mutual Information) — Top {max_items}")
    colls = results['collocations'][:max_items]
    if colls:
        for pmi, count, phrase in colls:
            disp = cjk_display(phrase, is_cjk)
            print(f"    [PMI={pmi:.1f}, {count}x] \"{disp}\"")
    else:
        print("    (none found)")

    # ── 4. Phrase Templates ──
    print_sub(f"📝 Phrase Templates (Skipgram-style) — Top {max_items}")
    templates = results['phrase_templates'][:max_items]
    if templates:
        for count, template, examples in templates:
            disp_template = cjk_display(template, is_cjk)
            print(f"    [{count}x] \"{disp_template}\"")
            for ex in examples[:3]:
                disp_ex = cjk_display(ex, is_cjk)
                print(f"           → \"{disp_ex}\"")
    else:
        print("    (none found)")

    # ── 5. Anaphora ──
    print_sub(f"🎭 Rhetorical: Anaphora (Repeated Openings)")
    anaphora = results['anaphora']
    if anaphora:
        for count, opening, sents in anaphora:
            print(f"    [{count}x] \"{opening}...\"")
            for s in sents[:2]:
                display = s[:70] + ("..." if len(s) > 70 else "")
                print(f"           → \"{display}\"")
    else:
        print("    (none found)")

    # ── 6. Epistrophe ──
    print_sub(f"🎭 Rhetorical: Epistrophe (Repeated Endings)")
    epistrophe = results['epistrophe']
    if epistrophe:
        for count, closing, sents in epistrophe:
            print(f"    [{count}x] \"...{closing}\"")
            for s in sents[:2]:
                display = s[:70] + ("..." if len(s) > 70 else "")
                print(f"           → \"{display}\"")
    else:
        print("    (none found)")

    # ── 7. Structural Patterns ──
    print_sub(f"🏗️ Structural Patterns")
    for count, pattern in results['structural_patterns']:
        print(f"    [{count}x] {pattern}")

    # ── 8. Clustered Words (Motifs) ──
    print_sub(f"🎯 Thematic Motif Words (Clustered in sections)")
    clustered = results['clustered_words']
    if clustered:
        for count, word, info in clustered:
            print(f"    [{count}x] \"{word}\" — {info}")
    else:
        print("    (none found)")

    # ── 9. Dialogue Patterns ──
    print_sub(f"💬 Dialogue Patterns — Top {max_items}")
    dialogue = results['dialogue_patterns'][:max_items]
    if dialogue:
        for count, phrase in dialogue:
            disp = cjk_display(phrase, is_cjk)
            print(f"    [{count}x] \"{disp}\"")
    else:
        print("    (none found)")

    # ── 10. High-Frequency Content Words ──
    print_sub(f"📊 High-Frequency Content Words — Top 20")
    for count, word in results['high_freq_words'][:20]:
        print(f"    [{count}x] \"{word}\"")


def print_cross_file_analysis(all_results: List[dict], max_items: int = 15):
    """Analyze patterns shared across multiple files."""
    if len(all_results) < 2:
        return

    print_sep("🔗 Cross-File Analysis")

    # ── Shared significant n-grams ──
    print_sub("📚 Shared Repeated Patterns Across Files")

    # Collect all n-grams from each file
    file_ngrams = {}
    for r in all_results:
        ngrams = set()
        for sig, count, phrase in r['significant_ngrams']:
            ngrams.add(phrase)
        for pmi, count, phrase in r['collocations']:
            ngrams.add(phrase)
        for count, length, substr in r['repeated_substrings']:
            ngrams.add(substr.lower().strip())
        file_ngrams[r['filename']] = ngrams

    # Find shared
    shared = set(file_ngrams[all_results[0]['filename']])
    for fn in list(file_ngrams.keys())[1:]:
        shared = shared & file_ngrams[fn]

    if shared:
        for phrase in sorted(shared, key=len, reverse=True)[:max_items]:
            files_with = [r['filename'] for r in all_results if phrase in file_ngrams[r['filename']]]
            print(f"    \"{phrase[:60]}\" → found in: {', '.join(files_with)}")
    else:
        print("    (no shared patterns across files)")

    # ── Shared high-frequency words ──
    print_sub("📚 Shared High-Frequency Content Words")
    file_word_maps = []
    for r in all_results:
        words = {word: count for count, word in r['high_freq_words']}
        file_word_maps.append((r['filename'], words))

    shared_words = set(file_word_maps[0][1].keys())
    for _, ws in file_word_maps[1:]:
        shared_words = shared_words & set(ws.keys())

    if shared_words:
        for word in sorted(shared_words,
                           key=lambda w: -sum(wm.get(w, 0) for _, wm in file_word_maps))[:max_items]:
            counts_str = " | ".join(f"{fn}: {wm.get(word, 0)}x"
                                    for fn, wm in file_word_maps)
            print(f"    \"{word}\" → {counts_str}")
    else:
        print("    (no shared high-frequency words)")

    # ── Style comparison ──
    print_sub("📊 Style Comparison")
    for r in all_results:
        text = r['text']
        tokens_count = r['token_count']
        sents = split_sentences_auto(text)
        avg_sent = tokens_count / max(len(sents), 1)
        dialogue = len(re.findall(r'["\u201c\u300c]', text))
        questions = text.count('?') + text.count('？')
        exclamations = text.count('!') + text.count('！')
        cjk_pct = r['cjk_ratio'] * 100
        print(f"    {r['filename']}:")
        print(f"      Avg sentence: {avg_sent:.1f} tokens | Dialogue: {dialogue} | "
              f"Questions: {questions} | Exclamations: {exclamations} | CJK: {cjk_pct:.0f}%")


# ═══════════════════════════════════════════════════════
# 15. CLI ENTRY POINT
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Detect repeating patterns in text files (language-agnostic, no hardcoded patterns)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Examples:
              python pattern_detector.py file1.txt
              python pattern_detector.py file1.txt file2.txt file3.txt
              python pattern_detector.py novel.txt --context
              python pattern_detector.py file.txt --min-count 3
              python pattern_detector.py *.txt --max-items 30

            Supports all languages: English, German, Chinese, Japanese, Indonesian, etc.
            No hardcoded word lists — function words are detected automatically via TF-IDF.
        """)
    )
    parser.add_argument('files', nargs='+', help='Input text file(s)')
    parser.add_argument('--context', action='store_true',
                        help='Show context around each pattern')
    parser.add_argument('--min-count', type=int, default=2,
                        help='Minimum repetition count (default: 2)')
    parser.add_argument('--max-items', type=int, default=25,
                        help='Max items per category (default: 25)')

    args = parser.parse_args()

    # Validate files
    for f in args.files:
        if not os.path.isfile(f):
            print(f"Error: File not found: {f}", file=sys.stderr)
            sys.exit(1)

    # Analyze each file
    all_results = []
    for filepath in args.files:
        result = analyze_file(filepath, min_count=args.min_count)
        all_results.append(result)
        print_results(result, show_context=args.context, max_items=args.max_items)

    # Cross-file analysis
    if len(all_results) >= 2:
        print_cross_file_analysis(all_results, max_items=args.max_items)

    print(f"\n{'═' * 72}")
    print(f"  Analysis complete. {len(all_results)} file(s) processed.")
    print(f"  Zero hardcoded patterns used. All patterns discovered algorithmically.")
    print(f"{'═' * 72}")


if __name__ == '__main__':
    main()
