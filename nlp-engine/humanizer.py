import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
import os
from typing import Any

from nltk.tokenize import TreebankWordTokenizer

from settings import MAX_TEXT_LENGTH, MODEL_NAME


MIN_PARAPHRASE_WORDS = 5
MIN_PARAPHRASE_SIMILARITY = 0.72
PARAPHRASES_PER_SENTENCE = 5
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "been", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "may", "might", "more", "most", "not", "of", "on", "or",
    "our", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "was", "we", "were", "what", "when", "which", "who", "will", "with",
    "would", "you", "your",
}


class HashMap:
    """Separate-chaining hash map used for word and phrase frequencies."""

    def __init__(self, capacity: int = 16) -> None:
        self._buckets: list[list[tuple[str, int]]] = [[] for _ in range(capacity)]
        self._size = 0

    def _index(self, key: str) -> int:
        return hash(key) % len(self._buckets)

    def get(self, key: str, default: int = 0) -> int:
        for stored_key, value in self._buckets[self._index(key)]:
            if stored_key == key:
                return value
        return default

    def set(self, key: str, value: int) -> None:
        bucket = self._buckets[self._index(key)]
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key == key:
                bucket[index] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self._size / len(self._buckets) > 0.75:
            self._resize()

    def increment(self, key: str, amount: int = 1) -> int:
        value = self.get(key) + amount
        self.set(key, value)
        return value

    def items(self) -> list[tuple[str, int]]:
        return [entry for bucket in self._buckets for entry in bucket]

    def _resize(self) -> None:
        old_items = self.items()
        self._buckets = [[] for _ in range(len(self._buckets) * 2)]
        self._size = 0
        for key, value in old_items:
            self.set(key, value)


class TrieNode:
    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.count = 0


class PhraseTrie:
    """Trie for repeated contiguous token sequences."""

    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, phrase: list[str]) -> int:
        node = self.root
        for token in phrase:
            node = node.children.setdefault(token, TrieNode())
        node.count += 1
        return node.count


class SentenceGraph:
    """Undirected graph whose vertices are sentences with shared content lemmas."""

    def __init__(self, size: int) -> None:
        self.adjacency: dict[int, list[tuple[int, float]]] = {
            index: [] for index in range(size)
        }

    def connect(self, left: int, right: int, weight: float) -> None:
        self.adjacency[left].append((right, weight))
        self.adjacency[right].append((left, weight))

    def edges(self) -> list[dict[str, Any]]:
        relationships = []
        for left, neighbors in self.adjacency.items():
            for right, weight in neighbors:
                if left < right:
                    relationships.append({
                        "sentenceA": left + 1,
                        "sentenceB": right + 1,
                        "similarity": round(weight, 3),
                    })
        return sorted(
            relationships,
            key=lambda edge: edge["similarity"],
            reverse=True,
        )[:8]


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    replacement: str
    original: str
    reason: str
    priority: int


class MaxPriorityQueue:
    """Binary max-heap for ranking candidate text improvements."""

    def __init__(self) -> None:
        self._items: list[tuple[int, int, Candidate]] = []
        self._sequence = 0

    def push(self, candidate: Candidate) -> None:
        item = (candidate.priority, -self._sequence, candidate)
        self._sequence += 1
        self._items.append(item)
        index = len(self._items) - 1
        while index > 0:
            parent = (index - 1) // 2
            if self._items[parent][:2] >= item[:2]:
                break
            self._items[index] = self._items[parent]
            index = parent
        self._items[index] = item

    def pop(self) -> Candidate | None:
        if not self._items:
            return None
        top = self._items[0][2]
        last = self._items.pop()
        if self._items:
            index = 0
            while index * 2 + 1 < len(self._items):
                child = index * 2 + 1
                if (
                    child + 1 < len(self._items)
                    and self._items[child + 1][:2] > self._items[child][:2]
                ):
                    child += 1
                if self._items[child][:2] <= last[:2]:
                    break
                self._items[index] = self._items[child]
                index = child
            self._items[index] = last
        return top

    def __len__(self) -> int:
        return len(self._items)


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def word_edit_distance(left: list[str], right: list[str]) -> int:
    """Levenshtein distance over word tokens with O(min(n, m)) memory."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_word in enumerate(left, start=1):
        current = [row]
        for column, right_word in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (left_word != right_word),
            ))
        previous = current
    return previous[-1]


def _choose_non_overlapping(candidates: list[Candidate]) -> list[Candidate]:
    """Weighted interval scheduling using dynamic programming."""
    ordered = sorted(candidates, key=lambda item: (item.end, item.start))
    ends = [candidate.end for candidate in ordered]
    previous_compatible = [
        bisect_right(ends, candidate.start, 0, index) - 1
        for index, candidate in enumerate(ordered)
    ]
    best = [0] * (len(ordered) + 1)
    take = [False] * len(ordered)

    for index, candidate in enumerate(ordered):
        include = candidate.priority + best[previous_compatible[index] + 1]
        exclude = best[index]
        if include > exclude:
            best[index + 1] = include
            take[index] = True
        else:
            best[index + 1] = exclude

    selected = []
    index = len(ordered) - 1
    while index >= 0:
        candidate = ordered[index]
        compatible_index = previous_compatible[index]
        include = candidate.priority + best[compatible_index + 1]
        if take[index] and include == best[index + 1]:
            selected.append(candidate)
            index = compatible_index
        else:
            index -= 1
    return sorted(selected, key=lambda item: item.start)


def _match_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _supports_pos(doc: Any, text: str, start: int, end: int, guard: str | None) -> bool:
    if guard is None:
        return True
    if guard == "sentence-leading":
        prefix = text[:start].rstrip()
        if not prefix or prefix.endswith((".", "!", "?")):
            return True
        trailing_clause = re.search(
            r"(?:to begin|first|second|finally|to finish|overall|however|moreover|additionally)\s*,\s*$",
            prefix,
            re.IGNORECASE,
        )
        return trailing_clause is not None
    span = doc.char_span(start, end, alignment_mode="contract")
    if span is None:
        return False
    if guard == "decision-verb":
        verb = next((token for token in span if token.lemma_ == "make"), None)
        noun = next((token for token in span if token.lemma_ == "decision"), None)
        return bool(verb and verb.pos_ == "VERB" and noun and noun.pos_ == "NOUN")
    return False


def _rules() -> list[tuple[re.Pattern[str], Any, str, int, str | None]]:
    return [
        (
            re.compile(r"\bit is important to note that\b", re.IGNORECASE),
            lambda _: "note that",
            "Removed a redundant introductory phrase",
            10,
            "sentence-leading",
        ),
        (
            re.compile(r"\bdue to the fact that\b", re.IGNORECASE),
            lambda _: "because",
            "Replaced a wordy causal phrase",
            10,
            None,
        ),
        (
            re.compile(r"\bat this point in time\b", re.IGNORECASE),
            lambda _: "now",
            "Replaced a wordy time phrase",
            9,
            None,
        ),
        (
            re.compile(r"\bin order to\b", re.IGNORECASE),
            lambda _: "to",
            "Removed unnecessary wording",
            8,
            None,
        ),
        (
            re.compile(r"\ba large number of\b", re.IGNORECASE),
            lambda _: "many",
            "Simplified a quantity phrase",
            8,
            None,
        ),
        (
            re.compile(r"\b(?:has|have) the ability to\b", re.IGNORECASE),
            lambda _: "can",
            "Simplified an ability phrase",
            8,
            None,
        ),
        (
            re.compile(r"\b(make|makes|made)\s+(?:a|the)\s+decision\b", re.IGNORECASE),
            lambda match: {
                "make": "decide",
                "makes": "decides",
                "made": "decided",
            }[match.group(1).lower()],
            "Replaced a verb-noun construction with its concise verb",
            9,
            "decision-verb",
        ),
    ]


def _collect_candidates(text: str, doc: Any) -> list[Candidate]:
    candidates = []
    for pattern, replacement_for, reason, priority, guard in _rules():
        for match in pattern.finditer(text):
            if not _supports_pos(doc, text, match.start(), match.end(), guard):
                continue
            replacement = _match_case(match.group(0), replacement_for(match))
            if replacement == match.group(0):
                continue
            candidates.append(Candidate(
                start=match.start(),
                end=match.end(),
                replacement=replacement,
                original=match.group(0),
                reason=reason,
                priority=priority,
            ))
    return candidates


def _apply_candidates(text: str, candidates: list[Candidate]) -> str:
    transformed = text
    for candidate in reversed(candidates):
        transformed = (
            transformed[:candidate.start]
            + candidate.replacement
            + transformed[candidate.end:]
        )
    return transformed


def _preserves_critical_content(original: Any, candidate: Any) -> bool:
    original_numbers = re.findall(r"\b\d+(?:[.,]\d+)*%?\b", original.text)
    candidate_numbers = re.findall(r"\b\d+(?:[.,]\d+)*%?\b", candidate.text)
    if original_numbers != candidate_numbers:
        return False

    original_entities = [(entity.text, entity.label_) for entity in original.ents]
    candidate_entities = [(entity.text, entity.label_) for entity in candidate.ents]
    if original_entities != candidate_entities:
        return False

    negations = {"not", "no", "never", "neither", "nor", "without"}
    original_negations = [token.lemma_.lower() for token in original if token.lemma_.lower() in negations]
    candidate_negations = [token.lemma_.lower() for token in candidate if token.lemma_.lower() in negations]
    return original_negations == candidate_negations


def _generate_paraphrases(
    sentences: list[str],
    paraphraser: tuple[Any, Any],
) -> list[list[str]]:
    import torch

    tokenizer, model = paraphraser
    paraphrase_groups: list[list[str]] = []
    batch_size = 4

    for batch_start in range(0, len(sentences), batch_size):
        batch = sentences[batch_start:batch_start + batch_size]
        prompts = [f"paraphrase: {sentence.strip()}" for sentence in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=96,
                do_sample=True,
                num_return_sequences=PARAPHRASES_PER_SENTENCE,
                top_k=50,
                top_p=0.95,
                temperature=0.9,
                no_repeat_ngram_size=2,
                repetition_penalty=1.15,
            )

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        paraphrase_groups.extend([
            [normalize_text(text) for text in decoded[index:index + PARAPHRASES_PER_SENTENCE]]
            for index in range(0, len(decoded), PARAPHRASES_PER_SENTENCE)
        ])

    return paraphrase_groups


def _clean_paraphrase(candidate: str, original: str) -> str:
    candidate = normalize_text(candidate)
    candidate = re.sub(r"^paraphrase:\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s+([,.;:!?])", r"\1", candidate)
    candidate = re.sub(r"([([{])\s+", r"\1", candidate)
    candidate = re.sub(r"\s+([)\]}])", r"\1", candidate)
    if original.endswith((".", "!", "?")) and candidate and candidate[-1].isalnum():
        candidate += original[-1]
    return candidate


def _has_wording_change(original: str, candidate: str) -> bool:
    tokenizer = TreebankWordTokenizer()
    original_words = [
        token.casefold()
        for token in tokenizer.tokenize(original)
        if re.search(r"[\w]", token)
    ]
    candidate_words = [
        token.casefold()
        for token in tokenizer.tokenize(candidate)
        if re.search(r"[\w]", token)
    ]
    return original_words != candidate_words


def _apply_paraphrases(
    text: str,
    nlp: Any,
    paraphraser: tuple[Any, Any],
) -> tuple[str, list[dict[str, Any]]]:
    doc = nlp(text)
    segments = list(doc.sents)
    eligible = [
        sentence for sentence in segments
        if sum(token.is_alpha for token in sentence) >= MIN_PARAPHRASE_WORDS
    ]
    if not eligible:
        return text, []

    generated_groups = _generate_paraphrases(
        [sentence.text for sentence in eligible],
        paraphraser,
    )
    replacements: dict[tuple[int, int], tuple[str, dict[str, Any]]] = {}

    for sentence, candidates in zip(eligible, generated_groups):
        original_text = sentence.text.strip()
        original_doc = nlp(original_text)
        valid = []
        for candidate in candidates:
            candidate = _clean_paraphrase(candidate, original_text)
            if not candidate or not _has_wording_change(original_text, candidate):
                continue
            if candidate[:1].islower() and original_text[:1].isupper():
                candidate = candidate[:1].upper() + candidate[1:]
            candidate_doc = nlp(candidate)
            if len(list(candidate_doc.sents)) != 1:
                continue
            if not _preserves_critical_content(original_doc, candidate_doc):
                continue
            similarity = _semantic_similarity(original_doc, candidate_doc)
            if similarity is None or similarity < MIN_PARAPHRASE_SIMILARITY:
                continue
            valid.append((similarity, candidate))

        if not valid:
            continue
        similarity, best_candidate = max(valid, key=lambda item: item[0])
        replacements[(sentence.start_char, sentence.end_char)] = (
            best_candidate,
            {
                "before": sentence.text,
                "after": best_candidate,
                "reason": "Local T5 paraphrase candidate; review meaning and grammar.",
                "similarity": similarity,
            },
        )

    if not replacements:
        return text, []

    parts = []
    changes = []
    cursor = 0
    for sentence in segments:
        key = (sentence.start_char, sentence.end_char)
        if key not in replacements:
            continue
        replacement, change = replacements[key]
        parts.append(text[cursor:sentence.start_char])
        parts.append(replacement)
        cursor = sentence.end_char
        changes.append(change)
    parts.append(text[cursor:])
    return "".join(parts), changes


def _flesch_reading_ease(text: str, sentence_count: int) -> float | None:
    words = [
        token.lower()
        for token in TreebankWordTokenizer().tokenize(text)
        if re.search(r"[A-Za-z]", token)
    ]
    if not words or sentence_count == 0:
        return None

    syllables = 0
    for word in words:
        groups = re.findall(r"[aeiouy]+", word)
        count = len(groups)
        if word.endswith("e") and count > 1:
            count -= 1
        syllables += max(count, 1)

    score = 206.835 - 1.015 * (len(words) / sentence_count) - 84.6 * (syllables / len(words))
    return round(max(0.0, min(100.0, score)), 1)


def _word_frequencies(sentences: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    word_counts = HashMap()
    phrase_counts = HashMap()
    trie = PhraseTrie()

    for sentence in sentences:
        lemmas = [
            token.lemma_.lower()
            for token in sentence
            if token.is_alpha and not token.is_stop and token.lemma_.lower() not in STOP_WORDS
        ]
        for lemma in lemmas:
            word_counts.increment(lemma)
        for size in range(2, 5):
            for start in range(len(lemmas) - size + 1):
                phrase = lemmas[start:start + size]
                if all(word in STOP_WORDS for word in phrase):
                    continue
                occurrences = trie.insert(phrase)
                phrase_counts.set(" ".join(phrase), occurrences)

    repeated_words = [
        {"word": word, "count": count}
        for word, count in word_counts.items()
        if count > 1
    ]
    repeated_words.sort(key=lambda item: (-item["count"], item["word"]))

    repeated_phrases = [
        {"phrase": phrase, "count": count}
        for phrase, count in phrase_counts.items()
        if count > 1
    ]
    repeated_phrases.sort(key=lambda item: (-item["count"], -len(item["phrase"])))
    return repeated_words[:10], repeated_phrases[:10]


def _sentence_graph(sentences: list[Any]) -> list[dict[str, Any]]:
    graph = SentenceGraph(len(sentences))
    terms = [
        {
            token.lemma_.lower()
            for token in sentence
            if token.is_alpha and not token.is_stop
        }
        for sentence in sentences
    ]
    for left in range(len(terms)):
        for right in range(left + 1, len(terms)):
            union = terms[left] | terms[right]
            if not union:
                continue
            similarity = len(terms[left] & terms[right]) / len(union)
            if similarity >= 0.2:
                graph.connect(left, right, similarity)
    return graph.edges()


def _pos_counts(doc: Any) -> list[dict[str, Any]]:
    counts = HashMap()
    for token in doc:
        if token.is_alpha:
            counts.increment(token.pos_ or "UNKNOWN")
    return [
        {"tag": tag, "count": count}
        for tag, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _semantic_similarity(original: Any, transformed: Any) -> float | None:
    if not original.vector_norm or not transformed.vector_norm:
        return None
    return round(float(original.similarity(transformed)), 4)


def process_text(
    text: str,
    nlp: Any,
    paraphraser: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError("Enter text before processing.")
    if len(normalized) > MAX_TEXT_LENGTH:
        raise ValueError(f"Text must be {MAX_TEXT_LENGTH} characters or fewer.")

    original_doc = nlp(normalized)
    sentences = list(original_doc.sents)
    if not sentences:
        raise ValueError("The text could not be segmented into sentences.")

    candidate_queue = MaxPriorityQueue()
    candidates = _collect_candidates(normalized, original_doc)
    for candidate in candidates:
        candidate_queue.push(candidate)
    ranked_candidates = []
    while len(candidate_queue):
        candidate = candidate_queue.pop()
        if candidate is not None:
            ranked_candidates.append(candidate)

    selected = _choose_non_overlapping(candidates)
    transformed_text = _apply_candidates(normalized, selected)
    changes = [
        {
            "before": candidate.original,
            "after": candidate.replacement,
            "reason": candidate.reason,
        }
        for candidate in selected
    ]
    if paraphraser is not None:
        transformed_text, paraphrase_changes = _apply_paraphrases(
            transformed_text,
            nlp,
            paraphraser,
        )
        changes.extend(paraphrase_changes)
    transformed_doc = nlp(transformed_text)
    repeated_words, repeated_phrases = _word_frequencies(sentences)
    pos_counts = _pos_counts(original_doc)
    nltk_tokens = TreebankWordTokenizer().tokenize(normalized)
    sentence_count = len(sentences)
    original_words = [
        token.lower()
        for token in nltk_tokens
        if re.search(r"[A-Za-z]", token)
    ]
    transformed_words = [
        token.lower()
        for token in TreebankWordTokenizer().tokenize(transformed_text)
        if re.search(r"[A-Za-z]", token)
    ]

    return {
        "originalText": normalized,
        "transformedText": transformed_text,
        "changes": changes,
        "analysis": {
            "wordCount": len(original_words),
            "characterCount": len(normalized),
            "sentenceCount": sentence_count,
            "repeatedWords": repeated_words,
            "repeatedPhrases": repeated_phrases,
            "partOfSpeech": pos_counts,
            "passiveSentenceCount": sum(
                any(token.dep_ == "auxpass" for token in sentence)
                for sentence in sentences
            ),
            "readabilityBefore": _flesch_reading_ease(normalized, sentence_count),
            "readabilityAfter": _flesch_reading_ease(transformed_text, len(list(transformed_doc.sents))),
            "semanticSimilarity": _semantic_similarity(original_doc, transformed_doc),
            "semanticMetric": "Cosine similarity of averaged spaCy en_core_web_md vectors; not a guarantee of preserved meaning.",
            "sentenceRelationships": _sentence_graph(sentences),
            "potentialImprovements": [
                {
                    "before": candidate.original,
                    "after": candidate.replacement,
                    "reason": candidate.reason,
                    "priority": candidate.priority,
                }
                for candidate in ranked_candidates
            ],
            "editDistance": word_edit_distance(original_words, transformed_words),
            "editDistanceUnit": "word tokens",
            "nltkTokenCount": len(nltk_tokens),
            "transformationCount": len(changes),
        },
    }


def load_nlp(model_name: str | None = None) -> Any:
    import spacy

    model_name = model_name or os.environ.get("SPACY_MODEL", MODEL_NAME)
    try:
        return spacy.load(model_name)
    except OSError as error:
        raise RuntimeError(
            f"spaCy model '{model_name}' is missing. Install it with: "
            f"python -m spacy download {model_name}"
        ) from error

