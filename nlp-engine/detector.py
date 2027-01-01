import re
from html import unescape
from typing import Any

from humanizer import MAX_TEXT_LENGTH, normalize_text


MIN_DETECTION_WORDS = 6
AI_LIKE_THRESHOLD = 0.65
HUMAN_LIKE_THRESHOLD = 0.35
MAX_MODEL_TOKENS = 512


def _label_indices(model: Any) -> tuple[int, int]:
    labels = model.config.id2label
    normalized = {int(index): label.casefold() for index, label in labels.items()}
    ai_index = next(
        (
            index for index, label in normalized.items()
            if any(marker in label for marker in ("fake", "chatgpt", "generated", "ai"))
        ),
        None,
    )
    human_index = next(
        (
            index for index, label in normalized.items()
            if any(marker in label for marker in ("real", "human"))
        ),
        None,
    )
    if ai_index is None or human_index is None:
        raise RuntimeError(f"Unexpected detector labels: {labels}")
    return ai_index, human_index


def _clean_detector_text(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?m)^\s*#+\s*", "", text)
    text = re.sub(r"(?m)^\s*>\s*", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*+]|\d+\.)\s+", "", text)
    return " ".join(unescape(text).split())


def detect_text(text: str, nlp: Any, detector: tuple[Any, Any]) -> dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError("Enter text before running AI-pattern detection.")
    if len(normalized) > MAX_TEXT_LENGTH:
        raise ValueError(f"Text must be {MAX_TEXT_LENGTH} characters or fewer.")

    tokenizer, model = detector
    ai_index, _ = _label_indices(model)
    sentences = list(nlp(normalized).sents)
    eligible = [
        sentence for sentence in sentences
        if sum(token.is_alpha for token in sentence) >= MIN_DETECTION_WORDS
    ]
    probabilities: list[float] = []
    if eligible:
        import torch

        for batch_start in range(0, len(eligible), 8):
            batch = eligible[batch_start:batch_start + 8]
            encoded = tokenizer(
                [
                    _clean_detector_text(sentence.text) or sentence.text
                    for sentence in batch
                ],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_MODEL_TOKENS,
            )
            with torch.inference_mode():
                logits = model(**encoded).logits
                batch_probabilities = torch.softmax(logits, dim=-1)[:, ai_index]
            probabilities.extend(float(probability) for probability in batch_probabilities)

    probability_by_span = {
        (sentence.start_char, sentence.end_char): probability
        for sentence, probability in zip(eligible, probabilities)
    }

    segments = []
    for sentence in sentences:
        probability = probability_by_span.get(
            (sentence.start_char, sentence.end_char),
        )
        if probability is None:
            label = "uncertain"
        elif probability >= AI_LIKE_THRESHOLD:
            label = "ai-like"
        elif probability <= HUMAN_LIKE_THRESHOLD:
            label = "human-like"
        else:
            label = "uncertain"
        segments.append({
            "start": sentence.start_char,
            "end": sentence.end_char,
            "text": normalized[sentence.start_char:sentence.end_char],
            "label": label,
            "aiProbability": round(probability, 4) if probability is not None else None,
        })

    if probabilities:
        weights = [
            max(1, sum(token.is_alpha for token in sentence))
            for sentence in eligible
        ]
        mean_probability = round(
            sum(
                probability * weight
                for probability, weight in zip(probabilities, weights)
            ) / sum(weights),
            4,
        )
        if mean_probability >= AI_LIKE_THRESHOLD:
            overall_label = "more-ai-like-signals"
        elif mean_probability <= HUMAN_LIKE_THRESHOLD:
            overall_label = "more-human-like-signals"
        else:
            overall_label = "mixed-signals"
    else:
        mean_probability = None
        overall_label = "insufficient-text"

    return {
        "originalText": normalized,
        "segments": segments,
        "analysis": {
            "sentenceCount": len(sentences),
            "analyzedSentenceCount": len(eligible),
            "skippedShortSentenceCount": len(sentences) - len(eligible),
            "meanAiProbability": mean_probability,
            "overallLabel": overall_label,
            "model": "fakespot-ai/roberta-base-ai-text-detection-v1",
            "modelTrainingScope": "English classifier trained on human and AI text from multiple LLMs; its score is a signal, not proof of authorship.",
            "minimumWordsPerSentence": MIN_DETECTION_WORDS,
        },
    }
