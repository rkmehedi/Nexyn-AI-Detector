from typing import Any

import torch

from humanizer import MAX_TEXT_LENGTH, normalize_text


MIN_DETECTION_WORDS = 6
AI_LIKE_THRESHOLD = 0.65
HUMAN_LIKE_THRESHOLD = 0.35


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
        for batch_start in range(0, len(eligible), 8):
            batch = eligible[batch_start:batch_start + 8]
            encoded = tokenizer(
                [sentence.text for sentence in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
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
        mean_probability = sum(
            probability * weight
            for probability, weight in zip(probabilities, weights)
        ) / sum(weights)
        mean_probability = round(mean_probability, 4)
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
            "model": "openai-community/roberta-base-openai-detector",
            "modelTrainingScope": "GPT-2-generated and human text; this model is not a reliable detector for all modern AI systems.",
            "minimumWordsPerSentence": MIN_DETECTION_WORDS,
        },
    }
