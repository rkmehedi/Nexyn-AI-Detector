import gc
from threading import Lock
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


PARAPHRASER_MODEL_ID = "humarin/chatgpt_paraphraser_on_T5_base"
DETECTOR_MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"

_MODEL_LOCK = Lock()
_MODELS: dict[str, tuple[Any, Any]] = {}


def _load_model(
    key: str,
    model_id: str,
    model_class: Any,
    allow_download: bool,
    use_fast_tokenizer: bool | None = None,
) -> tuple[Any, Any]:
    with _MODEL_LOCK:
        if key in _MODELS:
            return _MODELS[key]

        try:
            tokenizer_options = {}
            if use_fast_tokenizer is not None:
                tokenizer_options["use_fast"] = use_fast_tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                local_files_only=not allow_download,
                **tokenizer_options,
            )
            model = model_class.from_pretrained(
                model_id,
                local_files_only=not allow_download,
            )
        except OSError as error:
            raise RuntimeError(
                f"Local model '{model_id}' is not downloaded. "
                "Run `python download_models.py` from the nlp-engine folder."
            ) from error

        model.eval()
        model.to("cpu")
        _MODELS[key] = (tokenizer, model)
        return _MODELS[key]


def load_paraphraser(allow_download: bool = False) -> tuple[Any, Any]:
    return _load_model(
        "paraphraser",
        PARAPHRASER_MODEL_ID,
        AutoModelForSeq2SeqLM,
        allow_download,
        use_fast_tokenizer=False,
    )


def load_detector(allow_download: bool = False) -> tuple[Any, Any]:
    return _load_model(
        "detector",
        DETECTOR_MODEL_ID,
        AutoModelForSequenceClassification,
        allow_download,
    )


def release_models() -> None:
    with _MODEL_LOCK:
        _MODELS.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
