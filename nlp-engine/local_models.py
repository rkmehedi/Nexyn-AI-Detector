import gc
import os
from threading import Lock
from typing import Any, Literal


PARAPHRASER_MODEL_ID = "humarin/chatgpt_paraphraser_on_T5_base"
DETECTOR_MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

_MODEL_LOCK = Lock()
_MODELS: dict[str, tuple[Any, Any]] = {}


def _load_model(
    key: str,
    model_id: str,
    model_kind: Literal["seq2seq", "classification"],
    allow_download: bool,
    use_fast_tokenizer: bool | None = None,
) -> tuple[Any, Any]:
    with _MODEL_LOCK:
        if key in _MODELS:
            return _MODELS[key]

        _MODELS.clear()
        gc.collect()
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        torch.set_num_threads(1)
        model_class = (
            AutoModelForSeq2SeqLM
            if model_kind == "seq2seq"
            else AutoModelForSequenceClassification
        )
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
        "seq2seq",
        allow_download,
        use_fast_tokenizer=False,
    )


def load_detector(allow_download: bool = False) -> tuple[Any, Any]:
    return _load_model(
        "detector",
        DETECTOR_MODEL_ID,
        "classification",
        allow_download,
    )


def release_models() -> None:
    with _MODEL_LOCK:
        _MODELS.clear()
        gc.collect()
