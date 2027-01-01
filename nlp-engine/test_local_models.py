import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import local_models


class FakeTokenizer:
    @classmethod
    def from_pretrained(cls, model_id, **options):
        tokenizer = cls()
        tokenizer.model_id = model_id
        tokenizer.options = options
        return tokenizer


class FakeModel:
    loads = 0

    @classmethod
    def from_pretrained(cls, model_id, **options):
        cls.loads += 1
        model = cls()
        model.model_id = model_id
        model.options = options
        return model

    def eval(self):
        return self

    def to(self, device):
        self.device = device
        return self


class LocalModelTests(unittest.TestCase):
    def tearDown(self):
        local_models.release_models()

    def test_models_are_cpu_only_and_only_one_large_model_is_cached(self):
        FakeModel.loads = 0
        transformers = SimpleNamespace(
            AutoTokenizer=FakeTokenizer,
            AutoModelForSeq2SeqLM=FakeModel,
            AutoModelForSequenceClassification=FakeModel,
        )
        with patch.dict(sys.modules, {"transformers": transformers}):
            paraphraser = local_models.load_paraphraser()
            self.assertEqual(paraphraser[1].device, "cpu")
            del paraphraser
            detector = local_models.load_detector()
            detector_again = local_models.load_detector()

        self.assertEqual(detector[1].device, "cpu")
        self.assertIs(detector[1], detector_again[1])
        self.assertEqual(FakeModel.loads, 2)
        self.assertEqual(set(local_models._MODELS), {"detector"})
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")


if __name__ == "__main__":
    unittest.main()
