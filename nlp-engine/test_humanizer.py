import unittest
from types import SimpleNamespace

import torch

from detector import _document_token_chunks, detect_text
from humanizer import (
    HashMap,
    MaxPriorityQueue,
    Candidate,
    PhraseTrie,
    _choose_non_overlapping,
    _clean_paraphrase,
    _has_wording_change,
    load_nlp,
    normalize_text,
    process_text,
    word_edit_distance,
)


class DataStructureTests(unittest.TestCase):
    def test_hash_map_resizes_and_preserves_counts(self):
        table = HashMap(2)
        for index in range(40):
            table.increment(f"term-{index}")
        table.increment("term-4")
        self.assertEqual(table.get("term-4"), 2)
        self.assertEqual(len(table.items()), 40)

    def test_trie_counts_repeated_phrases(self):
        trie = PhraseTrie()
        self.assertEqual(trie.insert(["clear", "writing"]), 1)
        self.assertEqual(trie.insert(["clear", "writing"]), 2)

    def test_priority_queue_returns_highest_priority_first(self):
        queue = MaxPriorityQueue()
        low = Candidate(0, 2, "x", "a", "low", 1)
        high = Candidate(3, 5, "y", "b", "high", 9)
        queue.push(low)
        queue.push(high)
        self.assertEqual(queue.pop(), high)
        self.assertEqual(queue.pop(), low)

    def test_dynamic_programming_selects_best_non_overlapping_edits(self):
        candidates = [
            Candidate(0, 6, "a", "one", "overlap", 8),
            Candidate(0, 3, "b", "two", "left", 5),
            Candidate(3, 6, "c", "three", "right", 5),
        ]
        selected = _choose_non_overlapping(candidates)
        self.assertEqual([item.priority for item in selected], [5, 5])

    def test_word_edit_distance(self):
        self.assertEqual(word_edit_distance(["a", "clear", "line"], ["a", "clean", "line"]), 1)
        self.assertEqual(word_edit_distance([], ["one"]), 1)


class NlpPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = load_nlp()

    def test_normalization_preserves_paragraphs_and_collapses_spacing(self):
        self.assertEqual(normalize_text("  One   line.\r\n\r\nTwo\tlines.  "), "One line.\n\nTwo lines.")

    def test_paraphrase_cleanup_repairs_spacing_without_counting_it_as_a_rewrite(self):
        source = "The library provides access to many books."
        candidate = _clean_paraphrase("The library provides access to many books .", source)
        self.assertEqual(candidate, source)
        self.assertFalse(_has_wording_change(source, candidate))

    def test_paraphrase_cleanup_keeps_real_wording_changes(self):
        source = "The library provides access to many books."
        candidate = _clean_paraphrase("The library offers access to many books.", source)
        self.assertTrue(_has_wording_change(source, candidate))

    def test_pipeline_reports_nlp_dsa_and_applied_changes(self):
        result = process_text(
            "In order to finish, it is important to note that clear writing helps. "
            "A large number of students made a decision.",
            self.nlp,
        )
        self.assertEqual(
            result["transformedText"],
            "To finish, note that clear writing helps. Many students decided.",
        )
        self.assertGreater(result["analysis"]["editDistance"], 0)
        self.assertTrue(result["analysis"]["partOfSpeech"])
        self.assertEqual(result["analysis"]["transformationCount"], 4)
        self.assertIsNotNone(result["analysis"]["semanticSimilarity"])

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            process_text("  \n ", self.nlp)

    def test_phrase_trie_and_sentence_graph_find_repeated_topics(self):
        result = process_text(
            "Clear ideas guide teams. Clear ideas guide students.",
            self.nlp,
        )
        self.assertTrue(any(
            item["phrase"] == "clear idea" and item["count"] == 2
            for item in result["analysis"]["repeatedPhrases"]
        ))
        self.assertTrue(result["analysis"]["sentenceRelationships"])

    def test_introductory_phrase_rule_does_not_rewrite_mid_sentence(self):
        source = "We found it is important to note that context matters."
        result = process_text(source, self.nlp)
        self.assertEqual(result["transformedText"], source)
        self.assertEqual(result["analysis"]["transformationCount"], 0)


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = load_nlp()

    def test_short_text_is_reported_as_insufficient_not_scored(self):
        detector_model = SimpleNamespace(
            config=SimpleNamespace(id2label={0: "Human", 1: "ChatGPT"})
        )
        result = detect_text(
            "A very short sentence.",
            self.nlp,
            (None, detector_model),
        )
        self.assertEqual(result["analysis"]["overallLabel"], "insufficient-text")
        self.assertIsNone(result["analysis"]["meanAiProbability"])
        self.assertTrue(all(
            segment["label"] == "uncertain" and segment["aiProbability"] is None
            for segment in result["segments"]
        ))

    def test_overall_score_uses_the_full_passage_not_sentence_average(self):
        class FakeTokenizer:
            def __call__(self, texts, **_kwargs):
                return {"texts": texts}

            def encode(self, text, add_special_tokens=False):
                return list(range(len(text.split())))

            def num_special_tokens_to_add(self, pair=False):
                return 2

            def build_inputs_with_special_tokens(self, token_ids):
                return [0, *token_ids, 2]

            def pad(self, features, **_kwargs):
                return {"input_ids": [feature["input_ids"] for feature in features]}

        class FakeModel:
            config = SimpleNamespace(id2label={0: "AI", 1: "Human"})

            def __call__(self, texts=None, input_ids=None):
                if texts is not None:
                    scores = [
                        0.2 if "curious student" in text else 0.8
                        for text in texts
                    ]
                else:
                    scores = [0.9] * len(input_ids)
                logits = torch.tensor([
                    [score, 1 - score] for score in scores
                ]).log()
                return SimpleNamespace(logits=logits)

        text = (
            "A curious student carefully reads every chapter before submitting the report. "
            "The professor reviews each response and provides detailed feedback afterward."
        )
        result = detect_text(text, self.nlp, (FakeTokenizer(), FakeModel()))

        self.assertEqual(result["analysis"]["meanAiProbability"], 0.9)
        self.assertEqual(
            [segment["aiProbability"] for segment in result["segments"]],
            [0.2, 0.8],
        )

    def test_long_document_is_split_into_overlapping_model_windows(self):
        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(range(len(text.split())))

            def num_special_tokens_to_add(self, pair=False):
                return 2

            def build_inputs_with_special_tokens(self, token_ids):
                return [0, *token_ids, 2]

        text = " ".join(["word"] * 600)
        chunks, weights = _document_token_chunks(FakeTokenizer(), text)

        self.assertEqual(len(chunks), 2)
        self.assertEqual([len(chunk) for chunk in chunks], [512, 156])
        self.assertEqual(weights, [510, 90])
        self.assertEqual(sum(weights), 600)


if __name__ == "__main__":
    unittest.main()
