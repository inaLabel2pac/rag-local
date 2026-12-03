import unittest
from unittest.mock import patch

from semantic_verifier import decision_from_scores, verify_claim


class SemanticVerifierTests(unittest.TestCase):
    def test_explicit_labels_and_threshold_are_required(self):
        self.assertEqual(decision_from_scores({"entailment": .95, "neutral": .03, "contradiction": .02})["status"], "entailment")
        self.assertEqual(decision_from_scores({"entailment": .6, "neutral": .3, "contradiction": .1})["status"], "neutral")
        self.assertEqual(decision_from_scores({"entailment": .01, "neutral": .01, "contradiction": .98})["status"], "contradiction")
        self.assertEqual(decision_from_scores({"LABEL_0": 1})["status"], "unavailable")

    def test_invalid_scores_never_accept_claim(self):
        for values in ({"entailment": float("nan"), "neutral": 0, "contradiction": 0},
                       {"entailment": 5, "neutral": -2, "contradiction": -2}):
            self.assertEqual(decision_from_scores(values)["status"], "unavailable")

    def test_missing_model_never_triggers_download_or_inference(self):
        with patch("semantic_verifier._load_model") as load:
            self.assertEqual(verify_claim("Основание", "Тезис", "")["status"], "unavailable")
            load.assert_not_called()
        self.assertEqual(verify_claim("Основание", "Тезис", "/nonexistent/offline/nli")["status"], "unavailable")

    def test_neutral_nli_result_replaces_paraphrase_with_exact_quote(self):
        import config
        from rag import extract_evidence
        quote = "Частота резервного канала составляет 50 МГц."
        raw = {"evidence": [{"claim": "Частота резервного канала равна 50 МГц.",
                             "quote": quote, "source_id": 1}], "conflicts": []}
        hits = [{"text": quote, "meta": {"source": "radio.txt", "page": 1, "section": ""}}]
        with patch.object(config, "NLI_MODEL_DIR", "local-model"), patch("rag._chat_json", return_value=raw), \
             patch("semantic_verifier.verify_claim", return_value={"status": "neutral"}) as verify:
            result = extract_evidence("Частота канала?", hits)
        verify.assert_called_once()
        self.assertEqual(result["evidence"][0]["claim"], quote)
        self.assertEqual(result["evidence"][0]["nli_status"], "neutral")


if __name__ == "__main__":
    unittest.main()
