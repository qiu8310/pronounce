"""词典 IPA：空文本拒绝；段落按空白 token 一行。"""

import unittest

from pronounce.phonemes import ipa_for_text
from pronounce.phonemes.connected import assign_sentence_phones
from pronounce.score.phoneme.speech import reference_word_phonemes


class TestIpaForText(unittest.TestCase):
    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            ipa_for_text("  ")

    def test_paragraph_one_row_per_token(self):
        text = "Hello there. How are you today?"
        out = ipa_for_text(text)
        self.assertEqual(len(out["words"]), len(text.split()))
        self.assertTrue(out["ipa"])
        self.assertNotIn("O", out["ipa"])
        self.assertIn("oʊ", out["ipa"] + "".join(w["ipa"] for w in out["words"]))

    def test_style_none_matches_raw(self):
        raw = ipa_for_text("tree", lang="en-us", style="none")
        omitted = ipa_for_text("tree", lang="en-us")
        self.assertEqual(raw, omitted)

    def test_style_dj48_tree_en_us(self):
        out = ipa_for_text("tree", lang="en-us", style="dj48")
        self.assertIn("tr", out["words"][0]["ipa"])

    def test_style_dj48_rejects_es(self):
        with self.assertRaises(ValueError):
            ipa_for_text("hola", lang="es", style="dj48")

    def test_en_gb_x_rp_phonemizes(self):
        out = ipa_for_text("bath", lang="en-gb-x-rp")
        self.assertTrue(out["ipa"])
        self.assertEqual(out["words"][0]["word"], "bath")

    def test_connected_the_before_vowel_stays_one_row_per_token(self):
        out = ipa_for_text("the apple", lang="en-us")
        self.assertEqual([w["word"] for w in out["words"]], ["the", "apple"])
        self.assertTrue(out["words"][0]["ipa"].startswith("ðɪ"))
        self.assertIn("æ", out["words"][1]["ipa"])

    def test_connected_flap_stays_on_at(self):
        out = ipa_for_text("at eight", lang="en-us")
        self.assertEqual([w["word"] for w in out["words"]], ["at", "eight"])
        self.assertIn("ɾ", out["words"][0]["ipa"])
        self.assertNotIn("ɾ", out["words"][1]["ipa"])

    def test_connected_keeps_the_schwa_before_consonant(self):
        out = ipa_for_text("in the night", lang="en-us")
        self.assertEqual([w["word"] for w in out["words"]], ["in", "the", "night"])
        self.assertIn("ə", out["words"][1]["ipa"])
        self.assertNotIn("ɪ", out["words"][1]["ipa"].replace("ˈ", "").replace("ˌ", "")[1:])

    def test_display_ipa_keeps_espeak_connected_spans(self):
        out = ipa_for_text("in the night", lang="en-us")
        self.assertEqual(out["ipa"], "ɪnðə nˈaɪt")
        self.assertEqual(len(out["words"]), 3)

    def test_display_ipa_keeps_the_apple_as_espeak_spaces_it(self):
        out = ipa_for_text("the apple", lang="en-us")
        self.assertEqual(out["ipa"], "ðɪ ˈæpəl")

    def test_score_reference_uses_prevocalic_the(self):
        groups = reference_word_phonemes("the apple", "en-us")
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0][:2], ["ð", "ɪ"])


class TestAssignSentencePhones(unittest.TestCase):
    def test_substitution_stays_on_the_anchor_word(self):
        groups = assign_sentence_phones(
            [["ð", "ə"], ["ˈæ", "p", "əl"]],
            ["ð", "ɪ", "ˈæ", "p", "əl"],
        )
        self.assertEqual(groups, [["ð", "ɪ"], ["ˈæ", "p", "əl"]])

    def test_missing_space_does_not_merge_words(self):
        groups = assign_sentence_phones(
            [["ɪ", "n"], ["ð", "ə"], ["n", "aɪ", "t"]],
            ["ɪ", "n", "ð", "ə", "n", "aɪ", "t"],
        )
        self.assertEqual(len(groups), 3)
        self.assertEqual(groups[1], ["ð", "ə"])


if __name__ == "__main__":
    unittest.main()
