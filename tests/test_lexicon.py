import unittest

from pronounce.phonemes.ipa import ipa_for_text
from pronounce.phonemes.lexicon import lexicon_readings


class TestLexiconReadings(unittest.TestCase):
    def test_escort_us_lists_noun_and_verb(self):
        rows = lexicon_readings("escort", "en-us", style="dj48")
        self.assertEqual([row["roles"] for row in rows], [["DEFAULT"], ["VERB"]])
        self.assertEqual(rows[0]["phonemes"], "ˈɛskˌɔɹt")
        self.assertEqual(rows[1]["phonemes"], "ɪskˈɔɹt")
        self.assertEqual(rows[1]["ipa"], "ɪˈskɔːrt")
        self.assertEqual(rows[0]["ipa"], "ˈeˌskɔːrt")

    def test_escort_gb_uses_british_length(self):
        rows = lexicon_readings("escort", "en-gb", style="dj48")
        self.assertEqual(rows[1]["phonemes"], "ɪskˈɔːt")
        self.assertEqual(rows[1]["ipa"], "ɪˈskɔːt")

    def test_read_groups_shared_past_pronunciation(self):
        rows = lexicon_readings("read", "en-us", style="dj48")
        self.assertEqual(rows[0]["roles"], ["DEFAULT"])
        self.assertEqual(rows[0]["ipa"], "rid")
        self.assertEqual(rows[1]["roles"], ["ADJ", "VBP", "VBD", "VBN"])
        self.assertEqual(rows[1]["ipa"], "red")

    def test_face_expands_kokoro_letter(self):
        rows = lexicon_readings("face", "en-us", style="dj48")
        self.assertEqual(rows[0]["phonemes"], "fˈAs")
        self.assertEqual(rows[0]["ipa"], "feɪs")

    def test_vehicle_us_adds_the_h_reading(self):
        rows = lexicon_readings("vehicle", "en-us", style="dj48")
        self.assertEqual([row["roles"] for row in rows], [["DEFAULT"], ["H"]])
        self.assertEqual(rows[0]["phonemes"], "vˈiəkᵊl")
        self.assertEqual(rows[0]["ipa"], "ˈviəkəl")
        self.assertEqual(rows[1]["phonemes"], "vˈihɪkᵊl")
        self.assertEqual(rows[1]["ipa"], "ˈvihɪkəl")

    def test_vehicle_gb_stays_one_reading(self):
        rows = lexicon_readings("vehicle", "en-gb", style="dj48")
        self.assertEqual(len(rows), 1)

    def test_reread_has_three_readings(self):
        self.assertEqual(len(lexicon_readings("reread", "en-us")), 3)

    def test_sentence_and_unknown_and_rp_are_empty(self):
        self.assertEqual(lexicon_readings("an escort", "en-us"), [])
        self.assertEqual(lexicon_readings("notawordxyz", "en-us"), [])
        self.assertEqual(lexicon_readings("escort", "en-gb-x-rp"), [])

    def test_ipa_for_text_keeps_espeak_and_adds_readings(self):
        out = ipa_for_text("escort", lang="en-us", style="dj48")
        self.assertTrue(out["ipa"])
        self.assertEqual(out["readings"][1]["ipa"], "ɪˈskɔːrt")

    def test_ipa_for_text_sentence_has_no_readings(self):
        out = ipa_for_text("in the night", lang="en-us")
        self.assertEqual(out["readings"], [])
        self.assertEqual(out["ipa"], "ɪnðə nˈaɪt")
