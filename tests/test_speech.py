"""Tests for the speech service that need no model download."""

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from speech import SAMPLE_RATE, SpeechRecognizer  # noqa: E402


class Transcribe(unittest.TestCase):
    def setUp(self):
        self.rec = SpeechRecognizer()
        self.rec.model = object()    # loaded, but must not be reached for silence

    def test_silence_returns_no_text(self):
        res = self.rec.transcribe(b"\x00\x00" * 16000)
        self.assertEqual(res["text"], "")
        self.assertEqual(res["audio_s"], 1.0)

    def test_odd_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.rec.transcribe(b"\x00\x00\x00")

    def test_words_nobody_said_are_dropped_where_the_sound_breaks_off(self):
        heard = [(" The", 0.2, 0.98), (" universe", 0.4, 0.9), (" is", 1.1, 0.95), (" very", 1.3, 0.3), (" old.", 1.55, 0.9)]
        words = [SimpleNamespace(word=w, start=t, end=t + 0.2, probability=p) for w, t, p in heard]
        segment = SimpleNamespace(no_speech_prob=0.0, avg_logprob=-0.2, words=words)
        self.rec.model = SimpleNamespace(transcribe=lambda *a, **k: ([segment], None))
        sound = np.full(2 * SAMPLE_RATE, 0.1, np.float32)
        self.assertEqual("".join(w[0] for w in self.rec.words(sound)), " The universe is very old.")
        self.assertEqual("".join(w[0] for w in self.rec.words(sound, cut=1.6)), " The universe is")


if __name__ == "__main__":
    unittest.main()
