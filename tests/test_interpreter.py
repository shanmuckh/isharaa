"""Tests for the Watch tab: running speech -> timed signs. Whisper is replaced by
a stand-in that "hears" a fixed script, so no model is needed."""

import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
import wave
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import app  # noqa: E402
import interpreter as I  # noqa: E402
from interpreter import LiveSession, Media, make_unit, split_units  # noqa: E402
from speech import SAMPLE_RATE  # noqa: E402


def spoken(text, start=0.0, pace=0.4, gap=0.0):
    """Words with times, spoken evenly; "|" is a pause of a second."""
    out, t = [], start
    for w in text.split():
        if w == "|":
            t += 1.0
            continue
        out.append((" " + w, round(t, 2), round(t + pace - gap, 2)))
        t += pace
    return out


class Script:
    """Stands in for Whisper. The sound itself says where in the script it was cut
    out: every sample is its own position (in 1/100 s), so any piece can be "heard"."""

    def __init__(self, words):
        self.script = words
        self.calls = 0

    def sound(self, seconds):
        return (np.arange(int(seconds * SAMPLE_RATE)) // (SAMPLE_RATE // 100) + 1).astype("<i2")

    def words(self, audio, cut=None):
        self.calls += 1
        if not len(audio):
            return []
        start = (round(float(audio[0]) * 32768) - 1) / 100
        end = start + (len(audio) / SAMPLE_RATE if cut is None else cut)
        return [(w, a - start, b - start) for w, a, b in self.script if a >= start - 0.01 and b <= end + 0.01]


class Clauses(unittest.TestCase):
    def texts(self, words, **kw):
        units, rest = split_units(words, **kw)
        return ["".join(w[0] for w in u).strip() for u in units], "".join(w[0] for w in rest).strip()

    def test_sentences_and_pauses_end_a_clause(self):
        self.assertEqual(self.texts(spoken("It is hot. We go home | and sleep")),
                         (["It is hot.", "We go home"], "and sleep"))

    def test_comma_ends_only_a_longer_clause(self):
        self.assertEqual(self.texts(spoken("Yes, we can do that now, and then we stop"))[0], ["Yes, we can do that now,"])

    def test_abbreviations_do_not_end_a_sentence(self):
        self.assertEqual(self.texts(spoken("Ask Dr. Smith now"))[0], [])

    def test_long_clause_is_cut_before_a_little_word(self):
        units, rest = self.texts(spoken("one two three four five six seven eight nine ten of eleven twelve"), max_clause=12)
        self.assertEqual(units, ["one two three four five six seven eight nine ten"])
        self.assertEqual(rest, "of eleven twelve")

    def test_no_word_is_lost_or_repeated(self):
        words = spoken("the quick fox, which was red, ran over the hill and it | did not stop until the end of the very long day")
        units, rest = split_units(words)
        self.assertEqual([w for u in units for w in u] + rest, words)

    def test_numbers_in_pieces_stay_together(self):
        words = [(" about", 0, .3), (" 2", .3, .5), (",000", .5, .9), (" miles.", .9, 1.2), (" Next", 1.3, 1.6)]
        units, _ = split_units(words)
        unit = make_unit(units[0])
        self.assertEqual(unit["text"], "about 2,000 miles.")
        self.assertEqual(unit["words"], [["about", 0, .3], ["2,000", .3, .9], ["miles.", .9, 1.2]])


class Units(unittest.TestCase):
    def test_unit_has_times_words_and_signs(self):
        u = make_unit(spoken("What is your name?", start=3))
        self.assertEqual((u["t0"], u["t1"]), (3.0, 4.6))
        self.assertEqual([s["gloss"] for s in u["signs"]], ["YOUR", "NAME", "WHAT"])
        self.assertTrue(all("wh" in s["nmm"] for s in u["signs"]))
        self.assertEqual(u["words"][3], ["name?", 4.2, 4.6])

    def test_past_is_marked_once_in_a_story(self):
        first = make_unit(spoken("I ate."))
        self.assertEqual([s["gloss"] for s in first["signs"]][-1], "FINISH")
        second = make_unit(spoken("I drank water."), tense=first["tense"])
        self.assertNotIn("FINISH", [s["gloss"] for s in second["signs"]])

    def test_a_sign_is_not_repeated_for_the_next_word(self):
        signs = [s["gloss"] for s in make_unit(spoken("You get in the car and drive"))["signs"]]
        self.assertEqual(signs, ["YOU", "GET", "CAR"])

    def test_what_changes_the_meaning_weighs_most(self):
        weights = {s["gloss"]: s["weight"] for s in make_unit(spoken("Please do not eat my food"))["signs"]}
        self.assertGreater(weights["NOT"], weights["FOOD"])
        self.assertGreater(weights["FOOD"], weights["MY"])
        self.assertGreater(weights["MY"], weights["PLEASE"])
        it, obviously, _, billion, year = (s["weight"] for s in make_unit(spoken("It is obviously 13 billion years"))["signs"])
        self.assertGreater(billion, year)
        self.assertGreater(it, obviously)

    def test_numbers_and_negated_verbs_stay_in_one_piece(self):
        pieces = lambda text: "".join((" +" if s["joined"] else " ") + s["gloss"] for s in make_unit(spoken(text))["signs"]).strip()
        self.assertEqual(pieces("It was over 2,000 times as big"), "IX-3 OVER TWO +THOUSAND TIME BIG FINISH")
        self.assertEqual(pieces("13.5 billion stars"), "THIRTEEN +POINT +FIVE +fs-BILLION STAR")
        self.assertEqual(pieces("It is 78% water"), "IX-3 SEVEN +EIGHT +PERCENT WATER")
        self.assertEqual(pieces("We do not know the number"), "WE NOT +KNOW NUMBER")
        self.assertEqual(pieces("It is less than 1% water"), "IX-3 LESS +THAN +ONE +PERCENT WATER")

    def test_question_words_are_light_when_they_only_link(self):
        weight = lambda text, gloss: next(s["weight"] for s in make_unit(spoken(text))["signs"] if s["gloss"] == gloss)
        self.assertLess(weight("We know what it is.", "WHAT"), weight("We know what it is.", "KNOW"))
        self.assertGreater(weight("What is it?", "WHAT"), weight("We know it.", "KNOW"))
        self.assertGreater(weight("Tell me why.", "WHY"), weight("Tell me why.", "TELL"))


class WithScript(unittest.TestCase):
    def hear(self, script):
        script = Script(script)
        patch = mock.patch.object(I, "recognizer", script)
        patch.start()
        self.addCleanup(patch.stop)
        return script

    def video(self, script, seconds):
        f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        self.addCleanup(lambda: os.path.exists(f.name) and os.unlink(f.name))
        with wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(script.sound(seconds).tobytes())
        f.close()
        return f.name


SENTENCES = " ".join(f"Sentence number {k} is about water and food. |" for k in range(20))      # 4.2 s each


class VideoFile(WithScript):
    def setUp(self):
        self.script = self.hear(spoken(SENTENCES))
        self.path = self.video(self.script, 85)

    def open(self, **kw):
        media = Media(self.path, **kw)
        self.addCleanup(media.close)
        media.wait_until_readable()
        return media

    def test_every_clause_once_and_in_order(self):
        found = [r for r in self.open().units(0, float("inf"))]
        self.assertEqual(found[-1], {"end": True})
        units = [r for r in found if "text" in r]
        self.assertEqual(" ".join(u["text"] for u in units), SENTENCES.replace(" |", "").strip())
        self.assertEqual(units, sorted(units, key=lambda u: u["t0"]))

    def test_jumping_starts_in_the_clause_being_spoken(self):
        units = [r for r in self.open().units(30.0, 31) if "text" in r]
        self.assertEqual(units[0]["text"], "7 is about water and food.")
        self.assertAlmostEqual(units[0]["t0"], 30.2, places=1)

    def test_jumping_back_does_not_repeat_clauses(self):
        media = self.open()
        list(media.units(20.3, 21))                      # reads a window that starts in the middle of a clause
        units = [r for r in media.units(0, float("inf")) if "text" in r]
        self.assertEqual(" ".join(w[0] for u in units for w in u["words"]), SENTENCES.replace(" |", "").strip())

    def test_each_stretch_is_read_once(self):
        media = self.open()
        list(media.units(0, float("inf")))
        calls = self.script.calls
        list(media.units(0, float("inf")))
        self.assertEqual(self.script.calls, calls)

    def test_copy_is_deleted_after_reading(self):
        media = self.open(delete=True)
        media.read(media.duration, 1)                    # waits for the end of the soundtrack
        for _ in range(100):
            if not os.path.exists(self.path):
                break
            threading.Event().wait(0.02)
        self.assertFalse(os.path.exists(self.path))

    def test_file_without_sound_is_refused(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(b"this is not a video" * 100)
            f.flush()
            with self.assertRaisesRegex(ValueError, "could not be read"):
                I.Interpreter().open(f.name)


class LiveSound(WithScript):
    def play(self, script, seconds, step=0.5):
        """Feed the sound in piece by piece -> [(time it was ready, unit)]"""
        sound, session, out = self.hear(script).sound(seconds), LiveSession(), []
        n = int(step * SAMPLE_RATE)
        for k in range(0, len(sound), n):
            res = session.feed(sound[k:k + n].tobytes(), final=k + n >= len(sound))
            out += [(min(len(sound), k + n) / SAMPLE_RATE, u) for u in res["units"]]
            self.assertLess(len(session.audio) / SAMPLE_RATE, 20)
        return out

    def test_every_word_once_and_in_order(self):
        script = spoken("We go home. | The sun is a very hot star and we can see it every day but not at night | because it is dark. Good.")
        heard = [w[0] for _, u in self.play(script, 14) for w in u["words"]]
        self.assertEqual(heard, [w[0].strip() for w in script])

    def test_a_clause_is_ready_soon_after_it_was_said(self):
        for ready, unit in self.play(spoken(SENTENCES), 80):
            self.assertLess(ready - unit["t1"], 1.6, unit["text"])

    def test_sound_is_cut_in_the_gap_between_two_words(self):
        session = LiveSession()
        session.offset = 10.0
        session.audio = np.ones(3 * SAMPLE_RATE, np.float32) * 0.3
        session.audio[int(1.2 * SAMPLE_RATE):int(1.32 * SAMPLE_RATE)] = 0.001        # 11.20 to 11.32 s
        self.assertAlmostEqual(session._quietest(11.1, 11.5), 11.26, delta=0.04)
        self.assertAlmostEqual(session._quietest(11.1, 11.14), 11.12, places=2)      # too short to choose

    def test_the_viewer_pauses_the_video(self):
        n, rest = SAMPLE_RATE // 2, np.zeros(SAMPLE_RATE // 2, "<i2").tobytes()
        sound, session = self.hear(spoken("The sun is a very hot star. We see it")).sound(3.6), LiveSession()
        units = [u for k in range(0, len(sound), n) for u in session.feed(sound[k:k + n].tobytes())["units"]]
        units += session.feed(rest)["units"] + session.feed(rest)["units"]
        self.assertEqual([u["text"] for u in units], ["The sun is a very hot star.", "We see"])
        self.assertEqual(len(session.audio), 0)                  # half of "it" would be taken for another word

    def test_sound_that_breaks_off_is_told_from_a_speaker_who_stops(self):
        voice, silence = np.sin(np.arange(2 * SAMPLE_RATE) * 0.1) * 0.2, np.zeros(SAMPLE_RATE // 2)
        fading = voice * np.minimum(1, np.linspace(8, 0, len(voice)))
        for name, sound, final, cut in (
                ("paused", np.r_[voice, silence], False, 2.0), ("stopped", voice, True, 2.0), ("still talking", voice, False, None),
                ("ended", np.r_[fading, silence], False, None), ("nothing", silence, True, None)):
            session = LiveSession()
            session.audio = sound
            found = session._breaks_off(final)
            self.assertEqual(found if found is None else round(found, 2), cut, name)

    def test_silence_gives_nothing(self):
        self.assertEqual(self.play([], 6), [])


class Routes(WithScript):
    @classmethod
    def setUpClass(cls):
        quiet = mock.patch.object(app.IshaaraHandler, "log_message")
        quiet.start()
        cls.addClassCleanup(quiet.stop)
        cls.httpd = app.make_server(0)
        cls.addClassCleanup(cls.httpd.server_close)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.httpd.shutdown)

    def request(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=20)
        try:
            conn.request(method, path, body, headers)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_open_read_and_close_a_video(self):
        script = self.hear(spoken(SENTENCES))
        with open(self.video(script, 85), "rb") as f:
            status, body = self.request("POST", "/api/watch/open", f.read())
        self.assertEqual(status, 200, body)
        video = json.loads(body)
        self.assertAlmostEqual(video["duration"], 85, delta=0.5)
        status, body = self.request("GET", f"/api/watch/units?id={video['id']}&from=0&until=500")
        rows = [json.loads(line) for line in body.splitlines()]
        self.assertEqual((status, rows[-1]), (200, {"end": True}))
        self.assertEqual(sum("text" in r for r in rows), 20)
        self.assertEqual(self.request("POST", f"/api/watch/close?id={video['id']}")[0], 200)
        self.assertEqual(self.request("GET", f"/api/watch/units?id={video['id']}")[0], 404)

    def test_a_few_videos_can_be_open_in_different_tabs(self):
        self.hear([])
        desk = I.Interpreter()
        path = self.video(Script([]), 1)
        first, *others = [desk.open(path) for _ in range(desk.OPEN + 1)]
        self.assertTrue(first.closed)
        with self.assertRaises(KeyError):
            desk.find(first.id)
        for media in others:
            self.assertIs(desk.find(media.id), media)
            desk.close(media.id)
        self.assertEqual(desk.media, {})

    def test_live_sound(self):
        sound = self.hear(spoken("What is your name?")).sound(3).tobytes()
        status, body = self.request("POST", "/api/watch/live?session=a&final=1", sound)
        self.assertEqual(status, 200, body)
        self.assertEqual([s["gloss"] for s in json.loads(body)["units"][0]["signs"]], ["YOUR", "NAME", "WHAT"])

    def test_not_a_video(self):
        status, body = self.request("POST", "/api/watch/open", b"hello" * 1000)
        self.assertEqual(status, 400)
        self.assertIn("could not be read", json.loads(body)["error"])

    def test_other_websites_are_refused(self):
        for headers in ({"Origin": "https://example.com"}, {"Origin": "null"}, {"Host": "example.com:8000"}):
            with self.subTest(headers):
                self.assertEqual(self.request("POST", "/api/watch/live?session=a", b"\0\0", **headers)[0], 403)
        own = f"http://127.0.0.1:{self.httpd.server_port}"
        self.hear([])
        self.assertEqual(self.request("POST", "/api/watch/live?session=b", b"\0\0", Origin=own)[0], 200)


if __name__ == "__main__":
    unittest.main()
