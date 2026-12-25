# Ishaara Watch: method and implementation

Watch puts the signing avatar in the corner of a video and signs what is being
said, while it is being said. Captions show every spoken word. It works for

* **a video file**, played in Ishaara;
* **another browser tab**, such as YouTube, a lecture or a video call;
* **the microphone**, for somebody in the room or a TV.

![A video in full screen with the avatar in the corner](screenshots/watch.jpg)
<sub>The avatar signs BIG while the speaker says "bigger". Video: NASA, *How Big is Space?*</sub>

Speech recognition, translation and animation all run on this computer. Neither
the video nor its sound is sent anywhere.

```
video file ──► soundtrack ──┐                                        ┌─► avatar in the corner,
                            ├─► Whisper ─► clauses ─► signs ─► pacing ┤   or in a floating window
tab / microphone ─► sound ──┘   words      with       with           └─► captions, transcript
                                + times    times      weights
        browser             server: src/interpreter.py    browser: static/watch/
```

| Part | File |
|---|---|
| Clauses, signs and their times, for files and live sound | `src/interpreter.py` |
| Speech recognition with word times | `src/speech.py` (`words`) |
| When to sign, how fast, and what to leave out | `static/watch/pacing.js` |
| Where the sound comes from: file, tab, microphone | `static/watch/sources.js` |
| Player, captions, transcript, floating window | `static/watch/app.js` |
| 1,685 signs captured from WLASL videos | `src/signs/wlasl_signs.py`, `src/text2sign/data/clips_wlasl.json` |
| Synonyms and weights of words | `src/text2sign/data/words.json` |
| Measurements | `src/evaluate_watch.py`, `static/watch/tools/simulate.mjs` |
| Tests | `tests/test_interpreter.py`, `tests/pacing.test.mjs`, `tests/test_app.py` |

---

## 1. Why not every word is signed

People speak about twice as fast as anyone can sign. Bellugi and Fischer (1972)
measured about 4.7 words per second in speech and 2.3 signs per second in signing.
ASL makes up for it with its own grammar: it has no articles, few auxiliaries, and
it can show several things at once. A word-by-word copy of English would fall
further and further behind, and it would not be ASL.

So Watch does what human interpreters do. It signs the **meaning** of each
clause, stays close to the speaker, and leaves out what matters least when time
is short. The captions carry every word, and the transcript shows which signs
were left out. For a video file the viewer can also choose **Every word**: then
nothing is left out and the video waits for the signer.

## 2. From sound to clauses

**A video file.** The server decodes the soundtrack in the background (PyAV,
16 kHz mono) and transcribes it in windows of 28 s, ahead of the playhead. The
last clause of a window is usually cut off, so it is read again, whole, in the
next one. The browser stays 40 s ahead and holds the video if it ever gets too
close. After a jump it starts again from the new place.

**Live sound** arrives in pieces of 0.5 s. Whisper reads the last few seconds
again every time, and its last words change as more sound comes in. A word
counts as heard once two readings in a row agree on it ("local agreement",
Macháček et al. 2023) or once it is 2.5 s old. The sound of finished clauses is
cut off at the quietest moment between two words.

When the viewer pauses the video in the middle of a sentence, Whisper finishes the
sentence with words nobody said (*a whole bunch of ... people*). Such a break is easy
to notice, because the sound stops at full volume and is then completely silent. The
last words are dropped there if Whisper is unsure of them, or if they begin only at the
break. In 67 simulated pauses the end of the text was wrong 30 times without this rule
and 14 times with it. What is left are words that were only half spoken.

**Clauses.** Signs are planned one clause at a time. A clause ends at the end of
a sentence, at a pause of 0.7 s, at a comma after five words, or before a
conjunction once it is long. For live sound the limits are shorter.

## 3. From clauses to signs

Each clause goes through the same translator as Text to Sign
([TEXT_TO_SIGN.md](TEXT_TO_SIGN.md)). Three things are added:

* **Weight.** Every sign gets a number for how much of the meaning it carries:
  negation 10, question words 9, numbers 7, names, nouns and verbs 6, adjectives
  and times 5, pronouns and conjunctions 3, prepositions 2. `words.json` corrects
  this where the role misleads (*without* 8, *actually* 1).
* **Signs that belong together.** TWO is not TWO THOUSAND, and KNOW is not NOT
  KNOW. The parts of a number, a negation with its verb, and a comparison are
  signed together or not at all.
* **Tense** is marked once when it changes, not again in every clause.

## 4. Keeping up with the speaker

For every clause, `pacing.js` works out how much time there is before the avatar
would fall behind. Then it

1. signs at a relaxed 1.25x if everything fits (1x is careful dictionary signing);
2. signs faster, up to 2.1x;
3. leaves signs out if that is not enough. It keeps the combination that carries
   the most weight in the time available (a knapsack problem). Negations and
   question words always stay, and of every clause at least one sign.

Signs recorded for a dictionary are slow and separate. Between other signs, long
ones are shortened, as long as the wrist stays below 1.7 m/s before the speed-up.

**Every word** (files only) keeps all signs. It slows the video down to as little
as 0.4x, and pauses it if the hands are still busy when the next clause begins.

**Live sound** can only be signed after a clause was said and understood. A wait of
2.5 s is taken for granted. Beyond that, clauses get less time until the avatar
has caught up.

## 5. Teaching the avatar 1,685 new signs

With the 283 signs it had before, the avatar had a sign for only 33 % and 42 % of what
it had to say in the two test videos below, and had to spell the rest. Now it has
one for 84 % and 90 %. `src/signs/wlasl_signs.py` adds signs from
[WLASL](https://github.com/dxli94/WLASL), a collection of short videos of real
signers, for words that had no sign yet:

1. **Download** up to four clips for each of 1,716 words (6,750 clips, 2.4 GB).
2. **Track** hands and body in every clip with MediaPipe, at 10 frames per second.
3. **Choose** one clip per word. Clips of a word can show different signs, such as
   regional variants. So each clip is compared with the others of its word (finger
   bend, palm direction, hand position, best time alignment), and the one most like
   the others wins. Clips filmed from the side lose points. For 1,405 of the 1,685
   words the clips of two signers match closely (closer than 95 % of the pairs of
   clips that show different words).
4. **Track** the chosen clips again at their full frame rate. Repair swapped hands,
   spikes and short gaps, and cut away raising and lowering the hands.
5. **Retarget** them onto the avatar, like the ASL Citizen signs.

Two steps are new in the retargeting, and are used for both datasets:

* **How far a hand is from the body** cannot be measured in a flat picture. For
  signs that touch the face, the trackers report as much distance as for signs held
  out in front. `place.mjs` takes it from the place of the hand instead: at the head
  it is next to the head, elsewhere it is in the signing space, and never inside
  the body.
* **Glimpses of a hand** that is not there are removed, and very short signs are
  held for half a second so they can be read (`tidy.mjs`).

The avatar now has **1,978 signs** (116 written by hand, 1,862 captured) for 2,172
English words, and `words.json` leads 1,490 more words to one of them (*huge* → BIG).

The video clips themselves are not in this repository, only the movements made
from them.

## 6. Player and floating window

![The Watch tab](screenshots/watch-panel.jpg)
<sub>The transcript shows every clause with its signs. Signs that were left out are struck through. Video: NASA, *Why is Venus so Hot?*</sub>

* **Full screen** keeps the avatar and the captions in the picture. The avatar's
  window can change its size and its side.
* **Floating window.** The avatar can leave the page and float above other windows
  (Document Picture-in-Picture), so the video can be watched on its own site. This
  needs Chrome or Edge, as does sharing the sound of a tab. It was tested in Chrome 159
  on macOS.<br>
  <img src="screenshots/watch-floating.jpg" width="260" alt="The floating window: the avatar and the captions">
* **Full screen for another tab:** use the full-screen button in Ishaara, which shows
  the shared picture with the avatar in the corner. While a tab is being shared,
  Chrome keeps that tab's own full screen inside its window.
* **Keys:** space or K play and pause, arrow keys jump 5 s, F full screen, M mute,
  C captions.

## 7. Evaluation

Two NASA videos with human captions, on an Apple M2: *Why is Venus so Hot?* (79 s,
204 words) and *How Big is Space?* (96 s, 272 words). In both, a scientist explains
something with many technical words.

| | Venus | Space |
|---|---|---|
| **Speech recognition** | | |
| Word error rate, file / live | 10.3 % / 12.7 % | 9.9 % / 10.3 % |
| Time to understand the whole file | 4.0 s | 5.1 s |
| **Vocabulary** | | |
| Signs in the lexicon (the others are spelled) | 84 % (before: 33 %) | 90 % (before: 42 %) |
| **Video file** | | |
| Signs left out | 20 % | 27 % |
| Behind the speaker: median / 95 % / worst | 1.1 / 1.6 / 3.9 s | 1.1 / 2.3 / 4.2 s |
| Length with *Every word* | 99 s | 127 s |
| **Live sound** | | |
| Clause understood after its end: median / 95 % | 1.5 / 3.0 s | 1.8 / 3.8 s |
| Signs left out | 30 % | 33 % |
| Behind the speaker: median / 95 % / worst | 5.7 / 6.7 / 7.0 s | 5.4 / 6.5 / 6.9 s |

"Behind" compares the moment being signed with the moment being spoken. The avatar
makes 1.5 to 1.6 signs per second. In Chrome, one minute of the Venus video shared from
another tab was 5.6 s behind (median), which agrees with the simulation. The avatar
runs at 60 frames per second next to a full-screen video.

**What these numbers do not say.** They measure whether the avatar keeps up, not
whether anybody understands it. That needs a study with ASL users. Two short videos
are also a small sample: conversations, accents and noise will be harder.

```bash
uv run python src/evaluate_watch.py talk.mp4 --captions talk.srt --out units.json           # add --live for live sound
node static/watch/tools/simulate.mjs units.json                                             # add --every-word or --show
```

## 8. Limitations

* **No fluent signer has reviewed the signs.** Compared with their source clips, most
  of the captured signs that were checked follow the signer, but some are wrong in
  places (STANDARD, the end of SNOWMAN, the start of MOOSE). Finger positions are
  unreliable where a hand is seen from its edge or covers the other one.
* **One sign per word.** Words with several meanings get one of them. A few common ones
  are told apart by their neighbours (*left*, *like*, *second*), most are not.
* **Numbers** from 21 up are signed digit by digit, with HUNDRED, THOUSAND and MILLION.
* **Rare words and names are spelled**, which takes long, so they are often left out.
* **Mistakes add up.** A word that is heard wrongly is signed wrongly. Names are the weak
  point: *JWST* became *JVUSD*.
* **No spatial grammar.** The avatar does not place things in space and refer back to
  them, and its face only shows questions and negation.
* **English only.** It does not tell speakers apart.
* **Live sound is signed 5 to 7 s late.** A clause has to end before it can be translated.
* **Do not rely on it** for medical, legal or safety information.

## 9. Reproduce the signs

```bash
uv run python src/signs/wlasl_signs.py download                                              # ~2.4 GB, once
uv run --no-project --with mediapipe python src/signs/wlasl_signs.py track
uv run python src/signs/wlasl_signs.py choose
uv run --no-project --with mediapipe python src/signs/wlasl_signs.py track-chosen
uv run python src/signs/wlasl_signs.py export
node static/text2sign/tools/retarget.mjs data/wlasl_signs/motion_points.json src/text2sign/data/clips_wlasl.json
node static/text2sign/tools/validate.mjs
```

## References

* Bellugi, U. and Fischer, S. (1972). A comparison of sign language and spoken language. *Cognition* 1.
* Li, D. et al. (2020). Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison. *WACV*.
* Macháček, D., Dabre, R. and Bojar, O. (2023). Turning Whisper into Real-Time Transcription System. *IJCNLP-AACL, System Demonstrations*.
