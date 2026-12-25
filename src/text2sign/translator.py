"""English -> ASL gloss translation (rule-based, lexicon-driven).

Pipeline (every stage is recorded in the result's ``trace`` so it can be shown
in the UI and reported in the paper):

  1. normalise   expand contractions, symbols and numbers, split into sentences
  2. tokenise    words / numbers; remember capitalisation (proper nouns)
  3. phrases     greedy longest-match of multi-word lexicon entries
                 ("thank you" -> THANK-YOU, "i love you" -> I-LOVE-YOU)
  4. analyse     sentence type (statement / wh-question / yes-no question),
                 tense (past / future) and negation
  5. lemmatise   inflected form or synonym -> lexicon entry (went -> GO,
                 studies -> STUDY, huge -> BIG)
  6. filter      drop what ASL does not sign: articles, copula, auxiliaries,
                 infinitival "to", most prepositions, intensifiers
  7. reorder     ASL ordering rules: time adverbials first, WH-word last,
                 tense marked lexically (FINISH / FUTURE) when no time sign
  8. gloss       sign IDs; words with no sign are fingerspelled (fs-WORD)

Non-manual markers (eyebrows, head shake) are emitted as spans over the gloss:
  wh  -> brows furrowed over the whole WH-question
  yn  -> brows raised (and head forward) over a yes/no question
  neg -> head shake from the negation to the end of the clause
"""

import os
import re
from functools import lru_cache

from . import load_json

# ------------------------------------------------------------------ word lists
CONTRACTIONS = {
    "can't": "can not", "cannot": "can not", "won't": "will not", "shan't": "shall not",
    "ain't": "is not", "i'm": "i am", "let's": "let us", "gonna": "going to",
    "wanna": "want to", "gotta": "have to", "y'all": "you all",
}
SUFFIX_CONTRACTIONS = [("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"),
                       ("'d", " would"), ("'m", " am")]

ARTICLES = {"a", "an", "the"}
COPULA = {"am", "is", "are", "was", "were", "be", "been", "being"}
PRESENT_COPULA = {"am", "is", "are"}
DO_AUX = {"do", "does", "did"}
MODAL_DROP = {"would", "shall"}
PREPOSITIONS = {"to", "of", "at", "in", "on", "by", "as", "per", "into", "onto", "upon", "toward", "towards", "along", "via"}
INTENSIFIERS = {"very", "much", "so", "really", "too", "quite", "just", "even", "ever", "extremely", "relatively", "literally"}
FILLERS = {"um", "uh", "oh", "ish", "such", "yet", "according", "somehow", "actually", "basically"}
FILLER_CLAUSES = {"well", "you know", "i mean", "like", "so"}       # "Well, ..."
CONJ_DROP = {"and", "that"}
SIGNED_OR_DROPPED = {"but", "or", "if", "then", "than", "with", "for", "from", "about"}      # never worth spelling
ABBREVIATIONS = {"dr.": "doctor", "prof.": "professor", "mr.": "mr", "mrs.": "mrs", "ms.": "ms", "st.": "st", "vs.": "against",
                 "etc.": "etc", "e.g.": "for example", "i.e.": "meaning", "approx.": "about"}
STARTERS = "I|You|He|She|It|We|They|The|This|That|These|Those|There|And|But|So|If|When|What|Why|How|My|Our|His|Her|Its|Their"
# one English word that ASL says with several signs
IN_OTHER_WORDS = {"twice": "2 times", "dozen": "12", "dozens": "many", "decade": "10 years", "decades": "many years",
                  "century": "100 years", "centuries": "many hundred years", "unlikely": "not likely"}
DEMONSTRATIVE = {"this", "that", "these", "those"}

PAST_AUX = {"was", "were", "did", "had"}
FUTURE_AUX = {"will", "shall"}
NEGATORS = {"not", "no", "never"}
WH_WORDS = {"what", "where", "when", "why", "who", "whom", "how", "which"}
YN_STARTERS = DO_AUX | COPULA | {"can", "could", "will", "would", "should", "have", "has", "may", "shall"}
SUBJECTS = {"i", "you", "he", "she", "it", "we", "they", "the", "a", "an", "this", "that", "these", "those", "there",
            "my", "your", "his", "her", "its", "our", "their", "not"}
# "left" is a direction next to these words; otherwise it is the past of "leave"
LEFT_AFTER = {"the", "to", "on", "turn", "turned", "turning", "far", "top", "bottom", "upper", "lower", "right", "or",
              "my", "your", "his", "her", "its"}
LEFT_BEFORE = {"side", "hand", "foot", "arm", "leg", "eye", "ear", "turn", "lane", "corner", "or", "of"}
PRONOUNS = {"i", "you", "he", "she", "it", "we", "they", "who"}
POSSESSIVES = {"my", "your", "his", "her", "its", "our", "their"}
# "like" is no verb after these words: it looks like, something like
LIKE_AFTER = {"look", "looks", "looked", "looking", "sound", "sounds", "sounded", "feel", "feels", "felt", "seem", "seems", "seemed",
              "taste", "tastes", "smell", "smells", "is", "are", "was", "were", "be", "been", "being", "something", "anything",
              "nothing", "things", "more", "much", "exactly", "act", "acts", "works"}

TENS = {w: str(k) for k, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
TEENS = {w: str(k) for k, w in enumerate("eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 11)}
ONES = {w: str(k) for k, w in enumerate("one two three four five six seven eight nine".split(), 1)}
ORDINALS = {w: str(k) for k, w in enumerate("fifth sixth seventh eighth ninth tenth".split(), 5)}
MAGNITUDES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]

IRREGULAR = {
    "went": "go", "gone": "go", "ate": "eat", "eaten": "eat", "saw": "see", "seen": "see",
    "came": "come", "knew": "know", "known": "know", "thought": "think", "drank": "drink",
    "slept": "sleep", "met": "meet", "had": "have", "has": "have", "did": "do", "done": "do",
    "made": "make", "took": "take", "taken": "take", "gave": "give", "given": "give",
    "wrote": "write", "written": "write", "drove": "drive", "driven": "drive",
    "understood": "understand", "learnt": "learn", "felt": "feel", "told": "tell",
    "said": "say", "bought": "buy", "brought": "bring", "found": "find", "left": "leave",
    "got": "get", "ran": "run", "sat": "sit", "stood": "stand", "began": "begin",
    "children": "child", "people": "person", "men": "man", "women": "woman",
    "became": "become", "broken": "break", "built": "build", "caught": "catch", "chose": "choose",
    "chosen": "choose", "dealt": "deal", "drawn": "draw", "drew": "draw", "driving": "drive", "dug": "dig",
    "dying": "die", "fallen": "fall", "fed": "feed", "fell": "fall", "flew": "fly", "flown": "fly",
    "forgot": "forget", "forgotten": "forget", "fought": "fight", "froze": "freeze", "frozen": "freeze",
    "grew": "grow", "grown": "grow", "heard": "hear", "held": "hold", "hid": "hide", "hidden": "hide",
    "kept": "keep", "led": "lead", "lent": "lend", "lost": "lose", "lying": "lie", "meant": "mean", "paid": "pay",
    "proven": "prove", "rang": "ring", "risen": "rise", "rode": "ride", "rose": "rise", "sang": "sing", "sent": "send",
    "shone": "shine", "shook": "shake", "shot": "shoot", "shown": "show", "sold": "sell", "sought": "seek",
    "spoke": "speak", "spoken": "speak", "spent": "spend", "stole": "steal", "stolen": "steal", "struck": "strike",
    "sung": "sing", "swam": "swim", "swept": "sweep", "swore": "swear", "taught": "teach", "threw": "throw",
    "thrown": "throw", "tying": "tie", "woke": "wake", "won": "win", "wore": "wear", "worn": "wear",
    "feet": "foot", "teeth": "tooth", "mice": "mouse", "lives": "life", "wives": "wife", "knives": "knife",
    "wolves": "wolf", "leaves": "leaf", "further": "far", "farther": "far", "furthest": "far", "farthest": "far",
    "used": "use", "using": "use", "doing": "do", "died": "die", "lied": "lie", "tied": "tie", "owed": "owe",
}
PAST_FORMS = {"went", "ate", "saw", "came", "knew", "thought", "drank", "slept", "met", "had",
              "did", "made", "took", "gave", "wrote", "drove", "understood", "learnt", "felt",
              "told", "said", "bought", "brought", "found", "left", "got", "ran", "sat",
              "stood", "began", "was", "were",
              "became", "built", "caught", "chose", "drew", "dug", "fed", "fell", "flew", "forgot", "fought",
              "froze", "grew", "heard", "held", "hid", "kept", "led", "lost", "meant", "paid", "rang", "rode",
              "sang", "sent", "shone", "shook", "shot", "sold", "sought", "spoke", "spent", "stole", "struck",
              "swam", "swept", "swore", "taught", "threw", "woke", "won", "wore",
              # past participles
              "gone", "eaten", "seen", "known", "done", "taken", "given", "written", "driven",
              "been", "drunk", "died", "lied", "tied", "owed"}


# ------------------------------------------------------------------ lexicon
@lru_cache(maxsize=4)
def _index(stamp):
    """word -> sign id, phrase tuple -> sign id, sign id -> category.
    Covers the hand-authored lexicon, the signs captured from real signers, and
    the synonyms in words.json."""
    from . import clip_signs
    lex = {**load_json("lexicon.json")["signs"], **clip_signs()}
    words, phrases, cats = {}, {}, {}

    def add(text, sid):
        parts = tuple(text.lower().split())
        if len(parts) == 1:
            words.setdefault(parts[0], sid)
        else:
            phrases.setdefault(parts, sid)
    for sid, entry in lex.items():
        cats[sid] = entry.get("cat", "")
        for w in entry.get("words", []):
            add(w, sid)
    for word, others in load_json("words.json")["synonyms"].items():
        parts = tuple(word.split())
        sid = words.get(word) or phrases.get(parts)
        for w in others if sid else ():
            add(w, sid)
    max_len = max((len(p) for p in phrases), default=1)
    return words, phrases, cats, max_len


def display_gloss(sid: str) -> str:
    """ASL Citizen ids carry a variant number (BREAKFAST1); hand-authored
    glosses such as IX-3 keep theirs."""
    from . import CLIP_NAMES, clip_signs
    return CLIP_NAMES.get(sid) or (re.sub(r"\d+$", "", sid) if sid in clip_signs() else sid)


def lexicon_index():
    from . import data_stamp
    return _index(data_stamp())


# ------------------------------------------------------------------ stages
def normalise(text: str) -> list[str]:
    text = text.replace("’", "'").replace("‘", "'")
    text = expand_abbreviations(re.sub(r"\s+", " ", text).strip())
    sentences = re.findall(r"(?:[^.!?]|\.(?=\d))+[.!?]*", text)         # 13.5 is one number
    return [s.strip() for s in sentences if re.search(r"\w", s)]


def expand_abbreviations(text: str) -> str:
    """Full stops that end no sentence: Dr. Smith -> Doctor Smith, U.S. -> US, 5 p.m. -> 5 PM."""
    def written_out(m):
        full = ABBREVIATIONS[m.group(0).lower()]
        return full.capitalize() if m.group(0)[0].isupper() else full
    text = re.sub(rf"(?<!\w)(?:{'|'.join(map(re.escape, ABBREVIATIONS))})(?=\s|$|[,;:)])", written_out, text, flags=re.I)
    text = re.sub(r"\bNo\. ?(?=\d)", "number ", text)
    def initials(m):                                             # "...in the U.S. It is" does end a sentence
        ends = m.end() == len(text) or re.match(rf"\s+(?:{STARTERS})\b", text[m.end():])
        return m.group(0).replace(".", "").upper() + ("." if ends else "")
    return re.sub(r"\b(?:[A-Za-z]\.){2,}", initials, text)


def read_number(digits: str, year: bool = False) -> str:
    """Large numbers as they are signed: "186000" -> "186 thousand". The digits
    that remain are signed one by one, as are years."""
    n = int(digits)
    if n < 100 or (year and 1100 <= n < 2100 and n % 1000):
        return digits
    if n < 1000:
        return digits if n % 100 else f"{n // 100} hundred"
    for size, name in MAGNITUDES:
        if n >= size:
            rest = f" {read_number(str(n % size))}" if n % size else ""
            return f"{read_number(str(n // size))} {name}{rest}"


def expand_symbols(sentence: str) -> str:
    """Write out what stands for words: 45% -> 45 percent, $5 -> 5 dollars, twenty-five -> 25."""
    s = re.sub(r"\d{1,3}(?:,\d{3})+(?!\d)", lambda m: read_number(m.group(0).replace(",", "")), sentence)
    s = re.sub(r"\$\s?(\d+(?:\.\d+)?(?: (?:hundred|thousand|million|billion|trillion))*)", r"\1 dollars", s)
    s = re.sub(r"(\d)\s?%", r"\1 percent", s)
    s = re.sub(r"\s?°\s?([CF]\b)?", " degrees ", s)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: f"{m.group(1)} point {' '.join(m.group(2))}", s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: {"1": "first", "2": "second", "3": "third", "4": "fourth"}.get(m.group(1), m.group(1)), s, flags=re.I)
    s = re.sub(r"(?<![\d.])\d{3,15}(?![\d.])", lambda m: read_number(m.group(0), year=True), s)
    s = s.replace("&", " and ").replace("=", " equal ")
    s = re.sub(r"(?<=\d)\s?\+\s?(?=\d)", " plus ", s)
    s = re.sub(rf"\b(?:an? )?({'|'.join(IN_OTHER_WORDS)})\b", lambda m: IN_OTHER_WORDS[m.group(1).lower()], s, flags=re.I)

    def spoken(m):
        tens, ones = m.group(1).lower(), (m.group(2) or "").lower()
        return TENS[tens] + ONES.get(ones, "0")
    s = re.sub(rf"\b({'|'.join(TENS)})(?:[- ]({'|'.join(ONES)}))?\b", spoken, s, flags=re.I)
    return re.sub(rf"\b({'|'.join([*TEENS, *ORDINALS])})\b", lambda m: {**TEENS, **ORDINALS}[m.group(1).lower()], s, flags=re.I)


def expand_contractions(sentence: str) -> str:
    def repl(m):
        w = m.group(0)
        low = w.lower()
        if low in CONTRACTIONS:
            out = CONTRACTIONS[low]
        else:
            out = low
            for suf, rep in SUFFIX_CONTRACTIONS:
                if low.endswith(suf):
                    stem = low[: -len(suf)]
                    if suf == "n't":
                        stem = {"wo": "will", "ca": "can", "sha": "shall"}.get(stem, stem)
                    out = stem + rep
                    break
            else:
                if low.endswith("'s"):           # it's / what's / John's
                    stem = low[:-2]
                    out = stem + (" is" if stem in {"it", "what", "that", "there", "here", "he", "she", "who", "where", "how"} else "")
        return out if not w[0].isupper() else out[0].upper() + out[1:]
    return re.sub(r"[A-Za-z]+'[A-Za-z]+|\b(?:cannot|gonna|wanna|gotta)\b", repl, sentence, flags=re.I)


def tokenise(sentence: str) -> list[dict]:
    toks = []
    if sentence.isupper() and len(sentence.split()) > 1:          # typed in capitals: nothing is a name
        sentence = sentence.lower()
    for i, m in enumerate(re.finditer(r"[A-Za-z]+\d[A-Za-z\d]*|[A-Za-z]+|\d+", sentence)):        # CO2 is one word
        w = m.group(0)
        toks.append({"text": w, "low": w.lower(), "proper": w[0].isupper() and i > 0 and w != "I"})
    return toks


def lemma_candidates(w: str) -> list[str]:
    cands = [w]
    if w in IRREGULAR:
        cands.append(IRREGULAR[w])
    if w.endswith("ies") and len(w) > 4:
        cands.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        cands.append(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        cands.append(w[:-1])
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        cands += [stem, stem + "e"]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
    if w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        cands += [stem, w[:-1]]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
        if stem.endswith("i"):
            cands.append(stem[:-1] + "y")
    return cands


def adjective_forms(w: str) -> list[str]:
    """bigger, easiest, slowly, darkness -> possible adjectives they come from."""
    stem = next((w[: -len(end)] for end in ("est", "er", "ly", "ness") if w.endswith(end) and len(w) > len(end) + 2), None)
    if stem is None:
        return []
    out = [stem, stem + "e"]
    if stem.endswith("i"):
        out.append(stem[:-1] + "y")
    if len(stem) > 2 and stem[-1] == stem[-2]:
        out.append(stem[:-1])
    if w.endswith("ly"):
        out.append(stem + "le")                                   # simply -> simple
    return out


def lookup(w: str):
    """-> (sign_id or None, lemma, inflected_past)"""
    words, _, cats, _ = lexicon_index()
    cands = lemma_candidates(w)
    if w.endswith("s") and not w.endswith("ss"):
        cands += lemma_candidates(w[:-1])[1:]                     # settings -> setting -> set
    # regular past: "-ed" form whose stem is itself a sign (liked -> like), so
    # adjectives that merely end in -ed (tired) stay present
    regular_past = w.endswith("ed") and any(c in words for c in cands[1:])
    for c in cands:
        if c in words:
            return words[c], c, w in PAST_FORMS or regular_past
    for c in adjective_forms(w):
        if cats.get(words.get(c)) == "adj":
            return words[c], c, False
    lemma = lemma_candidates(w)[1] if w in IRREGULAR else w
    return None, lemma, w in PAST_FORMS


def merge_phrases(toks: list[dict]) -> list[dict]:
    _, phrases, _, max_len = lexicon_index()
    out, i = [], 0
    while i < len(toks):
        for n in range(min(max_len, len(toks) - i), 1, -1):
            rest = tuple(t["low"] for t in toks[i + 1:i + n])
            key = next((k for c in lemma_candidates(toks[i]["low"]) if (k := (c, *rest)) in phrases), None)      # gave up
            if key:
                out.append({"text": " ".join(t["text"] for t in toks[i:i + n]), "low": " ".join(key),
                            "proper": False, "sign": phrases[key]})
                i += n
                break
        else:
            out.append(toks[i])
            i += 1
    return out


def mark_senses(toks: list[dict]) -> list[dict]:
    """Common words with two meanings that ASL signs differently, told apart by the words next to them."""
    lows = [t["low"] for t in toks]
    for i, t in enumerate(toks):
        w, prev, nxt = lows[i], (lows[i - 1] if i else ""), (lows[i + 1] if i + 1 < len(lows) else "")
        if w == "left" and (prev in LEFT_AFTER or nxt in LEFT_BEFORE):
            t["low"] = "left-side"                                # the direction (sign LEFT), not the past of "leave"
        elif w == "like" and (prev in LIKE_AFTER or (not i and nxt not in PRONOUNS | {"it"} and len(toks) > 1)
                              or (prev not in PRONOUNS and i > 1 and _is_noun(prev) and any(map(_is_verb, lows[:i - 1])))):
            t["low"] = "same"                                     # planets like Venus
        elif w == "seconds" or (w == "second" and (prev.isdigit() or prev in {"a", "one", "per", "each", "every", "split"})):
            t["low"] = "seconds"                                  # of time, not the one after the first
        elif w == "own" and prev in POSSESSIVES:
            t["low"] = ""                                         # our own planet: nothing is owned
        elif w == "used" and nxt == "to" and prev in PRONOUNS:
            t["low"] = "past"                                     # we used to live here
        elif w == "let" and nxt == "us" and not i:
            t["low"] = ""                                         # let's go
        elif w == "types" and prev in PRONOUNS:
            t["low"] = "type"                                     # on a keyboard, not the kinds of something
        elif w == "pretty" and (nxt in {"much", "well"} or lexicon_index()[2].get(lookup(nxt)[0]) == "adj"):
            t["low"] = ""                                         # pretty sure
    return toks


def _is_noun(w):
    return lexicon_index()[2].get(lookup(w)[0], "noun") == "noun"


def _is_verb(w):
    return w in COPULA or lexicon_index()[2].get(lookup(w)[0]) == "verb"


def asks_wh(lows: list[str]) -> bool:
    """A clause that starts with a WH-word but is no question ("When we start to
    think...") has its subject before the verb: "when we", not "when do we"."""
    if lows[0] not in WH_WORDS:
        return False
    if lows[0] in {"who", "what", "which"} and not any(w in SUBJECTS for w in lows[1:3]):
        return True                                              # who ate the cake
    return any(a in YN_STARTERS and b in SUBJECTS for a, b in zip(lows[1:5], lows[2:6])) or (
        len(lows) > 1 and lows[1] in YN_STARTERS)


def analyse(raw: str, toks: list[dict]) -> dict:
    lows = [t["low"] for t in toks]
    question = raw.rstrip().endswith("?")
    has_wh = any(w in WH_WORDS for w in lows)
    starts_aux = bool(lows) and lows[0] in YN_STARTERS
    if has_wh and (question or asks_wh(lows)):
        stype = "wh"
    elif question or (starts_aux and len(lows) > 1 and lows[1] in {"you", "i", "we", "they", "he", "she", "it"}):
        stype = "yn"
    else:
        stype = "statement"
    tense = "present"
    if any(w in FUTURE_AUX for w in lows) or _going_to_future(lows):
        tense = "future"
    elif any(w in PAST_AUX for w in lows) or any(
            lookup(w)[2] and not PRESENT_COPULA & set(lows[max(0, i - 3):i]) for i, w in enumerate(lows) if w not in COPULA):
        tense = "past"                                            # but "it is called" is present
    return {"type": stype, "tense": tense, "negated": any(w in NEGATORS for w in lows)}


def _going_to_future(lows):
    _, _, cats, _ = lexicon_index()
    words = lexicon_index()[0]
    for i in range(len(lows) - 2):
        if lows[i] == "going" and lows[i + 1] == "to":
            sid = words.get(lows[i + 2])
            if sid and cats.get(sid) in {"verb", "modal"}:
                return True
    return False


def _filter_and_gloss(toks: list[dict], info: dict):
    """Stages 6 + 8 for one clause -> (kept gloss tokens, dropped, lemmas)."""
    words, phrases, cats, _ = lexicon_index()
    vocabulary = load_json("words.json")
    lows = [t["low"] for t in toks]
    kept, dropped, lemmas = [], [], []
    for i, t in enumerate(toks):
        w, nxt = t["low"], (lows[i + 1] if i + 1 < len(lows) else None)
        prev = lows[i - 1] if i else None
        reason = None
        if "sign" in t:
            kept.append({"gloss": display_gloss(t["sign"]), "sign": t["sign"], "src": t["text"], "cat": cats.get(t["sign"], "")})
            lemmas.append(t["low"])
            continue
        if not w:
            reason = "no meaning of its own here"
        elif w in ARTICLES:
            reason = "article"
        elif w in COPULA:
            reason = "copula"
        elif w in DO_AUX and (nxt in {"not", "you", "i", "we", "they", "he", "she", "it"} or i == 0 or prev in WH_WORDS
                              or (nxt and _is_verb(nxt))):
            reason = "auxiliary"
        elif w in FUTURE_AUX or w in MODAL_DROP or (w == "may" and i == 0 and nxt in SUBJECTS):
            reason = "tense auxiliary"
        elif w == "there" and nxt in COPULA:
            reason = "existential 'there'"
        elif w == "going" and nxt == "to" and info["tense"] == "future":
            reason = "future 'going to'"
        elif w == "to" and prev == "going" and info["tense"] == "future":
            reason = "future 'going to'"
        elif w in {"have", "has", "had"} and ("been" in lows[i + 1:i + 3] or any(lookup(x)[2] for x in lows[i + 1:i + 4] if x not in COPULA)):
            reason = "perfect auxiliary"
        elif w in PREPOSITIONS:
            reason = "preposition"
        elif w in INTENSIFIERS and prev != "how" and not (w == "too" and i and nxt is None):       # me too: also
            reason = "intensifier (non-manual)"
        elif (w in CONJ_DROP and not (w == "that" and nxt in COPULA)) or w in FILLERS or (w in SIGNED_OR_DROPPED and w not in words):
            reason = "function word"
        if reason:
            dropped.append({"word": t["text"], "reason": reason})
            continue

        # possessive/object "her": possessive when a content word follows
        if w == "her":
            sid = "POSS-3" if nxt and nxt not in NEGATORS and nxt not in COPULA else "IX-3"
            kept.append({"gloss": sid, "sign": sid, "src": t["text"], "cat": cats[sid]})
            lemmas.append("her")
            continue

        # names are fingerspelled, but places, holidays, days and titles the lexicon knows are signed
        sid, lemma, _ = lookup(w)
        if t["proper"] and cats.get(sid) not in {"proper", "time"} and lemma not in vocabulary["capital"]:
            sid, lemma = None, w
        # months are spelled in short; "march" and "may" are months only when written like one
        short = vocabulary["spelled"].get(w)
        if short and (t["proper"] or w not in {"march", "may"} or (nxt or "").isdigit()):
            sid, lemma = None, w
            kept.append({"gloss": f"fs-{short}", "fs": short, "src": t["text"], "cat": "fs"})
            lemmas.append(lemma)
            continue
        lemmas.append(lemma)
        if sid:
            kept.append({"gloss": display_gloss(sid), "sign": sid, "src": t["text"], "cat": cats.get(sid, "")})
        elif w.isdigit():
            head = [w[:2]] if len(w) == 4 and w[0] == "1" and w[:2] in words else []         # 1969: 19, 6, 9
            for d in head + list(w[2 * len(head):]):
                ds = words.get(d)
                kept.append({"gloss": ds, "sign": ds, "src": d, "cat": "num"})
        elif w in DEMONSTRATIVE:
            kept.append({"gloss": "IX-3", "sign": "IX-3", "src": t["text"], "cat": "pron"})
        elif w.startswith("un") and len(w) > 6 and not t["proper"] and cats.get(opposite := lookup(w[2:])[0]) in {"adj", "verb", "adv"}:
            kept.append({"gloss": "NOT", "sign": "NOT", "src": t["text"], "cat": "neg"})         # unclear: not clear
            kept.append({"gloss": display_gloss(opposite), "sign": opposite, "src": t["text"], "cat": cats[opposite]})
        else:
            word = t["text"] if t["proper"] or w == "left-side" else lemma
            kept.append({"gloss": f"fs-{word.upper()}", "fs": word.upper(), "src": t["text"], "cat": "fs"})
    return kept, dropped, lemmas


def _time_phrases(kept: list[dict]) -> list[dict]:
    """The time signs with the words that belong to them: every morning, last night.
    After a preposition (until night) they stay where they are."""
    move = set()
    for i, g in enumerate(kept):
        if g["cat"] == "time":
            a = i
            while a and (kept[a - 1]["gloss"] in {"EVERY", "LAST", "NEXT", "ALL"} or kept[a - 1]["cat"] == "num"):
                a -= 1
            if not a or kept[a - 1]["gloss"] not in {"UNTIL", "BEFORE", "AFTER", "SINCE", "FROM", "BETWEEN", "DURING", "THAN"}:
                move.update(range(a, i + 1))
    return [kept[i] for i in sorted(move)]


def _reorder(kept: list[dict], info: dict, wh_final: bool, mark_tense: bool):
    """Stage 7 for one clause: time-first, tense marking, WH-final."""
    time_signs = _time_phrases(kept)
    wh_signs = [g for g in kept if g["cat"] == "wh"] if wh_final else []
    moved = {id(g) for g in time_signs + wh_signs}
    core = [g for g in kept if id(g) not in moved]
    rules, tense_marker = [], []
    if time_signs:
        rules.append("time-first: " + " ".join(g["gloss"] for g in time_signs) + " moved to front")
    if mark_tense and core and not any(g["cat"] == "tense" for g in kept):
        if info["tense"] == "past":
            core.append({"gloss": "FINISH", "sign": "FINISH", "src": "(past)", "cat": "tense"})
            rules.append("past tense with no time sign: FINISH appended")
        elif info["tense"] == "future":
            tense_marker = [{"gloss": "FUTURE", "sign": "FUTURE", "src": "(future)", "cat": "tense"}]
            rules.append("future tense with no time sign: FUTURE placed first")
    if wh_signs:
        rules.append("wh-final: " + " ".join(g["gloss"] for g in wh_signs) + " moved to end")
    return tense_marker + time_signs + core + wh_signs, rules


def translate_sentence(raw: str) -> dict:
    expanded = expand_contractions(expand_symbols(raw))
    # clauses are reordered independently ("Thank you, see you tomorrow" must
    # not front TOMORROW before THANK-YOU)
    clause_texts = [c for c in re.split(r"[,;:]", expanded) if re.search(r"\w", c)]
    if len(clause_texts) > 1:
        clause_texts = [c for c in clause_texts if c.strip(" .!?").lower() not in FILLER_CLAUSES] or clause_texts
    clause_toks = [merge_phrases(mark_senses(tokenise(c))) for c in clause_texts]
    all_toks = [t for ct in clause_toks for t in ct]
    info = analyse(raw, all_toks)

    trace = {"input": raw, "expanded": expanded, "tokens": [t["text"] for t in all_toks],
             "lemmas": [], "dropped": [], "rules": [], "clauses": len(clause_toks)}
    # Tense is marked lexically once per sentence, and only when no time sign
    # (YESTERDAY, TOMORROW...) already carries it: FUTURE on the first future
    # clause, FINISH on the last past clause.
    clause_info = [analyse(clause_texts[k], toks) for k, toks in enumerate(clause_toks)]
    clause_kept = [_filter_and_gloss(toks, ci) for toks, ci in zip(clause_toks, clause_info)]
    has_time = any(g["cat"] == "time" for kept, _, _ in clause_kept for g in kept)
    past_k = [k for k, ci in enumerate(clause_info) if ci["tense"] == "past"]
    fut_k = [k for k, ci in enumerate(clause_info) if ci["tense"] == "future"]
    mark_at = set() if has_time else {past_k[-1]} if past_k else {fut_k[0]} if fut_k else set()
    gloss, nmm = [], []
    for k, toks in enumerate(clause_toks):
        cinfo = clause_info[k]
        kept, dropped, lemmas = clause_kept[k]
        is_question_clause = (
            (info["type"] == "wh" and any(g["cat"] == "wh" for g in kept))
            or (info["type"] == "yn" and k == len(clause_toks) - 1)
        )
        cg, rules = _reorder(kept, cinfo, wh_final=info["type"] == "wh" and is_question_clause, mark_tense=k in mark_at)
        trace["lemmas"] += lemmas
        trace["dropped"] += dropped
        trace["rules"] += rules
        base = len(gloss)
        gloss += cg
        if cg and is_question_clause:
            nmm.append({"type": info["type"], "from": base, "to": len(gloss) - 1})
        neg_at = next((i for i, g in enumerate(cg) if g["cat"] == "neg"), None)
        if neg_at is not None:
            nmm.append({"type": "neg", "from": base + neg_at, "to": len(gloss) - 1})
    return {
        "english": raw,
        "type": info["type"],
        "tense": info["tense"],
        "negated": info["negated"],
        "gloss": [g["gloss"] for g in gloss],
        "tokens": gloss,
        "nmm": nmm,
        "trace": trace,
    }


def translate(text: str) -> dict:
    """English text -> {sentences: [...], plan: {items, nmm}} for the avatar."""
    sentences = [translate_sentence(s) for s in normalise(text)]
    items, nmm = [], []
    for k, s in enumerate(sentences):
        if k:
            items.append({"kind": "pause", "gloss": "//"})
        base = len(items)
        for g in s["tokens"]:
            if "fs" in g:
                items.append({"kind": "fs", "word": g["fs"], "gloss": g["gloss"], "sentence": k})
            else:
                items.append({"kind": "sign", "id": g["sign"], "gloss": g["gloss"], "sentence": k})
        for span in s["nmm"]:
            nmm.append({"type": span["type"], "from": base + span["from"], "to": base + span["to"]})
    signed = sum(1 for i in items if i["kind"] == "sign")
    spelled = sum(1 for i in items if i["kind"] == "fs")
    return {
        "text": text,
        "sentences": sentences,
        "plan": {"items": items, "nmm": nmm},
        "stats": {"signs": signed, "fingerspelled": spelled,
                  "coverage": round(signed / (signed + spelled), 3) if signed + spelled else 1.0},
    }
