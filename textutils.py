"""
textutils.py
Language aware text helpers shared by the EDA and (later) the baselines.

Everything here is deliberately dependency free so the same tokenisation is
used in EDA, Baseline A features and our own lexical scoring. Keeping one
definition of a "token" avoids numbers that disagree between assignments.

Varieties
    en   English
    msa  Modern Standard Arabic
    arz  Egyptian Arabic
    ajp  Levantine Arabic
"""
import re
import unicodedata
from collections import Counter

ARABIC_VARIETIES = {"msa", "arz", "ajp"}

# ---------------------------------------------------------------- normalisation
_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF = re.compile(r"[آأإٱ]")  # آ أ إ ٱ  -> ا


def normalize(text, lang):
    """Light normalisation. English is lowercased. Arabic gets the standard
    orthographic folding used in Arabic NLP (diacritics, tatweel, alef forms,
    alef maqsura). Ta marbuta is kept because folding it changes meaning more
    often than it fixes spelling noise."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    if lang in ARABIC_VARIETIES:
        text = _AR_DIACRITICS.sub("", text).replace(_TATWEEL, "")
        text = _ALEF.sub("ا", text).replace("ى", "ي")  # ى -> ي
        # Latin words inside Arabic text (brand names etc.) are lowercased too
        text = text.lower()
    else:
        text = text.lower()
    return text


_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text, lang):
    """Word tokens after normalisation. \\w covers Arabic letters and digits.
    Arabic clitics (wa-, al-, bi-) stay attached, which is fine for counting
    but means Arabic type counts are inflated relative to English. The EDA
    reports this explicitly instead of hiding it."""
    return _TOKEN.findall(normalize(text, lang))


_SENT = re.compile(r"[.!?؟۔]+(?:\s|$)")  # . ! ? ؟ ۔


def n_sentences(text):
    text = str(text or "").strip()
    if not text:
        return 0
    parts = [p for p in _SENT.split(text) if p.strip()]
    return max(1, len(parts))


# ---------------------------------------------------------------- script profile
def script_profile(text):
    """Counts of Arabic letters, Latin letters and digits in the raw string."""
    ar = lat = dig = 0
    for ch in str(text or ""):
        cp = ord(ch)
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFEFF:
            if ch.isalpha():
                ar += 1
            elif ch.isdigit():
                dig += 1
        elif ch.isascii() and ch.isalpha():
            lat += 1
        elif ch.isdigit():
            dig += 1
    return ar, lat, dig


def latin_share(text):
    ar, lat, _ = script_profile(text)
    return lat / (ar + lat) if (ar + lat) else 0.0


# ---------------------------------------------------------------- stop words
# Small hand lists. They are only used to separate content words from function
# words in the overlap and new-entity features, not for any filtering of data.
EN_STOP = set("""
a an the and or but if of to in on at by for with from as is are was were be been being
this that these those it its they them their there here what which who whom whose when
where why how do does did can could would should may might will shall not no yes
i you he she we his her our your my me him us than then so such also very more most
some any all each both other into about over under up down out off again further
image picture photo shown seen visible depicted displayed scene appears appear likely
""".split())

AR_STOP = set("""
في من على الى إلى عن مع هذا هذه ذلك تلك هو هي هم هن انت أنت انا أنا نحن ما ماذا هل
كيف لماذا اين أين متى اي أي التي الذي الذين و او أو ثم قد لا لم لن ان أن إن كان كانت
يكون تكون كل بعض عند بين حول فوق تحت بها به لها له فيها فيه منها منه الصوره الصورة
شو ايش ليش وين مين هيدا هيدي هاد هاي يلي اللي ده دي دا ايه إيه ازاي فين امتى ليه
""".split())


def stopwords(lang):
    return EN_STOP if lang == "en" else {normalize(w, lang) for w in AR_STOP}


def content_tokens(text, lang):
    sw = stopwords(lang)
    return [t for t in tokenize(text, lang) if t not in sw and not t.isdigit()]


# ---------------------------------------------------------------- question type
# Question type is read from the ENGLISH version of each item (same id in every
# variety), which is far more reliable than keyword spotting in dialects where
# the wh-word can sit at the end of the sentence (Egyptian "...ده ايه؟").
_EN_QTYPES = [
    ("how many", r"^\W*how (many|much)\b"),
    ("what", r"^\W*what\b"),
    ("which", r"^\W*which\b"),
    ("how", r"^\W*how\b"),
    ("why", r"^\W*why\b"),
    ("where", r"^\W*where\b"),
    ("who", r"^\W*(who|whom|whose)\b"),
    ("when", r"^\W*when\b"),
    ("yes/no", r"^\W*(is|are|was|were|do|does|did|can|could|would|will|has|have|should)\b"),
]
_EN_QTYPES = [(n, re.compile(p, re.I)) for n, p in _EN_QTYPES]
_EN_ANYWH = re.compile(r"\b(what|which|how|why|where|who|whom|whose|when)\b", re.I)


def question_type_en(q):
    q = str(q or "").strip()
    for name, pat in _EN_QTYPES:
        if pat.search(q):
            return name
    # embedded question such as "In this image, what ..." or "Based on X, which ..."
    m = _EN_ANYWH.search(q)
    if m:
        w = m.group(1).lower()
        if w in ("whom", "whose"):
            w = "who"
        if w == "how" and re.search(r"\bhow (many|much)\b", q, re.I):
            return "how many"
        return w
    return "other"


# Arabic interrogatives (MSA, Egyptian, Levantine). Used only to check how often
# a dialect question still carries a recognisable wh-word.
AR_WH = {
    "what": ["ما", "ماذا", "ماهو", "ماهي", "شو", "ايش", "ايه", "إيه", "اية"],
    "which": ["اي", "أي", "أية", "اية", "انهي", "إنهي", "انهو"],
    "how": ["كيف", "ازاي", "إزاي", "كيفية"],
    "why": ["لماذا", "ليش", "ليه", "لم"],
    "where": ["اين", "أين", "وين", "فين"],
    "who": ["من", "مين"],
    "when": ["متى", "امتى", "إمتى", "ايمتى", "إيمتى"],
    "how many": ["كم", "قديش", "قداش"],
    "yes/no": ["هل"],
}
_AR_WH_FLAT = {}
for k, ws in AR_WH.items():
    for w in ws:
        _AR_WH_FLAT.setdefault(normalize(w, "msa"), k)


def has_arabic_wh(q, lang):
    toks = tokenize(q, lang)
    for i, t in enumerate(toks):
        k = _AR_WH_FLAT.get(t)
        if k is None:
            continue
        if t in ("من", "ما", "لم") and i > 0:  # also mean from / not, so only trust them at the start
            continue
        return True
    return False


# ---------------------------------------------------------------- cue lexicons (English pivot)
DEIXIS = re.compile(
    r"\b(in|on|from|of) (the|this) (image|picture|photo|photograph|scene)\b|"
    r"\b(shown|depicted|pictured|visible|displayed|seen|featured)\b|"
    r"\bthis (image|picture|photo|scene)\b|\b(in|on) the (background|foreground)\b",
    re.I,
)
HEDGE = re.compile(
    r"\b(likely|possibly|probably|perhaps|maybe|might|may|could|appears?|seems?|suggests?|"
    r"suggesting|indicat(e|es|ing)|presumably|typically|often|usually|generally)\b",
    re.I,
)

COUNTRIES = {
    "Algeria": ["algeria", "algerian"], "Bahrain": ["bahrain", "bahraini"],
    "Egypt": ["egypt", "egyptian"], "Iraq": ["iraq", "iraqi"], "Jordan": ["jordan", "jordanian"],
    "Kuwait": ["kuwait", "kuwaiti"], "Lebanon": ["lebanon", "lebanese"], "Libya": ["libya", "libyan"],
    "Morocco": ["morocco", "moroccan"], "Oman": ["oman", "omani"],
    "Palestine": ["palestine", "palestinian"], "Qatar": ["qatar", "qatari"],
    "Saudi Arabia": ["saudi"], "Sudan": ["sudan", "sudanese"], "Syria": ["syria", "syrian"],
    "Tunisia": ["tunisia", "tunisian"], "UAE": ["uae", "emirati", "emirates"],
    "Yemen": ["yemen", "yemeni"],
}
_COUNTRY_RE = re.compile(r"\b(" + "|".join(sorted({w for v in COUNTRIES.values() for w in v}, key=len, reverse=True)) + r")\b", re.I)


def mentions_country(text):
    return bool(_COUNTRY_RE.search(str(text or "")))


_WORD = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|[^\sA-Za-z]")
_CONNECT = {"of", "al", "el", "the", "de", "bin", "ibn", "and"}
_NOT_NAMES = {"I", "The", "This", "These", "That", "A", "An", "It", "In", "On", "Its"}


def proper_noun_spans(text):
    """Very light English proper noun spotter. Runs of capitalised words that
    are not sentence initial (connectors like 'of' or 'al' may sit inside a
    run). Imperfect, but transparent and good enough to compare groups
    (categories, varieties) against each other."""
    spans, cur = set(), []
    sent_start = True
    for tok in _WORD.findall(str(text or "")):
        if tok[0].isalpha():
            if tok[0].isupper() and not sent_start and tok not in _NOT_NAMES:
                cur.append(tok)
            elif cur and tok.lower() in _CONNECT:
                cur.append(tok)
            else:
                if cur:
                    while cur and cur[-1].lower() in _CONNECT:
                        cur.pop()
                    if cur:
                        spans.add(" ".join(cur).lower())
                    cur = []
            sent_start = False
        else:
            if cur:
                while cur and cur[-1].lower() in _CONNECT:
                    cur.pop()
                if cur:
                    spans.add(" ".join(cur).lower())
                cur = []
            if tok in ".!?":
                sent_start = True
    if cur:
        while cur and cur[-1].lower() in _CONNECT:
            cur.pop()
        if cur:
            spans.add(" ".join(cur).lower())
    return spans


def new_entities(question_en, answer_en):
    """Proper noun spans in the answer that do not appear in the question.
    A rough proxy for 'the model has to supply a culture specific name'."""
    q = str(question_en or "").lower()
    return {s for s in proper_noun_spans(answer_en) if s not in q}


# ---------------------------------------------------------------- lexical diversity
def mtld(tokens, threshold=0.72):
    """Measure of Textual Lexical Diversity (McCarthy and Jarvis 2010),
    bidirectional average. Robust to text length unlike raw TTR."""
    def one_pass(seq):
        factors, types, count = 0.0, set(), 0
        for t in seq:
            count += 1
            types.add(t)
            if len(types) / count <= threshold:
                factors += 1
                types, count = set(), 0
        if count:
            ttr = len(types) / count
            factors += (1 - ttr) / (1 - threshold) if ttr != 1 else 0
        return len(seq) / factors if factors else float("nan")

    if len(tokens) < 50:
        return float("nan")
    return (one_pass(tokens) + one_pass(tokens[::-1])) / 2


# ---------------------------------------------------------------- lexical scores
def token_f1(pred, gold, lang):
    p, g = tokenize(pred, lang), tokenize(gold, lang)
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _lcs(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred, gold, lang):
    """ROUGE-L F1 on our own tokens. We do NOT use the rouge-score package
    defaults because its tokenizer drops every non Latin character, which
    silently gives 0 for all Arabic text."""
    p, g = tokenize(pred, lang), tokenize(gold, lang)
    if not p or not g:
        return 0.0
    l = _lcs(p, g)
    if l == 0:
        return 0.0
    prec, rec = l / len(p), l / len(g)
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------- question intent (English pivot)
# 99% of English questions start with "what", so the wh-word says almost
# nothing. The intent of the FIRST clause is far more informative about the
# kind of answer that is expected. Rules are checked in order, first hit wins.
_INTENTS = [
    ("type or kind", r"^\W*what (type|types|kind|kinds|sort|sorts) of\b"),
    ("identify entity", r"\bname\b|^\W*(which|where|who)\b|^\W*what (city|cities|airline|organi[sz]ation|company|brand|team|"
                        r"club|landmark|monument|building|tower|structure|site|historical site|ancient site|mosque|church|"
                        r"temple|museum|dish|food|drink|beverage|flag|flags|country|place|location|institution|university|"
                        r"hotel|stadium|stadiums|bank|logo|national symbol|iconic)\b"),
    ("event or activity", r"\b(event|events|activity|activities|happening|occasion|celebrat\w*|ceremony|ritual|"
                          r"performing|doing|taking place|game|match)\b"),
    ("significance or meaning", r"\b(significance|significant|signif\w*|symboli\w*|symbol|represent\w*|meaning|"
                                r"importance|important|reflect\w*|convey\w*)\b"),
    ("purpose or inference", r"\b(purpose|function|used for|role|likely|might|inferred|infer|suggest\w*|why|how)\b"),
    ("describe features", r"\b(features?|elements?|characteristics|details?|style|design|look like|visible|displayed|"
                          r"items|ingredients|materials|colou?rs?|shown|depicted)\b"),
]
_INTENTS = [(n, re.compile(p, re.I)) for n, p in _INTENTS]
_COMPOUND = re.compile(r",\s*and\s+(what|how|why|which|where|who|whom|whose|when|is|are|does|do|can|could)\b|"
                       r"\band (what|how|why|which|where|who|whose)\b", re.I)


def question_intent_en(q):
    first = re.split(r",\s*and\b|\band (?=what|how|why|which|where|who)", str(q or ""), maxsplit=1, flags=re.I)[0]
    for name, pat in _INTENTS:
        if pat.search(first):
            return name
    return "other"


def is_compound_question(q):
    return bool(_COMPOUND.search(str(q or "")))


# space before punctuation, a typical machine translation / detokenisation artifact
SPACE_PUNCT = re.compile(r"\s[،,.؟?!:؛;]")
