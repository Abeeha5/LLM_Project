# a3_mbr.py -- MBR selection + BERTScore (official config: mmBERT-base, layer 17, idf off, no rescale)
import os, re, json, glob, unicodedata, hashlib
import numpy as np, pandas as pd, torch

TRACKS = ["en", "msa", "arz", "ajp"]

# ------------------------------------------------------------------ A1 normaliser (textutils.py)
_AR_DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_ALEF = re.compile(r"[آأإٱ]")
def normalize(text, lang):
    text = unicodedata.normalize("NFKC", str(text or ""))
    if lang != "en":
        text = _AR_DIAC.sub("", text).replace("ـ", "")
        text = _ALEF.sub("ا", text).replace("ى", "ي")
    return text.lower()

def latin_share(t):
    ar = sum(1 for c in str(t) if "؀" <= c <= "ۿ" and c.isalpha())
    la = sum(1 for c in str(t) if c.isascii() and c.isalpha())
    return la / (ar + la) if ar + la else 0.0

# ------------------------------------------------------------------ junk filter (fp16 overflow, script switching)
_FOREIGN = re.compile(r"[一-鿿぀-ヿЀ-ӿ가-힯฀-๿֐-׿ऀ-ॿ]")
def is_junk(s, track):
    s = str(s or "").strip()
    if len(s) < 3 or len(set(s.replace(" ", ""))) <= 3: return True
    if len(_FOREIGN.findall(s)) > 2: return True
    if track != "en" and latin_share(s) > 0.5: return True
    return False

# ------------------------------------------------------------------ data
def read_table(p):
    p = glob.glob(p, recursive=True)[0]
    if p.endswith(".parquet"): return pd.read_parquet(p)
    return pd.read_json(p, lines=p.endswith(".jsonl"), dtype={"id": str})

def read_jsonl(p):
    return [json.loads(l) for l in open(glob.glob(p, recursive=True)[0], encoding="utf-8")]

PRED_KEYS = ("prediction", "pred", "answer_pred", "generated", "output", "answer", "text")
def pred_text(rec):
    for k in PRED_KEYS:
        if k in rec and isinstance(rec[k], str): return rec[k]
    raise KeyError(f"no prediction field in {list(rec)}")

# ------------------------------------------------------------------ retrieval (A1 floor_nn settings)
def build_retriever(train_df, lang, exclude_ids=()):
    from sklearn.feature_extraction.text import TfidfVectorizer
    pool = train_df[~train_df["id"].astype(str).isin(set(exclude_ids))]
    if lang == "msa":   # A1: drop the 24 untranslated MSA answers
        pool = pool[pool["answer"].map(latin_share) <= 0.5]
    pool = pool.reset_index(drop=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                          preprocessor=lambda s: normalize(s, lang))
    X = vec.fit_transform(pool["question"].tolist())
    return vec, X, pool

def retrieve(vec, X, pool, questions, k):
    Q = vec.transform(questions)
    out = []
    for i in range(Q.shape[0]):
        sims = (X @ Q[i].T).toarray().ravel()
        order = np.argsort(-sims, kind="stable")      # ties -> lower train index (A1)
        ans, seen = [], set()
        for j in order:
            a = pool["answer"].iat[j]
            if a not in seen: ans.append(a); seen.add(a)
            if len(ans) == k: break
        out.append(ans)
    return out

# ------------------------------------------------------------------ BERTScore
class Scorer:
    def __init__(self, name="jhu-clsp/mmBERT-base", revision=None, layer=17, variant="norm", device="cuda", bs=128):
        from transformers import AutoTokenizer, AutoModel
        kw = {"revision": revision} if revision else {}
        try:
            self.tok = AutoTokenizer.from_pretrained(name, **kw); self.model = AutoModel.from_pretrained(name, **kw)
            self.revision = revision
        except Exception as e:
            print("revision pin failed, using main:", repr(e)[:120])
            self.tok = AutoTokenizer.from_pretrained(name); self.model = AutoModel.from_pretrained(name)
            self.revision = "main"
        self.model.eval().to(device).float()
        self.layer, self.variant, self.device, self.bs = layer, variant, device, bs
        self.special = [i for i in (self.tok.cls_token_id, self.tok.sep_token_id) if i is not None]
        print("scorer:", name, "rev", self.revision, "layer", layer, "variant", variant, "zeroed ids", self.special)

    @torch.no_grad()
    def embed(self, texts):
        out = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            enc = self.tok([texts[i] if texts[i] else " " for i in idx], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            o = self.model(**enc, output_hidden_states=True)
            h = o.hidden_states[self.layer]
            if self.variant == "norm":
                fn = getattr(self.model, "final_norm", None) or getattr(self.model, "norm", None)
                if fn is not None: h = fn(h)
            h = torch.nn.functional.normalize(h.float(), dim=-1)
            m = enc["attention_mask"].bool()
            for sid in self.special: m &= enc["input_ids"] != sid
            for r, i in enumerate(idx):
                out[i] = h[r][m[r]] if texts[i] else h[r][:0]
        return out

def f1_pair(a, b):
    if len(a) == 0 or len(b) == 0: return 0.0
    s = a @ b.T
    P, R = s.max(1).values.mean().item(), s.max(0).values.mean().item()
    return 2 * P * R / (P + R) if P + R > 0 else 0.0

def f1_matrix(embs):
    """K x K BERTScore F1, entry [a,b] = F1(candidate a vs reference b)."""
    K = len(embs); L = max(1, max(len(e) for e in embs)); d = embs[0].shape[-1] if K else 1
    E = torch.zeros(K, L, d, device=embs[0].device); M = torch.zeros(K, L, dtype=torch.bool, device=E.device)
    for i, e in enumerate(embs): E[i, :len(e)] = e; M[i, :len(e)] = True
    S = torch.einsum("ald,bmd->ablm", E, E).masked_fill(~M[None, :, None, :], -1e4)
    best = S.max(-1).values                                   # [a,b,l]
    n = M.sum(-1).clamp(min=1).float()
    P = (best * M[:, None, :]).sum(-1) / n[:, None]           # precision of a against b
    R = P.T
    F = torch.where(P + R > 0, 2 * P * R / (P + R), torch.zeros_like(P))
    empty = M.sum(-1) == 0
    F[empty, :] = 0; F[:, empty] = 0
    return F.cpu().numpy()

def score_pairs(scorer, cands, refs):
    E = scorer.embed(list(cands) + list(refs)); n = len(cands)
    return np.array([f1_pair(E[i], E[n + i]) for i in range(n)])

# ------------------------------------------------------------------ pools
def build_pool(rec, greedy, retrieved, track):
    """Candidate list with type tags. Junk generated candidates are dropped."""
    items = []
    for s in rec["samples"]:
        if not is_junk(s, track): items.append(("S", s))
    if rec.get("beam") and not is_junk(rec["beam"], track): items.append(("B", rec["beam"]))
    items.append(("G", greedy))                                # A2 greedy (fp32-fixed)
    for r, a in enumerate(retrieved): items.append((f"R{r+1}", a))
    return items

# ------------------------------------------------------------------ selection variants
def variants():
    V = {"A2 greedy (LoRA)": None, "beam-4": None, "retrieval top-1": None}
    for name, sup, kret in [("MBR S", "S", 0), ("MBR S+B", "SB", 0), ("MBR S+B+G", "SBG", 0),
                            ("MBR S+B+G +R1", "SBG", 1), ("MBR S+B+G +R2", "SBG", 2), ("MBR S+B+G +R4", "SBG", 4),
                            ("MBR S+B +R4", "SB", 4)]:
        V[name] = (sup, kret)
    return V

def select(types, F, spec):
    """Return index into pool. spec=(support types, n retrieved allowed as candidates)."""
    sup_types, k = spec
    sup = [i for i, t in enumerate(types) if t[0] in sup_types]
    gi = types.index("G")
    if len(sup) < 2: return gi
    cand = sup + [i for i, t in enumerate(types) if t[0] == "R" and int(t[1:]) <= k]
    best, bu = gi, -1
    for c in cand:
        others = [s for s in sup if s != c]
        u = F[c, others].mean()
        if u > bu: bu, best = u, c
    return best

def pick(types, F, name, spec):
    if name == "A2 greedy (LoRA)": return types.index("G")
    if name == "beam-4": return types.index("B") if "B" in types else types.index("G")
    if name == "retrieval top-1": return types.index("R1")
    return select(types, F, spec)

def bootstrap(a, b, n=10000, seed=13):
    rng = np.random.default_rng(seed); d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(d), size=(n, len(d))); m = d[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5]); p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return d.mean(), lo, hi, min(p, 1.0)
