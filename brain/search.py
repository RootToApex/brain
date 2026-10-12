"""BM25 검색 (한글 bigram 토큰화, 최근 문서 가중)."""
import json
import math
import os
import time
from collections import Counter

from . import DATA, load_config, short
from .embed import rrf
from .text import tokenize

K1, B = 1.5, 0.75


def load_chunks():
    p = os.path.join(DATA, "chunks.jsonl")
    if not os.path.exists(p):
        raise SystemExit("data/chunks.jsonl 없음 — 먼저 `brain index`")
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def bm25_rank(query, docs_tokens):
    """docs_tokens: list[list[str]] → [(점수, idx)] 내림차순(0점 제외)."""
    q = list(dict.fromkeys(tokenize(query)))
    n = len(docs_tokens)
    if not n or not q:
        return []
    tfs = [Counter(t) for t in docs_tokens]
    avg = sum(len(t) for t in docs_tokens) / n or 1
    df = Counter()
    for tf in tfs:
        for w in q:
            if w in tf:
                df[w] += 1
    res = []
    for i, tf in enumerate(tfs):
        dl = len(docs_tokens[i])
        s = 0.0
        for w in q:
            f = tf.get(w, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avg))
        if s > 0:
            res.append((s, i))
    res.sort(key=lambda x: -x[0])
    return res


def _vec_ranked(query, pool, cfg, store, qvec):
    """[(코사인, pool_idx)] 또는 None(임베딩 없음/쿼리 임베딩 실패)."""
    from .embed import embed_text, load_store, query_vector, text_hash, vec_rank
    store = store or load_store()
    if not store:
        return None
    qv = qvec or query_vector(query, cfg)
    if not qv:
        return None
    hs = [(i, text_hash(embed_text(c, cfg))) for i, c in enumerate(pool)]
    return vec_rank(qv, store, hs, cfg.get("embed", {}).get("topn", 100)) or None


def axis_ok(axis, want):
    return not want or axis == want or axis.startswith(want + ":")


def search(query, k=8, axis=None, per_file=2, chunks=None, cfg=None, now=None,
           mode="hybrid", store=None, qvec=None, weights=None):
    """mode: bm25 | vec | hybrid. 임베딩이 없거나 실패하면 조용히 bm25 로 폴백(절대 안 깨짐).
    store/qvec 는 테스트용 주입."""
    cfg = cfg or load_config()
    chunks = chunks if chunks is not None else load_chunks()
    pool = [c for c in chunks if axis_ok(c["axis"], axis)]
    # 제목(heading)·경로도 검색 대상에 넣는다(heading 은 2배)
    toks = [tokenize(c["heading"] + " " + c["heading"] + " " + os.path.basename(c["path"])
                     + " " + c["text"]) for c in pool]
    now = now or time.time()
    win = cfg["recency_days"] * 86400
    scored = []
    for s, i in bm25_rank(query, toks):
        if now - pool[i]["mtime"] <= win:
            s *= 1 + cfg["recency_boost"]
        scored.append((s, i))
    scored.sort(key=lambda x: -x[0])
    via = "bm25"
    if mode in ("vec", "hybrid"):
        try:
            vr = _vec_ranked(query, pool, cfg, store, qvec)
        except Exception:
            vr = None
        if vr:
            via = mode
            if mode == "vec":
                scored = vr
            else:
                topn = cfg.get("embed", {}).get("topn", 100)
                fused = rrf([[i for _, i in scored[:topn]], [i for _, i in vr[:topn]]],
                            cfg.get("embed", {}).get("rrf_k", 60),
                            weights or cfg.get("embed", {}).get("weights", [1, 1]))
                scored = fused
    # 복사본(내용 해시 동일)은 한 칸으로 접고 가장 최신 것만 보인다
    from .embed import content_key
    groups, order = {}, []
    for s_, i in scored:
        key = content_key(pool[i])
        if key not in groups:
            groups[key] = [s_, i, 0]
            order.append(key)
        else:
            g = groups[key]
            g[2] += 1
            if pool[i]["mtime"] > pool[g[1]]["mtime"]:
                g[1] = i
    out, cnt = [], Counter()
    for key in order:
        s_, i, extra = groups[key]
        c = pool[i]
        if cnt[c["path"]] >= per_file:
            continue
        cnt[c["path"]] += 1
        out.append(dict(c, score=s_, via=via, dups=extra, key=key))
        if len(out) >= k:
            break
    return out


def excerpt(text, n=60):
    if text.startswith("---"):
        from .text import parse_frontmatter
        d = parse_frontmatter(text)[0].get("description")
        if d:
            return d[:n]
    for ln in text.split("\n"):
        t = ln.strip()
        if t.startswith(("name:", "metadata:", "type:", "node_type:")):
            continue
        if t and not t.startswith(("---", "#")) and len(t) > 3:
            return t[:n]
    return text.strip().replace("\n", " ")[:n]


def index_time():
    """문서 색인 시각(index.json generated) — 결과가 얼마나 낡았는지 보이게."""
    try:
        with open(os.path.join(DATA, "index.json"), encoding="utf-8") as f:
            g = json.load(f).get("generated")
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(g)) if g else None
    except (OSError, ValueError):
        return None


def fmt(r):
    if r["path"].startswith("rec:"):
        n = r.get("record") or {}
        return "기록 %s %s [%s·%s]  %.2f  로컬 원본(갱신 %s) · bin/brain-rec show %s  — %s" % (
            n.get("db", ""), r["heading"], n.get("status") or "-", n.get("axis") or "-", r["score"],
            (r.get("indexed_at") or "?")[:16], n.get("id", ""), excerpt(r["text"], 80))
    more = "  (+%d곳)" % r["dups"] if r.get("dups") else ""
    return "%s:%d-%d  [%s]  %.2f  %s%s" % (short(r["path"]), r["start"], r["end"],
                                          r["heading"], r["score"], excerpt(r["text"]), more)
