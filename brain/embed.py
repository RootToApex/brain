"""로컬 임베딩(ollama bge-m3, 1024차원) — 표준 라이브러리만. numpy 가 있으면 검색에만 가속용으로 쓴다.

저장: data/vectors.f32 (L2 정규화 float32 행렬, 행 순서 = vectors_meta.json 의 hashes)
      data/vectors_meta.json {model, dim, ids[], hashes[]}
증분: 임베딩 대상 텍스트의 sha1 이 같으면 재계산하지 않는다.
검색 쪽은 절대 예외를 던지지 않는다(실패하면 None/빈 결과 → 호출부가 BM25 로 폴백).
"""
import hashlib
import json
import math
import os
import time
import urllib.request
from array import array
from operator import mul

from . import DATA, load_config
from .text import parse_frontmatter

VEC_PATH = os.path.join(DATA, "vectors.f32")
META_PATH = os.path.join(DATA, "vectors_meta.json")


def _opt(cfg, key, default):
    return (cfg or {}).get("embed", {}).get(key, default)


def chunk_id(c):
    return "%s:%d-%d" % (c["path"], c["start"], c["end"])


def embed_text(c, cfg=None):
    """임베딩 입력: 제목 + 파일명 + 본문(앞 max_chars 자)."""
    mx = _opt(cfg, "max_chars", 2000)
    return (c["heading"] + "\n" + os.path.basename(c["path"]) + "\n" + clean_body(c["text"]))[:mx]


def clean_body(text):
    """frontmatter 키 줄(name/metadata/...)은 빼고 description 문장만 맨 앞에 둔다."""
    if not text.startswith("---"):
        return text
    fm, start = parse_frontmatter(text)
    if not start:
        return text
    body = "\n".join(text.split("\n")[start:]).strip()
    d = fm.get("description", "")
    return (d + "\n" + body) if d else body


def content_key(c):
    """복사본 판별용 — frontmatter 의 세션 ID·수정시각 등을 뺀 description+본문 해시."""
    return text_hash(clean_body(c["text"]).strip())


def text_hash(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def normalize(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def ollama_embed(texts, cfg=None, timeout=None):
    """ollama /api/embed 호출 → 정규화된 벡터 리스트. 실패 시 예외."""
    url = _opt(cfg, "url", "http://localhost:11434") + "/api/embed"
    body = json.dumps({"model": _opt(cfg, "model", "bge-m3"), "input": texts,
                       "keep_alive": _opt(cfg, "keep_alive", "30m")}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout or _opt(cfg, "timeout_sec", 120)) as r:
        out = json.loads(r.read())["embeddings"]
    if len(out) != len(texts):
        raise RuntimeError("임베딩 개수 불일치")
    return [normalize(v) for v in out]


def load_store(vec_path=None, meta_path=None):
    """→ {model, dim, ids, hashes, vecs(array f)} 또는 None(없음·깨짐). 락 없이 읽어도 안전:
    meta 가 가리키는 벡터 파일(토큰 이름)만 읽고 길이가 안 맞으면 None."""
    vec_path, meta_path = vec_path or VEC_PATH, meta_path or META_PATH
    try:
        with open(meta_path, encoding="utf-8") as f:
            m = json.load(f)
        a = array("f")
        with open(m.get("file") and os.path.join(os.path.dirname(vec_path), m["file"]) or vec_path, "rb") as f:
            a.frombytes(f.read())
        if len(a) != len(m["hashes"]) * m["dim"] or len(m["ids"]) != len(m["hashes"]):
            return None
        m["vecs"] = a
        return m
    except Exception:
        return None


def save_store(model, dim, ids, hashes, vecs, vec_path=None, meta_path=None):
    """벡터는 새 이름(vectors.f32.<토큰>)으로 쓰고, meta 를 os.replace 로 마지막에 교체(= 커밋)."""
    import glob
    vec_path, meta_path = vec_path or VEC_PATH, meta_path or META_PATH
    os.makedirs(os.path.dirname(vec_path), exist_ok=True)
    token = "%d-%d" % (os.getpid(), int(time.time() * 1000))
    fname = os.path.basename(vec_path) + "." + token
    with open(os.path.join(os.path.dirname(vec_path), fname), "wb") as f:
        vecs.tofile(f)
    tm = "%s.tmp.%d" % (meta_path, os.getpid())
    with open(tm, "w", encoding="utf-8") as f:
        json.dump({"model": model, "dim": dim, "ids": ids, "hashes": hashes, "file": fname}, f)
    os.replace(tm, meta_path)
    for p in glob.glob(vec_path + ".*") + ([vec_path] if os.path.exists(vec_path) else []):
        if os.path.basename(p) != fname:
            try:
                os.remove(p)
            except OSError:
                pass


def sync(chunks, cfg=None, embed_fn=None, vec_path=None, meta_path=None, batch=16, log=None, text_fn=None):
    """청크 전체에 대해 벡터를 맞춘다(해시 같으면 재사용). embed_fn(texts)->vectors 주입 가능.
    text_fn(chunk)->임베딩 입력 — 대화 조각처럼 문서가 아닌 입력용(기본 embed_text)."""
    cfg = cfg or load_config()
    embed_fn = embed_fn or (lambda ts: ollama_embed(ts, cfg))
    model = _opt(cfg, "model", "bge-m3")
    t0 = time.time()
    old = load_store(vec_path, meta_path)
    cache = {}  # hash -> array 행
    if old and old["model"] == model:
        d = old["dim"]
        for i, h in enumerate(old["hashes"]):
            cache[h] = old["vecs"][i * d:(i + 1) * d]
    ids = [chunk_id(c) for c in chunks]
    texts = [(text_fn or (lambda c: embed_text(c, cfg)))(c) for c in chunks]
    hashes = [text_hash(t) for t in texts]
    need, seen = [], set()
    for t, h in zip(texts, hashes):
        if h not in cache and h not in seen:
            seen.add(h)
            need.append((h, t))
    new = 0
    for i in range(0, len(need), batch):
        part = need[i:i + batch]
        vs = embed_fn([t for _, t in part])
        for (h, _), v in zip(part, vs):
            cache[h] = array("f", v)
            new += 1
        if log and (i // batch) % 25 == 0:
            log("  %d/%d  %.0fs" % (min(i + batch, len(need)), len(need), time.time() - t0))
    dim = len(next(iter(cache.values()))) if cache else 0
    vecs = array("f")
    for h in hashes:
        vecs.extend(cache[h])
    save_store(model, dim, ids, hashes, vecs, vec_path, meta_path)
    return {"chunks": len(chunks), "new": new, "reused": len(chunks) - new, "dim": dim,
            "sec": time.time() - t0}


def vec_rank(qv, store, hashes_wanted, topn=100):
    """hashes_wanted: list[(pool_idx, hash)] → [(코사인, pool_idx)] 내림차순. 벡터 없는 청크는 제외."""
    d = store["dim"]
    if len(qv) != d:
        return []
    row = {h: i for i, h in enumerate(store["hashes"])}
    res = []
    try:
        import numpy as np
        M = np.frombuffer(store["vecs"], dtype=np.float32).reshape(-1, d)
        sims = M @ np.asarray(qv, dtype=np.float32)
        for pi, h in hashes_wanted:
            r = row.get(h)
            if r is not None:
                res.append((float(sims[r]), pi))
    except ImportError:
        vecs = store["vecs"]
        for pi, h in hashes_wanted:
            r = row.get(h)
            if r is not None:
                res.append((sum(map(mul, qv, vecs[r * d:(r + 1) * d])), pi))
    res.sort(key=lambda x: -x[0])
    return res[:topn]


def query_vector(query, cfg=None):
    """쿼리 임베딩. 실패하면 None (절대 예외 안 던짐)."""
    try:
        return ollama_embed([query], cfg, timeout=_opt(cfg, "query_timeout_sec", 8))[0]
    except Exception:
        return None


def rrf(rank_lists, k=60, weights=None):
    """rank_lists: list[list[id]] (각 리스트는 순위순) → [(rrf점수, id)] 내림차순. weights: 리스트별 가중치."""
    sc = {}
    weights = weights or [1.0] * len(rank_lists)
    for lst, w in zip(rank_lists, weights):
        for r, i in enumerate(lst, 1):
            sc[i] = sc.get(i, 0.0) + w / (k + r)
    return sorted(((s, i) for i, s in sc.items()), key=lambda x: (-x[0], x[1]))
