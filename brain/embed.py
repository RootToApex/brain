"""로컬 임베딩(ollama bge-m3, 1024차원) — 표준 라이브러리만. numpy 가 있으면 검색에만 가속용으로 쓴다.

문서 v2 저장: data/documents-<세대>/vectors.f32.<토큰>과 vectors_meta.json.
행렬은 float32이며 행 순서는 매니페스트의 hashes를 따른다. 이전 data/ 저장소도 읽는다.
증분: 임베딩 대상 텍스트의 sha1 이 같으면 재계산하지 않는다.
검색 쪽은 절대 예외를 던지지 않는다(실패하면 None/빈 결과 → 호출부가 BM25 로 폴백).
"""
import hashlib
import glob
import json
import math
import os
import stat
import time
import urllib.request
import uuid
from array import array
from operator import mul

from . import DATA, load_config
from .text import chunk_id as chunk_id, clean_body as clean_body

VEC_PATH = os.path.join(DATA, "vectors.f32")
META_PATH = os.path.join(DATA, "vectors_meta.json")


def _opt(cfg, key, default):
    return (cfg or {}).get("embed", {}).get(key, default)


def embed_text(c, cfg=None):
    """임베딩 입력: 제목 + 파일명 + 본문(앞 max_chars 자)."""
    mx = _opt(cfg, "max_chars", 2000)
    if c.get('input_version') == 'docs-v2':
        value = c.get('embed_prefix', c['heading'] + '\n' + os.path.basename(c['path']) + '\n')
        value += c['text'] if 'embed_prefix' in c else clean_body(c['text'])
        if len(value) > mx:
            raise ValueError('docs-v2 임베딩 입력 예산 초과')
        return value
    return (c["heading"] + "\n" + os.path.basename(c["path"]) + "\n" + clean_body(c["text"]))[:mx]


def content_key(c):
    """복사본 판별용 — frontmatter 의 세션 ID·수정시각 등을 뺀 description+본문 해시."""
    return text_hash((c['text'] if 'embed_prefix' in c else clean_body(c["text"])).strip())


def text_hash(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def normalize(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("로컬 모델 서버가 다른 곳으로 리디렉션함: %s" % newurl)


# 환경의 프록시 설정도 타지 않는다(본문이 로컬 밖으로 나가지 않게)
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def is_local_url(url):
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
        return parts.scheme in ("http", "https") and parts.hostname in LOCAL_HOSTS
    except ValueError:
        return False


def local_json(url, body=None, timeout=5):
    """로컬 모델 서버(127.0.0.1·::1·localhost)에만 JSON 을 보낸다. 이름 조회 없이 주소 문자열로 판정하고 리디렉션은 거부한다."""
    if not is_local_url(url):
        raise ValueError("로컬 모델 서버 주소만 허용: %s" % url)
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with _LOCAL_OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_embed(texts, cfg=None, timeout=None):
    """ollama /api/embed 호출 → 정규화된 벡터 리스트. 실패 시 예외."""
    url = _opt(cfg, "url", "http://localhost:11434") + "/api/embed"
    body = {"model": _opt(cfg, "model", "bge-m3"), "input": texts, "keep_alive": _opt(cfg, "keep_alive", "30m")}
    out = local_json(url, body, timeout or _opt(cfg, "timeout_sec", 120))["embeddings"]
    if len(out) != len(texts):
        raise RuntimeError("임베딩 개수 불일치")
    _validate_vectors(out)
    return [normalize(v) for v in out]


def _validate_vectors(vectors, dim=None):
    for v in vectors:
        if not v or (dim is not None and len(v) != dim):
            raise ValueError("임베딩 차원 불일치")
        dim = len(v)
        if not all(math.isfinite(x) for x in v) or not any(x != 0 for x in v):
            raise ValueError("임베딩 유한수/0벡터 오류")
    return dim


def load_store(vec_path=None, meta_path=None, model=None, input_version=None, model_id=None):
    """벡터 파일이 사라지면 매니페스트부터 한 번 다시 읽는다. 읽지 못하면 None을 반환한다."""
    vec_path, meta_path = vec_path or VEC_PATH, meta_path or META_PATH
    for _ in range(2):
        try:
            return _load_store(vec_path, meta_path, model, input_version, model_id)
        except FileNotFoundError:
            continue
        except Exception:
            return None
    return None


def _load_store(vec_path, meta_path, model, input_version, model_id):
    with open(meta_path, encoding="utf-8") as f:
        m = json.load(f)
    if model is not None and m.get("model") != model:
        return None
    if input_version is not None and m.get("input_version") != input_version:
        return None
    if model_id is not None and m.get("model_id") != model_id:
        return None
    if not isinstance(m["ids"], list) or not isinstance(m["hashes"], list):
        return None
    if m.get("file") and os.path.basename(m["file"]) != m["file"]:
        return None
    if not isinstance(m["dim"], int) or m["dim"] < 0 or (m["ids"] and not m["dim"]):
        return None
    if m.get("schema") is not None:
        required = {"schema", "input_version", "model_id", "generation", "file", "byte_length", "checksum"}
        if not required <= m.keys() or m["schema"] != 1:
            return None
    rows = len(m["hashes"])
    if len(m["ids"]) != rows or ('row_norms' in m and len(m['row_norms']) != rows):
        return None
    a = array("f", [0])
    count = rows * m["dim"]
    size = count * a.itemsize
    if m.get("schema") is not None and size != m["byte_length"]:
        return None
    with open(m.get("file") and os.path.join(os.path.dirname(vec_path), m["file"]) or vec_path, "rb") as f:
        if os.fstat(f.fileno()).st_size != size:
            return None
        a *= count
        if f.readinto(a) != size or f.read(1):
            return None
    if m.get("schema") is not None and hashlib.sha256(a).hexdigest() != m["checksum"]:
        return None
    m["vecs"] = a
    return m


def private_makedirs(path):
    os.makedirs(path, mode=0o700, exist_ok=True)
    if stat.S_IMODE(os.stat(path).st_mode) != 0o700:
        os.chmod(path, 0o700)


def private_open(path, flags):
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        os.close(fd)
        raise
    return fd


def restrict_files(paths):
    for path in paths:
        try:
            mode = os.stat(path, follow_symlinks=False).st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISREG(mode) and stat.S_IMODE(mode) != 0o600:
            os.chmod(path, 0o600)


def restrict_store_files(vec_path, meta_path):
    restrict_files([vec_path, meta_path, meta_path + '.previous', *glob.glob(vec_path + '.*')])


def save_store(model, dim, ids, hashes, vecs, vec_path=None, meta_path=None,
               retain_previous=False, input_version=None, model_id=None, manifest=None):
    """벡터는 새 이름(vectors.f32.<토큰>)으로 쓰고, meta 를 os.replace 로 마지막에 교체(= 커밋)."""
    vec_path, meta_path = vec_path or VEC_PATH, meta_path or META_PATH
    private_makedirs(os.path.dirname(vec_path))
    if len(ids) != len(hashes) or len(vecs) != len(ids) * dim or (ids and dim <= 0):
        raise ValueError("저장소 행/차원 불일치")
    norms = []
    if dim:
        for i in range(0, len(vecs), dim):
            row = vecs[i:i + dim]
            # float32의 제곱은 float64 범위 안에 있고 모두 음이 아니다.
            squared = sum(map(mul, row, row))
            if not math.isfinite(squared) or not squared:
                raise ValueError("임베딩 유한수/0벡터 오류")
            norms.append(math.sqrt(squared))
    restrict_store_files(vec_path, meta_path)
    previous = load_store(vec_path, meta_path) if retain_previous else None
    token = uuid.uuid4().hex
    fname = os.path.basename(vec_path) + "." + token
    with open(os.path.join(os.path.dirname(vec_path), fname), "wb", opener=private_open) as f:
        vecs.tofile(f)
    m = dict(manifest or {})
    m.update({"model": model, "dim": dim, "ids": ids, "hashes": hashes, "file": fname})
    # 값 검사는 쓰기에서 끝낸다. 비정규화 입력도 검색 때 행 전체를 정규화하지 않는다.
    m['row_norms'] = norms
    if input_version is not None:
        m.update(schema=1, input_version=input_version, model_id=model_id or model,
                 generation=token, byte_length=len(vecs) * vecs.itemsize,
                 checksum=hashlib.sha256(vecs.tobytes()).hexdigest())
    tm = "%s.tmp.%s" % (meta_path, token)
    with open(tm, "w", encoding="utf-8", opener=private_open) as f:
        json.dump(m, f)
    if previous:
        pm = dict(previous)
        pm.pop("vecs")
        with open(tm + ".previous", "w", encoding="utf-8", opener=private_open) as f:
            json.dump(pm, f)
        os.replace(tm + ".previous", meta_path + ".previous")
    os.replace(tm, meta_path)
    for p in glob.glob(vec_path + ".*") + ([vec_path] if os.path.exists(vec_path) else []):
        previous_file = (previous.get("file") or os.path.basename(vec_path)) if previous else None
        if os.path.basename(p) not in {fname, previous_file}:
            try:
                os.remove(p)
            except OSError:
                pass


def sync(chunks, cfg=None, embed_fn=None, vec_path=None, meta_path=None, batch=16, log=None, text_fn=None,
         retain_previous=False, input_version=None, manifest=None, max_new=None, reuse_existing=True,
         keep_stale=False, now=None):
    """청크 전체에 대해 벡터를 맞춘다(해시 같으면 재사용). embed_fn(texts)->vectors 주입 가능.
    text_fn(chunk)->임베딩 입력 — 대화 조각처럼 문서가 아닌 입력용(기본 embed_text)."""
    cfg = cfg or load_config()
    embed_fn = embed_fn or (lambda ts: ollama_embed(ts, cfg))
    if text_fn is None and any(c.get('input_version') == 'docs-v2' for c in chunks):
        input_version = input_version or 'docs-v2'
        retain_previous = True
    model = _opt(cfg, "model", "bge-m3")
    t0 = time.time()
    model_id = _opt(cfg, "model_id", model)
    old = load_store(vec_path, meta_path, model=model, input_version=input_version,
                     model_id=model_id if input_version is not None else None) if reuse_existing else None
    if old is None and input_version == 'docs-v2':
        legacy = load_store(vec_path, meta_path, model=model)
        if legacy and legacy.get('input_version') is None and legacy.get('model_id', model) == model_id:
            old = legacy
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
    # 이미 대기 중인 해시를 앞으로 가져오고 새 해시는 수집 순서대로 그 뒤에 붙인다.
    if keep_stale and old:
        waiting = dict(need)
        need = [(h, waiting.pop(h)) for h in old.get('pending_hashes', []) if h in waiting]
        need.extend(waiting.items())
    pending = need[max_new:] if max_new is not None else []
    if max_new is not None:
        need = need[:max_new]
    dim = (old["dim"] or None) if old else _opt(cfg, "dim", None)
    for i in range(0, len(need), batch):
        part = need[i:i + batch]
        vs = embed_fn([t for _, t in part])
        if keep_stale and vs is None:
            pending = need[i:] + pending
            break
        if len(vs) != len(part):
            raise ValueError("임베딩 개수 불일치")
        dim = _validate_vectors(vs, dim)
        for (h, _), v in zip(part, vs):
            cache[h] = array("f", v)
            new += 1
        if log and ((i // batch) % 25 == 0 or i + batch >= len(need)):
            log("  %d/%d  %.0fs" % (min(i + batch, len(need)), len(need), time.time() - t0))
    dim = len(next(iter(cache.values()))) if cache else 0
    vecs = array("f")
    previous_hash = dict(zip(old['ids'], old['hashes'])) if keep_stale and old else {}
    ready = [(key, h if h in cache else previous_hash.get(key)) for key, h in zip(ids, hashes)]
    ready = [(key, h) for key, h in ready if h in cache]
    if keep_stale:
        now = t0 if now is None else now
        previous_since = (old or {}).get('pending_since', {})
        previous_pending = set((old or {}).get('pending_hashes', ()))
        previous_time = min(now, os.path.getmtime(meta_path or META_PATH)) if previous_pending else now
        manifest = dict(manifest or {}, pending_since={
            h: previous_since.get(h, previous_time if h in previous_pending else now) for h, _ in pending
        })
    if keep_stale or max_new is not None:
        manifest = dict(manifest or {}, pending_hashes=[h for h, _ in pending])
    ids, hashes = [key for key, _ in ready], [h for _, h in ready]
    for h in hashes:
        vecs.extend(cache[h])
    if retain_previous or input_version is not None or manifest is not None:
        save_store(model, dim, ids, hashes, vecs, vec_path, meta_path,
                   retain_previous=retain_previous, input_version=input_version,
                   model_id=model_id, manifest=manifest)
    else:
        save_store(model, dim, ids, hashes, vecs, vec_path, meta_path)
    return {"chunks": len(chunks), "new": new, "reused": len(ready) - new, "dim": dim,
            "sec": time.time() - t0, "pending": len(pending)}


def document_hashes(store):
    return (set(store['hashes']), dict(zip(store.get('ids', ()), store['hashes'])),
            set(store.get('pending_hashes', ())))


def document_hash(chunk, cfg, lookup):
    h = text_hash(embed_text(chunk, cfg))
    hashes, by_id, pending = lookup
    return by_id.get(chunk_id(chunk), h) if h in pending and h not in hashes else h


def vec_rank(qv, store, hashes_wanted, topn=100):
    """정규화된 쿼리와 저장 행의 내적을 내림차순으로 반환한다. 벡터 없는 청크는 제외한다."""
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
