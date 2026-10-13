"""대화 원문 검색: 대화 jsonl 을 메시지 단위로 찾는다.

  ① 키워드 기준선: ripgrep(rg_search) · BM25 단독(search mode=bm25)
  ② (B) brain 확장: BM25 + bge-m3 + RRF(search mode=hybrid). 임베딩은 embed_sync 로 따로 돌린다(오래 걸림).

메시지 추출은 기록 체계 수집기(brain.record.collect.parse_line)를 그대로 쓴다 — 도구 결과·작업 알림·시스템 주입은 빠지고,
서브에이전트 대화와 임시 폴더(claude -p) 대화는 수집기와 같은 규칙으로 뺀다. 같은 메시지 UUID 가 재개 세션에 복사돼 있어도 한 번만.
결과는 원문 위치(세션·메시지 UUID·파일:줄)와 색인 시각을 함께 돌려준다.

색인: data/conv/{meta.json, pieces.jsonl, bm25.pkl}(+ 임베딩 vectors.f32.* / vectors_meta.json)
"""
import glob
import json
import math
import os
import pickle
import re
import subprocess
import time
from collections import Counter

from . import DATA, load_config
from .text import tokenize

CONV_DIR = os.path.join(DATA, "conv")
PIECE_CHARS = 2000  # 임베딩 입력 상한(config embed.max_chars)과 같은 크기로 자른다 — 조각 수 = 임베딩 호출 단위
CTX_CHARS = 0       # 오너 메시지 첫 조각 임베딩에 앞 허브 응답 끝부분을 붙이는 길이. 붙이면 순위가 나빠져 끔(0)


def _rec_cfg():
    from .record import cfg
    return cfg()


def list_files(since_ts=None, rc=None):
    """수집기와 같은 대상: ~/.claude/projects/*/*.jsonl 중 임시 폴더 제외. since_ts(초)보다 오래 안 바뀐 파일은 뺀다."""
    rc = rc or _rec_cfg()
    rx = re.compile(rc["exclude_project_regex"]) if rc.get("exclude_project_regex") else None
    out = []
    for p in glob.glob(rc["projects_glob"]):
        if rx and rx.search(os.path.basename(os.path.dirname(p))):
            continue
        try:
            if since_ts and os.path.getmtime(p) < since_ts:
                continue
        except OSError:
            continue
        out.append(p)
    return sorted(out)


def iter_messages(files, since_iso=None):
    """→ dict(uuid, session_id, file, line(1부터), ts, role, text). UUID 전역 한 번. 파서 실패 줄은 센다."""
    from .record.collect import ParseError, parse_line
    seen = set()
    stats = {"parse_errors": 0}
    for p in files:
        try:
            f = open(p, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with f:
            prev_hub = ""
            for no, ln in enumerate(f, 1):
                if not ln.strip():
                    continue
                try:
                    m = parse_line(json.loads(ln))
                except (ValueError, ParseError):
                    stats["parse_errors"] += 1
                    continue
                if not m:
                    continue
                if m["role"] == "assistant":
                    prev_hub = m["text"]
                m["prev_hub"] = prev_hub if m["role"] == "user" else ""
                if m["uuid"] in seen:
                    continue
                if since_iso and m["ts"] and m["ts"] < since_iso:
                    continue
                seen.add(m["uuid"])
                m["file"], m["line"] = p, no
                yield m
    iter_messages.stats = stats


def split_pieces(text, size=PIECE_CHARS):
    """긴 메시지는 size 자씩(생략 없음). → [(start, end)]"""
    if len(text) <= size:
        return [(0, len(text))]
    return [(s, min(len(text), s + size)) for s in range(0, len(text), size)]


def _iso(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts))


def build(days=30, out_dir=None, files=None, now=None, size=PIECE_CHARS, ctx_chars=CTX_CHARS):
    """조각 목록 + BM25 역색인. days=None 이면 남아 있는 대화 전부."""
    out_dir = out_dir or CONV_DIR
    now = now or time.time()
    t0 = time.time()
    since_ts = now - days * 86400 if days else None
    since_iso = _iso(since_ts) if since_ts else None
    files = files if files is not None else list_files(since_ts)
    pieces, n_msgs = [], 0
    for m in iter_messages(files, since_iso):
        n_msgs += 1
        for a, b in split_pieces(m["text"], size):
            pc = {"uuid": m["uuid"], "session_id": m["session_id"], "file": m["file"], "line": m["line"],
                  "ts": m["ts"], "role": m["role"], "start": a, "end": b, "text": m["text"][a:b]}
            if m["role"] == "user" and a == 0 and ctx_chars and m.get("prev_hub"):
                pc["ctx"] = m["prev_hub"][-ctx_chars:]
            pieces.append(pc)
    perr = getattr(iter_messages, "stats", {}).get("parse_errors", 0)
    # 역색인: 용어 → [(조각, tf)]
    post, dl = {}, []
    for i, pc in enumerate(pieces):
        tf = Counter(tokenize(pc["text"]))
        dl.append(sum(tf.values()))
        for w, n in tf.items():
            post.setdefault(w, []).append((i, n))
    os.makedirs(out_dir, exist_ok=True)
    meta = {"built_at": _iso(time.time()) + "Z", "days": days, "since": since_iso, "files": len(files),
            "messages": n_msgs, "pieces": len(pieces), "piece_chars": size, "ctx_chars": ctx_chars, "parse_errors": perr,
            "sec": round(time.time() - t0, 1)}
    _atomic(os.path.join(out_dir, "pieces.jsonl"), "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pieces))
    tmp = os.path.join(out_dir, "bm25.pkl.tmp.%d" % os.getpid())
    with open(tmp, "wb") as f:
        pickle.dump({"post": post, "dl": dl}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, os.path.join(out_dir, "bm25.pkl"))
    _atomic(os.path.join(out_dir, "meta.json"), json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def _atomic(path, text):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class Corpus:
    def __init__(self, out_dir=None):
        out_dir = out_dir or CONV_DIR
        self.dir = out_dir
        p = os.path.join(out_dir, "meta.json")
        if not os.path.exists(p):
            raise SystemExit("대화 색인 없음 — 먼저 `brain conv-index`")
        with open(p, encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(os.path.join(out_dir, "pieces.jsonl"), encoding="utf-8") as f:
            self.pieces = [json.loads(x) for x in f if x.strip()]
        with open(os.path.join(out_dir, "bm25.pkl"), "rb") as f:
            ix = pickle.load(f)
        self.post, self.dl = ix["post"], ix["dl"]
        self.avg = (sum(self.dl) / len(self.dl)) if self.dl else 1.0

    def bm25(self, query, topn=200, k1=1.5, b=0.75):
        q = list(dict.fromkeys(tokenize(query)))
        n = len(self.pieces)
        sc = {}
        for w in q:
            plist = self.post.get(w)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, f in plist:
                sc[i] = sc.get(i, 0.0) + idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self.dl[i] / self.avg))
        return sorted(((s, i) for i, s in sc.items()), key=lambda x: -x[0])[:topn]

    def vec_paths(self):
        return os.path.join(self.dir, "vectors.f32"), os.path.join(self.dir, "vectors_meta.json")


def piece_embed_text(pc, cfg=None):
    """임베딩 입력. 오너 메시지 첫 조각은 '허브(앞 응답 끝): … / 오너: …' — 짧은 승인('해')도 무엇에 대한 것인지 담기게."""
    mx = (cfg or {}).get("embed", {}).get("max_chars", PIECE_CHARS)
    if pc.get("ctx"):
        return ("허브: %s\n오너: %s" % (pc["ctx"], pc["text"]))[:mx]
    return pc["text"][:mx]


def piece_hash(pc, cfg=None):
    from .embed import text_hash
    return text_hash(piece_embed_text(pc, cfg))


def embed_sync(corpus=None, cfg=None, log=None, embed_fn=None):
    """(B) 임베딩 — 무겁다(CPU 부담이 큼). 해시 같으면 재사용."""
    from .embed import sync
    cfg = cfg or load_config()
    corpus = corpus or Corpus()
    vp, mp = corpus.vec_paths()
    chunks = [{"path": pc["uuid"], "start": pc["start"], "end": pc["end"], "heading": "", "text": piece_embed_text(pc, cfg)}
              for pc in corpus.pieces]
    return sync(chunks, cfg, embed_fn=embed_fn, vec_path=vp, meta_path=mp, log=log, text_fn=lambda c: c["text"])


def estimate(corpus=None, rate=5.0):
    """임베딩 예상: 아직 벡터 없는 조각 수 / rate(초당 조각)."""
    from .embed import load_store
    corpus = corpus or Corpus()
    vp, mp = corpus.vec_paths()
    st = load_store(vp, mp)
    have = set(st["hashes"]) if st else set()
    cfg = load_config()
    need = len({piece_hash(pc, cfg) for pc in corpus.pieces} - have)
    return {"pieces": len(corpus.pieces), "need": need, "rate": rate, "sec": need / rate}


def _result(pc, score, via, meta):
    return {"uuid": pc["uuid"], "session_id": pc["session_id"], "ts": pc["ts"], "role": pc["role"],
            "file": pc["file"], "line": pc["line"], "start": pc["start"], "end": pc["end"],
            "text": pc["text"], "score": score, "via": via, "indexed_at": meta.get("built_at")}


COMPACT = "This session is being continued from a previous conversation"
OWNER_BOOST = 1.3  # 오너 메시지 가중. BM25 는 질문 낱말만 쓴다


def _skip(pc):
    """대화 압축 요약(전 대화를 다시 적은 긴 글)·서브에이전트 보고는 결과에서 뺀다 — 같은 내용을 다시 말해 원문 자리를 밀어냄."""
    return pc["role"] == "agent" or (pc["start"] == 0 and pc["text"].startswith(COMPACT))


def _piece_rows(corpus, store, cfg):
    """조각 → (조각 번호, 임베딩 해시) — 질문마다 2만여 번 sha1 을 다시 하지 않게 코퍼스에 한 번만."""
    key = (id(store), (cfg or {}).get("embed", {}).get("max_chars", PIECE_CHARS))
    if getattr(corpus, "_hs_key", None) != key:
        corpus._hs = [(i, piece_hash(pc, cfg)) for i, pc in enumerate(corpus.pieces)]
        corpus._hs_key = key
    return corpus._hs


def _load_store(corpus, store=None):
    from .embed import load_store
    if store:
        return store
    if getattr(corpus, "_store", None) is None:
        vp, mp = corpus.vec_paths()
        corpus._store = load_store(vp, mp) or False
    return corpus._store or None


def _ranked(query, mode, corpus, cfg, qvec=None, store=None, weights=None, include_all=False):
    """→ ([(점수, 조각 번호)] 메시지당 첫 조각만·점수순, via). 임베딩 없거나 실패면 BM25(via 로 확인)."""
    topn = cfg.get("embed", {}).get("topn", 100)
    ranked = corpus.bm25(" ".join(keywords(query)) or query, topn=max(topn, 200))
    via = "bm25"
    if mode in ("hybrid", "vec"):
        vr = None
        try:
            from .embed import query_vector, vec_rank
            store = _load_store(corpus, store)
            if store:
                qv = qvec or query_vector(query, cfg)
                if qv:
                    vr = vec_rank(qv, store, _piece_rows(corpus, store, cfg), topn) or None
        except Exception:
            vr = None
        if vr:
            from .embed import rrf
            via = mode
            ranked = vr if mode == "vec" else rrf([[i for _, i in ranked[:topn]], [i for _, i in vr[:topn]]],
                                                   cfg.get("embed", {}).get("rrf_k", 60),
                                                   weights or cfg.get("embed", {}).get("weights", [1, 1]))
    ranked = sorted(((sc * (OWNER_BOOST if corpus.pieces[i]["role"] == "user" else 1.0), i) for sc, i in ranked),
                    key=lambda x: -x[0])
    out, seen = [], set()
    for s, i in ranked:
        pc = corpus.pieces[i]
        if pc["uuid"] in seen or (not include_all and _skip(pc)):
            continue
        seen.add(pc["uuid"])
        out.append((s, i))
    return out, via


# ---------- 당일 보완: 색인 뒤에 바뀐 대화는 검색할 때 증분 BM25 로(임베딩 없이) ----------
# 야간(01~06시)에만 색인을 다시 만들어서 그날 한 대화는 색인에 없다. 검색 때 색인 시각 이후 바뀐 jsonl 의 새 메시지만
# 그 자리에서 BM25 로 찾아(df 는 색인 + 새 조각) 결과에 섞는다. 운영 색인(CONV_DIR)에만 — 시험용 색인은 건드리지 않는다.

FRESH_WEIGHT = 1.0


def _built_ts(corpus):
    import calendar
    try:
        return calendar.timegm(time.strptime(corpus.meta["built_at"][:19], "%Y-%m-%dT%H:%M:%S"))
    except (KeyError, ValueError, TypeError):
        return None


def fresh_results(query, corpus, k=3, size=PIECE_CHARS, files=None):
    """→ 색인에 없는 새 메시지 중 질문 낱말이 맞는 상위 k(결과 dict, via='bm25+당일'). 해당 없으면 []."""
    if files is None:
        if os.path.abspath(corpus.dir) != os.path.abspath(CONV_DIR):
            return []
        bt = _built_ts(corpus)
        if bt is None:
            return []
        files = list_files(bt - 60)
    if not files:
        return []
    have = getattr(corpus, "_uuid_set", None)
    if have is None:
        have = corpus._uuid_set = {pc["uuid"] for pc in corpus.pieces}
    pcs = []
    for m in iter_messages(files):
        if m["uuid"] in have or m["role"] == "agent":
            continue
        for a, b in split_pieces(m["text"], size):
            pcs.append({"uuid": m["uuid"], "session_id": m["session_id"], "file": m["file"], "line": m["line"], "ts": m["ts"],
                        "role": m["role"], "start": a, "end": b, "text": m["text"][a:b]})
    if not pcs:
        return []
    q = list(dict.fromkeys(tokenize(" ".join(keywords(query)) or query)))
    tfs = [Counter(tokenize(pc["text"])) for pc in pcs]
    dl = [sum(t.values()) for t in tfs]
    avg = (sum(dl) / len(dl)) or 1.0
    n = len(corpus.pieces) + len(pcs)
    sc = {}
    for w in q:
        df = len(corpus.post.get(w) or []) + sum(1 for t in tfs if w in t)
        if not df:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for i, t in enumerate(tfs):
            f = t.get(w)
            if f:
                sc[i] = sc.get(i, 0.0) + idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * dl[i] / avg))
    out, seen = [], set()
    for i, s_ in sorted(sc.items(), key=lambda x: -x[1] * (OWNER_BOOST if pcs[x[0]]["role"] == "user" else 1.0)):
        if pcs[i]["uuid"] in seen or _skip(pcs[i]):
            continue
        if sum(1 for w in q if w in tfs[i]) < max(1, len(q) / 2):
            continue  # 질문 낱말의 절반 이상이 맞아야 보완 결과로 쓴다(흔한 낱말 하나로 끼어들지 않게)
        seen.add(pcs[i]["uuid"])
        out.append(_result(pcs[i], s_, "bm25+당일", dict(corpus.meta, built_at=None)))
        if len(out) >= k:
            break
    return out


def merge_fresh(results, fresh, k, cfg=None, weight=FRESH_WEIGHT):
    """본 검색 결과에 당일 보완 결과를 RRF(낮은 가중)로 섞어 상위 k."""
    if not fresh:
        return results[:k]
    from .embed import rrf
    by = {r["uuid"]: r for r in results}
    by.update({r["uuid"]: r for r in fresh if r["uuid"] not in by})
    fused = rrf([[r["uuid"] for r in results], [r["uuid"] for r in fresh]], (cfg or {}).get("embed", {}).get("rrf_k", 60),
                [1.0, weight])
    return [by[u] for _, u in fused][:k]


def search(query, k=5, mode="hybrid", corpus=None, cfg=None, qvec=None, store=None, weights=None, include_all=False, fresh=True):
    """→ 메시지 단위(같은 UUID 조각은 하나로) 상위 k. 임베딩 없거나 실패면 BM25 로 폴백(via 로 확인).
    BM25 에는 질문의 낱말만(뭐로·했지 같은 말 뺌), 임베딩에는 질문 전체. 오너 메시지는 OWNER_BOOST 배.
    fresh=True 면 색인 뒤에 바뀐 대화(당일)를 증분 BM25 로 보완해 섞는다(운영 색인일 때만)."""
    corpus = corpus or Corpus()
    cfg = cfg or load_config()
    ranked, via = _ranked(query, mode, corpus, cfg, qvec, store, weights, include_all)
    res = [_result(corpus.pieces[i], s, via, corpus.meta) for s, i in ranked[:k]]
    if fresh:
        res = merge_fresh(res, fresh_results(query, corpus), k, cfg)
    return res


# ---------- 질문 넓히기(multi-query): 작은 모델로 바꿔 말한 질문 몇 개 → 각각 혼합 검색 → RRF ----------
# 원문과 질문의 낱말이 다를 때(한↔영 용어·줄임말·상위어) 정답이 후보에 아예 안 들어오는 재현 문제용.
# 동의어 사전은 두지 않는다 — 바꿔 말하기는 모델이, 결과는 질문 문자열 기준 로컬 캐시(같은 질문 재호출 0).

MQ_VERSION = 1
MQ_CACHE = os.path.join(DATA, "conv_mq_cache.json")
MQ_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["queries"],
             "properties": {"queries": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                                        "description": "바꿔 말한 검색 질문 3~4개"}}}
MQ_PROMPT = """개발 대화 기록(한국어·영어가 섞인 메시지)에서 아래 질문의 답이 적힌 메시지를 찾으려 한다.
원문은 질문과 다른 낱말로 적혀 있을 수 있다. 질문을 검색용으로 3~4개 바꿔 써라. 서로 다른 낱말을 쓰게:
- 한국어 용어 ↔ 영어 용어·약어(원문이 영어 약어로 썼을 수도, 한국어로 풀어 썼을 수도 있다)
- 고유 이름(도구·모델·제품) 대신 그것이 하는 일·분류를 가리키는 일반 낱말, 또는 그 반대
- 더 넓은 상위 개념의 말
- 대화에서 실제로 했을 법한 짧은 구어체 문장
뜻을 바꾸지 말고, 질문에 없는 숫자·이름·결론을 지어내지 마라. 각 질문은 한 줄.

질문: {q}
"""


def _mq_load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _mq_key(query, model):
    return "v%d|%s|%s" % (MQ_VERSION, model, query.strip())


def expand(query, model="haiku", n=4, cache_path=None, runner=None, timeout=90, c=None):
    """→ 바꿔 말한 질문 목록(원 질문 제외, 최대 n). 캐시에 있으면 모델을 부르지 않는다.
    모델 호출이 실패하면 [](원 질문만으로 검색) — 실패는 캐시하지 않는다(다음에 다시 시도)."""
    cache_path = cache_path or MQ_CACHE
    key = _mq_key(query, model)
    cache = _mq_load(cache_path)
    if key in cache:
        return list(cache[key]["queries"])[:n]
    if runner is None:
        from .record.claude import run_extract
        from .record.usage import guard_cfg

        def runner(prompt):
            # 관문(사용량 예산)을 지나고 usage_log 에 남는다(c 를 주면 그 설정의 DB). 막히면 예외 → 아래에서 [] (원 질문만으로 검색, 오류 아님)
            with guard_cfg(c):
                return run_extract(prompt, MQ_SCHEMA, model, timeout, kind="conv-넓히기")[0]
    try:
        out = runner(MQ_PROMPT.format(q=query))
    except Exception:
        return []
    qs = []
    for x in (out or {}).get("queries") or []:
        x = re.sub(r"\s+", " ", str(x)).strip()
        if x and x != query.strip() and x not in qs:
            qs.append(x)
    qs = qs[:n]
    if not qs:
        return []
    cache = _mq_load(cache_path)  # 다른 프로세스가 그사이 쓴 것을 지우지 않게 다시 읽고 합친다
    cache[key] = {"queries": qs, "at": _iso(time.time()) + "Z"}
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    _atomic(cache_path, json.dumps(cache, ensure_ascii=False, indent=1))
    return qs


MQ_ORIG_WEIGHT = 3.0  # 원 질문 목록 가중(바꿔 말한 질문은 각 1.0)
MQ_KEEP = 2           # 원 질문 혼합 검색 상위 2개는 자리를 지킨다 — 바꿔 말하기가 뜻을 비틀어도(질문 표류) 원래 1·2위를 잃지 않게


def search_multi(query, k=5, corpus=None, cfg=None, rewrites=None, model="haiku", orig_weight=MQ_ORIG_WEIGHT,
                 keep=MQ_KEEP, depth=100, store=None, qvecs=None, cache_path=None, runner=None, fresh=True):
    """질문 넓히기 검색: [원 질문] + 바꿔 말한 질문 각각 혼합 검색 → 메시지 단위 RRF(원 질문 가중 orig_weight),
    원 질문 상위 keep 개는 맨 앞에 둔다. rewrites 를 주면 모델을 안 부른다. 넓히기 실패면 search 와 같은 결과."""
    corpus = corpus or Corpus()
    cfg = cfg or load_config()
    if rewrites is None:
        rewrites = expand(query, model, cache_path=cache_path, runner=runner)
    qs = [query] + [r for r in rewrites if r != query]
    if qvecs is None:
        qvecs = [None] * len(qs)
        try:
            from .embed import ollama_embed
            if _load_store(corpus, store):
                qvecs = ollama_embed(qs, cfg, timeout=cfg.get("embed", {}).get("query_timeout_sec", 8) * 2)
        except Exception:
            qvecs = [None] * len(qs)
    lists, best, vias = [], {}, set()
    for q, qv in zip(qs, qvecs):
        ranked, via = _ranked(q, "hybrid", corpus, cfg, qvec=qv, store=store)
        vias.add(via)
        lst = []
        for s, i in ranked[:depth]:
            u = corpus.pieces[i]["uuid"]
            lst.append(u)
            best.setdefault(u, i)
        lists.append(lst)
    via = ("hybrid" if "hybrid" in vias else "bm25") + ("+넓히기%d" % (len(qs) - 1) if len(qs) > 1 else "")
    if len(lists) == 1:
        order = lists[0]
    else:
        from .embed import rrf
        fused = [u for _, u in rrf(lists, cfg.get("embed", {}).get("rrf_k", 60),
                                   [orig_weight] + [1.0] * (len(lists) - 1))]
        order = list(dict.fromkeys(lists[0][:keep] + fused))
    res = [_result(corpus.pieces[best[u]], 1.0 / (n + 1), via, corpus.meta) for n, u in enumerate(order[:k])]
    if fresh:
        res = merge_fresh(res, fresh_results(query, corpus), k, cfg)
    return res


# ---------- 로컬 교차 인코더 재정렬(bge-reranker-v2-m3 GGUF, llama-server /v1/rerank) ----------
# 정답이 후보 안에 있는데 순위가 밀리는 문제용. 교차 인코더 순서만 쓰면 오히려 나빠져서,
# 앞 단계 순위와 교차 인코더 순위를 RRF(k=10)로 섞는다. 오너 메시지는 교차 점수에 +1.
# 서버가 없으면 autostart 설정일 때 띄우고(스레드 절반 이하), 그래도 안 되면 원래 순서(절대 안 깨짐).

CE_DEFAULTS = {"url": "http://127.0.0.1:8091", "model": "~/.cache/brain/models/bge-reranker-v2-m3-Q8_0.gguf",
               "threads": 6, "autostart": True, "idle_sleep_sec": 1800, "top": 40, "max_chars": 1000,
               "blend_k": 10, "owner_bonus": 1.0, "timeout_sec": 30, "start_wait_sec": 30}
CE_LOG = os.path.expanduser("~/.local/state/brain/reranker.log")


def ce_cfg(cfg=None):
    return dict(CE_DEFAULTS, **((cfg or {}).get("rerank") or {}))


def _http_json(url, body=None, timeout=5):
    import urllib.request
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ce_alive(rc):
    try:
        return _http_json(rc["url"] + "/health", timeout=2).get("status") == "ok"
    except Exception:
        return False


def ce_server_cmd(rc):
    from urllib.parse import urlparse
    u = urlparse(rc["url"])
    return ["llama-server", "-m", os.path.expanduser(rc["model"]), "--rerank", "-t", str(rc["threads"]),
            "-tb", str(rc["threads"]), "-c", "8192", "-b", "2048", "-ub", "2048", "-np", "1",
            "--host", u.hostname or "127.0.0.1", "--port", str(u.port or 8091),
            "--sleep-idle-seconds", str(rc["idle_sleep_sec"])]


def ce_server_start(cfg=None, wait=True):
    """llama-server 를 떼어 띄운다(이미 살아 있으면 그대로). → 준비됐나."""
    rc = ce_cfg(cfg)
    if ce_alive(rc):
        return True
    if not os.path.exists(os.path.expanduser(rc["model"])):
        return False
    os.makedirs(os.path.dirname(CE_LOG), exist_ok=True)
    try:
        with open(CE_LOG, "ab") as log:
            subprocess.Popen(ce_server_cmd(rc), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    if not wait:
        return True
    t0 = time.time()
    while time.time() - t0 < rc["start_wait_sec"]:
        if ce_alive(rc):
            return True
        time.sleep(0.5)
    return False


def ce_server_stop():
    """띄운 재정렬 서버를 내린다(모델 파일 이름으로 찾음 — ollama 의 llama-server 는 안 건드림). → 내렸나."""
    return subprocess.run(["pkill", "-f", "llama-server .*bge-reranker"], capture_output=True).returncode == 0


def ce_rerank(query, results, cfg=None, top=None, max_chars=None, post=None, blend=True, autostart=None):
    """results 앞 top 개를 (질문, 메시지 원문 앞 max_chars 자) 교차 점수로 다시 줄 세운다. 나머지는 뒤에 그대로.
    blend=True 면 앞 단계 순위와 교차 순위를 RRF(k=blend_k)로 섞는다. 실패하면 results 그대로."""
    if len(results) < 2:
        return results
    rc = ce_cfg(cfg)
    top = top or rc["top"]
    max_chars = max_chars or rc["max_chars"]
    head, tail = results[:top], results[top:]
    docs = [re.sub(r"\s+", " ", r["text"])[:max_chars] for r in head]
    try:
        if post is None:
            if not ce_alive(rc) and not ((rc["autostart"] if autostart is None else autostart) and ce_server_start(cfg)):
                return results

            def post(body):
                return _http_json(rc["url"] + "/v1/rerank", body, timeout=rc["timeout_sec"])
        out = post({"query": query, "documents": docs, "top_n": len(docs)})
        sc = {int(x["index"]): float(x["relevance_score"]) for x in out["results"]}
        if set(sc) != set(range(len(docs))):
            return results
    except Exception:
        return results
    adj = {i: sc[i] + (rc["owner_bonus"] if head[i].get("role") == "user" else 0.0) for i in sc}
    ce_order = sorted(range(len(head)), key=lambda i: -adj[i])
    if blend:
        k = rc["blend_k"]
        fused = {i: 1.0 / (k + i + 1) for i in range(len(head))}
        for r, i in enumerate(ce_order, 1):
            fused[i] += 1.0 / (k + r)
        order = sorted(range(len(head)), key=lambda i: (-fused[i], i))
    else:
        order = ce_order
    res = []
    for i in order:
        r = dict(head[i])
        r["ce"] = sc[i]
        r["via"] = (r.get("via") or "") + "+교차"
        res.append(r)
    return res + tail


def deep_search(query, k=5, corpus=None, cfg=None, expand_q=True, ce=False, keep_server=False, fresh=True, **kw):
    """대화 검색 기본(허브가 직접 부를 때): 질문 넓히기 + 혼합 검색(RRF) → 상위 k. 교차 재정렬(ce=True, `--ce`)은 켠 때만:
    서버가 안 떠 있으면 띄우고 검색이 끝나면 내린다(메모리에 계속 남지 않게). keep_server=True 면 내리지 않는다(시험이 연속 호출할 때).
    넓히기 실패(또는 예산 관문에 막힘)면 원 질문만, 교차 서버가 없으면 그 단계만 건너뛴다."""
    cfg = cfg or load_config()
    top = ce_cfg(cfg)["top"]
    n = max(k, top) if ce else k
    rs = (search_multi(query, n, corpus=corpus, cfg=cfg, fresh=fresh, **kw) if expand_q
          else search(query, n, corpus=corpus, cfg=cfg, fresh=fresh))
    if ce:
        started = not ce_alive(ce_cfg(cfg))
        try:
            rs = ce_rerank(query, rs, cfg, top=top, autostart=True)
        finally:
            if started and not keep_server:
                ce_server_stop()
    return rs[:k]


# ---------- 키워드 기준선: ripgrep ----------

STOP = {"뭐", "뭐로", "뭘로", "뭐라고", "언제", "어떻게", "왜", "했지", "했었지", "하기로", "하자고", "얘기", "처음", "그거", "거",
        "한", "있지", "했던", "몇", "어디", "무슨", "얼마", "얼마였지", "였지", "이었지", "그때", "적", "있어", "있었지", "말했던",
        "뺐지", "했나", "건", "게", "것", "좀", "꺼낸", "날"}
SUFFIXES = sorted(["으로", "에서", "하기로", "했지", "했었지", "였지", "이었지", "하자고", "했던", "이랑", "랑", "는", "은", "이",
                   "가", "을", "를", "에", "로", "의", "도", "만", "지", "야", "과", "와", "한", "할", "된", "했", "하는"],
                  key=len, reverse=True)
_W = re.compile(r"[0-9A-Za-z][0-9A-Za-z_.\-]*|[가-힣]+")


def keywords(query):
    out = []
    for w in _W.findall(query):
        lw = w.lower()
        if lw in STOP:
            continue
        if re.match(r"[가-힣]", w):
            for s in SUFFIXES:
                if w.endswith(s) and len(w) - len(s) >= 2:
                    w = w[:-len(s)]
                    break
            if w in STOP:
                continue
        if len(w) >= 2 and w.lower() not in out:
            out.append(w.lower())
    return out


def rg_binary():
    """rg 가 PATH 에 없으면 Claude Code 에 든 ripgrep 을 argv0=rg 로 부른다(셸 함수와 같은 방식)."""
    import shutil
    p = shutil.which("rg")
    if p:
        return ["rg"], None
    cl = os.path.realpath(os.path.expanduser("~/.local/bin/claude"))
    return ["rg"], cl


def rg_search(query, k=5, files=None, since_iso=None, days=30, now=None):
    """키워드를 rg 로 찾고(고정 문자열, 대소문자 무시) 메시지마다 맞은 키워드 종류 수 → 횟수 → 최근 순."""
    from .record.collect import ParseError, parse_line
    now = now or time.time()
    if files is None:
        since_ts = now - days * 86400 if days else None
        files = list_files(since_ts)
        since_iso = since_iso or (_iso(since_ts) if since_ts else None)
    kws = keywords(query)
    if not kws or not files:
        return []
    argv, exe = rg_binary()
    cmd = argv + ["-n", "-i", "-F", "--no-heading", "--with-filename"] + sum((["-e", w] for w in kws), []) + list(files)
    p = subprocess.Popen(cmd, executable=exe, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    best = {}
    for raw in p.stdout:
        try:
            ln = raw.decode("utf-8", "replace")
            path, no, js = _split_rg(ln, files)
            m = parse_line(json.loads(js))
        except (ValueError, ParseError, TypeError):
            continue
        if not m or (since_iso and m["ts"] and m["ts"] < since_iso):
            continue
        low = m["text"].lower()
        hit = [w for w in kws if w in low]
        if not hit:
            continue
        key = (len(hit), sum(low.count(w) for w in hit), m["ts"])
        if m["uuid"] not in best or key > best[m["uuid"]][0]:
            best[m["uuid"]] = (key, {"uuid": m["uuid"], "session_id": m["session_id"], "ts": m["ts"], "role": m["role"],
                                     "file": path, "line": int(no), "start": 0, "end": len(m["text"]),
                                     "text": m["text"], "score": key[0], "via": "rg", "keywords": hit,
                                     "indexed_at": None})
    p.wait()
    ranked = sorted(best.values(), key=lambda x: x[0], reverse=True)
    return [r for _, r in ranked[:k]]


def _split_rg(ln, files):
    """rg 출력 '경로:줄:내용' — 경로에 ':' 가 없다고 가정하지 않고 아는 파일 경로로 자른다."""
    for f in files:
        if ln.startswith(f + ":"):
            rest = ln[len(f) + 1:]
            no, js = rest.split(":", 1)
            return f, no, js
    raise ValueError("경로 불명")


def fmt(r, n=110):
    snip = re.sub(r"\s+", " ", r["text"])[:n]
    idx = (" · 색인 %s" % r["indexed_at"][:16]) if r.get("indexed_at") else ""
    return "%s [%s] 세션 %s · 메시지 %s · %s:%d%s\n    %s" % (
        (r["ts"] or "")[:16], r["role"], (r["session_id"] or "")[:8], r["uuid"], r["file"].replace(os.path.expanduser("~"), "~"),
        r["line"], idx, snip)


# ---------- 상위 20 재정렬(작은 모델, 질문당 1회) — 허브가 대화 검색을 직접 부를 때만. 주입 훅에는 쓰지 않는다 ----------

RERANK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["order"],
                 "properties": {"order": {"type": "array", "items": {"type": "string"},
                                          "description": "질문에 답이 되는 순서로 후보 번호(r1…). 관련 없는 것은 빼도 됨"}}}
RERANK_PROMPT = """질문에 답하는 원문을 고르는 일이다. 아래 후보(대화 메시지) 중 질문의 답이 직접 적힌 것, 특히 그 결정·지시를
처음 한 오너 메시지나 그 답을 말한 메시지를 앞으로 오게 순서를 매겨라. 같은 내용을 나중에 요약·되풀이한 것은 뒤로.

질문: {q}

{cands}
"""


def rerank(query, results, model="haiku", timeout=120, c=None):
    """results(검색 상위 20 안팎) → 재정렬한 목록. 실패하면 원래 순서(절대 안 깨짐)."""
    if len(results) < 2:
        return results
    from .record.claude import ClaudeError, run_extract
    from .record.usage import guard_cfg
    lines = []
    for i, r in enumerate(results, 1):
        lines.append("[r%d · %s · %s] %s" % (i, r["role"], (r["ts"] or "")[:16], re.sub(r"\s+", " ", r["text"])[:500]))
    try:
        with guard_cfg(c):
            out, meta = run_extract(RERANK_PROMPT.format(q=query, cands="\n".join(lines)), RERANK_SCHEMA, model, timeout,
                                    kind="conv-재정렬")
    except ClaudeError:
        return results
    order, seen = [], set()
    for x in out.get("order") or []:
        m = re.match(r"r(\d+)$", str(x).strip())
        if m and 1 <= int(m.group(1)) <= len(results) and int(m.group(1)) not in seen:
            seen.add(int(m.group(1)))
            order.append(results[int(m.group(1)) - 1])
    order += [r for i, r in enumerate(results, 1) if i not in seen]
    for r in order:
        r["via"] = (r.get("via") or "") + "+재정렬"
    return order
