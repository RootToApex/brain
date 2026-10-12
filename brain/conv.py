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


def search(query, k=5, mode="hybrid", corpus=None, cfg=None, qvec=None, store=None, weights=None, include_all=False):
    """→ 메시지 단위(같은 UUID 조각은 하나로) 상위 k. 임베딩 없거나 실패면 BM25 로 폴백(via 로 확인).
    BM25 에는 질문의 낱말만(뭐로·했지 같은 말 뺌), 임베딩에는 질문 전체. 오너 메시지는 OWNER_BOOST 배."""
    corpus = corpus or Corpus()
    cfg = cfg or load_config()
    topn = cfg.get("embed", {}).get("topn", 100)
    ranked = corpus.bm25(" ".join(keywords(query)) or query, topn=max(topn, 200))
    via = "bm25"
    if mode in ("hybrid", "vec"):
        vr = None
        try:
            from .embed import load_store, query_vector, vec_rank
            vp, mp = corpus.vec_paths()
            store = store or load_store(vp, mp)
            if store:
                qv = qvec or query_vector(query, cfg)
                if qv:
                    hs = [(i, piece_hash(pc, cfg)) for i, pc in enumerate(corpus.pieces)]
                    vr = vec_rank(qv, store, hs, topn) or None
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
        out.append(_result(pc, s, via, corpus.meta))
        if len(out) >= k:
            break
    return out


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


def rerank(query, results, model="haiku", timeout=120):
    """results(검색 상위 20 안팎) → 재정렬한 목록. 실패하면 원래 순서(절대 안 깨짐)."""
    if len(results) < 2:
        return results
    from .record.claude import ClaudeError, run_extract
    lines = []
    for i, r in enumerate(results, 1):
        lines.append("[r%d · %s · %s] %s" % (i, r["role"], (r["ts"] or "")[:16], re.sub(r"\s+", " ", r["text"])[:500]))
    try:
        out, meta = run_extract(RERANK_PROMPT.format(q=query, cands="\n".join(lines)), RERANK_SCHEMA, model, timeout)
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
