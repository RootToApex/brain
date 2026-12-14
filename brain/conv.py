"""대화 원문 검색: 대화 jsonl 을 메시지 단위로 찾는다.

  ① 키워드 기준선: ripgrep(rg_search) · BM25 단독(search mode=bm25)
  ② (B) brain 확장: BM25 + bge-m3 + RRF(search mode=hybrid). 낮 tick과 야간 정리가 임베딩 대기분을 처리한다.

메시지 추출은 기록 체계 수집기(brain.record.collect.parse_line)를 그대로 쓴다 — 도구 결과·작업 알림·시스템 주입은 빠지고,
서브에이전트 대화와 임시 폴더(claude -p) 대화는 수집기와 같은 규칙으로 뺀다. 같은 메시지 UUID 가 재개 세션에 복사돼 있어도 한 번만.
결과는 원문 위치(세션·메시지 UUID·파일:줄)와 색인 시각을 함께 돌려준다.

색인: data/conv/semantic.json이 base 조각, delta, 벡터 세대를 가리킨다.
이전 형식인 data/conv/{meta.json, pieces.jsonl, bm25.pkl}도 읽는다.
"""
import fcntl
import glob
import json
import math
import os
import pickle
import re
import signal
import subprocess
import sys
import time
import hashlib
import uuid
import shutil
from array import array
from collections import Counter
from contextlib import contextmanager
from itertools import chain

from . import DATA, load_config
from .embed import private_makedirs, private_open, restrict_files, restrict_store_files
from .text import tokenize

CONV_DIR = os.path.join(DATA, "conv")
PIECE_CHARS = 2000  # 임베딩 입력 상한(config embed.max_chars)과 같은 크기로 자른다 — 조각 수 = 임베딩 호출 단위
CTX_CHARS = 0       # 오너 메시지 첫 조각 임베딩에 앞 허브 응답 끝부분을 붙이는 길이. 붙이면 순위가 나빠져 끔(0)


def _rec_cfg():
    from .record import cfg
    return cfg()


def list_files(since_ts=None, rc=None):
    """수집기와 같은 대상: ~/.claude/projects/*/*.jsonl 중 임시 폴더 제외. since_ts(초)보다 오래 안 바뀐 파일은 뺀다."""
    from .record import collect
    out = []
    for p in collect.list_files(rc or _rec_cfg()):
        try:
            if since_ts and os.path.getmtime(p) < since_ts:
                continue
        except OSError:
            continue
        out.append(p)
    return out


def file_fingerprint(st):
    return "%d:%d" % (st.st_mtime_ns, st.st_size)


def iter_messages(files, since_iso=None, inventory=None):
    """→ dict(uuid, session_id, file, line(1부터), ts, role, text). UUID 전역 한 번. 파서 실패 줄은 센다.
    inventory 를 주면 끝까지 읽은 파일만 {경로: {fingerprint, keys}} 로 남긴다. keys 에는 다른 파일과 겹치는 메시지도 든다.
    since_iso 로 뺀 메시지가 있으면 fingerprint 는 None(다음 낮 갱신이 다시 읽는다). 못 읽은 파일은 inventory 에 없고 메시지도 내지 않는다."""
    from .record.collect import ParseError, parse_line
    seen = set()
    stats = {"parse_errors": 0}
    for p in files:
        rows, prev_hub = [], ""
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                fingerprint = file_fingerprint(os.fstat(f.fileno()))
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
                    if since_iso and m["ts"] and m["ts"] < since_iso:
                        fingerprint = None
                        continue
                    m["file"], m["line"] = p, no
                    rows.append(m)
        except OSError:
            continue
        if inventory is not None:
            inventory[p] = dict(fingerprint=fingerprint, keys=list(dict.fromkeys(map(message_key, rows))))
        for m in rows:
            if m["uuid"] not in seen:
                seen.add(m["uuid"])
                yield m
    iter_messages.stats = stats


def iter_app_messages(export_dir, paths, inventory):
    """내보내기 파일마다 읽은 메시지와 inventory. 사본끼리 겹치는 메시지는 파일마다 나온다."""
    from .claude_app import iter_export_messages
    for path in paths:
        fingerprint = file_fingerprint(os.stat(path))
        rows = list(iter_export_messages(export_dir, paths=[path]))
        inventory[path] = dict(fingerprint=fingerprint, keys=[message_key(m) for m in rows])
        yield from rows


def split_pieces(text, size=PIECE_CHARS):
    """긴 메시지는 size 자씩(생략 없음). → [(start, end)]"""
    if len(text) <= size:
        return [(0, len(text))]
    return [(s, min(len(text), s + size)) for s in range(0, len(text), size)]


def _iso(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts))


def build(days=30, out_dir=None, files=None, now=None, size=PIECE_CHARS, ctx_chars=CTX_CHARS, app_export=None):
    """대화를 다시 읽어 조각·BM25 역색인·파일 목록을 한 세대로 만들고, 다 만든 뒤 포인터로 공개한다. 첫 색인도 같다.
    days=None 이면 남아 있는 대화 전부. 못 읽은 파일의 조각은 이전 세대 것을 이어 쓴다."""
    from .embed import save_store
    export_dir = app_export if app_export is not None else (
        load_config().get("claude_app_export") if out_dir is None else None
    )
    out_dir = out_dir or CONV_DIR
    with writer_lock(out_dir) as got:
        if not got:
            raise RuntimeError('대화 writer 실행 중')
        state = load_semantic_state(out_dir)
        previous, store = semantic_snapshot(out_dir, state, segmented=True)
        directory = os.path.join(out_dir, 'base-' + uuid.uuid4().hex)
        meta, pieces, inventory, unreadable = _write_base(directory, days, files, now, size, ctx_chars, export_dir)
        present = {message_key(p) for p in pieces}
        kept = [p for p in previous if p['file'] in unreadable and message_key(p) not in present]
        inventory.update((path, dict(fingerprint=None, keys=[])) for path in unreadable)
        by_message = {}
        for p in pieces + kept:
            by_message.setdefault(message_key(p), []).append(p)
        for key in dict.fromkeys(map(message_key, kept)):
            inventory[by_message[key][0]['file']]['keys'].append(key)
        wanted = {piece_id(p): piece_hash(p) for p in pieces + kept}
        state['stale_hashes'] = stale_piece_hashes(previous, wanted, store, state, None)
        if store:
            retained = set(wanted.values()) | set(state['stale_hashes'].values())
            hashes = [h for h in store['hashes'] if h in retained]
            save_store(store['model'], store['dim'], hashes, hashes, vector_matrix(store, hashes),
                       os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json'),
                       input_version='conv-v1', model_id=store.get('model_id'))
        have = set(store['hashes']) if store else set()
        update_pending(state, wanted.values(), have, time.time() if now is None else now)
        state.update(base_dir=directory, delta=kept, replaced=[], vector_dir=None, files=inventory,
                     fingerprints={key: message_fingerprint(pcs) for key, pcs in by_message.items()},
                     built_at=meta['built_at'])
        publish_semantic_state(out_dir, state)
        return meta


def _write_base(directory, days, files, now, size, ctx_chars, export_dir):
    """새 세대 폴더에 조각과 역색인을 쓴다. → (meta, 조각, 파일별 목록, 못 읽은 파일)."""
    from .claude_app import export_message_files
    t0 = time.time()
    since_ts = (now or t0) - days * 86400 if days else None
    since_iso = _iso(since_ts) if since_ts else None
    files = files if files is not None else list_files(since_ts)
    inventory = {}
    pieces, n_msgs = [], 0
    n_app, seen = 0, set()
    for m in chain(iter_messages(files, since_iso, inventory),
                   iter_app_messages(export_dir, export_message_files(export_dir) if export_dir else (), inventory)):
        if m["uuid"] in seen:
            continue
        seen.add(m["uuid"])
        is_app = "title" in m
        n_app += int(is_app)
        n_msgs += 1
        pieces.extend(message_pieces(m, {'embed': {'max_chars': size}}, ctx_chars=ctx_chars))
    perr = getattr(iter_messages, "stats", {}).get("parse_errors", 0)
    unreadable = {p for p in files if p not in inventory}
    post, dl = piece_index(pieces)
    restrict_conversation_files(directory)
    meta = {"built_at": _iso(time.time()) + "Z", "days": days, "since": since_iso, "files": len(files),
            "unreadable": len(unreadable), "messages": n_msgs, "claude_app_messages": n_app, "pieces": len(pieces),
            "piece_chars": size, "ctx_chars": ctx_chars, "parse_errors": perr, "sec": round(time.time() - t0, 1)}
    _atomic(os.path.join(directory, "pieces.jsonl"), "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pieces))
    with open(os.path.join(directory, "bm25.pkl"), "wb", opener=private_open) as f:
        pickle.dump({"post": post, "dl": dl}, f, protocol=pickle.HIGHEST_PROTOCOL)
    _atomic(os.path.join(directory, "meta.json"), json.dumps(meta, ensure_ascii=False, indent=1))
    return meta, pieces, inventory, unreadable


def _atomic(path, text):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8", opener=private_open) as f:
        f.write(text)
    os.replace(tmp, path)


def restrict_conversation_files(directory):
    if os.path.dirname(directory) == DATA:
        private_makedirs(DATA)
    private_makedirs(directory)
    restrict_files(os.path.join(directory, name) for name in ('pieces.jsonl', 'bm25.pkl', 'meta.json'))
    restrict_store_files(os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json'))


@contextmanager
def writer_lock(out_dir):
    restrict_conversation_files(out_dir)
    with open(os.path.join(out_dir, 'semantic.lock'), 'a', opener=private_open) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Corpus:
    def __init__(self, out_dir=None, *, with_bm25=True, segmented=False):
        out_dir = out_dir or CONV_DIR
        self.dir = out_dir
        pointer = os.path.join(out_dir, 'semantic.json')
        if os.path.exists(pointer):
            for attempt in range(2):
                with open(pointer, encoding='utf-8') as f:
                    published = json.load(f)
                try:
                    state = _read_semantic_delta(out_dir, published)
                except FileNotFoundError:
                    if attempt == 0:
                        continue
                    state = None
                except (_CorruptDelta, json.JSONDecodeError, UnicodeDecodeError):
                    state = None
                base = (published if state is None else state).get('base_dir') or out_dir
                if state is None:
                    from .embed import load_store
                    try:
                        with open(os.path.join(base, 'pieces.jsonl'), encoding='utf-8') as f:
                            base_pieces = [json.loads(line) for line in f if line.strip()]
                    except FileNotFoundError:
                        continue
                    pieces = base_pieces
                    store = load_store(os.path.join(base, 'vectors.f32'),
                                       os.path.join(base, 'vectors_meta.json')) or False
                else:
                    base_pieces = load_base_pieces(base)
                    pieces, store = semantic_snapshot(out_dir, state, base_pieces=base_pieces, segmented=segmented)
                post, dl = semantic_index(base, base_pieces, pieces) if with_bm25 else ({}, [])
                # base와 벡터 로더도 삭제 경합에서 빈 값을 돌려줄 수 있다.
                with open(pointer, encoding='utf-8') as f:
                    current = json.load(f)
                if current != published:
                    try:
                        with open(pointer + '.previous', encoding='utf-8') as f:
                            if json.load(f) != published:
                                continue
                    except FileNotFoundError:
                        continue
                if state is None:
                    self.meta = dict(built_at=None, semantic_error='delta_unavailable')
                else:
                    self.semantic_state = state
                    self.meta = dict(built_at=state.get('built_at'), pieces=len(pieces))
                self.pieces, self._store = pieces, store
                self.post, self.dl = post, dl
                self.avg = sum(dl) / len(dl) if dl else 1.0
                return
            raise RuntimeError('대화 세대를 읽지 못함. 다시 검색하세요.')
        p = os.path.join(out_dir, "meta.json")
        if not os.path.exists(p):
            raise SystemExit("대화 색인 없음 — 먼저 `brain conv-index`")
        with open(p, encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(os.path.join(out_dir, "pieces.jsonl"), encoding="utf-8") as f:
            self.pieces = [json.loads(x) for x in f if x.strip()]
        self.post, self.dl = semantic_index(out_dir, self.pieces, self.pieces) if with_bm25 else ({}, [])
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
    if pc.get('input_version') == 'conv-v1':
        value = ('허브: %s\n오너: %s' % (pc['ctx'], pc['text'])) if pc.get('ctx') else pc['text']
        if len(value) > mx:
            raise ValueError('대화 조각 입력 예산 초과')
        return value
    if pc.get("ctx"):
        return ("허브: %s\n오너: %s" % (pc["ctx"], pc["text"]))[:mx]
    return pc["text"][:mx]


def message_key(message):
    source = 'claude_app' if 'title' in message else message.get('source', 'claude_code')
    return source + ':' + message['uuid']


def message_fingerprint(pieces):
    from .embed import text_hash
    return text_hash(json.dumps(pieces, sort_keys=True, ensure_ascii=False))


def message_pieces(message, cfg=None, ctx_chars=None):
    """수집기의 byte 위치와 conv 줄 위치를 구분하고 문맥도 입력 예산에 넣는다."""
    m = dict(message)
    if m.get('location_kind') == 'byte':
        offset = m['line']
        with open(m['file'], 'rb') as f:
            m['line'] = f.read(offset).count(b'\n') + 1
        m['byte_offset'] = offset
        m['location_kind'] = 'line'
    if 'title' in m:
        m['source'] = 'claude_app'
        m['location_kind'] = 'message'
    limit = (cfg or {}).get('embed', {}).get('max_chars', PIECE_CHARS)
    ctx_chars = CTX_CHARS if ctx_chars is None else ctx_chars
    context = m.get('prev_hub', '')[-ctx_chars:] if m['role'] == 'user' and ctx_chars else ''
    context = context[:max(0, limit - len('허브: \n오너: ') - 1)]
    out, start = [], 0
    while start < len(m['text']):
        ctx = context if start == 0 else ''
        budget = limit - (len(ctx) + len('허브: \n오너: ') if ctx else 0)
        end = min(len(m['text']), start + budget)
        pc = {k: v for k, v in m.items() if k not in ('prev_hub', 'extra')}
        pc.update(start=start, end=end, text=m['text'][start:end], input_version='conv-v1')
        if ctx:
            pc['ctx'] = ctx
        out.append(pc)
        start = end
    return out


def piece_index(pieces):
    post, dl = {}, []
    for i, pc in enumerate(pieces):
        tf = Counter(tokenize(pc['text']))
        dl.append(sum(tf.values()))
        for word, count in tf.items():
            post.setdefault(word, []).append((i, count))
    return post, dl


def semantic_index(base, base_pieces, pieces):
    path = os.path.join(base, 'bm25.pkl')
    try:
        if os.stat(path).st_mtime_ns < os.stat(os.path.join(base, 'pieces.jsonl')).st_mtime_ns:
            return piece_index(pieces)
        with open(path, 'rb') as f:
            saved = pickle.load(f)
        post, dl = saved['post'], saved['dl']
        if not isinstance(post, dict) or not isinstance(dl, list) or len(dl) != len(base_pieces):
            return piece_index(pieces)
        base_count = len(base_pieces)
        if len(pieces) >= base_count and all(a is b for a, b in zip(pieces, base_pieces)):
            extra, lengths = piece_index(pieces[base_count:])
            for term, entries in extra.items():
                post.setdefault(term, []).extend((base_count + i, n) for i, n in entries)
            return post, dl + lengths
        positions = {id(p): i for i, p in enumerate(pieces)}
        remap = [positions.get(id(p)) for p in base_pieces]
        base_positions = {i for i in remap if i is not None}
        lengths = [0] * len(pieces)
        for old, new in enumerate(remap):
            if new is not None:
                lengths[new] = dl[old]
        delta = [i for i in range(len(pieces)) if i not in base_positions]
        extra, extra_lengths = piece_index([pieces[i] for i in delta])
        for i, length in zip(delta, extra_lengths):
            lengths[i] = length
        result = {}
        for term, entries in post.items():
            kept = [(remap[i], n) for i, n in entries if remap[i] is not None]
            if kept:
                result[term] = kept
        for term, entries in extra.items():
            result.setdefault(term, []).extend((delta[i], n) for i, n in entries)
        # 보통 남은 base 뒤에 delta가 붙는다. 중복 좌표가 순서를 바꾼 경우도 점수 동률 순서를 보존한다.
        ordered = [i for i in remap if i is not None] + delta
        if ordered != list(range(len(pieces))):
            for entries in result.values():
                entries.sort()
        return result, lengths
    except (OSError, EOFError, pickle.PickleError, TypeError, ValueError, KeyError, IndexError, AttributeError):
        return piece_index(pieces)


def load_semantic_state(out_dir):
    pointer = os.path.join(out_dir, 'semantic.json')
    try:
        with open(pointer, encoding='utf-8') as f:
            p = json.load(f)
    except FileNotFoundError:
        return dict(base_dir=out_dir, delta=[], replaced=[], fingerprints={}, files={}, pending=[],
                    cursor=0, failures=0, retry_at=0, last_tick=None, vector_dir=None)
    return _read_semantic_delta(out_dir, p)


class _CorruptDelta(ValueError):
    pass


def _read_semantic_delta(out_dir, pointer):
    name = pointer.get('file')
    if not isinstance(name, str) or name in ('', '.', '..') or os.path.basename(name) != name:
        raise ValueError('대화 세대 파일 이름 오류')
    with open(os.path.join(out_dir, name), 'rb') as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != pointer['checksum']:
        raise _CorruptDelta('대화 세대 checksum 불일치')
    return json.loads(raw)


def publish_semantic_state(out_dir, state):
    """완성된 delta와 queue를 한 포인터로 공개한다. base는 매 회차 다시 쓰지 않는다."""
    restrict_conversation_files(out_dir)
    name = 'delta-' + uuid.uuid4().hex + '.json'
    raw = json.dumps(state, ensure_ascii=False).encode('utf-8')
    with open(os.path.join(out_dir, name), 'wb', opener=private_open) as f:
        f.write(raw)
    pointer = os.path.join(out_dir, 'semantic.json')
    if os.path.exists(pointer):
        with open(pointer, encoding='utf-8') as f:
            _atomic(pointer + '.previous', f.read())
    _atomic(pointer, json.dumps(dict(file=name, checksum=hashlib.sha256(raw).hexdigest(), base_dir=state['base_dir'])))
    _prune_semantic(out_dir, state, name)


def _prune_semantic(out_dir, state, name):
    """현재·직전 완성 세대와 그 base/벡터만 보존한다."""
    names = {name}
    states = [state]
    try:
        with open(os.path.join(out_dir, 'semantic.json.previous'), encoding='utf-8') as f:
            previous = json.load(f)
        states.append(_read_semantic_delta(out_dir, previous))
        names.add(previous['file'])
    except (FileNotFoundError, ValueError):
        pass
    directories = {s.get(key) for s in states for key in ('base_dir', 'vector_dir')}
    for path in glob.glob(os.path.join(out_dir, 'delta-*.json')):
        if os.path.basename(path) in names:
            restrict_files([path])
        else:
            os.remove(path)
    for pattern in ('base-*', 'vectors-*'):
        for path in glob.glob(os.path.join(out_dir, pattern)):
            if os.path.isdir(path):
                if path in directories:
                    restrict_conversation_files(path)
                else:
                    shutil.rmtree(path)


def load_base_pieces(base):
    try:
        with open(os.path.join(base, 'pieces.jsonl'), encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def semantic_pieces(base_pieces, state):
    replaced = set(state['replaced'])
    pieces = [p for p in base_pieces if message_key(p) not in replaced] + state['delta']
    return list({(message_key(p), p['start'], p['end']): p for p in pieces}.values())


def semantic_snapshot(out_dir, state, cfg=None, *, base_pieces=None, segmented=False):
    from .embed import load_store
    base = state.get('base_dir') or out_dir
    pieces = semantic_pieces(load_base_pieces(base) if base_pieces is None else base_pieces, state)
    stores = {}
    for directory in (base, state.get('vector_dir')):
        if directory:
            expected = (cfg or {}).get('embed', {})
            st = load_store(os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json'),
                            model=expected.get('model'))
            if st and expected.get('model_id', expected.get('model')) not in (None, st.get('model_id', st['model'])):
                st = None
            if st:
                stores[directory] = st
    if not stores:
        return pieces, None
    last = next(reversed(stores.values()))
    model, dim = last['model'], last['dim']
    model_id = last.get('model_id', model)
    rows = {}
    for st in stores.values():
        if (st['model'], st['dim'], st.get('model_id', st['model'])) == (model, dim, model_id):
            for i, h in enumerate(st['hashes']):
                rows[h] = st['vecs'], i * dim
    result = dict(model=model, model_id=model_id, dim=dim, hashes=list(rows), ids=list(rows), rows=rows)
    if segmented:
        base_store = stores.get(base)
        # writer는 호환되지 않는 base 행도 이전과 같이 delta 중복 제거에서만 고려한다.
        result['base_hashes'] = set(base_store['hashes']) if base_store else set()
    else:
        result['vecs'] = (last['vecs'] if len(stores) == 1 and len(rows) == len(last['hashes'])
                          else vector_matrix(result, result['hashes']))
        del result['rows']
    return pieces, result


def vector_row(store, h):
    data, offset = store['rows'][h]
    return data[offset:offset + store['dim']]


def vector_matrix(store, hashes):
    matrix = array('f')
    for h in hashes:
        matrix.extend(vector_row(store, h))
    return matrix


def piece_id(p):
    return '%s:%d-%d' % (message_key(p), p['start'], p['end'])


def stale_piece_hashes(previous, wanted, store, state, cfg):
    if not store:
        return {}
    have = store['rows']
    stale = state.get('stale_hashes', {})
    missing = {key for key, h in wanted.items() if h not in have}
    if not missing:
        return {}
    positions = {key.rpartition('-')[0] for key in missing}
    by_id, by_start = {}, {}
    for p in previous:
        key = piece_id(p)
        start = key.rpartition('-')[0]
        if start in positions:
            h = piece_hash(p, cfg)
            by_id[key] = h if h in have else stale.get(key)
            by_start[start] = None if start in by_start else by_id[key]
    result = {}
    for key in missing:
        h = by_id.get(key) or by_start.get(key.rpartition('-')[0])
        if h in have:
            result[key] = h
    return result


def piece_store_hash(p, cfg, stale, have):
    h = piece_hash(p, cfg)
    return stale.get(piece_id(p), h) if stale and h not in have else h


def pending_hashes(queued, wanted, have):
    missing = set(wanted) - have
    return list(dict.fromkeys(h for h in chain(queued, wanted) if h in missing))


def update_pending(state, wanted, have, now):
    wanted = list(wanted)
    queued = set(state['pending'])
    pending = pending_hashes(state['pending'], wanted, have)
    since = state.get('pending_since', {})
    state['pending'] = pending
    state['pending_since'] = {h: since.get(h, state.get('queue_since', now)) if h in queued else now
                              for h in pending}
    state['queue_since'] = min(state['pending_since'].values(), default=now)


def compact(out_dir=None, cfg=None, locked=False, state=None, *, snapshot=None):
    """모델 호출 없이 base+delta를 완성 세대에 복사한 뒤 포인터를 교체한다."""
    out_dir = out_dir or CONV_DIR
    if not locked:
        with writer_lock(out_dir) as got:
            return compact(out_dir, cfg, locked=True) if got else False
    from .embed import save_store
    state = load_semantic_state(out_dir) if state is None else state
    pieces, store = semantic_snapshot(out_dir, state, cfg, segmented=True) if snapshot is None else snapshot
    directory = os.path.join(out_dir, 'base-' + uuid.uuid4().hex)
    os.mkdir(directory, 0o700)
    _atomic(os.path.join(directory, 'pieces.jsonl'), ''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in pieces))
    post, dl = piece_index(pieces)
    with open(os.path.join(directory, 'bm25.pkl'), 'wb', opener=private_open) as f:
        pickle.dump(dict(post=post, dl=dl), f, protocol=pickle.HIGHEST_PROTOCOL)
    _atomic(os.path.join(directory, 'meta.json'), json.dumps(dict(built_at=state.get('built_at'), pieces=len(pieces))))
    if store:
        wanted = {piece_hash(p, cfg) for p in pieces}
        wanted.update(state.get('stale_hashes', {}).values())
        hashes = [h for h in store['hashes'] if h in wanted]
        save_store(store['model'], store['dim'], hashes, hashes, vector_matrix(store, hashes),
                   os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json'),
                   input_version='conv-v1', model_id=store.get('model_id'))
        if snapshot is not None:
            store['base_hashes'] = set(hashes)
    state.update(base_dir=directory, delta=[], replaced=[], vector_dir=None)
    publish_semantic_state(out_dir, state)
    return True


def piece_hash(pc, cfg=None):
    from .embed import text_hash
    return text_hash(piece_embed_text(pc, cfg))


def embed_sync(corpus=None, cfg=None, log=None, embed_fn=None):
    """(B) 임베딩 — 무겁다(CPU 부담이 큼). 해시 같으면 재사용."""
    from .embed import sync
    cfg = cfg or load_config()
    corpus = corpus or Corpus()
    if hasattr(corpus, 'semantic_state'):
        return _embed_semantic(corpus.dir, cfg, log, embed_fn)
    vp, mp = corpus.vec_paths()
    chunks = [{"path": pc["uuid"], "start": pc["start"], "end": pc["end"], "heading": "", "text": piece_embed_text(pc, cfg)}
              for pc in corpus.pieces]
    return sync(chunks, cfg, embed_fn=embed_fn, vec_path=vp, meta_path=mp, log=log, text_fn=lambda c: c["text"])


def _embed_semantic(out_dir, cfg, log, embed_fn):
    from .embed import save_store, sync
    with writer_lock(out_dir) as got:
        if not got:
            raise RuntimeError('대화 writer 실행 중')
        state = load_semantic_state(out_dir)
        pieces, store = semantic_snapshot(out_dir, state, cfg)
        directory = os.path.join(out_dir, 'vectors-' + uuid.uuid4().hex)
        os.mkdir(directory, 0o700)
        vp, mp = os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json')
        if store:
            save_store(store['model'], store['dim'], store['ids'], store['hashes'], store['vecs'], vp, mp,
                       input_version='conv-v1', model_id=store.get('model_id'))
        chunks = [dict(path=message_key(p), start=p['start'], end=p['end'], text=piece_embed_text(p, cfg)) for p in pieces]
        result = sync(chunks, cfg, embed_fn=embed_fn, vec_path=vp, meta_path=mp, log=log,
                      text_fn=lambda c: c['text'], input_version='conv-v1')
        state.update(vector_dir=directory, pending=[], pending_since={}, stale_hashes={},
                     cursor=state['cursor']+result['new'])
        publish_semantic_state(out_dir, state)
        return result


def estimate(corpus=None, rate=5.0):
    """임베딩 예상: 아직 벡터 없는 조각 수 / rate(초당 조각)."""
    from .embed import load_store
    corpus = corpus or Corpus()
    vp, mp = corpus.vec_paths()
    st = _load_store(corpus) if hasattr(corpus, 'semantic_state') else load_store(vp, mp)
    have = set(st["hashes"]) if st else set()
    cfg = load_config()
    need = len({piece_hash(pc, cfg) for pc in corpus.pieces} - have)
    return {"pieces": len(corpus.pieces), "need": need, "rate": rate, "sec": need / rate}


def _result(pc, score, via, meta):
    result = {"uuid": pc["uuid"], "session_id": pc["session_id"], "ts": pc["ts"], "role": pc["role"],
            "file": pc["file"], "line": pc["line"], "start": pc["start"], "end": pc["end"],
            "text": pc["text"], "score": score, "via": via, "indexed_at": meta.get("built_at")}
    for key in ('location_kind', 'byte_offset'):
        if key in pc:
            result[key] = pc[key]
    if pc.get("source") == "claude_app":
        result.update(source=pc["source"], title=pc.get("title", ""))
    return result


COMPACT = "This session is being continued from a previous conversation"
OWNER_BOOST = 1.3  # 오너 메시지 가중. BM25 는 질문 낱말만 쓴다


def _skip(pc):
    """대화 압축 요약(전 대화를 다시 적은 긴 글)·서브에이전트 보고는 결과에서 뺀다 — 같은 내용을 다시 말해 원문 자리를 밀어냄."""
    return pc["role"] == "agent" or (pc["start"] == 0 and pc["text"].startswith(COMPACT))


def _piece_rows(corpus, store, cfg):
    """조각 → (조각 번호, 임베딩 해시) — 질문마다 2만여 번 sha1 을 다시 하지 않게 코퍼스에 한 번만."""
    key = (id(store), (cfg or {}).get("embed", {}).get("max_chars", PIECE_CHARS))
    if getattr(corpus, "_hs_key", None) != key:
        stale = getattr(corpus, 'semantic_state', {}).get('stale_hashes', {})
        have = set(store['hashes']) if stale else ()
        corpus._hs = [(i, piece_store_hash(pc, cfg, stale, have)) for i, pc in enumerate(corpus.pieces)]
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
    ranked = sorted(((sc * (OWNER_BOOST if corpus.pieces[i]["role"] == "user"
                           and corpus.pieces[i].get("source") != "claude_app" else 1.0), i) for sc, i in ranked),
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
# 낮 tick 이후 아직 색인되지 않은 메시지만 BM25로 찾아(df는 색인 + 새 조각) 결과에 섞는다.
# 원문 자동 탐색은 운영 색인(CONV_DIR)에서만 한다.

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
    BM25 에는 질문의 낱말만(뭐로·했지 같은 말 뺌), 임베딩에는 질문 전체. Code 오너 메시지는 OWNER_BOOST 배.
    fresh=True 면 색인 뒤에 바뀐 대화(당일)를 증분 BM25 로 보완해 섞는다(운영 색인일 때만)."""
    corpus = corpus or Corpus()
    cfg = cfg or load_config()
    ranked, via = _ranked(query, mode, corpus, cfg, qvec, store, weights, include_all)
    res = [_result(corpus.pieces[i], s, via, corpus.meta) for s, i in ranked[:k]]
    if fresh:
        res = merge_fresh(res, fresh_results(query, corpus), k, cfg)
    return res


# ---------- 로컬 교차 인코더 재정렬(bge-reranker-v2-m3 GGUF, llama-server /v1/rerank) ----------
# 정답이 후보 안에 있는데 순위가 밀리는 문제용. 교차 인코더 순서만 쓰면 오히려 나빠져서,
# 앞 단계 순위와 교차 인코더 순위를 RRF(k=10)로 섞는다. Code 오너 메시지는 교차 점수에 +1.
# 서버가 없으면 autostart 설정일 때 띄우고(스레드 절반 이하), 그래도 안 되면 원래 순서(절대 안 깨짐).

CE_DEFAULTS = {"url": "http://127.0.0.1:8091", "model": "~/.cache/brain/models/bge-reranker-v2-m3-Q8_0.gguf",
               "threads": 6, "autostart": True, "idle_sleep_sec": 1800, "top": 40, "max_chars": 1000,
               "blend_k": 10, "owner_bonus": 1.0, "timeout_sec": 30, "start_wait_sec": 30}
CE_LOG = os.path.expanduser("~/.local/state/brain/reranker.log")
_CE_PROCESSES = set()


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


def ce_server_start(cfg=None, wait=True, *, started=None):
    """llama-server 를 떼어 띄운다(이미 살아 있으면 그대로). → 준비됐나."""
    rc = ce_cfg(cfg)
    if ce_alive(rc):
        return True
    if not os.path.exists(os.path.expanduser(rc["model"])):
        return False
    os.makedirs(os.path.dirname(CE_LOG), exist_ok=True)
    try:
        with open(CE_LOG, "ab") as log:
            process = subprocess.Popen(ce_server_cmd(rc), stdout=log, stderr=log,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    _CE_PROCESSES.add(process)
    if started is not None:
        started.append(process)
    return not wait or _ce_wait(rc)


def _ce_wait(rc):
    t0 = time.time()
    while time.time() - t0 < rc["start_wait_sec"]:
        if ce_alive(rc):
            return True
        time.sleep(0.5)
    return False


def ce_server_stop(*, processes=None):
    """현재 프로세스가 시작한 재정렬 서버에만 종료 신호를 보낸다."""
    stopped = False
    for process in tuple(_CE_PROCESSES if processes is None else processes):
        if process not in _CE_PROCESSES:
            continue
        if process.poll() is None:
            process.terminate()
            stopped = True
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
        _CE_PROCESSES.discard(process)
    return stopped


def _ce_start_time(pid):
    """PID가 재사용되어도 구별할 수 있는 운영체제의 프로세스 시작 시각."""
    try:
        if sys.platform == 'darwin':
            import ctypes

            class BSDInfo(ctypes.Structure):
                # <sys/proc_info.h>의 proc_bsdinfo. 끝의 두 필드는 초와 마이크로초다.
                _fields_ = [('flags_and_ids', ctypes.c_uint32 * 12), ('names', ctypes.c_char * 48),
                            ('file_and_job_info', ctypes.c_uint32 * 6),
                            ('start_sec', ctypes.c_uint64), ('start_usec', ctypes.c_uint64)]

            info = BSDInfo()
            proc_pidinfo = ctypes.CDLL('/usr/lib/libproc.dylib').proc_pidinfo
            proc_pidinfo.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
            length = proc_pidinfo(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info))
            if length == ctypes.sizeof(info):
                return '%d.%06d' % (info.start_sec, info.start_usec)
        elif sys.platform.startswith('linux'):
            with open('/proc/%d/stat' % pid, encoding='utf-8') as f:
                ticks = f.read().rsplit(')', 1)[1].split()[19]  # field 22, in clock ticks
            with open('/proc/sys/kernel/random/boot_id', encoding='ascii') as f:
                return f.read().strip() + ':' + ticks
    except (OSError, IndexError, ValueError):
        pass
    return None


def ce_saved_server(action, cfg=None):
    """별도 CLI 호출 사이에서 start가 남긴 서버 식별을 사용한다."""
    import fcntl

    rc = ce_cfg(cfg)
    path = os.path.splitext(CE_LOG)[0] + '.json'
    try:
        if action == 'start':
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.lock', 'a', opener=private_open) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                with open(path, encoding='utf-8') as f:
                    saved = json.load(f)
            except (OSError, ValueError):
                saved = {}
            if not isinstance(saved, dict):
                saved = {}
            pid, started_at = saved.get('pid'), saved.get('started_at')
            matches = (type(pid) is int and 1 < pid <= 0x7fffffff and isinstance(started_at, str)
                       and bool(started_at) and _ce_start_time(pid) == started_at)
            if action == 'stop':
                if not matches:
                    return False
                os.kill(pid, signal.SIGTERM)
                return True
            if matches:
                return ce_alive(rc) or _ce_wait(rc)
            started = []
            if not ce_server_start(cfg, wait=False, started=started):
                return False
            if not started:  # 이미 준비된 서버는 이 호출이 시작한 서버가 아니다.
                return True
            process = started[0]
            try:
                started_at = _ce_start_time(process.pid)
                if not started_at:
                    raise OSError('프로세스 시작 시각 확인 실패')
                _atomic(path, json.dumps(dict(pid=process.pid, started_at=started_at)))
            except OSError:
                ce_server_stop(processes=started)
                return False
            return _ce_wait(rc)
    except OSError:
        return False


def parse_rerank(response, count, *, strict=True, error='ce_response'):
    """응답 순서와 기존 경로별 응답 검사 조건을 보존한다."""
    results = response['results']
    scores = {int(item['index']): float(item['relevance_score']) for item in results}
    if (strict and len(results) != count) or set(scores) != set(range(count)):
        raise ValueError(error)
    if strict and not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(error)
    return scores


def ce_rerank(query, results, cfg=None, top=None, max_chars=None, post=None, blend=True, autostart=None,
              *, started=None):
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
            if not ce_alive(rc) and not ((rc["autostart"] if autostart is None else autostart)
                                        and ce_server_start(cfg, started=started)):
                return results

            def post(body):
                return _http_json(rc["url"] + "/v1/rerank", body, timeout=rc["timeout_sec"])
        out = post({"query": query, "documents": docs, "top_n": len(docs)})
        sc = parse_rerank(out, len(docs), strict=False)
    except Exception:
        return results
    adj = {i: sc[i] + (rc["owner_bonus"] if head[i].get("role") == "user"
                      and head[i].get("source") != "claude_app" else 0.0) for i in sc}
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


def deep_search(query, k=5, corpus=None, cfg=None, ce=False, keep_server=False, fresh=True):
    """대화 검색 기본: BM25 + bge-m3 혼합 검색(RRF) → 상위 k. 교차 재정렬(ce=True, `--ce`)은 켠 때만:
    서버가 안 떠 있으면 띄우고 검색이 끝나면 내린다(메모리에 계속 남지 않게). keep_server=True 면 내리지 않는다(시험이 연속 호출할 때).
    교차 서버가 없으면 그 단계만 건너뛴다."""
    cfg = cfg or load_config()
    top = ce_cfg(cfg)["top"]
    n = max(k, top) if ce else k
    rs = search(query, n, mode="hybrid", corpus=corpus, cfg=cfg, fresh=fresh)
    if ce:
        started = []
        try:
            rs = ce_rerank(query, rs, cfg, top=top, autostart=True, started=started)
        finally:
            if started and not keep_server:
                ce_server_stop(processes=started)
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
    if r.get("source") == "claude_app":
        return "[claude 앱] %s · %s [%s] · 메시지 %s · %s:%d%s\n    %s" % (
            re.sub(r"\s+", " ", r.get("title") or "제목 없음"), (r["ts"] or "")[:16], r["role"],
            r["uuid"], r["file"], r["line"], idx, snip)
    return "%s [%s] 세션 %s · 메시지 %s · %s:%d%s\n    %s" % (
        (r["ts"] or "")[:16], r["role"], (r["session_id"] or "")[:8], r["uuid"], r["file"].replace(os.path.expanduser("~"), "~"),
        r["line"], idx, snip)
