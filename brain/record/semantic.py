"""낮 로컬 전용 의미 갱신. 외부 전송·추출·worker 진입점과 분리한다."""
import fcntl
import json
import os
import time
import uuid
import sqlite3
from array import array
from contextlib import contextmanager

from .. import conv, load_config
from ..embed import _validate_vectors, load_store, save_store, text_hash


@contextmanager
def writer_lock(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'semantic.lock'), 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def publish_vectors(out_dir, state, cache, cfg):
    directory = os.path.join(out_dir, 'vectors-' + uuid.uuid4().hex)
    os.mkdir(directory)
    dim = len(next(iter(cache.values()))) if cache else 0
    model = cfg.get('embed', {}).get('model', 'bge-m3')
    save_store(model, dim, list(cache), list(cache), array('f', (v for row in cache.values() for v in row)),
               os.path.join(directory, 'vectors.f32'), os.path.join(directory, 'vectors_meta.json'),
               input_version='conv-v1', model_id=cfg.get('embed', {}).get('model_id', model))
    state['vector_dir'] = directory


def _request(texts, cfg, timeout):
    """같은 프로세스에서 남은 예산을 HTTP timeout으로 전달한다. 마감은 호출 뒤 확인한다."""
    from ..embed import ollama_embed
    return ollama_embed(texts, cfg, timeout=timeout)


def drain_pending(state, pieces, store, cfg, out_dir, embed_fn=None, clock=time.monotonic,
                  deadline=None, max_batches=2):
    """FIFO 고유 해시 최대 8×2. 공개가 성공해야 pending/cursor가 전진한다."""
    started = clock()
    deadline = started + 10 if deadline is None else deadline
    cache = {}
    if store:
        d = store['dim']
        cache = {h: list(store['vecs'][i*d:(i+1)*d]) for i, h in enumerate(store['hashes'])}
    texts = {conv.piece_hash(p, cfg): conv.piece_embed_text(p, cfg) for p in pieces}
    pending = [h for h in state['pending'] if h in texts and h not in cache]
    new = 0
    dim = store['dim'] if store else cfg.get('embed', {}).get('dim')
    for offset in range(0, min(max_batches * 8, len(pending)), 8):
        remaining = deadline - clock()
        if remaining <= .05:
            break
        part = pending[offset:offset+8]
        batch = [texts[h] for h in part]
        vectors = embed_fn(batch) if embed_fn else _request(batch, cfg, timeout=max(.001, remaining - .01))
        if clock() > deadline:
            raise TimeoutError('semantic-tick 회차 10초 초과')
        if len(vectors) != len(part):
            raise ValueError('임베딩 개수 불일치')
        dim = _validate_vectors(vectors, dim)
        cache.update(zip(part, vectors))
        new += len(part)
    if new:
        # base 벡터를 매번 다시 쓰지 않고 base에 없는 해시만 delta에 둔다.
        base = load_store(os.path.join(state['base_dir'], 'vectors.f32'), os.path.join(state['base_dir'], 'vectors_meta.json'),
                          model=cfg.get('embed', {}).get('model', 'bge-m3'))
        model = cfg.get('embed', {}).get('model', 'bge-m3')
        if base and base.get('model_id', base['model']) != cfg.get('embed', {}).get('model_id', model):
            base = None
        have = set(base['hashes']) if base else set()
        publish_vectors(out_dir, state, {h: cache[h] for h in texts if h in cache and h not in have}, cfg)
        if clock() > deadline:
            raise TimeoutError('semantic-tick 저장 예산 초과')
    state['pending'] = [h for h in pending if h not in cache]
    state['cursor'] += new
    return new


def _local_messages(cfg, state, now):
    """파일 fingerprint가 바뀐 원문만 읽는다. 과거 timestamp도 거르지 않는다."""
    from . import cfg as record_cfg
    from .collect import collect
    from .db import connect
    from ..claude_app import iter_export_messages
    rc = record_cfg() | cfg.get('record', {})
    con = connect(rc['db'])
    try:
        changed = []
        collect(con, rc, None, changed=changed)
        con.commit()
    finally:
        con.close()
    files = conv.list_files(rc=rc)
    app = cfg.get('claude_app_export')
    app_files = []
    if app:
        from pathlib import Path
        root = Path(app).expanduser()
        app_files = [str(p) for p in [root/'conversations.json', *sorted((root/'design_chats').glob('*.json'))] if p.is_file()]
    previous = state.get('files', {})
    current, messages, removed = {}, [], set()
    changed_app = []
    for path in files + app_files:
        st = os.stat(path)
        fingerprint = '%d:%d' % (st.st_mtime_ns, st.st_size)
        old = previous.get(path)
        if old and old['fingerprint'] == fingerprint:
            current[path] = old
            continue
        if now - st.st_mtime < 2:
            if old:
                current[path] = old
            continue
        current[path] = dict(fingerprint=fingerprint, keys=[])
        if path in app_files:
            changed_app.append(path)
        else:
            messages.extend(conv.iter_messages([path]))
        removed.update((old or {}).get('keys', []))
    if changed_app:
        messages.extend(iter_export_messages(app, paths=changed_app))
    for path, old in previous.items():
        if path not in files + app_files:
            removed.update(old['keys'])
    for m in messages:
        current[m['file']]['keys'].append(conv.message_key(m))
    return messages, removed, current


def tick(cfg=None, out_dir=None, messages=None, embed_fn=None, now=None, clock=time.monotonic, pressure=None,
         record_con=None):
    wall_started = time.monotonic()
    cfg = cfg or load_config()
    cfg = dict(cfg, embed=dict(cfg.get('embed', {}), keep_alive='60s'))
    out_dir = os.path.expanduser(out_dir or cfg.get('record', {}).get('semantic_dir') or conv.CONV_DIR)
    now = time.time() if now is None else now
    local = messages is None
    with writer_lock(out_dir) as got:
        if not got:
            return dict(new=0, reason='locked')
        state = conv.load_semantic_state(out_dir)
        if state['last_tick'] is not None and now < max(state['last_tick'] + 30, state['retry_at']):
            return dict(new=0, pending=len(state['pending']), reason='interval', cursor=state['cursor'])
        pieces, store = conv.semantic_snapshot(out_dir, state, cfg)
        if messages is None:
            messages, removed, files = _local_messages(cfg, state, now)
            state['files'] = files
            removed -= {conv.message_key(m) for m in messages}
        else:
            present = {conv.message_key(m) for m in messages}
            removed = {conv.message_key(p) for p in pieces} - present
        fingerprints = state['fingerprints']
        changed = set(removed)
        additions = []
        seen = set()
        for m in messages:
            key = conv.message_key(m)
            if key in seen:
                continue
            seen.add(key)
            pcs = conv.message_pieces(m, cfg)
            fingerprint = text_hash(json.dumps(pcs, sort_keys=True, ensure_ascii=False))
            if fingerprints.get(key) != fingerprint:
                changed.add(key)
                additions.extend(pcs)
                fingerprints[key] = fingerprint
        for key in removed:
            fingerprints.pop(key, None)
        state['delta'] = [p for p in state['delta'] if conv.message_key(p) not in changed] + additions
        state['replaced'] = sorted(set(state['replaced']) | changed)
        state['built_at'] = conv._iso(now) + 'Z'
        pieces, store = conv.semantic_snapshot(out_dir, state, cfg)
        have = set(store['hashes']) if store else set()
        wanted = list(dict.fromkeys(conv.piece_hash(p, cfg) for p in pieces))
        pending = [h for h in state['pending'] if h in wanted and h not in have]
        pending.extend(h for h in wanted if h not in have and h not in pending)
        state['pending'] = pending
        state['queue_since'] = state.get('queue_since', now) if pending else now
        state['last_tick'] = now
        # BM25/수정 tombstone을 모델 요청보다 먼저 공개한다.
        if len(state['delta']) >= 1024 or len(state['replaced']) >= 1024:
            conv.compact(out_dir, cfg, locked=True, state=state)
            state = conv.load_semantic_state(out_dir)
            pieces, store = conv.semantic_snapshot(out_dir, state, cfg)
        else:
            conv.publish_semantic_state(out_dir, state)
        result = dict(new=0, reused=len(wanted) - len(pending), need=len(pending), model_calls=0,
                      thermal='unknown' if pressure is None else pressure(), queue_age=max(0, now-state['queue_since']))
        if result['thermal'] not in ('serious', 'critical', 'memory'):
            try:
                deadline = clock() + 10
                calls = []
                def bounded_embed(texts):
                    remaining = deadline - clock()
                    if remaining <= .05 or len(calls) >= 2:
                        raise TimeoutError('semantic-tick 공용 예산 소진')
                    calls.append(len(texts))
                    vectors = embed_fn(texts) if embed_fn else _request(texts, cfg, timeout=max(.001, remaining - .01))
                    if clock() > deadline:
                        raise TimeoutError('semantic-tick 공용 회차 초과')
                    return vectors
                if (local or record_con is not None) and cfg.get('record', {}).get('vectors', True):
                    from . import cfg as record_cfg
                    from .vectors import sync_records, projection_config, projection_enabled
                    owned = record_con is None
                    if owned:
                        rc = record_cfg() | cfg.get('record', {})
                        record_con = sqlite3.connect('file:%s?mode=ro' % os.path.expanduser(rc['db']), uri=True)
                        record_con.row_factory = sqlite3.Row
                    try:
                        projections = projection_enabled(cfg)
                        # W는 기존 2회 예산을 full-v1/proj-v2에 한 배치씩 나눈다.
                        result['records'] = sync_records(record_con, cfg, bounded_embed,
                                                         max_new=8 if projections else 16, batch=8)
                        if projections:
                            result['record_projections'] = sync_records(record_con, projection_config(cfg),
                                                                       bounded_embed, max_new=8, batch=8)
                    finally:
                        if owned:
                            record_con.close()
                result['new'] = drain_pending(state, pieces, store, cfg, out_dir, bounded_embed, clock,
                                              deadline=deadline, max_batches=2-len(calls))
                result['model_calls'] = len(calls)
                state.update(failures=0, retry_at=0)
                conv.publish_semantic_state(out_dir, state)
            except Exception as error:
                # 공개 전 실패는 이전 queue/cursor를 읽어 재시작한다.
                state = conv.load_semantic_state(out_dir)
                state['failures'] += 1
                state['retry_at'] = now + (60, 120, 240, 600)[min(state['failures']-1, 3)]
                conv.publish_semantic_state(out_dir, state)
                result.update(new=0, error=type(error).__name__, model_calls=len(calls))
        result.update(pending=len(state['pending']), cursor=state['cursor'], retry_at=state['retry_at'])
        result['sec'] = time.monotonic() - wall_started
        return result
