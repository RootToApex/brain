"""결정 관계·원문 조회. 검색은 출발점만 정하고 관계는 끝까지 따라간다."""
import datetime
import json
import re

from . import parse_ts
from .rows import current_search_body, is_active, origin_bounds


def props(row):
    return json.loads(row.get('props') or '{}')


def candidate(con, row):
    r = con.execute('SELECT * FROM candidates WHERE req_key=?', (row.get('record_key'),)).fetchone()
    return dict(r) if r else {}


def source_texts(con, row):
    """행이 근거로 든 원문 메시지 전문들 — 후보의 원문·제안 UUID 와 근거·본문에 적힌 UUID. 후보가 가리키는 메시지가 하나라도
    없거나 아무 메시지도 찾지 못하면 None(출처를 확인할 수 없음)."""
    cd, p = candidate(con, row), props(row)
    linked = {cd.get('src_uuid'), cd.get('proposal_uuid')} - {None, ''}
    named = ' '.join(str(x or '') for x in (p.get('근거'), p.get('근거 상세'), row.get('body')))
    uuids = linked | set(re.findall(r'메시지\s+([\w-]+)', named)) | set(re.findall(r'\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b', named))
    found = {}
    for uuid in uuids:
        message = con.execute('SELECT text FROM messages WHERE uuid=?', (uuid,)).fetchone()
        if message:
            found[uuid] = message['text'] or ''
    return list(found.values()) if found and linked <= set(found) else None


def origin(con, row):
    lo, hi = origin_bounds(con, row)
    cd = candidate(con, row)
    day = props(row).get('date:날짜:start')
    if lo is not None:
        stamp = parse_ts(cd.get('ts'))
        if stamp is None and day and len(day) == 10:
            label = day
        else:
            stamp = stamp or parse_ts(day) or lo
            label = stamp.astimezone(datetime.timezone(datetime.timedelta(hours=9))).strftime('%Y-%m-%d %H:%M')
    else:
        label = '시각 불명확' + (' (기록 %s)' % row['created_at'] if hi else '')
    return (lo or hi).timestamp() if lo or hi else float('inf'), label


def relations(con):
    rows = {r['display_id']: dict(r) for r in con.execute("SELECT * FROM records WHERE db='decision'")}
    edges = {}
    for did, row in rows.items():
        p = props(row)
        for key in ('대체한 결정', '대체된 결정'):
            ids = p.get(key) or []
            if isinstance(ids, str):
                ids = re.findall(r'DEC-\d+', ids)
            for other in ids:
                old, new = (other, did) if key == '대체한 결정' else (did, other)
                if old not in rows or new not in rows or old == new:
                    continue
                # 옛 행의 역방향 관계는 전이가 적용된 근거다. 새 미확정 행의 단방향 요청은 구별한다.
                confirmed = key == '대체된 결정' or rows[new]['status'] != '미확정'
                edges[old, new] = edges.get((old, new), False) or confirmed
    return rows, edges


def walk(seeds, edges, confirmed_only=False, backwards=False):
    seen = set(seeds)
    pending = list(seeds)
    while pending:
        did = pending.pop()
        for (old, new), confirmed in edges.items():
            if confirmed_only and not confirmed:
                continue
            others = [old] if backwards and new == did else ([] if backwards else
                      [new] if old == did else [old] if new == did else [])
            for other in others:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
    return seen


def previous(did, edges):
    return walk([did], edges, confirmed_only=True, backwards=True) - {did}


def is_current(con, row):
    p = props(row)
    withdrawal = candidate(con, row).get('kind') == '철회' or bool(p.get('철회 근거') and p.get('대체한 결정'))
    return row['status'] in ('유효', '일부 대체') and is_active(row, p) and not withdrawal


def similar(rows, query, axis=None, limit=3, historical=False):
    """기존 BM25·토큰화 재사용. 모델/임베딩 호출 없이 현재 본문만 비교한다."""
    from ..search import bm25_rank
    from ..text import tokenize
    pool = [r for r in rows if axis is None or r['axis'] in (axis, '전역')]
    texts = [r['title'] + ' ' + ((props(r).get('내용') or '') if historical else
                                (current_search_body(r, props(r)) or '')) for r in pool]
    return [pool[i] for _, i in bm25_rank(query, [tokenize(t) for t in texts])[:limit]]


def history(con, query):
    rows, edges = relations(con)
    exact = query.upper() in rows
    seeds = [query.upper()] if exact else [r['display_id'] for r in similar(list(rows.values()), query, limit=8, historical=True)]
    selected = walk(seeds, edges)
    groups, group_of = [], {}
    ordered = sorted(selected, key=lambda did: (origin(con, rows[did])[0], did))
    for did in ordered:
        if did not in group_of:
            group = walk([did], edges, confirmed_only=True) & selected
            groups.append(group)
            group_of.update({x: len(groups) for x in group})
    out = []
    for did in ordered:
        r, p = rows[did], props(rows[did])
        cd = candidate(con, r)
        group = groups[group_of[did] - 1]
        mark = '확정 관계 묶음 %d' % group_of[did] if len(group) > 1 else ('지정 결정' if exact and did in seeds else
               '추정 · 낱말 유사' if did in seeds else '미확정 관계')
        session = cd.get('session_id') or ''
        if not session:
            match = re.search(r'세션\s+([\w-]+)', p.get('근거') or '')
            session = match[1] if match else '-'
        out.append('- %s · %s [%s] %s · 세션 %s · %s' %
                   (did, origin(con, r)[1], '미확정(오너 확인 전)' if r['status'] == '미확정' else r['status'], r['title'], session[:8], mark))
        out.append('  내용 요지: %s · 적용 범위: %s · 결정자: %s' %
                   (p.get('내용') or '-', p.get('적용 범위') or '-', '·'.join(p.get('결정자') or []) or '-'))
        out.append('  이유: %s' % (p.get('이유') or '이유 미기록'))
        if r['status'] == '일부 대체':
            out.append('  남은 범위(유효): %s' % (p.get('남은 범위') or '미기록'))
        if p.get('철회 근거'):
            out.append('  철회 근거: %s' % p['철회 근거'])
        if p.get('대체 근거'):
            out.append('  대체 근거: %s' % p['대체 근거'])
        if r['status'] in ('대체됨', '철회됨', '일부 대체') and not any(old == did for old, _ in edges):
            out.append('  바뀌기 전: %s · 바뀐 뒤: %s · 바꾼 이유: %s' %
                       (p.get('내용') or '-', '철회됨' if r['status'] == '철회됨' else '새 결정 연결 미기록',
                        p.get('대체 근거') or p.get('철회 근거') or '이유 미기록'))
        for (old, new), confirmed in edges.items():
            if old != did or new not in selected:
                continue
            np = props(rows[new])
            reason = ' / '.join(str(x) for x in (np.get('이유'), p.get('대체 근거'), p.get('철회 근거'), np.get('철회 근거')) if x) or '이유 미기록'
            out.append('  %s → %s · 바뀌기 전: %s · 바뀐 뒤: %s · 적용 범위: %s → %s · 결정자: %s → %s · 바꾼 이유: %s' %
                       ('확정 관계' if confirmed else '바꾸자는 말 있음·미확정', new, p.get('내용') or '-', np.get('내용') or '-',
                        p.get('적용 범위') or '-', np.get('적용 범위') or '-', '·'.join(p.get('결정자') or []) or '-',
                        '·'.join(np.get('결정자') or []) or '-', reason))
    for i, group in enumerate(groups, 1):
        if len(group) < 2:
            continue
        live = []
        for did in ordered:
            if did not in group:
                continue
            r = rows[did]
            p = props(r)
            if is_current(con, r):
                live.append(did + (' (남은 범위: %s)' % p.get('남은 범위', '미기록') if r['status'] == '일부 대체' else ''))
        state = ('함께 유효: ' if len(live) > 1 else '유효: ') + ', '.join(live) if live else (
            '미확정(오너 확인 전)' if any(rows[did]['status'] == '미확정' for did in group) else '지금 유효한 결정 없음')
        out.append('현재 상태 · 묶음 %d: %s' % (i, state))
    return '\n'.join(out) if out else '(결과 없음)'


def source_window(message, n, more):
    """messages.line은 바이트 오프셋. 이 위치를 실제 원문 줄/메시지로 변환한다."""
    from .collect import ParseError, parse_line
    messages, anchor = [], None
    try:
        with open(message['file'], 'rb') as f:
            number = 0
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                number += 1
                try:
                    obj = json.loads(raw)
                    if not isinstance(obj, dict):
                        continue
                    msg = parse_line(obj)
                except (ValueError, UnicodeError, ParseError):
                    continue
                if not msg or msg['session_id'] != message['session_id']:
                    continue
                if offset == message['line'] and msg['uuid'] == message['uuid']:
                    anchor = len(messages)
                messages.append((number, offset, msg))
    except OSError:
        return '원문 없음: %s' % message['file']
    if anchor is None:
        return '원문 없음: 저장된 바이트 위치의 UUID를 찾지 못함'
    radius = n * (2 if more else 1)
    out = []
    for number, offset, msg in messages[max(0, anchor - radius):anchor + radius + 1]:
        text = msg['text']
        if not more and len(text) > 1200:
            text = text[:1200] + '… (--more)'
        out.append('%s#%d · 바이트 %d · %s · %s · %s\n%s' %
                   (message['file'], number, offset, msg['uuid'], msg['ts'], msg['role'], text))
    return '\n'.join(out)


def context(con, row, n=6, more=False):
    cd, p = candidate(con, row), props(row)
    out, anchors = [], []
    if cd.get('src_uuid'):
        anchors.append(('오너 원문 [%s-%s] · 인용: %s' % (cd.get('src_start'), cd.get('src_end'), cd.get('quote') or ''), cd['src_uuid']))
    else:
        evidence = ' '.join(str(p.get(k) or '') for k in ('근거', '확정 인용', '확정 근거'))
        uuids = re.findall(r'메시지\s+([\w-]+)', evidence)
        uuids += re.findall(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b', evidence)
        for uuid in dict.fromkeys(uuids):
            anchors.append(('근거 UUID', uuid))
    if not anchors:
        evidence = str(p.get('근거') or '')
        match = re.search(r'세션\s+([\w-]+)', evidence)
        session = cd.get('session_id') or (match[1] if match else '')
        day = cd.get('ts') or p.get('date:날짜:start') or row.get('created_at') or ''
        if session:
            near = con.execute("SELECT * FROM messages WHERE session_id LIKE ? ORDER BY ABS(julianday(ts)-julianday(?)) LIMIT 1", (session + '%', day)).fetchone()
            if near:
                anchors.append(('추정 · 세션·날짜 근처', near['uuid']))
    if cd.get('proposal_uuid') or cd.get('proposal_quote'):
        out.append('승인 대상 제안 · %s\n%s' % (cd.get('proposal_uuid') or '-', cd.get('proposal_quote') or ''))
        if cd.get('proposal_uuid'):
            anchors.append(('승인 대상 제안 원문', cd['proposal_uuid']))
    if not anchors:
        out.append('원문 없음')
    for label, uuid in dict.fromkeys(anchors):
        message = con.execute('SELECT * FROM messages WHERE uuid=?', (uuid,)).fetchone()
        out.append(label + ' · ' + uuid)
        out.append(source_window(dict(message), n, more) if message else '원문 없음')
    return '\n'.join(out)
