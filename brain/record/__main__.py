"""기록 체계 CLI.

  python3 -m brain.record worker [--no-sync] [--no-send] [--no-extract]
  python3 -m brain.record rec 결정|할일|지식 --title .. --content .. --evidence .. [--quote ..] [--axis ..] ...
  python3 -m brain.record recall <축> [작업어 ...] [--note] [--kind 할일] [--all]   # 로컬 원본: 결정 + 열린 할 일(+지식)
  python3 -m brain.record history DEC-12 | context DEC-12 [--n 6] [--more]
  python3 -m brain.record done TSK-3 --evidence .. | drop TSK-3 --reason .. | supersede DEC-1 --by DEC-9 --reason ..
  python3 -m brain.record wait TSK-3 --date YYYY-MM-DD 또는 --until .. 또는 --open | retract DEC-12 --reason ..
  python3 -m brain.record reextract 1-22 --reason .. | fill-note-content
  python3 -m brain.record show DEC-12 | note-verify KNW-3 | set-axis DEC-12 <축> | import-notion [--overwrite]
  python3 -m brain.record confirm DEC-12 --quote "오너 원문" | confirm DEC-12 --decider 허브 --evidence .. | demote DEC-12[,DEC-13] --reason ..
  python3 -m brain.record reclassify [--apply] | reorder-mark [--apply] | unblock 12,13 --reason ..
  python3 -m brain.record retry-queue 12 --reason .. | recheck-queue 13 --reason ..
  python3 -m brain.record status
  python3 -m brain.record review
  python3 -m brain.record init [--since ISO]
  python3 -m brain.record search-text [--dry-run] | semantic-tick
"""
import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import closing

from .. import ConfigError
from . import cfg, local, now_iso, today
from .db import connect, meta_get, meta_set, tx

KIND_ALIASES = {"결정": "결정", "할일": "할 일", "할 일": "할 일", "지식": "지식",
                "번복": "번복", "철회": "철회", "미결": "미결 논의"}


def _sha20(text):
    return hashlib.sha1(text.encode()).hexdigest()[:20]


def rec_key(con, kind, axis, session, src_uuid, a, b, title, content, supersedes, remaining):
    """rec 요청 키: 종류·축·세션·원문 위치(메시지 UUID·범위)·제목·내용·대체 대상. 다른 축·다른 세션·다른 메시지의 같은 문구는 다른 키.
    콜론으로 이어 만든 예전 키는 제목과 내용의 경계를 잃는다 — 그 키로 저장된 기록의 내용이 정말 같을 때만 예전 키를 이어 쓴다."""
    old = _sha20("rec:%s:%s:%s:%s:%s-%s:%s:%s" % (kind, axis, session or "", src_uuid or "", a, b, title, content))
    if supersedes:
        old = _sha20("%s:%s:%s" % (old, supersedes, remaining))
    cand = con.execute("SELECT data FROM candidates WHERE req_key=?", (old,)).fetchone()
    if cand:
        d = json.loads(cand["data"] or "{}")
        same = (d.get("title"), d.get("content"), d.get("supersedes") or "") == (title, content, supersedes)
    else:  # 행만 복원한 백업에는 후보가 없다
        row = con.execute("SELECT props FROM records WHERE record_key=?", (old,)).fetchone()
        same = bool(row) and local.props(row).get("내용") == content
    if same:
        return old
    return _sha20(json.dumps(["rec", kind, axis, session, src_uuid, a, b, title, content, supersedes, remaining], ensure_ascii=False))


def cmd_fill_todo(a, c):
    """rec 할일 --id: 열린·기다림·옛 보류 행의 조건을 같은 행에 보완한다."""
    from . import local
    from .check import missing_fields
    from .rows import ACTIVE_STATUS
    with closing(connect(c["db"])) as con, tx(con):
        r = local.get(con, a.id.upper())
        if not r or r["db"] != "todo" or r["status"] not in ACTIVE_STATUS["todo"] + ("보류(조건 부족)",):
            print("거부: --id 는 열린·기다림·기존 조건 부족 할 일에만 사용", file=sys.stderr)
            return 1
        p = local.props(r)
        up = {}
        for name, value in (("다음 행동", a.next), ("끝남 기준", a.done)):
            if value:
                up[name] = value
        if a.wait_date is not None or a.wait_until is not None:
            up.update({"상태": "기다림", "시작 날짜": (a.wait_date or "").strip(),
                       "시작 조건": (a.wait_until or "").strip()})
        p.update(up)
        up["상태"] = p["상태"] if p["상태"] in ACTIVE_STATUS["todo"] else "열림"
        p.update(up)
        miss = missing_fields("todo", p)
        if miss:
            return refuse_todo(miss)
        local.update(con, r["page_id"], up, "조건 보완(rec)")
    print("수정: %s (상태 %s)" % (r["display_id"], up["상태"]))
    return 0


def refuse_todo(miss):
    print("거부: 할 일은 --next(다음 행동)와 --done(끝남 기준)이 둘 다 필요 — 빠진 것: " + ", ".join(miss), file=sys.stderr)
    return 1


def cmd_wait(a, c):
    """기존 할 일의 날짜·조건 기다림 전환 또는 허브가 확인한 조건형 열기."""
    from . import local
    from .check import missing_fields
    from .rows import ACTIVE_STATUS
    with closing(connect(c["db"])) as con, tx(con):
        r = local.get(con, a.id.upper())
        if not r or r["db"] != "todo" or r["status"] not in ACTIVE_STATUS["todo"]:
            print("거부: 열린·기다림 할 일만 전환 가능", file=sys.stderr)
            return 1
        if a.open and r["status"] != "기다림":
            print("거부: 기다림 할 일만 열 수 있음", file=sys.stderr)
            return 1
        up = {"상태": "열림" if a.open else "기다림"}
        if not a.open:
            up.update({"시작 날짜": (a.date or "").strip() or None, "시작 조건": (a.until or "").strip() or None})
        for name, value in (("다음 행동", a.next), ("끝남 기준", a.done)):
            if value is not None:
                up[name] = value
        p = local.props(r)
        p.update(up)
        miss = missing_fields("todo", p)
        if miss:
            return refuse_todo(miss)
        local.update(con, r["page_id"], up, "기다림 해제(wait)" if a.open else "기다림 전환(wait)")
    print("수정: %s (상태 %s)" % (r["display_id"], up["상태"]))
    return 0


def _old_transition(moved):
    if not moved:
        return ""
    did, state = moved
    if state is None:
        return ", 옛 행 %s 전이 보류(검토)" % did
    return ", 옛 행 %s → %s" % (did, state)


def cmd_rec(a, c):
    """즉시 기록. 행은 '미확정'으로 만들고, 유효는 rows.make_valid(정산·confirm·주간 검토와 같은 함수)로만 올린다:
    결정자 오너 + 인용이 오너 원문 메시지에 실제로 있음(--message-uuid 의 그 메시지, 없으면 --session 의 최근 오너 메시지들 —
    세션 인자를 모두 생략하면 CLAUDE_CODE_SESSION_ID 로 지정된 호출 세션만 대조한다. 환경 변수도 없으면 미확정으로 기록한다.
    messages 표·세션 jsonl 의 UUID 있는 메시지만 대조하고 프롬프트 훅 본문은 근처 메시지 힌트로만 쓴다.
    --status 유효 를 줘도 같은 대조를 거친다. 번복·철회의 옛 행 전이도 make_valid 안에서.
    인용이 대조되지 않으면 원문 위치(메시지 UUID)를 자동으로 채우지 않는다 — 세션 마지막 오너 메시지는 '세션 근처 메시지'로만 남긴다."""
    from .check import check_payload
    from .hooks import wake_worker
    from .rows import (_append_review, body_md, build_props, last_owner, location, make_valid,
                       rec_proposal, resolve_target, review, verify_owner_quote, write_local_row)
    kind = KIND_ALIASES.get(a.kind)
    if not kind:
        print("거부: 종류는 결정/할일/지식/번복/철회/미결", file=sys.stderr)
        return 2
    if getattr(a, "id", ""):
        if kind != "할 일":
            print("거부: --id 는 할일 조건 보완에만 사용", file=sys.stderr)
            return 1
        return cmd_fill_todo(a, c)
    if kind == "할 일":
        from .check import missing_fields
        wait_date, wait_until = getattr(a, "wait_date", None), getattr(a, "wait_until", None)
        waiting = wait_date is not None or wait_until is not None
        miss = missing_fields("todo", {"근거": "입력 검사", "다음 행동": a.next, "끝남 기준": a.done,
                                      "상태": "기다림" if waiting else "열림",
                                      "시작 날짜": (wait_date or "").strip(), "시작 조건": (wait_until or "").strip()})
        if miss:
            return refuse_todo(miss)
    if not a.title or not a.content:
        print("거부: 새 기록은 --title/--content 가 필요", file=sys.stderr)
        return 1
    if not (a.evidence or "").strip():
        print("거부: --evidence(근거: 세션·메시지·날짜·인용) 가 비었다", file=sys.stderr)
        return 1
    with closing(connect(c["db"])) as con:
        axis = a.axis if a.axis in c["axes"] else "미정"
        supersedes = (getattr(a, 'supersedes', '') or '').upper()
        partial_remaining = getattr(a, 'partial_remaining', '') or ''
        if (supersedes and kind != '결정') or (partial_remaining and not supersedes):
            print('거부: --supersedes는 결정에만, --partial-remaining은 --supersedes와 함께 사용', file=sys.stderr)
            return 1
        suggestions, suggestion_error = [], False
        if kind == '결정':
            try:
                from .history import is_current, similar
                from .rows import current_search_body
                existing = [dict(r) for r in con.execute("SELECT * FROM records WHERE db='decision' AND status IN ('유효','일부 대체')")]
                existing = [r for r in existing if is_current(con, r) and current_search_body(r, local.props(r))]
                suggestions = similar(existing, a.title + ' ' + a.content, axis, 3)
            except Exception:
                suggestion_error = True
        quote = (a.quote or "").strip()
        session = (a.session or "").strip()
        src_uuid, sa, sb, ts = (a.message_uuid or "").strip() or None, 0, 0, None
        owner_decision = a.decider == "오너" and kind in ("결정", "번복", "철회")
        if owner_decision and quote and not (session or src_uuid):
            session = os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip()
        ver = verify_owner_quote(con, c, quote, session or None, src_uuid)
        want = kind in ("결정", "번복", "철회") and a.status != "미확정" and (a.status == "유효" or a.decider == "오너")
        fail = None
        if want and not (session or src_uuid):
            fail = "오너 원문 대조 실패: %s" % ver["why"]
        elif want and a.decider != "오너":
            fail = "결정자가 오너가 아님(%s)" % a.decider
        if ver["ok"]:
            src_uuid, sa, sb, ts = ver["uuid"] or src_uuid, ver["start"], ver["end"], ver["ts"]
            quote = ver["quote"]
        near = None
        if not src_uuid:  # 원문 위치는 비워 둔다 — 세션의 마지막 오너 메시지는 '근처'로만(정산 행의 '중복 의심' 표시용)
            nu, nts = last_owner(con, c, session)
            if nu:
                near = {"uuid": nu, "ts": nts}
                ts = ts or nts
        session = session or (ver.get("session") if ver["ok"] else "") or ""
        if not session and src_uuid:
            r = con.execute("SELECT session_id FROM messages WHERE uuid=?", (src_uuid,)).fetchone()
            session = r["session_id"] if r else ""
        proposal_uuid = getattr(a, "proposal_uuid", "")
        proposal = rec_proposal(con, c, session, src_uuid, proposal_uuid)
        if proposal_uuid and not proposal:
            print("거부: 같은 세션의 오너 답 이전 허브 제안 UUID를 못 찾음", file=sys.stderr)
            return 1
        confirmed = want and not fail  # 유효 '시도' — 실제 대조는 make_valid
        key = rec_key(con, kind, axis, session, src_uuid, sa, sb, a.title, a.content, supersedes, partial_remaining)
        cand = {"kind": kind, "req_key": key, "quote": quote or a.content, "src_uuid": src_uuid,
                "src_start": sa, "src_end": sb, "session_id": session, "ts": ts or now_iso(),
                "speaker": "오너" if confirmed else "허브", "decider": a.decider,
                "certainty": "승인" if confirmed else "제안", "axis": axis,
                "proposal_quote": proposal["text"] if proposal else "", "proposal_uuid": proposal["uuid"] if proposal else None}
        data = {"title": a.title, "content": a.content, "reason": a.reason or "", "scope": a.scope or "",
                "alternatives": a.alternatives or "", "next_action": a.next or "", "done_criteria": a.done or "",
                "related": a.related or "", "withdraw_reason": a.withdraw_reason or "", "knowledge_type": a.ktype or "",
                "remaining_scope": a.remaining or "", "partial": bool((a.remaining or "").strip())}
        if kind == "할 일":
            data.update(wait_date=wait_date, wait_until=wait_until)
        if supersedes:
            data.update(supersedes=supersedes, related=supersedes,
                        remaining_scope=partial_remaining, partial=bool(partial_remaining.strip()))
        docs = [{"path": path, "status": "반영" if getattr(a, "doc_applied", False) else "미반영",
                 "evidence": getattr(a, "doc_evidence", "")} for path in getattr(a, "doc", [])]
        if docs:
            data["documents"] = docs
        if near:
            data["_near_msg"] = near
        if a.axis and a.axis not in c["axes"]:
            data["_axis_raw"] = a.axis
        db, props = build_props(c, cand, data, ["rec"], "즉시")
        props["근거"] = a.evidence
        confirm_hint = 'brain-rec confirm %s --quote "오너 원문 인용" --message-uuid <답 UUID>'
        if fail:
            review(props, fail, owner="허브", nxt="오너 원문을 찾아 " + confirm_hint % "<번호>")
        if a.always and db == "decision":
            props["항상 읽기"] = "__YES__"
        content = body_md(con, cand, ["rec"])
        ok, _, _, flags, miss = check_payload(db, props, content, location(con, src_uuid, sa, sb))
        if not ok:
            print("거부: 필수 칸 없음 — %s" % ", ".join(miss), file=sys.stderr)
            return 1
        moved = None
        with tx(con):
            resolve_target(con, kind, data, props)  # 대상 표시(대체한 결정) — 옛 행 전이는 유효가 될 때 make_valid 가
            con.execute("""INSERT OR IGNORE INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,
              axis,data,paths,session_id,ts,status,created_at,proposal_uuid,proposal_quote) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (key, kind, cand["quote"], src_uuid, sa, sb, cand["speaker"], a.decider,
                         cand["certainty"], cand["axis"], json.dumps(data, ensure_ascii=False), json.dumps(["rec"]),
                         cand["session_id"], cand["ts"], "행됨", now_iso(), cand["proposal_uuid"], cand["proposal_quote"]))
            cid = con.execute("SELECT id FROM candidates WHERE req_key=?", (key,)).fetchone()["id"]
            st = write_local_row(con, key, "create", db, props, content, cid)
            if st == "기록" and props.get("_want_valid"):
                mine = con.execute("SELECT page_id FROM records WHERE record_key=?", (key,)).fetchone()["page_id"]
                res = make_valid(con, c, mine, quote, "오너", a.evidence)
                if res["ok"]:
                    moved = res.get("moved")
                else:
                    fail = res["why"]
                    rp = {}
                    review(rp, fail, owner="허브", nxt="오너 원문을 찾아 " + confirm_hint % mine)
                    _append_review(con, mine, rp)
        did = con.execute("SELECT page_id, display_id, status FROM records WHERE record_key=?", (key,)).fetchone()
        if did and c.get('vectors', True):
            try:
                from .. import load_config
                from .vectors import project_row, repair_rows
                vector_cfg = load_config()
                vector_cfg = dict(vector_cfg, record=dict(vector_cfg.get('record', {}), **c))
                row = project_row(dict(con.execute('SELECT * FROM records WHERE page_id=?', (did['page_id'],)).fetchone()))
                if row is not None:
                    repair_rows([row], vector_cfg)
            except Exception:
                pass  # 기록은 이미 commit됐다. 벡터 실패가 등록 성공을 바꾸지 않는다.
        print("등록: %s %s (%s, 상태 %s%s%s)" % (did["display_id"] if did else "-", key, st,
                                             (did["status"] if did else None) or props.get("상태") or props.get("검증"),
                                             _old_transition(moved),
                                             ", 원문 생략 " + props.get("원문 생략 사유", "") if props.get("원문 생략") else ""))
        if fail:
            print("주의: 유효로 넣지 못함(미확정) — %s" % fail, file=sys.stderr)
            if did:
                print("안내: 다시 rec 하지 말고 오너 원문을 찾아 `%s` 로 기존 행을 확정하세요." %
                      (confirm_hint % did["display_id"]), file=sys.stderr)
        if kind == '결정':
            if suggestion_error:
                print('연결 확인 안 함 — 색인 조회 실패')
            else:
                print('연결 후보(같은 축+전역, 상위 3건):')
                for r in suggestions:
                    print('- %s [%s] %s — history %s' % (r['display_id'], r['status'], r['title'], r['display_id']))
                if not suggestions:
                    print('(후보 없음)')
        if not a.no_wake:
            wake_worker(c)
        return 0 if st in ("기록", "대기", "중복 요청") else 1


def _recall_text(r, p):
    return " ".join(str(p.get(k) or "") for k in ("내용", "적용 범위", "다음 행동", "다시 꺼낼 조건", "끝남 기준", "재처리 조건",
                                                  "해결법", "원인", "증상", "근거 상세"))


def cmd_recall(a, c):
    """로컬 원본 표에서 축(+전역)의 결정·할 일과 요청한 지식을 작업어로 찾는다.
    점수 0(작업어와 겹침 없음)은 '일치 없음'으로 따로 센다 — 일치 0 이면 '그 낱말로는 없음'이지 '결정 없음'이 아니다.
    축 '미정' 행은 보조 결과로 따로. 노션을 읽지 않는다(원본이 로컬)."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .hooks import copy_time
    from .rows import ACTIVE_STATUS, CLOSED_STATUS as closed, RETRACT_MARK, shown_body
    from .status import skip_locked
    want = KIND_ALIASES.get(a.kind)
    if a.kind and want not in ("결정", "할 일", "지식"):
        print("거부: --kind %r. 결정, 할일, 지식 중 하나를 사용하세요." % a.kind, file=sys.stderr)
        return 2
    axes = list(dict.fromkeys([*c["axes"], "미정", "전역"]))
    if a.axis not in axes:
        print("거부: 모르는 축 %r. 사용 가능한 축: %s" % (a.axis, ", ".join(axes)), file=sys.stderr)
        return 2
    with closing(connect(c["db"])) as con:
        from .history import is_current, origin, previous, relations, walk
        _, history_edges = relations(con)
        displayed = set()
        # 공통 상태 필터: 기본은 살아 있는 행만(rows.ACTIVE_STATUS) — --closed 면 철회·대체·끝남·미실행 종결·반려도
        sts_of = {db: tuple(ACTIVE_STATUS[db]) + (closed[db] if getattr(a, "closed", False) else ()) for db in closed}
        kinds = [("결정", "decision", sts_of["decision"]), ("할 일", "todo", sts_of["todo"])]
        if a.note or want == "지식":
            kinds.append(("지식", "note", sts_of["note"]))
        if want:
            kinds = [k for k in kinds if k[0] == want]
        words = " ".join(a.words)
        axes = ("미정",) if a.axis == "미정" else (a.axis, "전역")
        out, counts = [], []

        def ranked(rows):
            if not words:
                rows.sort(key=lambda r: ((local.props(r).get("date:날짜:start") or r["created_at"] or "")), reverse=True)
                return [(None, r) for r in rows], []
            texts = ["%s %s" % (r["title"], _recall_text(r, local.props(r))) for r in rows]
            sc = {i: s for s, i in bm25_rank(words, [tokenize(t) for t in texts])}
            ph = " ".join(words.split())
            for i, t in enumerate(texts):  # 작업어가 글자 그대로 붙어 있으면 가산(예: '배포 뒤')
                if len(a.words) > 1 and ph in " ".join(t.split()):
                    sc[i] = sc.get(i, 0) + 5.0
            hit = sorted(sc, key=lambda i: -sc[i])
            return [(sc[i], rows[i]) for i in hit], [rows[i] for i in range(len(rows)) if i not in sc]

        def line(label, score, r):
            p = local.props(r)
            cond = (" · 다시 꺼낼 조건: %s" % p["다시 꺼낼 조건"]) if p.get("다시 꺼낼 조건") else ""
            displayed.add(r['display_id'])
            text = "- %s [%s·%s·%s] %s — %s%s | 원문 날짜: %s | 근거: %s" % (r["display_id"], label, r["status"], r["axis"], r["title"],
                                                         shown_body(r, p, 200), cond, origin(con, r)[1], (p.get("근거") or "")[:120])
            n = len(previous(r['display_id'], history_edges)) if r['db'] == 'decision' else 0
            return text + ('\n  이전 %d건 — history %s' % (n, r['display_id']) if n else '')

        from .usage import retro_unconfirmed_ids
        retro = retro_unconfirmed_ids(con)  # 소급 미확정은 본 결과에서 빼고 보조 결과로

        def event(r):  # 설정 변경 사건(미확정)은 결정 목록에 안 낸다 — 방침이면 confirm(make_valid)을 거쳐 유효가 된다
            return r["db"] == "decision" and r["kind"] == "설정 변경" and r["status"] == "미확정"

        def live(rows):  # 재추출로 거둔 행은 --closed 일 때만
            rows = [r for r in rows if r["page_id"] not in retro and not event(r)]
            return rows if getattr(a, "closed", False) else [r for r in rows if not local.props(r).get(RETRACT_MARK)]

        total_hit = 0
        for label, db, sts in kinds:
            q = "SELECT * FROM records WHERE db=? AND axis IN (%s) AND status IN (%s)" % (",".join("?" * len(axes)), ",".join("?" * len(sts)))
            rows = live([dict(r) for r in con.execute(q, (db,) + tuple(axes) + tuple(sts))])
            hit, miss = ranked(rows)
            total_hit += len(hit)
            counts.append("%s %d/%d" % (label, len(hit), len(rows)))
            out.append("## %s — %s %d건%s" % (label, "일치" if words else "전체", len(hit),
                                              (" · 일치 없음 %d건" % len(miss)) if words else ""))
            for _, r in hit[:a.limit]:
                out.append(line(label, _, r))
            if len(hit) > a.limit:
                out.append("… 외 %d건(--limit)" % (len(hit) - a.limit))
            if a.all and miss:
                out.append("### %s — 일치 없음(점수 0) %d건" % (label, len(miss)))
                out += [line(label, 0, r) for r in miss[:a.limit]]
        aux = []
        if a.axis != "미정":  # 축 미정 행은 보조 결과로(축을 못 정한 소급·정산 행)
            for label, db, sts in kinds:
                q = "SELECT * FROM records WHERE db=? AND axis='미정' AND status IN (%s)" % ",".join("?" * len(sts))
                rows = live([dict(r) for r in con.execute(q, (db,) + tuple(sts))])
                hit, _ = ranked(rows) if words else ([], [])
                aux += [line(label, s, r) for s, r in hit[:10]]
        aux_retro = []
        if retro and any(db == "decision" for _, db, _ in kinds):
            rows = [dict(r) for r in con.execute("SELECT * FROM records WHERE db='decision' AND status='미확정' AND axis IN (%s)"
                                                 % ",".join("?" * len(axes)), tuple(axes)) if r["page_id"] in retro]
            hit, _ = ranked(rows) if words else ([], [])
            aux_retro = [line("결정", s, r) for s, r in hit[:10]]
        print("[recall %s %s] %s · %s · %s" % (a.axis, words, now_iso()[:16], " · ".join(counts), copy_time(con)))
        for ln in out:
            print(ln)
        if aux:
            print("## 보조: 축 미정 행 중 일치 %d건(상위 10)" % len(aux))
            for ln in aux:
                print(ln)
        if aux_retro:
            print("## 보조: 소급 미확정 결정 중 일치 %d건(상위 10, 오너 확인 전)" % len(aux_retro))
            for ln in aux_retro:
                print(ln)
        decision_rows, _ = relations(con)
        live_ids = {did for did in displayed if did in decision_rows and is_current(con, decision_rows[did])}
        while live_ids:
            did = min(live_ids)
            group = walk([did], history_edges, confirmed_only=True) & live_ids
            live_ids -= group
            if len(group) > 1:
                print('함께 유효 — 확인 후보: ' + ', '.join(sorted(group)))
        if words and not total_hit:
            print("(일치 없음 — '%s' 와 겹치는 행이 없다. 결정이 없다는 뜻은 아니다: 낱말을 바꾸거나 --all 로 전부 본다)" % words)
        elif not words and not total_hit:
            print("(이 축 행 없음 — 로컬 원본 기준)")
        sys.stdout.flush()
        with skip_locked(con), tx(con):
            con.execute("INSERT INTO lookups(ts,axis,ok,count,complete,note) VALUES(?,?,?,?,?,?)",
                        (now_iso(), a.axis, 1, total_hit, 1, "recall(로컬) " + words))
        return 0


def cmd_history(a, c):
    from .history import history
    con = connect(c['db'])
    try:
        print(history(con, a.query))
    finally:
        con.close()
    return 0


def cmd_context(a, c):
    from .history import context
    from .local import get
    con = connect(c['db'])
    try:
        row = get(con, a.id.upper())
        if not row or row['db'] != 'decision':
            print('결정 없음: ' + a.id)
            return 1
        if a.n < 0:
            print('거부: --n은 0 이상')
            return 1
        try:
            text = context(con, row, a.n, a.more)
        except (AttributeError, TypeError):
            print('원문 조회 실패: 대화 파일의 메시지 형식을 확인하세요.', file=sys.stderr)
            return 1
        print(text)
    finally:
        con.close()
    return 0


def cmd_done(a, c):
    """할 일 끝남(끝남 근거 필수). GitHub 닫힘만으로 쓰지 않는다 — 끝남 기준을 확인한 근거를 적는다."""
    from .rows import close_todo
    with closing(connect(c["db"])) as con, tx(con):
        ok, msg = close_todo(con, a.id.upper(), "끝남", a.evidence, "끝남(done)")
    print(msg)
    return 0 if ok else 1


def cmd_drop(a, c):
    """할 일 취소 → 상태 '미실행 종결'(종결 사유 필수)."""
    from .rows import close_todo
    with closing(connect(c["db"])) as con, tx(con):
        ok, msg = close_todo(con, a.id.upper(), "미실행 종결", a.reason, "취소(drop)")
    print(msg)
    return 0 if ok else 1


def cmd_supersede(a, c):
    """옛 결정을 이미 있는 유효 결정이 대체(번복 경로와 같은 상태 전이·양쪽 관계·변경 이력)."""
    from .rows import supersede
    with closing(connect(c["db"])) as con, tx(con):
        ok, msg = supersede(con, a.id.upper(), a.by.upper(), a.reason,
                            partial_remaining=getattr(a, 'partial_remaining', None))
    print(msg)
    return 0 if ok else 1


def cmd_retract(a, c):
    """결정 철회(중복·잘못 들어간 행): 새 행 없이 옛 행만 '철회됨'(사유 필수, 변경 이력)."""
    from .rows import retract_decision
    with closing(connect(c["db"])) as con, tx(con):
        ok, msg = retract_decision(con, a.id.upper(), a.reason)
    print(msg)
    return 0 if ok else 1


def cmd_note_reject(a, c):
    """지식 초안 반려(틀린 초안 거두기): 행은 남기고 검증만 '반려'(사유 필수, 정정본 연결 선택, 변경 이력)."""
    from .rows import reject_note
    with closing(connect(c["db"])) as con, tx(con):
        ok, msg = reject_note(con, a.id.upper(), a.reason, (a.by or "").upper() or None)
    print(msg)
    return 0 if ok else 1


def cmd_fill_note_content(a, c):
    """지식 행 '내용' 칸 채우기: 정산이 빠뜨린 내용을 후보 data 에서. 정식 update 경로(변경 이력)."""
    from .local import update
    with closing(connect(c["db"])) as con:
        n = 0
        with tx(con):
            for r in con.execute("""SELECT r.page_id, c.data FROM records r JOIN candidates c ON c.req_key=r.record_key
                                    WHERE r.db='note' AND json_extract(r.props,'$.내용') IS NULL""").fetchall():
                v = (json.loads(r["data"] or "{}").get("content") or "").strip()
                if v:
                    update(con, r["page_id"], {"내용": v}, "내용 채움(후보 data)")
                    n += 1
        print("지식 행 내용 채움 %d건" % n)
        return 0


def _seg_ids(spec):
    out = []
    for part in spec.split(","):
        match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", part.strip())
        if not match:
            raise ValueError(part)
        start = int(match[1])
        end = int(match[2]) if match[2] else start
        if not 1 <= start <= end <= 2**63 - 1:
            raise ValueError(part)
        out.extend(range(start, end + 1))
    return out


def _segment_format_error():
    print("거부: 구간 형식 오류. 1-3,5처럼 양의 정수와 오름차순 범위를 쓰세요.", file=sys.stderr)
    return 2


def cmd_reextract(a, c):
    """구간 재추출: 작업자 잠금 → 사용량 관문(소급 구간이면 retro_gate: 밤 시간대·주간 소급 몫·5시간 창) → 옛 산출 행 거두기
    (지우지 않음) → 작업자와 같은 추출 함수 → 행. 회차 중에도 호출마다 5시간·주간 85% 를 본다(rate_over). 같은 세션의 앞 구간이
    아직 미처리면(이번 목록에 없는) 그 구간은 건너뛴다. 실패한 호출·probe 도 usage_log 에 남긴다. 소급 창(retro_run) 설정은 건드리지 않는다."""
    from .usage import guard_cfg
    with guard_cfg(c):  # 안의 claude 호출이 전역 cfg() 대신 이 설정으로 관문·기록
        return _reextract(a, c)


def _reextract(a, c):
    if not c.get("llm_extract", False):
        print("전체 추출 꺼짐(설정) — 기존 구간·기록 유지")
        return 1
    try:
        ids = sorted(_seg_ids(a.segments))
    except ValueError:
        return _segment_format_error()
    from .claude import ClaudeError, logged_probe
    from .extract import extract_segment, retract_segments
    from .rows import merge_captures, plan_rows
    from .send import allow_ids
    from .usage import gate, is_retro_seg, log_call, rate_over, retro_gate
    from .worker import Locked, acquire
    try:
        fd = acquire(c)
    except Locked:
        print("작업자가 도는 중(잠금) — 나중에 다시")
        return 1
    try:
        with closing(connect(c["db"])) as con:
            since = meta_get(con, "since") or ""
            segs = {r["id"]: dict(r) for r in con.execute(
                "SELECT * FROM segments WHERE id IN (%s)" % ",".join("?" * len(ids)), ids)} if ids else {}
            retro = any(is_retro_seg(since, s["units"]) for s in segs.values())
            okb, why = retro_gate(con, c) if retro else gate(c, probe_fn=logged_probe(c))
            print("사용량 관문(%s): %s" % ("소급" if retro else "라이브", why))
            if not okb:
                return 1
            if not a.keep_old:
                print("거둠: %s" % json.dumps(retract_segments(con, ids, a.reason), ensure_ascii=False))
            res = {"ok": 0, "fail": 0, "cost": 0.0, "held": 0}
            for sid in ids:
                seg = con.execute("SELECT * FROM segments WHERE id=?", (sid,)).fetchone()
                if not seg or seg["status"] == "성공":
                    continue
                early = [r["id"] for r in con.execute("SELECT id FROM segments WHERE session_id=? AND id<? AND status<>'성공'",
                                                      (seg["session_id"], sid))]
                if early:
                    res["held"] += 1
                    print("구간 %d 건너뜀: 같은 세션 앞 구간 %s 가 아직 미처리(순서)" % (sid, early[:5]))
                    continue
                kind = "retro" if is_retro_seg(since, seg["units"]) else "live"
                try:
                    k, meta = extract_segment(con, c, dict(seg))
                    res["ok"] += 1
                    res["cost"] += meta.get("cost") or 0
                    if meta.get("calls", 1):
                        log_call(con, kind, meta.get("rate"), sid)
                    w = ((meta.get("rate") or {}).get("unifiedWindows") or {}).get("five_hour") or {}
                    print("구간 %d: 후보 %d · 5시간 %s" % (sid, k, w.get("utilization")))
                    if w.get("utilization") is not None and 100 * w["utilization"] >= a.five_hour_stop:
                        print("5시간 창 %d%% — 멈춤(남은 구간은 '대기')" % round(100 * w["utilization"]))
                        break
                    over = rate_over(c, meta.get("rate"))  # 회차 중 주간 85%·5시간 상한
                    if over:
                        print("사용량 예산: %s — 멈춤(남은 구간은 '대기')" % over)
                        break
                except (ClaudeError, ValueError, KeyError, TypeError) as e:
                    res["fail"] += 1
                    with tx(con):
                        con.execute("UPDATE segments SET status='실패', reason=?, updated_at=? WHERE id=?",
                                    ("%s: %s" % (getattr(e, "kind", "파싱 실패"), str(e)[:300]), now_iso(), sid))
                        log_call(con, kind + "-실패", getattr(e, "rate", None), sid)
                    print("구간 %d 실패: %s" % (sid, str(e)[:200]))
            merge_captures(con, c)
            res["rows"] = plan_rows(con, c, allow_ids(con, c))
            res["cost"] = round(res["cost"], 4)
            print(json.dumps(res, ensure_ascii=False))
            return 0 if not res["fail"] else 1
    finally:
        os.close(fd)


def cmd_show(a, c):
    from .local import get
    with closing(connect(c["db"])) as con:
        r = get(con, a.id.upper())
        if not r:
            print("없음: %s" % a.id)
            return 1
        p = local.props(r)
        print("%s [%s · %s · %s] %s" % (r["display_id"], r["db"], r["status"], r["axis"], r["title"]))
        for k, v in p.items():
            if v not in ("", None, [], "__NO__") and k not in ("제목",):
                print("  %s: %s" % (k, v))
        if r["body"]:
            print("--- 본문\n" + r["body"])
        return 0


def cmd_note_verify(a, c):
    """로컬 지식 행을 검증됨으로(주간 검토·허브). 종류가 TIL·트러블슈팅·정책이면 다음 야간에 노션으로 발행된다."""
    from .local import get, update
    with closing(connect(c["db"])) as con:
        r = get(con, a.id.upper())
        if not r or r["db"] != "note":
            print("지식 행 아님: %s" % a.id)
            return 1
        with tx(con):
            update(con, r["page_id"], {"검증": "검증됨"}, "검증")
        print("%s 검증됨 (%s)" % (r["page_id"], r["kind"]))
        return 0


def cmd_confirm(a, c):
    """미확정 결정 → 유효. rows.make_valid 한 곳: 오너 확정은 --quote 필수(오너 원문 대조 — --message-uuid 의 그 메시지,
    --session 의 최근 오너 메시지, 둘 다 없으면 행을 만든 원문 메시지), 아니면 --decider 허브 --evidence 로만(결정자 '허브' 표기).
    번복·철회에서 온 행이면 옛 행 전이도 같이. 변경 이력(changelog)에 남는다."""
    from .local import get
    from .rows import make_valid
    with closing(connect(c["db"])) as con:
        r = get(con, a.id.upper())
        if not r or r["db"] != "decision":
            print("결정 행 아님: %s" % a.id)
            return 1
        if a.decider == "오너" and not (a.quote or "").strip():
            print("거부: 오너 확정은 --quote(오너 원문 인용)가 있어야 한다 — 오너 말이 없으면 --decider 허브 --evidence ..")
            return 1
        with tx(con):
            res = make_valid(con, c, r["page_id"], a.quote, a.decider, a.evidence, session=a.session or None,
                             uuid=a.message_uuid or None)
        if not res["ok"]:
            print("유효로 못 올림: %s" % res["why"])
            return 1
        r = get(con, r["page_id"])
        p = local.props(r)
        print("%s 유효 (결정자 %s%s · 남은 검토 사유: %s)" % (r["page_id"], a.decider,
                                                     _old_transition(res.get("moved")),
                                                     p.get("검토 사유") or "없음"))
        return 0


class _Abort(Exception):
    pass


def cmd_demote(a, c):
    """유효 결정 → 미확정(검토 담당 허브). 소급에서 잘못 유효가 된 행을 되돌리는 정식 경로.
    ID 여러 개(쉼표)는 한 트랜잭션 — 하나라도 거부되면 아무것도 바꾸지 않는다."""
    from .rows import demote_decision
    with closing(connect(c["db"])) as con:
        ids = [x.strip().upper() for x in a.id.split(",") if x.strip()]
        msgs = []
        try:
            with tx(con):
                for did in ids:
                    ok, msg = demote_decision(con, did, a.reason, owner=a.owner)
                    msgs.append(msg)
                    if not ok:
                        raise _Abort(msg)
        except _Abort as e:
            print("거부(아무것도 안 바꿈): %s" % e)
            return 1
        for msg in msgs:
            print(msg)
        return 0


def cmd_unblock(a, c):
    """재시도를 다 쓴 '차단' 구간을 원인 해결 뒤 다시 '대기'로(시도 횟수 0). 같은 세션 뒤 구간은 그 뒤 순서대로 풀린다."""
    from .db import changelog
    from .worker import BLOCKED
    try:
        ids = _seg_ids(a.ids)
    except ValueError:
        return _segment_format_error()
    if not (a.reason or "").strip():
        print("거부: --reason(무엇을 고쳤나) 이 비었다", file=sys.stderr)
        return 1
    with closing(connect(c["db"])) as con:
        n = 0
        with tx(con):
            for i in ids:
                r = con.execute("SELECT status FROM segments WHERE id=?", (i,)).fetchone()
                if not r or r["status"] != BLOCKED:
                    print("구간 %d: 차단 아님(%s) — 건너뜀" % (i, r["status"] if r else "없음"))
                    continue
                con.execute("UPDATE segments SET status='대기', attempts=0, reason=?, updated_at=? WHERE id=?",
                            ("재시작(unblock): " + a.reason, now_iso(), i))
                changelog(con, "구간 재시작(unblock)", "seg:%d" % i, {"reason": a.reason})
                n += 1
        print("재시작 %d구간" % n)
        return 0 if n else 1


def cmd_retry_queue(a, c):
    from .send import retry_blocked_create
    reason = a.reason.strip()
    if not reason:
        print("거부: --reason(무엇을 고쳤나) 이 비었다", file=sys.stderr)
        return 1
    with closing(connect(c["db"])) as con:
        error = retry_blocked_create(con, c, a.id, reason)
    if error:
        print("대기열 %d · %s" % (a.id, error), file=sys.stderr)
        return 1
    print("대기열 %d · 대기로 변경" % a.id)
    return 0


def cmd_recheck_queue(a, c):
    from .send import recheck_uncertain_create
    reason = a.reason.strip()
    if not reason:
        print("거부: --reason(왜 다시 확인하나) 이 비었다", file=sys.stderr)
        return 1
    with closing(connect(c["db"])) as con:
        error = recheck_uncertain_create(con, a.id, reason)
    if error:
        print("대기열 %d · %s" % (a.id, error), file=sys.stderr)
        return 1
    print("대기열 %d · 자동 확인 횟수 초기화 (재전송 없음)" % a.id)
    return 0


def cmd_reclassify(a, c):
    """이미 모은 '오너' 메시지(role=user)의 역할을 오너 판별 함수(collect.owner_role)로 다시 매긴다.
    원본 jsonl 의 그 줄(messages.line = 바이트 위치)을 다시 읽어 판별하고, 파일·줄이 없으면 본문 앞머리로 본다.
    바뀐 메시지가 든 미처리 구간(대기·실패·추출 중)은 units·맥락의 역할도 고친다. 이미 성공한 구간에서 그 메시지로 생긴
    유효 결정은 목록만 낸다. 메시지마다 변경 이력. --apply 없으면 미리보기."""
    from .worker import Locked, acquire
    fd = None
    if a.apply:
        try:
            fd = acquire(c)
        except Locked:
            print("작업자가 도는 중(잠금) — 나중에 다시")
            return 1
    try:
        with closing(connect(c["db"])) as con:
            return _reclassify(con, c, a.apply)
    finally:
        if fd is not None:
            os.close(fd)


def _reclassify(con, c, apply):
    from collections import Counter
    from .collect import ParseError, parse_line, text_role
    msgs = [dict(r) for r in con.execute("SELECT uuid, file, line, text, seg_id FROM messages WHERE role='user'")]
    fh, change = {}, {}
    for m in msgs:
        new = None
        try:
            f = fh.get(m["file"])
            if f is None:
                f = fh[m["file"]] = open(m["file"], "rb")
            f.seek(m["line"] or 0)
            o = json.loads(f.readline().decode("utf-8", "replace"))
            if o.get("uuid") != m["uuid"]:
                raise ValueError("줄 위치가 다른 메시지")
            pm = parse_line(o)
            new = pm["role"] if pm else "system"  # 이제는 모으지 않는 줄(작업 알림·명령) — 지울 수 없으니 맥락 전용
        except (OSError, ValueError, ParseError, KeyError, TypeError):
            tr = text_role(m["text"])
            new = {"drop": "system"}.get(tr, tr)
        if new != "user":
            change[m["uuid"]] = (new, m["seg_id"])
    for f in fh.values():
        f.close()
    by_role = Counter(v[0] for v in change.values())
    segs = sorted({v[1] for v in change.values() if v[1]})
    seg_st = {r["id"]: r["status"] for r in con.execute(
        "SELECT id, status FROM segments WHERE id IN (%s)" % ",".join("?" * len(segs)), segs)} if segs else {}
    open_segs = [i for i in segs if seg_st.get(i) != "성공"]
    done_segs = [i for i in segs if seg_st.get(i) == "성공"]
    valid = []
    uu = list(change)
    for i in range(0, len(uu), 500):
        part = uu[i:i + 500]
        valid += [dict(r) for r in con.execute(
            """SELECT r.display_id, r.status, r.title, c.src_uuid FROM candidates c JOIN records r ON r.record_key=c.req_key
               WHERE c.src_uuid IN (%s) AND r.db='decision' AND r.status IN ('유효','일부 대체')""" % ",".join("?" * len(part)), part)]
    print("오너(role=user) %d개 중 오너 아님 %d개: %s" % (len(msgs), len(change), dict(by_role)))
    print("구간: 미처리 %d개(units 역할 고침) · 이미 성공 %d개 %s" % (len(open_segs), len(done_segs), done_segs[:40]))
    print("이미 성공한 구간에서 그 메시지를 원문으로 한 유효 결정 %d건:" % len(valid))
    for v in valid:
        print("  - %s [%s] %s (메시지 %s → %s)" % (v["display_id"], v["status"], v["title"][:70], v["src_uuid"], change[v["src_uuid"]][0]))
    if not apply:
        print("(미리보기 — --apply 로 적용)")
        return 0
    _reclassify_apply(con, change, open_segs)
    fixed, kept = _fix_prompt_meta(con, c)
    print("적용: 메시지 %d개 역할 변경 · 미처리 구간 %d개 units 갱신 · 훅 '마지막 오너 프롬프트' 고침 %d개" % (len(change), len(open_segs), fixed))
    if kept:
        print("훅 '마지막 오너 프롬프트' 중 수집 제외 프로젝트라 그대로 둠 %d개" % kept)
    return 0


def _fix_prompt_meta(con, c):
    """옛 훅이 meta prompt:<세션> 에 넣은 오너 아닌 입력(서브에이전트 보고·작업 알림)을 그 세션 jsonl 의 실제 마지막 오너 메시지로
    바꾼다(없으면 키를 지운다). 변경 이력에 남긴다. 수집 제외 프로젝트라 원문을 안 연 세션은 그대로 둔다. → (고친 수, 그대로 둔 수)."""
    from .collect import is_owner_text
    from .db import changelog
    from .rows import _jsonl_owner, _session_paths
    n = kept = 0
    for r in con.execute("SELECT k, v FROM meta WHERE k LIKE 'prompt:%'").fetchall():
        try:
            v = json.loads(r["v"])
        except ValueError:
            v = {}
        if is_owner_text(v.get("text")):
            continue
        sid = r["k"][len("prompt:"):]
        got = []
        for p in _session_paths(con, c, sid):
            got += _jsonl_owner(p)
        if not got and _session_paths(con, c, sid, excluded=True):
            kept += 1
            continue
        got.sort(key=lambda x: x[2] or "")
        with tx(con):
            if got:
                last = got[-1]
                nv = dict(v, ts=last[2], text=(last[1] or "")[:4000], uuid=last[0])
                con.execute("UPDATE meta SET v=? WHERE k=?", (json.dumps(nv, ensure_ascii=False), r["k"]))
            else:
                con.execute("DELETE FROM meta WHERE k=?", (r["k"],))
            changelog(con, "훅 마지막 오너 프롬프트 고침", r["k"], {"전": (v.get("text") or "")[:120],
                                                            "후": (got[-1][1][:120] if got else "(지움)")})
        n += 1
    return n, kept


def _reclassify_apply(con, change, open_segs):
    from .db import changelog
    with tx(con):
        for u, (new, _) in change.items():
            con.execute("UPDATE messages SET role=? WHERE uuid=? AND role='user'", (new, u))
            changelog(con, "메시지 역할 재분류", u, {"전": "user", "후": new, "근거": "오너 판별 함수"})
        for sid_ in open_segs:
            seg = con.execute("SELECT units, context FROM segments WHERE id=?", (sid_,)).fetchone()
            units, ctx = json.loads(seg["units"] or "[]"), json.loads(seg["context"] or "[]")
            for u in units + ctx:
                if u.get("uuid") in change:
                    u["role"] = change[u["uuid"]][0]
            con.execute("UPDATE segments SET units=?, context=?, updated_at=? WHERE id=?",
                        (json.dumps(units), json.dumps(ctx), now_iso(), sid_))


def cmd_reorder_mark(a, c):
    """같은 세션에서 앞 구간이 미처리인데 뒤 구간이 이미 성공한 경우(순서 역전)를 찾아 '앞 구간 처리 뒤 재추출' 표시를 남긴다.
    실제 재추출은 작업자가 앞 구간을 다 처리한 뒤 순서대로(모델 호출은 그때). --apply 없으면 미리보기."""
    from .worker import Locked, acquire, mark_reordered
    with closing(connect(c["db"])) as con:
        fd = None
        if a.apply:
            try:
                fd = acquire(c)
            except Locked:
                print("작업자가 도는 중(잠금) — 나중에 다시")
                return 1
        try:
            out = mark_reordered(con, apply=a.apply)
        finally:
            if fd is not None:
                os.close(fd)
        for sess, sid, early in out:
            print("세션 %s · 뒤 구간 %d (앞 미처리 %d개: %s~%s)" % (sess[:8], sid, len(early), early[0], early[-1]))
        print("%s %d개" % ("표시함" if a.apply else "(미리보기) 표시할 구간", len(out)))
        return 0


def cmd_set_axis(a, c):
    """행의 축을 바꾼다(축 목록 안에서만). '축 판정 안 됨(…)' 검토 사유는 지운다. 변경 이력(changelog)에 남는다.
    축 변경도 rows.change_axis(주간 검토 judge_axes 와 같은 함수)를 지나 소급 전역 정책을 다시 본다."""
    from .local import get
    from .rows import change_axis
    if a.axis not in c["axes"]:
        print("축 목록에 없음: %s (가능: %s)" % (a.axis, ", ".join(c["axes"])))
        return 1
    with closing(connect(c["db"])) as con:
        r = get(con, a.id.upper())
        if not r:
            print("없음: %s" % a.id)
            return 1
        with tx(con):
            res = change_axis(con, r["page_id"], a.axis, "축 변경(set-axis)")
        print("%s 축 %s → %s (남은 검토 사유: %s)%s" % (r["page_id"], res["old"], a.axis, " / ".join(res["left"]) or "없음",
                                                   " — 소급 전역 정책: 유효 → 미확정(허브 확인)" if res["held"] else ""))
        return 0


def cmd_import(a, c):
    from . import importer
    cb = []
    con = connect(c["db"])
    try:
        importer.check_overwrite(con, a.overwrite)
        data = importer.read_all(c, cb, page_size=a.page_size)
        keep, skipped, idmap = importer.plan(data)
        importer.check_read(con, data, keep, idmap)
        bodies = {} if a.no_bodies else importer.fetch_bodies(c, keep, cb)
        with tx(con):
            importer.check_read(con, data, keep, idmap)  # 본문을 받는 사이 생긴 로컬 행
            st = importer.apply(con, keep, idmap, bodies, overwrite_config=c if a.overwrite else None)
            rep = importer.verify(con, data, keep, idmap)
            if not rep["ok"]:
                raise importer.ImportRefused("대조 불일치 — 빠진 행 %s · 속성 차이 %s · 건수 노션 %s / 로컬 %s · 근거 %d/%d" % (
                    rep["missing"][:20], rep["props_diff"][:20], rep["kept"], rep["local"], rep["evidence_ok"], rep["evidence"]))
    except importer.ImportRefused as exc:
        print("거부: %s — 로컬 원본은 그대로" % exc, file=sys.stderr)
        return 1
    finally:
        con.close()
    if "backup" in st:
        rep["backup"] = st["backup"]
    rep.update({"skipped": skipped, "bodies_got": len(bodies),
                "dangling": st["dangling"][:50], "dangling_n": len(st["dangling"]), "dup_keys": st["dup_keys"],
                "model_calls": len(cb), "cost": round(sum(cb), 3)})
    from .. import DATA
    os.makedirs(os.path.join(DATA, "record"), exist_ok=True)
    p = os.path.join(DATA, "record", "import-%s.json" % now_iso()[:19].replace(":", ""))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("dangling",)}, ensure_ascii=False, default=str)[:3000])
    print(p)
    return 0


def cmd_status(a, c):
    from .status import summary_lines
    with closing(connect(c["db"])) as con:
        for ln in summary_lines(con, c):
            print(ln)
        print("기준 시각(since): %s · 마지막 실행: %s · 마지막 사본: %s" % (meta_get(con, "since"), meta_get(con, "last_run"),
                                                                meta_get(con, "last_sync")))
        for r in con.execute("SELECT stage, err_kind, detail, updated_at FROM worker_state WHERE err_kind IS NOT NULL"):
            print("실패 %s · %s · %s · %s" % (r["stage"], r["err_kind"], r["updated_at"][:16], (r["detail"] or "")[:200]))
        return 0


def _has_refusals(counts):
    return bool(counts.get("검사 거부") or counts.get("대상 거부"))


def cmd_review(a, c):
    """주간 검토: 모델 판정(지식 초안 검증·놓친 결정 찾기, 사용량 예산 안) + 기계 부분(확인 필요·인용 불일치·안 묶인 훅 후보·실패 구간)."""
    from .. import DATA
    with closing(connect(c["db"])) as con:
        out = ["# 주간 검토 %s" % today(), ""]
        code = 0
        if not getattr(a, "no_model", False):
            from . import review
            try:
                res = review.run(con, c)
            except Exception as e:
                res = {"error": str(e)[:300] or type(e).__name__}
            skip = res.get("skip", "")
            if skip.startswith("작업자가 돌고 있음"):
                code = 3
            elif (res.get("error") or (skip and skip != "전체 추출 꺼짐(설정)")
                  or ("budget" in res and "notes" not in res)
                  or _has_refusals(res.get("publish_queue", {}))
                  or res.get("missed", {}).get("응답 누락")
                  or any(isinstance(v, dict) and v.get("fail") for v in res.values())):
                code = 1
            out.append("## 모델 판정")
            out.append("- 예산: %s" % res.get("budget"))
            for k in ("skip", "error"):
                if res.get(k):
                    out.append("- %s: %s" % (k, res[k]))
            if "notes" in res:
                n = res["notes"]
                out.append("- 지식 초안 %d건 → 검증됨 %d · 반려 %d · 실패 %d" % (n["want"], n["검증됨"], n["반려"], n["fail"]))
            if "dups" in res:
                d = res["dups"]
                out.append("- 중복 의심(둘 다 유효) %d쌍 → 하나 철회 %d · 다른 결정 %d · 허브 몫 %d · 실패 %d" % (
                    d["want"], d["철회"], d["다른 결정"], d["허브 몫"], d["fail"]))
            if "missed" in res:
                m = res["missed"]
                out.append("- 이어지지 않은 오너 메시지 %d개(조각 %d) → 놓친 결정·할 일 %d건(미확정·확인 필요로 기록) · 응답 누락 %d(그 입력에서 멈춤)" % (
                    m["messages"], m.get("pieces", 0), m["missed"], m.get("응답 누락", 0)))
            if "publish_queue" in res:
                out.append("- 노션 발행 대기열: %s" % res["publish_queue"])
            out.append("- 비용(목록가) $%s" % res.get("cost", 0))
            out.append("")
        out.append("## 확인 필요(로컬 원본, 담당별)")
        for r in con.execute("""SELECT review_owner, COUNT(*) n, MIN(review_date) d FROM records WHERE review='확인 필요'
                              AND NOT (db='todo' AND COALESCE(status,'') IN ('기다림','보류(조건 부족)')) GROUP BY review_owner"""):
            out.append("- %s %d건 · 가장 오래된 %s" % (r["review_owner"] or "미정", r["n"], r["d"]))
        out.append("\n## 지난 7일 후보 → 상태")
        for r in con.execute("SELECT status, COUNT(*) n FROM candidates WHERE created_at >= date('now','-7 day') GROUP BY status"):
            out.append("- %s %d" % (r["status"], r["n"]))
        out.append("\n## 원문과 글자 그대로 안 맞는 인용")
        for r in con.execute("SELECT id, src_uuid, substr(quote,1,80) q FROM candidates WHERE data LIKE '%_quote_mismatch%' AND created_at >= date('now','-7 day')"):
            out.append("- 후보 %d · %s · %s" % (r["id"], r["src_uuid"], r["q"]))
        out.append("\n## 아직 메시지와 안 이어진 훅 후보(승인 신호·선택지 답)")
        for r in con.execute("SELECT id, path, session_id, ts, answer_text FROM captures WHERE answer_uuid IS NULL"):
            out.append("- %d %s 세션 %s %s “%s”" % (r["id"], r["path"], (r["session_id"] or "")[:8], (r["ts"] or "")[:16], (r["answer_text"] or "")[:40]))
        out.append("\n## 실패 구간")
        for r in con.execute("SELECT id, file, reason, attempts FROM segments WHERE status='실패'"):
            out.append("- 구간 %d (%d회) %s · %s" % (r["id"], r["attempts"], os.path.basename(r["file"] or ""), r["reason"]))
        out.append("\n## 거부·실패 대기열")
        for r in con.execute("SELECT id, status, db, last_error FROM queue WHERE status IN ('검사 거부','대상 거부','실패','오너 편집')"):
            out.append("- %d %s %s · %s" % (r["id"], r["status"], r["db"], (r["last_error"] or "")[:160]))
        d = os.path.join(DATA, "record")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "review-%s.md" % today())
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        print(p)
        return code


def _worker_exit_code(c, result, started):
    if result.get("skip"):
        return 3
    if (any(result.get(k) for k in ("parse_errors", "unreadable_files", "extract_failed", "send_failed", "record_vectors_error",
                                   "conv_index_error"))
            or _has_refusals(result.get("rows", {})) or _has_refusals(result.get("publish", {}))
            or result.get("auth", "claude.ai") != "claude.ai"):
        return 1
    # 일부 단계는 반환값 대신 worker_state에 오류를 기록한다.
    import sqlite3
    from pathlib import Path
    from .worker import DAYTIME_DOCS_STAGE
    db_uri = Path(c["db"]).expanduser().absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as con:
        error = con.execute("""SELECT 1 FROM worker_state WHERE stage NOT IN ('훅', ?) AND err_kind IS NOT NULL
                             AND last_err BETWEEN ? AND (SELECT v FROM meta WHERE k='last_run') LIMIT 1""",
                            (DAYTIME_DOCS_STAGE, started)).fetchone()
    return 1 if error else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain.record")
    sp = ap.add_subparsers(dest="cmd", required=True)
    stxt = sp.add_parser('search-text', help='검색 문장 채우기(기본 꺼짐, 원문 보존)')
    stxt.add_argument('--limit', type=int)
    stxt.add_argument('--ids', nargs='+', help='표시 ID 목록(공백 또는 쉼표 구분)')
    stxt.add_argument('--dry-run', action='store_true', help='모델·예산 조회 없이 대상과 예상 입력 글자 수만')
    stxt.add_argument('--enable', action='store_true', help='이번 명령에서만 명시적으로 생성 켬')
    stxt.add_argument('--sample', type=int, help='자동 주입 대상 풀의 균등 무작위 표본 크기')
    stxt.add_argument('--seed', type=int, default=1026)
    stxt.add_argument('--review-out', help='명시적으로 원문·생성문을 저장할 새 허브 로컬 JSONL 파일')
    st = sp.add_parser('semantic-tick', help='로컬 대화 의미 색인 한 회차(전송·추출 없음)')
    st.add_argument('--fixture')
    st.add_argument('--json', action='store_true')
    w = sp.add_parser("worker")
    w.add_argument("--no-sync", action="store_true")
    w.add_argument("--no-send", action="store_true")
    w.add_argument("--no-extract", action="store_true")
    r = sp.add_parser("rec")
    r.add_argument("kind")
    r.add_argument("--title", default="")
    r.add_argument("--content", default="")
    r.add_argument("--id", default="", help="할 일 조건 보완: rec 할일 --id TSK-n --next … --done …")
    r.add_argument("--wait-date", nargs="?", const="", default=None, help="기다림 시작 날짜 YYYY-MM-DD")
    r.add_argument("--wait-until", nargs="?", const="", default=None, help="기다림 시작 조건 한 줄")
    r.add_argument("--evidence", default="")
    r.add_argument("--quote", default="", help="오너 원문 인용. --message-uuid 의 원문 또는 --session 의 오너 메시지에서 대조. 오너 결정에서 두 인자를 생략하면 CLAUDE_CODE_SESSION_ID 의 호출 세션만 사용")
    r.add_argument("--axis", default="미정")
    r.add_argument("--status", default=None, choices=["유효", "미확정"],
                   help="생략: --decider 오너 면 유효를 시도. 오너 인용 대조에 실패하면 미확정으로 기록하고 기존 번호로 brain-rec confirm 안내")
    r.add_argument("--decider", default="없음", choices=["오너", "허브", "없음"])
    for k in ("reason", "scope", "alternatives", "next", "done", "related", "withdraw-reason", "ktype", "remaining",
              "session", "message-uuid"):
        r.add_argument("--" + k, default="")
    r.add_argument("--always", action="store_true", help="결정: 항상 읽기(시작 훅 주입)")
    r.add_argument("--no-wake", action="store_true")
    r.add_argument("--proposal-uuid", default="", help="승인 대상 허브 메시지 UUID(생략하면 같은 세션의 직전 응답)")
    r.add_argument("--doc", action="append", default=[], help="반영할 문서 경로(여러 번 지정 가능, 기본 미반영)")
    r.add_argument("--doc-applied", action="store_true", help="지정 문서의 반영 여부를 명시 표시")
    r.add_argument("--doc-evidence", default="", help="문서 반영 근거 위치")
    r.add_argument('--supersedes', default='', help='결정: 대체할 DEC-id(기존 확정·시각 검사 적용)')
    r.add_argument('--partial-remaining', default='', help='일부 대체 뒤 옛 결정의 남은 범위')
    hi = sp.add_parser('history', help='결정의 양방향 대체 관계와 현재 상태')
    hi.add_argument('query', help='낱말 또는 DEC-id')
    cx = sp.add_parser('context', help='결정의 오너 원문·허브 제안 앞뒤 메시지')
    cx.add_argument('id')
    cx.add_argument('--n', type=int, default=6)
    cx.add_argument('--more', action='store_true', help='앞뒤 범위를 두 배로, 본문 전체 표시')
    rc = sp.add_parser("recall")
    rc.add_argument("axis")
    rc.add_argument("words", nargs="*")
    rc.add_argument("--limit", type=int, default=40, help="종류마다")
    rc.add_argument("--note", action="store_true", help="지식(초안·검증됨)도")
    rc.add_argument("--kind", default="", help="결정 / 할일 / 지식 하나만")
    rc.add_argument("--all", action="store_true", help="일치 없음(점수 0) 행도 보여 준다")
    rc.add_argument("--closed", action="store_true", help="철회·대체·끝남·미실행 종결·반려·보류(조건 부족) 행도")
    wt = sp.add_parser("wait", help="할 일을 날짜·조건까지 기다림으로 전환하거나 허브 판단으로 열기")
    wt.add_argument("id")
    wg = wt.add_mutually_exclusive_group(required=True)
    wg.add_argument("--date", help="시작 날짜 YYYY-MM-DD")
    wg.add_argument("--until", help="시작 조건 한 줄")
    wg.add_argument("--open", action="store_true", help="조건 충족을 확인한 허브가 열기")
    wt.add_argument("--next", default=None)
    wt.add_argument("--done", default=None)
    dn = sp.add_parser("done", help="할 일 끝남(근거 필수)")
    dn.add_argument("id")
    dn.add_argument("--evidence", required=True)
    dr = sp.add_parser("drop", help="할 일 취소 → 미실행 종결(사유 필수)")
    dr.add_argument("id")
    dr.add_argument("--reason", required=True)
    su = sp.add_parser("supersede", help="옛 결정을 이미 있는 유효 결정이 대체")
    su.add_argument("id")
    su.add_argument("--by", required=True)
    su.add_argument("--reason", required=True)
    su.add_argument('--partial-remaining', help='일부 대체 뒤 옛 결정의 남은 범위(빈 값 불가)')
    rt = sp.add_parser("retract", help="결정 철회(중복·잘못 들어감) → 철회됨(사유 필수)")
    rt.add_argument("id")
    rt.add_argument("--reason", required=True)
    nr = sp.add_parser("note-reject", help="지식 초안 반려(틀린 초안 거두기) → 반려(사유 필수, 행은 남김)")
    nr.add_argument("id")
    nr.add_argument("--reason", required=True)
    nr.add_argument("--by", help="정정본 지식 행(KNW-n). 연결만 남긴다")
    sp.add_parser("fill-note-content", help="지식 행 내용 칸을 후보 data 에서 채움")
    rx = sp.add_parser("reextract", help="구간 재추출(옛 산출 행은 거두고 새 계약으로)")
    rx.add_argument("segments", help="예: 1-22 또는 3,5,7")
    rx.add_argument("--reason", required=True)
    rx.add_argument("--keep-old", action="store_true", help="옛 행을 거두지 않음(이미 거둔 뒤 이어서)")
    rx.add_argument("--five-hour-stop", type=int, default=50)
    sp.add_parser("status")
    sh = sp.add_parser("show")
    sh.add_argument("id")
    nv = sp.add_parser("note-verify")
    nv.add_argument("id")
    cf = sp.add_parser("confirm", help="미확정 결정 → 유효(오너 인용 대조 또는 결정자 허브)")
    cf.add_argument("id")
    cf.add_argument("--quote", default="", help="오너 원문 인용(결정자 오너면 필수)")
    cf.add_argument("--decider", default="오너", choices=["오너", "허브"])
    cf.add_argument("--evidence", default="", help="확정 근거(결정자 허브면 필수)")
    cf.add_argument("--session", default="")
    cf.add_argument("--message-uuid", default="")
    ub = sp.add_parser("unblock", help="재시도 소진 '차단' 구간을 다시 대기로(원인 해결 뒤)")
    ub.add_argument("ids", help="구간 id(쉼표·범위 1-3)")
    ub.add_argument("--reason", required=True)
    rq = sp.add_parser("retry-queue", help="차단 원인이나 축 제외 설정을 해소한 노션 생성 건을 대기로")
    rq.add_argument("id", type=int, help="노션 전송 대기열 번호")
    rq.add_argument("--reason", required=True)
    cq = sp.add_parser("recheck-queue", help="결과 미확인인 노션 생성 건의 자동 확인 횟수를 초기화(재전송 없음)")
    cq.add_argument("id", type=int, help="노션 전송 대기열 번호")
    cq.add_argument("--reason", required=True)
    dm = sp.add_parser("demote", help="유효 결정 → 미확정(허브 확인)")
    dm.add_argument("id")
    dm.add_argument("--reason", required=True)
    dm.add_argument("--owner", default="허브")
    rcl = sp.add_parser("reclassify", help="모은 오너 메시지의 역할을 오너 판별 함수로 다시 매김")
    rcl.add_argument("--apply", action="store_true")
    rom = sp.add_parser("reorder-mark", help="순서가 뒤집힌 세션의 뒤 구간에 '앞 구간 뒤 재추출' 표시")
    rom.add_argument("--apply", action="store_true")
    sa = sp.add_parser("set-axis", help="행의 축 바꾸기(축 목록 안에서)")
    sa.add_argument("id")
    sa.add_argument("axis")
    im = sp.add_parser("import-notion", help="노션 결정·할 일·지식(조사·운영법) → 로컬 원본(한 번)")
    im.add_argument("--page-size", type=int, default=100)
    im.add_argument("--no-bodies", action="store_true")
    im.add_argument("--overwrite", action="store_true", help="로컬 원본이 있으면 먼저 백업한 뒤 덮어쓰기")
    rv = sp.add_parser("review")
    rv.add_argument("--no-model", action="store_true", help="기계 부분만(모델 판정 안 함)")
    i = sp.add_parser("init")
    i.add_argument("--since")
    a = ap.parse_args(argv)
    if a.cmd == 'semantic-tick':
        from .semantic import tick
        if a.fixture:
            from pathlib import Path
            fixture = Path(a.fixture)
            with (fixture / 'messages.json').open(encoding='utf-8') as f:
                messages = json.load(f)
            conf = {'embed': {'model': 'fixture', 'max_chars': 2000}, 'record': {'vectors': False}}
            res = tick(conf, out_dir=str(fixture / 'semantic'), messages=messages,
                       embed_fn=lambda ts: [[1.0, 0.0] for _ in ts])
        else:
            res = tick()
        print(json.dumps(res, ensure_ascii=False))
        if res.get("reason") == "locked":
            return 3
        return 1 if res.get("error") else 0
    try:
        c = cfg()
    except ConfigError as e:
        print("설정 오류: %s — 고칠 때까지 기록·전송·모델 호출을 하지 않는다" % e, file=sys.stderr)
        return 1
    if a.cmd == 'search-text':
        import sqlite3
        from urllib.parse import quote
        from .search_text import backfill, options as search_text_options
        if a.enable:
            c = dict(c, search_text=dict(search_text_options(c), enabled=True))
        # dry-run/꺼짐은 스키마 생성·DB journal 변경조차 하지 않는다.
        readonly = a.dry_run or not search_text_options(c)['enabled']
        if readonly:
            con = sqlite3.connect('file:' + quote(os.path.abspath(os.path.expanduser(c['db']))) + '?mode=ro', uri=True)
        else:
            con = connect(c['db'])
        try:
            if readonly:
                con.row_factory = sqlite3.Row
            ids = [x for part in a.ids for x in part.split(',') if x] if a.ids is not None else None
            result = backfill(con, c, limit=a.limit, dry_run=a.dry_run, ids=ids, sample=a.sample, seed=a.seed,
                              review_out=a.review_out)
            print(json.dumps(result, ensure_ascii=False))
            return 0 if not result.get('stopped') and not result.get('oversized') else 1
        finally:
            con.close()
    if a.cmd == "worker":
        from .worker import run
        started = now_iso()
        res = run(c, no_sync=a.no_sync, extract=not a.no_extract, send=not a.no_send)
        print(json.dumps(res, ensure_ascii=False))
        return _worker_exit_code(c, res, started)
    if a.cmd == "rec":
        a.message_uuid = getattr(a, "message_uuid", "") or None
        return cmd_rec(a, c)
    if a.cmd == "recall":
        return cmd_recall(a, c)
    if a.cmd == "wait":
        return cmd_wait(a, c)
    if a.cmd == 'history':
        return cmd_history(a, c)
    if a.cmd == 'context':
        return cmd_context(a, c)
    if a.cmd == "status":
        return cmd_status(a, c)
    if a.cmd == "retry-queue":
        return cmd_retry_queue(a, c)
    if a.cmd == "recheck-queue":
        return cmd_recheck_queue(a, c)
    if a.cmd in ("done", "drop", "supersede", "retract", "fill-note-content", "reextract"):
        return {"done": cmd_done, "drop": cmd_drop, "retract": cmd_retract, "supersede": cmd_supersede, "fill-note-content": cmd_fill_note_content,
                "reextract": cmd_reextract}[a.cmd](a, c)
    if a.cmd == "show":
        return cmd_show(a, c)
    if a.cmd == "note-reject":
        return cmd_note_reject(a, c)
    if a.cmd == "note-verify":
        return cmd_note_verify(a, c)
    if a.cmd == "confirm":
        return cmd_confirm(a, c)
    if a.cmd in ("demote", "reclassify", "reorder-mark", "unblock"):
        return {"demote": cmd_demote, "reclassify": cmd_reclassify, "reorder-mark": cmd_reorder_mark,
                "unblock": cmd_unblock}[a.cmd](a, c)
    if a.cmd == "set-axis":
        return cmd_set_axis(a, c)
    if a.cmd == "import-notion":
        return cmd_import(a, c)
    if a.cmd == "review":
        return cmd_review(a, c)
    if a.cmd == "init":
        with closing(connect(c["db"])) as con:
            cur = meta_get(con, "since")
            if cur and not a.since:
                print("since 이미 %s" % cur)
                return 0
            meta_set(con, "since", a.since or now_iso())
            print("since = %s" % meta_get(con, "since"))
            return 0


if __name__ == "__main__":
    sys.exit(main())
