"""기록 체계 CLI.

  python3 -m brain.record worker [--no-sync] [--no-send] [--no-extract]
  python3 -m brain.record rec 결정|할일|지식 --title .. --content .. --evidence .. [--quote ..] [--axis ..] ...
  python3 -m brain.record recall <축> [작업어 ...] [--note] [--kind 할일] [--all]   # 로컬 원본: 결정 + 열린 할 일(+지식)
  python3 -m brain.record done TSK-3 --evidence .. | drop TSK-3 --reason .. | supersede DEC-1 --by DEC-9 --reason ..
  python3 -m brain.record reextract 1-22 --reason .. | fill-note-content
  python3 -m brain.record show DEC-12 | note-verify KNW-3 | confirm DEC-12 | set-axis DEC-12 <축> | import-notion
  python3 -m brain.record status
  python3 -m brain.record review
  python3 -m brain.record init [--since ISO]
"""
import argparse
import hashlib
import json
import os
import re
import sys

from . import cfg, now_iso, today
from .db import connect, meta_get, meta_set, tx


def rec_key(kind, axis, session, src_uuid, a, b, title, content):
    """rec 요청 키: 종류·축·세션·원문 위치(메시지 UUID·범위)·제목·내용. 다른 축·다른 세션·다른 메시지의 같은 문구는 다른 키."""
    raw = "rec:%s:%s:%s:%s:%s-%s:%s:%s" % (kind, axis, session or "", src_uuid or "", a, b, title, content)
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def cmd_rec(a, c):
    """즉시 기록. 결정이 '유효'가 되려면: 결정자 오너 + 인용이 오너 원문 메시지에 실제로 있음(--message-uuid 의 그 메시지,
    없으면 --session 의 최근 오너 메시지들 — messages 표·세션 jsonl·프롬프트 훅 기록). --status 유효 를 줘도 같은 대조를 거친다.
    번복·철회는 정산과 같은 상태 전이(rows.resolve_target·apply_transition)를 같은 트랜잭션에서 탄다."""
    from .check import check_payload
    from .hooks import wake_worker
    from .rows import (apply_transition, body_md, build_props, ds_of, enqueue, last_owner, location, resolve_target,
                       review, verify_owner_quote)
    from .send import allow_ids
    kind = {"할일": "할 일", "할 일": "할 일", "결정": "결정", "지식": "지식", "번복": "번복", "철회": "철회",
            "미결": "미결 논의"}.get(a.kind)
    if not kind:
        print("거부: 종류는 결정/할일/지식/번복/철회/미결", file=sys.stderr)
        return 2
    if not (a.evidence or "").strip():
        print("거부: --evidence(근거: 세션·메시지·날짜·인용) 가 비었다", file=sys.stderr)
        return 1
    con = connect(c["db"])
    quote = (a.quote or "").strip()
    axis = a.axis if a.axis in c["axes"] else "미정"
    ver = verify_owner_quote(con, c, quote, a.session or None, a.message_uuid) if quote else {"ok": False, "why": "인용 없음"}
    src_uuid, sa, sb, ts = a.message_uuid, 0, 0, None
    if ver["ok"]:
        src_uuid, sa, sb, ts = ver["uuid"] or a.message_uuid, ver["start"], ver["end"], ver["ts"]
    if not src_uuid:  # 세션의 마지막 오너 메시지(훅이 남긴 기록 위치 또는 messages 표)
        src_uuid, ts = last_owner(con, c, a.session)
    session = a.session or (ver.get("session") if ver["ok"] else "") or ""
    if not session and src_uuid:
        r = con.execute("SELECT session_id FROM messages WHERE uuid=?", (src_uuid,)).fetchone()
        session = r["session_id"] if r else ""
    want = kind in ("결정", "번복", "철회") and a.status != "미확정" and (a.status == "유효" or a.decider == "오너")
    fail = None
    if want:
        if a.decider != "오너":
            fail = "결정자가 오너가 아님(%s)" % a.decider
        elif not ver["ok"]:
            fail = "오너 원문 대조 실패: %s" % ver["why"]
    confirmed = want and not fail
    key = rec_key(kind, axis, session, src_uuid, sa, sb, a.title, a.content)
    cand = {"kind": kind, "req_key": key, "quote": quote or a.content, "src_uuid": src_uuid,
            "src_start": sa, "src_end": sb, "session_id": session, "ts": ts or now_iso(),
            "speaker": "오너" if confirmed else "허브", "decider": a.decider,
            "certainty": "승인" if confirmed else "제안", "axis": axis, "proposal_quote": "", "proposal_uuid": None}
    data = {"title": a.title, "content": a.content, "reason": a.reason or "", "scope": a.scope or "",
            "alternatives": a.alternatives or "", "next_action": a.next or "", "done_criteria": a.done or "",
            "related": a.related or "", "withdraw_reason": a.withdraw_reason or "", "knowledge_type": a.ktype or "",
            "remaining_scope": a.remaining or "", "partial": bool((a.remaining or "").strip())}
    if a.axis and a.axis not in c["axes"]:
        data["_axis_raw"] = a.axis
    db, props = build_props(c, cand, data, ["rec"], "즉시")
    props["근거"] = a.evidence
    if fail:
        review(props, fail, owner="허브", nxt="오너 원문을 찾아 --message-uuid 로 다시 rec 하거나 brain-rec confirm")
    if a.always and db == "decision":
        props["항상 읽기"] = "__YES__"
    content = body_md(con, cand, ["rec"])
    ok, _, _, flags, miss = check_payload(db, props, content, location(con, src_uuid, sa, sb))
    if not ok:
        print("거부: 필수 칸 없음 — %s" % ", ".join(miss), file=sys.stderr)
        return 1
    moved = None
    with tx(con):
        target = resolve_target(con, kind, data, props)
        con.execute("""INSERT OR IGNORE INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,
          axis,data,paths,session_id,ts,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (key, kind, cand["quote"], src_uuid, sa, sb, cand["speaker"], a.decider,
                     cand["certainty"], cand["axis"], json.dumps(data, ensure_ascii=False), json.dumps(["rec"]),
                     cand["session_id"], cand["ts"], "행됨", now_iso()))
        cid = con.execute("SELECT id FROM candidates WHERE req_key=?", (key,)).fetchone()["id"]
        st = enqueue(con, c, key, "create", db, ds_of(c, db), props, content, cid, location(con, src_uuid, sa, sb),
                     allow_ids(con, c))
        if target and st == "기록" and props.get("상태") == "유효":
            mine = con.execute("SELECT page_id FROM records WHERE record_key=?", (key,)).fetchone()["page_id"]
            moved = (target["display_id"], apply_transition(con, kind, data, mine, target, "rec"))
    did = con.execute("SELECT display_id FROM records WHERE record_key=?", (key,)).fetchone()
    print("등록: %s %s (%s, 상태 %s%s%s)" % (did["display_id"] if did else "-", key, st, props.get("상태") or props.get("검증"),
                                         ", 옛 행 %s → %s" % moved if moved else "",
                                         ", 원문 생략 " + props.get("원문 생략 사유", "") if props.get("원문 생략") else ""))
    if fail:
        print("주의: 유효로 넣지 못함(미확정) — %s" % fail, file=sys.stderr)
    if not a.no_wake:
        wake_worker(c)
    return 0 if st in ("기록", "대기", "중복 요청") else 1


RECALL_TODO = ("열림", "진행", "막힘", "검증 대기")


def _recall_text(r, p):
    return " ".join(str(p.get(k) or "") for k in ("내용", "적용 범위", "다음 행동", "다시 꺼낼 조건", "끝남 기준", "재처리 조건",
                                                  "해결법", "원인", "증상", "근거 상세"))


def cmd_recall(a, c):
    """로컬 원본 표에서 축(+전역)의 결정(유효·일부 대체·미확정)과 열린 할 일(+ --note 면 지식)을 작업어로 찾는다.
    점수 0(작업어와 겹침 없음)은 '일치 없음'으로 따로 센다 — 일치 0 이면 '그 낱말로는 없음'이지 '결정 없음'이 아니다.
    축 '미정' 행은 보조 결과로 따로. 노션을 읽지 않는다(원본이 로컬)."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .hooks import copy_time
    con = connect(c["db"])
    kinds = [("결정", "decision", ("유효", "일부 대체", "미확정")), ("할 일", "todo", RECALL_TODO)]
    if a.note:
        kinds.append(("지식", "note", ("초안", "검증됨")))
    if a.kind:
        want = {"결정": "결정", "할일": "할 일", "할 일": "할 일", "지식": "지식"}.get(a.kind, a.kind)
        kinds = [k for k in kinds if k[0] == want] or kinds
    words = " ".join(a.words)
    axes = ("미정",) if a.axis == "미정" else (a.axis, "전역")
    out, counts = [], []

    def ranked(rows):
        if not words:
            rows.sort(key=lambda r: ((json.loads(r["props"] or "{}").get("date:날짜:start") or r["created_at"] or "")), reverse=True)
            return [(None, r) for r in rows], []
        texts = ["%s %s" % (r["title"], _recall_text(r, json.loads(r["props"] or "{}"))) for r in rows]
        sc = {i: s for s, i in bm25_rank(words, [tokenize(t) for t in texts])}
        ph = " ".join(words.split())
        for i, t in enumerate(texts):  # 작업어가 글자 그대로 붙어 있으면 가산(예: '배포 뒤')
            if len(a.words) > 1 and ph in " ".join(t.split()):
                sc[i] = sc.get(i, 0) + 5.0
        hit = sorted(sc, key=lambda i: -sc[i])
        return [(sc[i], rows[i]) for i in hit], [rows[i] for i in range(len(rows)) if i not in sc]

    def line(label, score, r):
        p = json.loads(r["props"] or "{}")
        body = p.get("내용") or p.get("다음 행동") or p.get("해결법") or ""
        cond = (" · 다시 꺼낼 조건: %s" % p["다시 꺼낼 조건"]) if p.get("다시 꺼낼 조건") else ""
        return "- %s [%s·%s·%s] %s — %s%s | 근거: %s" % (r["display_id"], label, r["status"], r["axis"], r["title"],
                                                     re.sub(r"\s+", " ", body)[:200], cond, (p.get("근거") or "")[:120])

    total_hit = 0
    for label, db, sts in kinds:
        q = "SELECT * FROM records WHERE db=? AND axis IN (%s) AND status IN (%s)" % (",".join("?" * len(axes)), ",".join("?" * len(sts)))
        rows = [dict(r) for r in con.execute(q, (db,) + tuple(axes) + tuple(sts))]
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
            rows = [dict(r) for r in con.execute(q, (db,) + tuple(sts))]
            hit, _ = ranked(rows) if words else ([], [])
            aux += [line(label, s, r) for s, r in hit[:10]]
    with tx(con):
        con.execute("INSERT INTO lookups(ts,axis,ok,count,complete,note) VALUES(?,?,?,?,?,?)",
                    (now_iso(), a.axis, 1, total_hit, 1, "recall(로컬) " + words))
    print("[recall %s %s] %s · %s · %s" % (a.axis, words, now_iso()[:16], " · ".join(counts), copy_time(con)))
    for ln in out:
        print(ln)
    if aux:
        print("## 보조: 축 미정 행 중 일치 %d건(상위 10)" % len(aux))
        for ln in aux:
            print(ln)
    if words and not total_hit:
        print("(일치 없음 — '%s' 와 겹치는 행이 없다. 결정이 없다는 뜻은 아니다: 낱말을 바꾸거나 --all 로 전부 본다)" % words)
    elif not words and not total_hit:
        print("(이 축 행 없음 — 로컬 원본 기준)")
    return 0


def cmd_done(a, c):
    """할 일 끝남(끝남 근거 필수). GitHub 닫힘만으로 쓰지 않는다 — 끝남 기준을 확인한 근거를 적는다."""
    from .rows import close_todo
    con = connect(c["db"])
    with tx(con):
        ok, msg = close_todo(con, a.id.upper(), "끝남", a.evidence, "끝남(done)")
    print(msg)
    return 0 if ok else 1


def cmd_drop(a, c):
    """할 일 취소 → 상태 '미실행 종결'(종결 사유 필수)."""
    from .rows import close_todo
    con = connect(c["db"])
    with tx(con):
        ok, msg = close_todo(con, a.id.upper(), "미실행 종결", a.reason, "취소(drop)")
    print(msg)
    return 0 if ok else 1


def cmd_supersede(a, c):
    """옛 결정을 이미 있는 유효 결정이 대체(번복 경로와 같은 상태 전이·양쪽 관계·변경 이력)."""
    from .rows import supersede
    con = connect(c["db"])
    with tx(con):
        ok, msg = supersede(con, a.id.upper(), a.by.upper(), a.reason)
    print(msg)
    return 0 if ok else 1


def cmd_retract(a, c):
    """결정 철회(중복·잘못 들어간 행): 새 행 없이 옛 행만 '철회됨'(사유 필수, 변경 이력)."""
    from .rows import retract_decision
    con = connect(c["db"])
    with tx(con):
        ok, msg = retract_decision(con, a.id.upper(), a.reason)
    print(msg)
    return 0 if ok else 1


def cmd_fill_note_content(a, c):
    """지식 행 '내용' 칸 채우기: 정산이 빠뜨린 내용을 후보 data 에서. 정식 update 경로(변경 이력)."""
    from .local import update
    con = connect(c["db"])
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
        if "-" in part:
            x, y = part.split("-")
            out += list(range(int(x), int(y) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def cmd_reextract(a, c):
    """구간 재추출: 작업자 잠금 → 사용량 관문 → 옛 산출 행 거두기(지우지 않음) → 작업자와 같은 추출 함수 → 행.
    소급 창(retro_run) 설정은 건드리지 않는다."""
    from .claude import ClaudeError
    from .extract import extract_segment, retract_segments
    from .rows import merge_captures, plan_rows
    from .send import allow_ids
    from .usage import gate, log_call
    from .worker import Locked, acquire
    try:
        fd = acquire(c)
    except Locked:
        print("작업자가 도는 중(잠금) — 나중에 다시")
        return 1
    try:
        okb, why = gate(c)
        print("사용량 관문: %s" % why)
        if not okb:
            return 1
        con = connect(c["db"])
        ids = _seg_ids(a.segments)
        if not a.keep_old:
            print("거둠: %s" % json.dumps(retract_segments(con, ids, a.reason), ensure_ascii=False))
        res = {"ok": 0, "fail": 0, "cost": 0.0}
        for sid in ids:
            seg = con.execute("SELECT * FROM segments WHERE id=?", (sid,)).fetchone()
            if not seg or seg["status"] == "성공":
                continue
            try:
                k, meta = extract_segment(con, c, dict(seg))
                res["ok"] += 1
                res["cost"] += meta.get("cost") or 0
                if meta.get("calls", 1):
                    log_call(con, "retro", meta.get("rate"), sid)
                w = ((meta.get("rate") or {}).get("unifiedWindows") or {}).get("five_hour") or {}
                print("구간 %d: 후보 %d · 5시간 %s" % (sid, k, w.get("utilization")))
                if w.get("utilization") is not None and 100 * w["utilization"] >= a.five_hour_stop:
                    print("5시간 창 %d%% — 멈춤(남은 구간은 '대기')" % round(100 * w["utilization"]))
                    break
            except (ClaudeError, ValueError, KeyError, TypeError) as e:
                res["fail"] += 1
                with tx(con):
                    con.execute("UPDATE segments SET status='실패', reason=?, updated_at=? WHERE id=?",
                                ("%s: %s" % (getattr(e, "kind", "파싱 실패"), str(e)[:300]), now_iso(), sid))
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
    con = connect(c["db"])
    r = get(con, a.id.upper())
    if not r:
        print("없음: %s" % a.id)
        return 1
    p = json.loads(r["props"] or "{}")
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
    con = connect(c["db"])
    r = get(con, a.id.upper())
    if not r or r["db"] != "note":
        print("지식 행 아님: %s" % a.id)
        return 1
    with tx(con):
        update(con, r["page_id"], {"검증": "검증됨"}, "검증")
    print("%s 검증됨 (%s)" % (r["page_id"], r["kind"]))
    return 0


def cmd_confirm(a, c):
    """미확정 결정 → 유효(오너가 확정했음을 허브가 확인한 뒤). 변경 이력(changelog)에 남는다."""
    from .local import get, update
    con = connect(c["db"])
    r = get(con, a.id.upper())
    if not r or r["db"] != "decision":
        print("결정 행 아님: %s" % a.id)
        return 1
    if r["status"] != "미확정":
        print("%s 는 이미 %s" % (r["page_id"], r["status"]))
        return 1
    p = json.loads(r["props"] or "{}")
    up = {"상태": "유효"}
    left = [x for x in (p.get("검토 사유") or "").split(" / ") if x and not x.startswith("확정 아님")]
    if left:
        up["검토 사유"] = " / ".join(left)
    else:
        up.update({k: None for k in ("검토", "검토 사유", "검토 담당", "검토 다음 행동",
                                     "date:검토 올린 날:start", "date:검토 올린 날:is_datetime")})
    with tx(con):
        update(con, r["page_id"], up, "확정(confirm)")
    print("%s 유효 (남은 검토 사유: %s)" % (r["page_id"], " / ".join(left) or "없음"))
    return 0


def cmd_set_axis(a, c):
    """행의 축을 바꾼다(축 목록 안에서만). '축 판정 안 됨(…)' 검토 사유는 지운다. 변경 이력(changelog)에 남는다."""
    from .local import get, update
    if a.axis not in c["axes"]:
        print("축 목록에 없음: %s (가능: %s)" % (a.axis, ", ".join(c["axes"])))
        return 1
    con = connect(c["db"])
    r = get(con, a.id.upper())
    if not r:
        print("없음: %s" % a.id)
        return 1
    p = json.loads(r["props"] or "{}")
    up = {"축": a.axis}
    reasons = [x for x in (p.get("검토 사유") or "").split(" / ") if x]
    left = [x for x in reasons if not x.startswith("축 판정 안 됨")]
    if len(left) != len(reasons):
        if left:
            up["검토 사유"] = " / ".join(left)
        else:
            up.update({k: None for k in ("검토", "검토 사유", "검토 담당", "검토 다음 행동",
                                         "date:검토 올린 날:start", "date:검토 올린 날:is_datetime")})
    with tx(con):
        update(con, r["page_id"], up, "축 변경(set-axis)")
    print("%s 축 %s → %s (남은 검토 사유: %s)" % (r["page_id"], r["axis"], a.axis, " / ".join(left) or "없음"))
    return 0


def cmd_import(a, c):
    from . import importer
    con = connect(c["db"])
    cb = []
    data = importer.read_all(c, cb, page_size=a.page_size)
    keep, skipped, idmap = importer.plan(data)
    bodies, fail, want = ({}, [], 0) if a.no_bodies else importer.fetch_bodies(c, keep, cb)
    st = importer.apply(con, keep, idmap, bodies)
    rep = importer.verify(con, data, keep, idmap)
    rep.update({"skipped": skipped, "bodies_wanted": want, "bodies_got": len(bodies), "bodies_failed": fail,
                "dangling": st["dangling"][:50], "dangling_n": len(st["dangling"]), "dup_keys": st["dup_keys"],
                "model_calls": len(cb), "cost": round(sum(cb), 3)})
    from .. import DATA
    import os
    os.makedirs(os.path.join(DATA, "record"), exist_ok=True)
    p = os.path.join(DATA, "record", "import-%s.json" % now_iso()[:19].replace(":", ""))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("dangling",)}, ensure_ascii=False, default=str)[:3000])
    print(p)
    return 0 if rep["ok"] else 1


def cmd_status(a, c):
    from .status import summary_lines
    con = connect(c["db"])
    for ln in summary_lines(con, c):
        print(ln)
    print("기준 시각(since): %s · 마지막 실행: %s · 마지막 사본: %s" % (meta_get(con, "since"), meta_get(con, "last_run"),
                                                            meta_get(con, "last_sync")))
    for r in con.execute("SELECT stage, err_kind, detail, updated_at FROM worker_state WHERE err_kind IS NOT NULL"):
        print("실패 %s · %s · %s · %s" % (r["stage"], r["err_kind"], r["updated_at"][:16], (r["detail"] or "")[:200]))
    return 0


def cmd_review(a, c):
    """주간 검토: 모델 판정(지식 초안 검증·놓친 결정 찾기, 사용량 예산 안) + 기계 부분(확인 필요·인용 불일치·안 묶인 훅 후보·실패 구간)."""
    from .. import DATA
    con = connect(c["db"])
    out = ["# 주간 검토 %s" % today(), ""]
    if not getattr(a, "no_model", False):
        from . import review
        try:
            res = review.run(con, c)
        except Exception as e:
            res = {"error": str(e)[:300]}
        out.append("## 모델 판정")
        out.append("- 예산: %s" % res.get("budget"))
        for k in ("skip", "error"):
            if res.get(k):
                out.append("- %s: %s" % (k, res[k]))
        if "notes" in res:
            n = res["notes"]
            out.append("- 지식 초안 %d건 → 검증됨 %d · 반려 %d · 실패 %d" % (n["want"], n["검증됨"], n["반려"], n["fail"]))
        if "missed" in res:
            m = res["missed"]
            out.append("- 이어지지 않은 오너 메시지 %d개 → 놓친 결정·할 일 %d건(미확정·확인 필요로 기록)" % (m["messages"], m["missed"]))
        if "publish_queue" in res:
            out.append("- 노션 발행 대기열: %s" % res["publish_queue"])
        out.append("- 비용(목록가) $%s" % res.get("cost", 0))
        out.append("")
    out.append("## 확인 필요(로컬 원본, 담당별)")
    for r in con.execute("SELECT review_owner, COUNT(*) n, MIN(review_date) d FROM records WHERE review='확인 필요' GROUP BY review_owner"):
        out.append("- %s %d건 · 가장 오래된 %s" % (r["review_owner"] or "미정", r["n"], r["d"]))
    out.append("\n## 지난 7일 후보 → 상태")
    for r in con.execute("SELECT status, COUNT(*) n FROM candidates WHERE created_at >= date('now','-7 day') GROUP BY status"):
        out.append("- %s %d" % (r["status"], r["n"]))
    out.append("\n## 원문과 글자 그대로 안 맞는 인용")
    for r in con.execute("SELECT id, src_uuid, substr(quote,1,80) q FROM candidates WHERE data LIKE '%_quote_mismatch%' AND created_at >= date('now','-7 day')"):
        out.append("- 후보 %d · %s · %s" % (r["id"], r["src_uuid"], r["q"]))
    out.append("\n## 아직 메시지와 안 이어진 훅 후보(승인 신호·선택지 답)")
    for r in con.execute("SELECT id, path, session_id, ts, answer_text FROM captures WHERE answer_uuid IS NULL"):
        out.append("- %d %s 세션 %s %s “%s”" % (r["id"], r["path"], (r["session_id"] or "")[:8], r["ts"][:16], (r["answer_text"] or "")[:40]))
    out.append("\n## 실패 구간")
    for r in con.execute("SELECT id, file, reason, attempts FROM segments WHERE status='실패'"):
        out.append("- 구간 %d (%d회) %s · %s" % (r["id"], r["attempts"], os.path.basename(r["file"]), r["reason"]))
    out.append("\n## 거부·실패 대기열")
    for r in con.execute("SELECT id, status, db, last_error FROM queue WHERE status IN ('검사 거부','대상 거부','실패','오너 편집')"):
        out.append("- %d %s %s · %s" % (r["id"], r["status"], r["db"], (r["last_error"] or "")[:160]))
    d = os.path.join(DATA, "record")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "review-%s.md" % today())
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(p)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain.record")
    sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("worker")
    w.add_argument("--no-sync", action="store_true")
    w.add_argument("--no-send", action="store_true")
    w.add_argument("--no-extract", action="store_true")
    r = sp.add_parser("rec")
    r.add_argument("kind")
    r.add_argument("--title", required=True)
    r.add_argument("--content", required=True)
    r.add_argument("--evidence", default="")
    r.add_argument("--quote", default="")
    r.add_argument("--axis", default="미정")
    r.add_argument("--status", default=None, choices=["유효", "미확정"],
                   help="생략: --decider 오너 면 유효를 시도. 유효는 --quote 가 오너 원문에 실제로 있을 때만(--status 유효 도 같은 대조)")
    r.add_argument("--decider", default="없음", choices=["오너", "허브", "없음"])
    for k in ("reason", "scope", "alternatives", "next", "done", "related", "withdraw-reason", "ktype", "remaining",
              "session", "message-uuid"):
        r.add_argument("--" + k, default="")
    r.add_argument("--always", action="store_true", help="결정: 항상 읽기(시작 훅 주입)")
    r.add_argument("--no-wake", action="store_true")
    rc = sp.add_parser("recall")
    rc.add_argument("axis")
    rc.add_argument("words", nargs="*")
    rc.add_argument("--limit", type=int, default=40, help="종류마다")
    rc.add_argument("--note", action="store_true", help="지식(초안·검증됨)도")
    rc.add_argument("--kind", default="", help="결정 / 할일 / 지식 하나만")
    rc.add_argument("--all", action="store_true", help="일치 없음(점수 0) 행도 보여 준다")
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
    rt = sp.add_parser("retract", help="결정 철회(중복·잘못 들어감) → 철회됨(사유 필수)")
    rt.add_argument("id")
    rt.add_argument("--reason", required=True)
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
    cf = sp.add_parser("confirm", help="미확정 결정 → 유효")
    cf.add_argument("id")
    sa = sp.add_parser("set-axis", help="행의 축 바꾸기(축 목록 안에서)")
    sa.add_argument("id")
    sa.add_argument("axis")
    im = sp.add_parser("import-notion", help="노션 결정·할 일·지식(조사·운영법) → 로컬 원본(한 번)")
    im.add_argument("--page-size", type=int, default=100)
    im.add_argument("--no-bodies", action="store_true")
    rv = sp.add_parser("review")
    rv.add_argument("--no-model", action="store_true", help="기계 부분만(모델 판정 안 함)")
    i = sp.add_parser("init")
    i.add_argument("--since")
    a = ap.parse_args(argv)
    c = cfg()
    if a.cmd == "worker":
        from .worker import run
        res = run(c, no_sync=a.no_sync, extract=not a.no_extract, send=not a.no_send)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    if a.cmd == "rec":
        a.withdraw_reason = getattr(a, "withdraw_reason", "")
        a.message_uuid = getattr(a, "message_uuid", "") or None
        return cmd_rec(a, c)
    if a.cmd == "recall":
        return cmd_recall(a, c)
    if a.cmd == "status":
        return cmd_status(a, c)
    if a.cmd in ("done", "drop", "supersede", "retract", "fill-note-content", "reextract"):
        return {"done": cmd_done, "drop": cmd_drop, "retract": cmd_retract, "supersede": cmd_supersede, "fill-note-content": cmd_fill_note_content,
                "reextract": cmd_reextract}[a.cmd](a, c)
    if a.cmd == "show":
        return cmd_show(a, c)
    if a.cmd == "note-verify":
        return cmd_note_verify(a, c)
    if a.cmd == "confirm":
        return cmd_confirm(a, c)
    if a.cmd == "set-axis":
        return cmd_set_axis(a, c)
    if a.cmd == "import-notion":
        return cmd_import(a, c)
    if a.cmd == "review":
        return cmd_review(a, c)
    if a.cmd == "init":
        con = connect(c["db"])
        cur = meta_get(con, "since")
        if cur and not a.since:
            print("since 이미 %s" % cur)
            return 0
        meta_set(con, "since", a.since or now_iso())
        print("since = %s" % meta_get(con, "since"))
        return 0


if __name__ == "__main__":
    sys.exit(main())
