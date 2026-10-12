"""기록 체계 CLI.

  python3 -m brain.record worker [--no-sync] [--no-send] [--no-extract]
  python3 -m brain.record rec 결정|할일|지식 --title .. --content .. --evidence .. [--quote ..] [--axis ..] ...
  python3 -m brain.record recall <축> [작업어 ...]
  python3 -m brain.record status
  python3 -m brain.record review
  python3 -m brain.record init [--since ISO]
"""
import argparse
import hashlib
import json
import os
import sys

from . import cfg, now_iso, today
from .db import connect, meta_get, meta_set, tx


def cmd_rec(a, c):
    from .check import check_payload
    from .hooks import wake_worker
    from .rows import build_props, body_md, ds_of, enqueue, location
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
    key = hashlib.sha1(("rec:%s:%s:%s" % (kind, a.title, a.content)).encode()).hexdigest()[:20]
    cand = {"kind": kind, "req_key": key, "quote": a.quote or a.content, "src_uuid": a.message_uuid,
            "src_start": 0, "src_end": len(a.quote or ""), "session_id": a.session or "", "ts": now_iso(),
            "speaker": "오너" if a.status == "유효" else "허브", "decider": a.decider,
            "certainty": "승인" if a.status == "유효" else "제안", "axis": a.axis if a.axis in c["axes"] else "미정",
            "proposal_quote": "", "proposal_uuid": None}
    data = {"title": a.title, "content": a.content, "reason": a.reason or "", "scope": a.scope or "",
            "alternatives": a.alternatives or "", "next_action": a.next or "", "done_criteria": a.done or "",
            "related": a.related or "", "withdraw_reason": a.withdraw_reason or "", "knowledge_type": a.ktype or "",
            "remaining_scope": a.remaining or ""}
    if a.axis and a.axis not in c["axes"]:
        data["_axis_raw"] = a.axis
    db, props = build_props(c, cand, data, ["rec"], "즉시")
    props["근거"] = a.evidence
    if a.always and db == "decision":
        props["항상 읽기"] = "__YES__"
    content = body_md(con, cand, ["rec"])
    ok, _, _, flags, miss = check_payload(db, props, content, location(con, a.message_uuid, 0, 0))
    if not ok:
        print("거부: 필수 칸 없음 — %s" % ", ".join(miss), file=sys.stderr)
        return 1
    with tx(con):
        con.execute("""INSERT OR IGNORE INTO candidates(req_key,kind,quote,src_uuid,src_start,src_end,speaker,decider,certainty,
          axis,data,paths,session_id,ts,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (key, kind, cand["quote"], a.message_uuid, 0, cand["src_end"], cand["speaker"], a.decider,
                     cand["certainty"], cand["axis"], json.dumps(data, ensure_ascii=False), json.dumps(["rec"]),
                     cand["session_id"], cand["ts"], "행됨", now_iso()))
        cid = con.execute("SELECT id FROM candidates WHERE req_key=?", (key,)).fetchone()["id"]
        st = enqueue(con, c, key, "create", db, ds_of(c, db), props, content, cid, location(con, a.message_uuid, 0, 0),
                     allow_ids(con, c))
    print("등록: %s (%s, 상태 %s%s)" % (key, st, props.get("상태") or props.get("검증"),
                                     ", 원문 생략 " + props.get("원문 생략 사유", "") if props.get("원문 생략") else ""))
    if not a.no_wake:
        wake_worker(c)
    return 0 if st in ("대기", "중복 요청") else 1


def cmd_recall(a, c):
    from ..search import bm25_rank
    from ..text import tokenize
    from .notion import NotionError
    from .send import sync_decisions
    con = connect(c["db"])
    live, note = True, ""
    try:
        n, complete = sync_decisions(con, c, [])
        note = "노션 view 모드 %d행 · 완결=%s" % (n, "예" if complete else "아니오(부분 — 전체로 답하지 말 것)")
    except (NotionError, Exception) as e:
        live = False
        newest = con.execute("SELECT MAX(copied_at) m FROM notion_copy WHERE db='decision'").fetchone()["m"]
        note = "조회 실패 — 결정 없음 아님(%s). 로컬 사본(색인 %s)으로 대신 보여 준다" % (str(e)[:120], newest or "없음")
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM notion_copy WHERE db='decision' AND (axis=? OR axis='전역') AND status IN ('유효','일부 대체','미확정')",
        (a.axis,))]
    words = " ".join(a.words)
    if words:
        rank = bm25_rank(words, [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("내용", ""))) for r in rows])
        order = [i for _, i in rank] + [i for i in range(len(rows)) if i not in {j for _, j in rank}]
        rows = [rows[i] for i in order]
    with tx(con):
        con.execute("INSERT INTO lookups(ts,axis,ok,count,complete,note) VALUES(?,?,?,?,?,?)",
                    (now_iso(), a.axis, 1 if live else 0, len(rows), 1 if live and "완결=예" in note else 0,
                     "recall " + words))
    print("[recall %s %s] %s · %s" % (a.axis, words, now_iso()[:16], note))
    for r in rows[:a.limit]:
        p = json.loads(r["props"] or "{}")
        print("- D-%s [%s·%s] %s — %s | 근거: %s" % (r["display_id"] or "?", r["status"], r["axis"], r["title"],
                                                (p.get("내용") or "")[:200].replace("\n", " "), (p.get("근거") or "")[:120]))
    if len(rows) > a.limit:
        print("… 외 %d건(--limit)" % (len(rows) - a.limit))
    return 0 if live else 3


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
    """주간 검토(기계 부분): 확인 필요·인용 불일치·안 묶인 훅 후보·실패 구간을 모아 보고서로."""
    from .. import DATA
    con = connect(c["db"])
    out = ["# 주간 검토 %s" % today(), ""]
    out.append("## 확인 필요(사본, 담당별)")
    for r in con.execute("SELECT review_owner, COUNT(*) n, MIN(review_date) d FROM notion_copy WHERE review='확인 필요' GROUP BY review_owner"):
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
    r.add_argument("--status", default="미확정", choices=["유효", "미확정"])
    r.add_argument("--decider", default="오너", choices=["오너", "허브", "없음"])
    for k in ("reason", "scope", "alternatives", "next", "done", "related", "withdraw-reason", "ktype", "remaining",
              "session", "message-uuid"):
        r.add_argument("--" + k, default="")
    r.add_argument("--always", action="store_true", help="결정: 항상 읽기(시작 훅 주입)")
    r.add_argument("--no-wake", action="store_true")
    rc = sp.add_parser("recall")
    rc.add_argument("axis")
    rc.add_argument("words", nargs="*")
    rc.add_argument("--limit", type=int, default=40)
    sp.add_parser("status")
    sp.add_parser("review")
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
