"""기록 체계 CLI.

  python3 -m brain.record worker [--no-sync] [--no-send] [--no-extract]
  python3 -m brain.record rec 결정|할일|지식 --title .. --content .. --evidence .. [--quote ..] [--axis ..] ...
  python3 -m brain.record recall <축> [작업어 ...]      # 로컬 원본에서
  python3 -m brain.record show DEC-12 | note-verify KNW-3 | confirm DEC-12 | set-axis DEC-12 <축> | import-notion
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
    status = a.status or ("유효" if a.decider == "오너" and (a.quote or "").strip() else "미확정")
    con = connect(c["db"])
    key = hashlib.sha1(("rec:%s:%s:%s" % (kind, a.title, a.content)).encode()).hexdigest()[:20]
    cand = {"kind": kind, "req_key": key, "quote": a.quote or a.content, "src_uuid": a.message_uuid,
            "src_start": 0, "src_end": len(a.quote or ""), "session_id": a.session or "", "ts": now_iso(),
            "speaker": "오너" if status == "유효" else "허브", "decider": a.decider,
            "certainty": "승인" if status == "유효" else "제안", "axis": a.axis if a.axis in c["axes"] else "미정",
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
    return 0 if st in ("기록", "대기", "중복 요청") else 1


def cmd_recall(a, c):
    """로컬 원본 표에서 축 결정(유효·일부 대체·미확정)을 작업어로 정렬해 보여 준다. 노션을 읽지 않는다(원본이 로컬)."""
    from ..search import bm25_rank
    from ..text import tokenize
    from .hooks import copy_time
    con = connect(c["db"])
    rows = [dict(r) for r in con.execute(
        "SELECT * FROM records WHERE db='decision' AND (axis=? OR axis='전역') AND status IN ('유효','일부 대체','미확정')",
        (a.axis,))]
    words = " ".join(a.words)
    if words:
        rank = bm25_rank(words, [tokenize("%s %s" % (r["title"], json.loads(r["props"] or "{}").get("내용", ""))) for r in rows])
        order = [i for _, i in rank] + [i for i in range(len(rows)) if i not in {j for _, j in rank}]
        rows = [rows[i] for i in order]
    with tx(con):
        con.execute("INSERT INTO lookups(ts,axis,ok,count,complete,note) VALUES(?,?,?,?,?,?)",
                    (now_iso(), a.axis, 1, len(rows), 1, "recall(로컬) " + words))
    print("[recall %s %s] %s · 로컬 원본 %d건 · %s" % (a.axis, words, now_iso()[:16], len(rows), copy_time(con)))
    for r in rows[:a.limit]:
        p = json.loads(r["props"] or "{}")
        print("- %s [%s·%s] %s — %s | 근거: %s" % (r["display_id"], r["status"], r["axis"], r["title"],
                                              (p.get("내용") or "")[:200].replace("\n", " "), (p.get("근거") or "")[:120]))
    if len(rows) > a.limit:
        print("… 외 %d건(--limit)" % (len(rows) - a.limit))
    if not rows:
        print("(이 축 결정 없음 — 로컬 원본 기준)")
    return 0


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
    r.add_argument("--status", default=None, help="생략하면 --decider 오너 + --quote 있으면 유효, 아니면 미확정", choices=["유효", "미확정"])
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
