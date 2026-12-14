"""GitHub 상태 사본 — 닫힘 ≠ 끝남. "PR #n 머지" 기준이고 머지됐을 때만 자동 '끝남'.

조회 실패는 사본 그대로 + 상태 표시. 완료·부재로 처리하지 않는다.
"""
import json
import re
import subprocess

from . import now_iso, today
from .db import changelog, tx
from .rows import review

URL_RX = re.compile(r"https://github\.com/([^/\s]+/[^/\s]+)/(issues|pull)/(\d+)")
PR_DONE_RX = re.compile(r"^\s*PR\s*#(\d+)\s*머지\s*$")
CLOSED_STATES = ("끝남", "미실행 종결", "중복", "대체됨")


def gh_state(url, runner=None):
    """→ dict(kind, state, reason, merged). 실패면 예외."""
    m = URL_RX.search(url or "")
    if not m:
        raise ValueError("GitHub 링크 아님")
    repo, typ, num = m.group(1), m.group(2), m.group(3)
    fields = "state,stateReason,closed" if typ == "issues" else "state,closed,mergedAt"
    cmd = ["gh", "issue" if typ == "issues" else "pr", "view", num, "-R", repo, "--json", fields]
    run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=60))
    p = run(cmd)
    if p.returncode != 0:
        raise RuntimeError("gh 실패: %s" % (p.stderr or "")[:200])
    d = json.loads(p.stdout)
    return {"kind": "issue" if typ == "issues" else "pr", "repo": repo, "num": int(num),
            "state": d.get("state"), "reason": d.get("stateReason"), "merged": bool(d.get("mergedAt"))}


def pr_merged(repo, num, runner=None):
    return gh_state("https://github.com/%s/pull/%d" % (repo, num), runner)["merged"]


def decide(row_props, gs, runner=None):
    """GitHub 상태 → (갱신 props, 검토 사유 or None, 로그 종류 or None)."""
    copy_txt = "%s %s%s" % (gs["kind"], gs["state"], (" (%s)" % gs["reason"]) if gs.get("reason") else "")
    if gs["kind"] == "pr" and gs["state"] == "MERGED":
        copy_txt = "pr MERGED"
    up = {"GitHub 상태 사본": copy_txt, "date:GitHub 조회 시각:start": now_iso()[:19] + "Z",
          "date:GitHub 조회 시각:is_datetime": 1}
    st = row_props.get("상태")
    open_now = gs["state"] == "OPEN"
    if open_now:
        if st in CLOSED_STATES:
            up["상태"] = "열림"
            return up, None, "재열림"
        return up, None, None
    # 닫힘
    if gs["kind"] == "pr" and not gs["merged"]:
        return up, "PR 이 머지되지 않고 닫힘 — 완료 근거로 안 씀", None
    if gs["kind"] == "issue" and gs.get("reason") in ("NOT_PLANNED", "DUPLICATE"):
        return up, "GitHub 닫힘(%s) — 미실행 종결·중복·대체 판정 필요" % gs["reason"], None
    crit = (row_props.get("끝남 기준") or "").strip()
    m = PR_DONE_RX.match(crit)
    if m and st not in CLOSED_STATES:
        n = int(m.group(1))
        merged = gs["merged"] if (gs["kind"] == "pr" and gs["num"] == n) else pr_merged(gs["repo"], n, runner)
        if merged:
            up["상태"] = "끝남"
            up["끝남 근거"] = "https://github.com/%s/pull/%d 머지 확인 %s" % (gs["repo"], n, today())
            return up, None, "자동 끝남"
        return up, "끝남 기준 PR #%d 미머지인데 GitHub 닫힘" % n, None
    if st in CLOSED_STATES:
        return up, None, None
    return up, "GitHub 닫힘(완료) — 끝남 기준이 기계 판정 형식이 아님(자연어)", None


def sync_github(con, c, runner=None):
    """로컬 할 일 중 GitHub 링크가 있는 행 → 상태 비교 → 바뀐 것만 로컬 원본 갱신(노션 호출 없음).
    조회를 기다리는 사이 고친 행은 옛 기준으로 낸 판정이라 쓰지 않고 다음 조회로 넘긴다."""
    from .rows import enqueue
    from .send import allow_ids
    ids = allow_ids(con, c)
    stats = {"조회": 0, "실패": 0, "갱신": 0, "검토": 0, "바뀐 행 건너뜀": 0}
    for r in [dict(x) for x in con.execute("SELECT * FROM records WHERE db='todo'")]:
        p = json.loads(r["props"] or "{}")
        url = p.get("GitHub 이슈·PR")
        if not url:
            continue
        if c.get("test_only_prefix") and not (r["title"] or "").startswith(c["test_only_prefix"]):
            continue
        stats["조회"] += 1
        try:
            gs = gh_state(url, runner)
        except Exception as e:  # 조회 실패 ≠ 완료·부재
            stats["실패"] += 1
            with tx(con):
                changelog(con, "GitHub 조회 실패", r["page_id"], str(e)[:200])
            continue
        up, why, ev = decide(p, gs, runner)
        old_txt = (p.get("GitHub 상태 사본") or "").upper()
        same_state = gs["state"] in old_txt or (gs["merged"] and "MERGED" in old_txt) or \
            (gs["state"] == "CLOSED" and ("닫힘" in old_txt or "CLOSED" in old_txt)) or (gs["state"] == "OPEN" and "열림" in old_txt)
        if same_state and "상태" not in up and not why:
            continue  # 상태가 그대로 — 사본 문구만 다른 것으로 호출하지 않는다
        if why:
            review(up, why, nxt="GitHub 결과와 끝남 기준을 대조해 끝남·미실행 종결·중복·대체 판정")
        key = "gh:%s:%s:%s" % (r["page_id"], up["GitHub 상태 사본"], up.get("상태", ""))
        with tx(con):
            now = con.execute("SELECT props FROM records WHERE page_id=?", (r["page_id"],)).fetchone()
            if now is None or now["props"] != r["props"]:
                stats["바뀐 행 건너뜀"] += 1
                continue
            enqueue(con, c, key, "update", "todo", r["page_id"], up, None, None, ids)
            if ev:
                changelog(con, ev, r["page_id"], {"github": gs})
        stats["갱신"] += 1
        if why:
            stats["검토"] += 1
    return stats
