"""새 정리 리포트 알림: 확인한 리포트의 오너 결정과 비교한다."""
import hashlib
import json
import os
import re

from . import DATA


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _dir():
    return os.path.join(DATA, "maintain")


def _report(base, date):
    path = os.path.join(base, date, "report.md")
    try:
        with open(path, encoding="utf-8") as f:
            report = f.read()
            mtime = int(os.fstat(f.fileno()).st_mtime)
    except OSError:
        return None
    if "(dry-run)" in report.split("\n", 1)[0]:
        return None
    _, heading, section = report.partition("\n## 이번 주 결정\n")
    if heading:
        report = section.lstrip("\n").split("\n\n", 1)[0]
    decisions = re.findall(r"(?m)^\d+\. (.+(?:\n[ \t]+- .+)*)", report)
    digest = hashlib.sha256("\n".join(sorted(decisions)).encode("utf-8")).hexdigest()
    return date, path, mtime, len(decisions), digest


def _latest_report(base):
    try:
        names = sorted((n for n in os.listdir(base) if _DATE.fullmatch(n)), reverse=True)
    except OSError:
        return None
    for date in names:
        report = _report(base, date)
        if report:
            return report
    return None


def latest_report(base=None):
    """가장 최근 '정식' 리포트 (날짜, 경로, mtime, 결정 수). dry-run 리포트·없음 → None."""
    report = _latest_report(base or _dir())
    return report[:4] if report else None


def _acked(base):
    try:
        with open(os.path.join(base, "acked.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def message(base=None):
    base = base or _dir()
    r = _latest_report(base)
    if not r:
        return None
    acked = _acked(base)
    last_acked_date = max((date for date in acked if _DATE.fullmatch(date)), default=r[0])
    for date in {r[0], last_acked_date}:
        saved = acked.get(date)
        if isinstance(saved, int):  # 옛 mtime 기록은 당시 파일이 남아 있을 때 결정 비교에 쓴다.
            previous = r if date == r[0] else _report(base, date)
            if previous and previous[2] == saved:
                saved = previous[4]
        if saved == r[4]:
            return None
    return "· 새 정리 리포트(%s): 결정 %d개 — %s. 세션 첫 답에서 오너에게 먼저 알린다." % (r[0], r[3], r[1])


def ack(base=None):
    """최근 정식 리포트를 '확인함'으로 기록. 기록한 날짜 또는 None."""
    from .maintain import _exclusive_lock, _save_json

    base = base or _dir()
    if not os.path.isdir(base):
        return None
    with _exclusive_lock(os.path.join(base, ".ack.lock")) as locked:
        if not locked:
            return None
        r = _latest_report(base)
        if not r:
            return None
        a = _acked(base)
        a[r[0]] = r[4]
        _save_json(os.path.join(base, "acked.json"), a)
        return r[0]
