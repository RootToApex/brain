"""노션 사본에서 연락처(전화·이메일·주소)를 가린다. 주소는 칸 이름이 있으면 값 전체를 가리고, 값이 어디까지인지 모르면 MaskRangeUnknown."""
import re

PHONE = re.compile(r"(?<!\d)(?:\+82[- ]?)?0?1[016789][- .]?\d{3,4}[- .]?\d{4}(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
UNIT = r"\d+\s*(?:동|호|층)(?!\w)"
# 도로명·지번 주소와 뒤따르는 건물 이름·동·호·층·괄호
ROAD = re.compile(r"[가-힣]+(?:특별시|광역시|시|도)\s+[가-힣]+(?:구|군|시)\s+[가-힣0-9]+(?:로|길|동)\s*\d[\d-]*(?:번길\s*\d[\d-]*)?"
                  r"(?:[ ,]*(?:(?:[가-힣A-Za-z0-9]+\s+){0,3}" + UNIT + r"|\([^)\n]*\)))*")
HOUSE = re.compile(r"(?<!\d)\d+\s*동\s*\d+\s*호(?!\w)")
LABEL = r"(?:(?:현|자택|집|거주지|home)\s*)?(?:주소지?|거주지역?|address)(?:\s*\([^()|\n]*\))?"
FIELD = re.compile(r"(?:^|[/·,;(])[^\w|]*(?:\d+[.)]\s*)?" + LABEL + r"[^\w:：|]*[:：][*_]*", re.I)
NAME_ONLY = re.compile(r"[^\w|]*" + LABEL + r"[^\w|]*", re.I)
HTML_NAME = re.compile(r">\s*" + LABEL + r"\s*[:：]?\s*<", re.I)
# 이어지는 값이 아니라 새 문단·목록·표·칸이 시작되는 줄
NEW_BLOCK = re.compile(r"\s*(?:[#|<]|[-*+]\s|\d+[.)]\s|```|~~~|---)|[^\w\n]*[\w ()/·]{1,20}[:：]")
SEPARATOR = re.compile(r"[\s|:]*-[\s|:-]*")
PLACE = re.compile(r"\d|[가-힣](?:시|도|구|군|읍|면|동|로|길)(?:\s|$)")
MASK = "[주소 가림]"


class MaskRangeUnknown(ValueError):
    """주소 칸은 있는데 값이 어디까지인지 정할 수 없다. 글에는 줄 번호만 담는다."""


def _unknown(line_no):
    return MaskRangeUnknown("주소 가림 범위를 정할 수 없음(%d번째 줄) — '주소: 값' 한 줄로 적을 것" % line_no)


def _indent(line):
    return len(line) - len(line.lstrip())


def _mask_table(rows, first_no):
    """'|' 로 나뉜 이어진 줄들. 주소 칸이 머리행이면 그 열을, 아니면 그 행의 나머지 칸(이름 칸이 빈 다음 행 포함)을 가린다."""
    sep = next((k for k, row in enumerate(rows) if SEPARATOR.fullmatch(row)), None)
    column, pair_head = None, False  # 주소 열 번호, 머리행 자리에 '주소 | 값' 쌍이 있는가
    name_at, empty_no, n = None, None, 0  # 바로 앞 주소 행의 이름 칸 번호, 아직 값을 못 찾은 줄
    for k, row in enumerate(rows):
        if k == sep:
            continue
        cells = re.split(r"(?<!\\)\|", row)
        at = next((x for x, cell in enumerate(cells) if NAME_ONLY.fullmatch(cell)), None)
        targets = set()
        if at is not None and sep is not None and k == sep - 1:
            pair_head = not "".join(cells[:at]).strip() and any(PLACE.search(x.strip()) for x in cells[at + 1:])
            column, empty_no = at, first_no + k
            if pair_head:
                targets.update(range(at + 1, len(cells)))
        elif at is not None:
            if empty_no and column is None:
                raise _unknown(empty_no)
            name_at, empty_no = at, first_no + k
            targets.update(range(at + 1, len(cells)))
        elif name_at is not None and not "".join(cells[:name_at + 1]).strip():
            targets.update(range(name_at + 1, len(cells)))
        else:
            name_at = None
        if column is not None and sep is not None and k > sep and column < len(cells):
            if not pair_head or PLACE.search(cells[column].strip()):
                targets.add(column)
        hit = [x for x in targets if cells[x].strip()]
        for x in hit:
            cells[x] = " %s " % MASK
        for x, cell in enumerate(cells):  # 칸 안에 '주소: 값' 을 함께 적은 경우
            field = FIELD.match(cell) if x not in targets and x != at else None
            if field:
                cells[x] = cell[:field.end()] + " %s " % MASK
                hit.append(x)
        if hit:
            rows[k], n, empty_no = "|".join(cells), n + len(hit), None
    if empty_no:
        raise _unknown(empty_no)
    return rows, n


def _mask_named(text):
    """'주소' 칸(한 줄·여러 줄·표)의 값 전체를 가린다."""
    lines, out, n, i = text.split("\n"), [], 0, 0
    while i < len(lines):
        line, j = lines[i], i + 1
        if HTML_NAME.search(line):
            raise _unknown(i + 1)
        if "|" in line:
            while j < len(lines) and "|" in lines[j]:
                j += 1
            rows, k = _mask_table(lines[i:j], i + 1)
            out += rows
            n += k
            i = j
            continue
        field = FIELD.search(line)
        if field:
            while j < len(lines) and lines[j].strip() and (_indent(lines[j]) > _indent(line) or not NEW_BLOCK.match(lines[j])):
                j += 1
            if j == i + 1 and not line[field.end():].strip(" *_"):
                raise _unknown(i + 1)
            line, n = "%s %s" % (line[:field.end()], MASK), n + 1
        elif NAME_ONLY.fullmatch(line):
            raise _unknown(i + 1)
        out.append(line)
        i = j
    return "\n".join(out), n


def mask_contacts(text):
    """보고서 사본용: 전화·이메일·주소 가림. → (가린 글, 가린 개수). 주소 값의 범위를 모르면 MaskRangeUnknown."""
    text, n = _mask_named(text)
    for rx, rep in ((EMAIL, "[이메일 가림]"), (PHONE, "[전화 가림]"), (ROAD, MASK), (HOUSE, MASK)):
        text, k = rx.subn(rep, text)
        n += k
    return text, n
