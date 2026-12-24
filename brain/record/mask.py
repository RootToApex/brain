"""노션 사본에서 연락처(전화·이메일·주소)를 가린다. 주소는 칸 이름이 있으면 값 전체를 가리고, 값이 어디까지인지 모르면 MaskRangeUnknown."""
import re

# 지역번호 02·0xx, 인터넷전화 070, 수신자 부담 080, 안심·개인번호 050x (맨 앞 0 은 뺀 모양)
AREA = r"(?:2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|[78]0|50\d?)"
PHONE = re.compile(
    r"(?<!\d)(?:(?:\+82[- ]?)?0?1[016789][- .]?|\(01[016789]\)[- ]?|01[016789]\) ?)\d{3,4}[- .]?\d{4}(?!\d)"
    r"|(?<!\d)(?<!\d[-.])(?:\+82[- .]?(?:\(0\)|0)?" + AREA + r"[- .]?|\(0" + AREA + r"\)[- ]?|0" + AREA + r"(?:\) ?|[- .]))"
    r"[1-9]\d{2,3}[- .]?\d{4}(?!\d)"
    r"|(?<![\dA-Fa-f_])(?<!\d[-.])0" + AREA + r"[1-9]\d{6,7}(?![\dA-Za-z_])")  # 붙여 쓴 번호는 해시·식별자의 일부가 아닐 때만
EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
UNIT = r"\d+\s*(?:동|호|층)(?!\w)"
SIDO = (r"(?:서울|부산|대구|인천|광주|대전|울산|경기|강원|충북|충남|전북|전남|경북|경남|제주|충청[남북]|전라[남북]|경상[남북])"
        r"(?:특별자치시|특별자치도|특별시|광역시|시|도)?")
# 시·도 없이 적은 주소와 '동시·필요시·연구' 같은 낱말을 가르려면 실제 시·군·구 이름이어야 한다
SIGUNGU = (
    r"(?:(?:수원|성남|의정부|안양|부천|광명|평택|동두천|안산|고양|과천|구리|남양주|오산|시흥|군포|의왕|하남|용인|파주|이천|안성|김포|화성|광주|양주|포천|여주"
    r"|춘천|원주|강릉|동해|태백|속초|삼척|청주|충주|제천|천안|공주|보령|아산|서산|논산|계룡|당진|전주|군산|익산|정읍|남원|김제|목포|여수|순천|나주|광양"
    r"|포항|경주|김천|안동|구미|영주|영천|상주|문경|경산|창원|진주|통영|사천|김해|밀양|거제|양산|제주|서귀포)시"
    r"|(?:기장|달성|군위|강화|옹진|울주|연천|가평|양평|홍천|횡성|영월|평창|정선|철원|화천|양구|인제|고성|양양|보은|옥천|영동|증평|진천|괴산|음성|단양"
    r"|금산|부여|서천|청양|홍성|예산|태안|완주|진안|무주|장수|임실|순창|고창|부안|담양|곡성|구례|고흥|보성|화순|장흥|강진|해남|영암|무안|함평|영광|장성"
    r"|완도|진도|신안|의성|청송|영양|영덕|청도|고령|성주|칠곡|예천|봉화|울진|울릉|의령|함안|창녕|남해|하동|산청|함양|거창|합천)군"
    r"|(?:중|동|서|남|북|종로|용산|성동|광진|동대문|중랑|성북|강북|도봉|노원|은평|서대문|마포|양천|강서|구로|금천|영등포|동작|관악|서초|강남|송파|강동"
    r"|영도|부산진|동래|해운대|사하|금정|연제|수영|사상|수성|달서|미추홀|연수|남동|부평|계양|제물포|영종|검단|광산|유성|대덕|장안|권선|팔달|영통"
    r"|수정|중원|분당|만안|동안|상록|단원|덕양|일산동|일산서|처인|기흥|수지|원미|소사|오정|만세|효행|병점|동탄|상당|서원|흥덕|청원|동남|서북"
    r"|완산|덕진|의창|성산|마산합포|마산회원|진해)구)")
REGION = (r"(?:(?<![가-힣])(?:(?:" + SIDO + r"\s*)?(?:" + SIGUNGU + r"\s+){1,2}|세종(?:특별자치시|시)?\s+)(?:[가-힣0-9]{1,8}[읍면동리]\s+){0,2}"
          r"|[가-힣]{1,10}[시도]\s+[가-힣]{1,10}[구군시]\s+)")
LOT = r"(?:[가-힣]{1,8}\s?\d가|[가-힣0-9]{1,10}동|(?<=[읍면]\s)[가-힣0-9]{1,8}리)\s*(?:산\s*)?"
STREET = r"[가-힣0-9]{1,12}(?:(?<!으)로|길)\s*(?:지하\s*)?"
# 번지·건물번호. 날짜·소수·천 단위 수와 세는 말이 붙은 수는 주소가 아니다
NUMBER = (r"(?!\d{4}-\d{1,2}-\d)\d+(?:-\d+)*(?:번?[가-힣]?길(?:\s*\d+(?:-\d+)*)?|번지|동|호|층)?"
          r"(?!\d|%|[.:]\d|,\d{3}(?!\d|\s*[동호])|[개건명배회곳시년월일위차원만천억점분초대종줄달자장권쪽칸]|번(?!지|[가-힣]?길)|가지|단계|페이지)")
# 도로명·지번 주소와 뒤따르는 건물 이름·동·호·층·괄호
ROAD = re.compile(REGION + r"(?:" + LOT + r"|" + STREET + r")" + NUMBER +
                  r"(?:[ ,]*(?:(?:[가-힣A-Za-z0-9]+\s+){0,3}" + UNIT + r"|\([^)\n]{0,200}\)))*")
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
