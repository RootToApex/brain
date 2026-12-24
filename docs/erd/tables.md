# 데이터

기록 DB(`record.db`, SQLite)의 표와 관계를 다룬다. 열의 정본은 `brain/record/db.py`의 `SCHEMA`와 `MIGRATE`다.

## 관계도

```mermaid
%%{init: {"theme": "neutral"}}%%
erDiagram
  files ||--o{ messages : "file"
  segments |o--o{ messages : "seg_id"
  segments |o--o{ candidates : "seg_id"
  messages |o--o{ candidates : "src_uuid"
  messages |o--o{ captures : "answer_uuid"
  candidates |o--o{ captures : "cand_id"
  candidates |o--o| records : "req_key = record_key"
  records ||--o{ changelog : "page_id"
  records |o--o| queue : "pub:표시 ID = req_key"
  records |o--o| notion_copy : "notion_page_id"
  notion_copy ||--o| bodies : "page_id"
  files {
    text path PK
    int offset "읽은 바이트 위치"
    text last_uuid
    int parse_errors
  }
  messages {
    text uuid PK
    text file
    text session_id
    text role
    text text
    int seg_id
  }
  segments {
    int id PK
    text session_id
    text status
    int attempts
  }
  candidates {
    int id PK
    text req_key UK
    text kind
    text quote
    text src_uuid
    text decider
    text status
  }
  captures {
    int id PK
    text proposal_text
    text answer_text
    text status
    int cand_id
  }
  records {
    text page_id PK "DEC-n, TSK-n, KNW-n"
    text db "decision, todo, note"
    text title
    text axis
    text status
    text review
    text record_key UK
    text props "JSON"
    text notion_page_id
  }
  queue {
    int id PK
    text req_key UK
    text op
    text status
    text notion_id
  }
  notion_copy {
    text page_id PK
    text record_key
    text props
  }
  bodies {
    text page_id PK
    text content
  }
  changelog {
    int id PK
    text kind
    text page_id
    text detail
  }
```

- 외래 키 제약은 없다. 선은 코드가 값으로 잇는 관계다.
- 메시지 UUID가 기본 키라서 같은 대화가 여러 파일에 있어도 한 번만 처리한다.
- `req_key`는 후보와 전송 요청의 중복을 막는다. 전송이 끝나도 행을 지우지 않는다.

## 표

| 표 | 담는 것 |
| --- | --- |
| `records` | 결정·할 일·지식의 **원본** |
| `files` | 대화 파일마다 어디까지 읽었는지 |
| `messages` | 수집한 대화 메시지 |
| `segments` | 모델에 보낼 구간과 처리 상태 |
| `candidates` | 추출했거나 `rec`로 받은 후보, 원문 위치 |
| `captures` | 훅이 잡은 제안과 답 |
| `unresolved` | 세션별 아직 답하지 않은 제안 |
| `queue` | 노션 전송 대기열 |
| `notion_copy`, `bodies` | 노션 사본의 속성과 본문 |
| `notion_deleted` | 노션에서 사라진 행. 백업 복원 때 쓴다 |
| `allowed_targets` | 실행 중에 더한 노션 쓰기 허용 대상 |
| `changelog` | 기록이 바뀐 이력 |
| `lookups` | `recall` 조회 이력 |
| `config_changes` | 설정이 바뀐 시각과 세션 |
| `usage_log` | 모델 호출마다의 구독 사용률 |
| `worker_state` | 작업자 단계별 마지막 성공·실패 |
| `counters`, `meta` | 하루 단위 횟수, 처리 기준값 |

## 기록 한 건

- `page_id`는 사람이 부르는 번호다. 결정은 `DEC-`, 할 일은 `TSK-`, 지식은 `KNW-`로 시작한다.
- 종류마다 다른 칸은 `props`에 JSON으로 둔다. 자주 거르는 축·상태·종류·검토는 열로도 둔다.
- 기록 사이의 관계도 `props`에 표시 ID 목록으로 둔다.

| 관계 칸 | 뜻 |
| --- | --- |
| `대체한 결정` · `대체된 결정` | 새 결정과 옛 결정을 양쪽에서 가리킴 |
| `관련 결정` | 대체는 아니지만 함께 볼 결정 |
| `개정 대상` · `개정 제안` | 대체할지 확인이 필요한 쌍 |
| `정정본` | 반려한 지식을 대신하는 지식 |

DB 밖의 색인·벡터·백업 파일은 [설정과 파일](../api/config.md#파일-위치)에 있다.
