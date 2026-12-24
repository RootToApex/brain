# 구조

구성 요소와 코드 위치, 쓰는 기술을 다룬다. 전체 그림은 [README](../../README.md#구성)에 있다.

## 코드 위치

| 책임 | 코드 |
| --- | --- |
| 검색 명령의 입구 | `bin/brain` → `brain/__main__.py` |
| 기록 명령의 입구 | `bin/rec`·`bin/recall`·`bin/brain-rec` → `brain/record/__main__.py` |
| 문서 색인·검색 | `indexer.py`, `search.py`, `embed.py`, `text.py` |
| 대화 색인·검색 | `conv.py`, `claude_app.py`, `record/semantic.py` |
| 이어 보기 | `related.py` |
| 기록 저장과 상태 전이 | `record/db.py`, `record/local.py`, `record/rows.py` |
| 수집과 추출 | `record/collect.py`, `record/extract.py` |
| 작업자·훅·검토 | `record/worker.py`, `record/hooks.py`, `record/review.py` |
| 모델 호출과 사용량 | `llm.py`, `record/claude.py`, `record/usage.py` |
| 외부 전송 | `record/send.py`, `record/policy.py`, `record/notion.py`, `record/write_guard.py` |
| 검사와 가리기 | `record/check.py`, `record/mask.py` |
| 백업·가져오기·설정 추적 | `record/backup.py`, `record/importer.py`, `record/cfggit.py` |
| 문서 누락 점검·정리 제안 | `audit.py`, `maintain.py`, `dupes.py`, `promote.py`, `notify.py` |
| 검색 평가 | `evalset.py`, `t4.py`, `inject_eval.py` |
| 정기 실행·훅 등록 | `ops/` |

`ops/`를 뺀 경로는 `brain/` 아래다. `bin/_retired/`는 쓰지 않는 명령을 보관한 곳이다.

## 기술

| 기술 | 쓰는 곳 | 없으면 |
| --- | --- | --- |
| Python 3.9 이상(표준 라이브러리만) | 전부 | 실행 불가 |
| SQLite(WAL) | 기록 DB, 낱말 통계 | Python에 포함 |
| ollama + `bge-m3`(1024차원) | 임베딩 | 낱말 검색만 |
| NumPy | 벡터 계산 | 표준 라이브러리로 계산 |
| llama-server + `bge-reranker-v2-m3` | 대화 검색 `--ce` | 재정렬 단계만 건너뜀 |
| Claude Code | 훅, 모델 호출, 노션 중계 | 검색과 직접 기록은 동작 |
| GitHub CLI(`gh`) | 할 일의 이슈·PR 상태 조회 | 조회 실패로 남고 기록은 그대로 |
| launchd | 정기 실행(macOS) | 명령을 직접 실행 |
| `jq` | 훅 등록 스크립트 | 등록 불가 |

## 동시에 돌 때

- 작업자는 `record.lock`으로 한 번에 하나만 돈다. 모델을 쓰는 주간 검토와 재추출도 같은 잠금을 쓴다.
- 문서 색인과 대화 색인은 각각 쓰기 잠금이 있다. 먼저 도는 쪽이 있으면 `index`는 조용히 끝나고 `conv-index`는 오류로 끝난다.
- 기록 DB의 상태 변경은 `BEGIN IMMEDIATE` 트랜잭션으로 묶는다.
