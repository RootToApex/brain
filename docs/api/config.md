# 설정과 파일

`config.json`의 키, 환경 변수, 파일 위치를 다룹니다. 기본값의 정본은 표마다 적은 코드입니다.

- `record` 설정은 파일이 없으면 기본값으로 돕니다. 파일이 있는데 읽을 수 없으면 `설정 오류`로 멈춥니다. 꺼 둔 호출이 기본값으로 켜지는 일을 막기 위해서입니다.
- 저장소의 경로와 축 이름은 예시입니다. 처음에 자기 환경에 맞게 바꿉니다.

## 문서 색인

값은 `config.json`에 있습니다.

| 키 | 뜻 |
| --- | --- |
| `roots` | 색인할 폴더와 축 이름 목록 |
| `files` | 폴더와 별도로 색인할 파일 |
| `rules_dir`, `rules_doc` | 규칙 문서 위치 |
| `memory_glob`, `memory_exclude_dir_regex` | Claude Code 메모리 폴더와 뺄 폴더 |
| `exclude_dirs`, `max_file_bytes` | 뺄 폴더 이름, 읽을 최대 크기 |
| `chunk_max_lines`, `chunk_overlap`, `splitter_version` | 문서를 나누는 기준 |
| `recency_days`, `recency_boost` | 최근 문서 가산 |
| `index_md_max_lines`, `dupe_jaccard` | 목록 줄 수, 비슷한 메모 기준 |
| `claude_app_export` | claude.ai 내보내기 폴더. 쓰지 않으면 지웁니다 |
| `claude_model`, `claude_timeout_sec` | `audit`·`promote`의 모델과 시간 제한. `maintain`은 `sonnet`을 쓰고 시간 제한은 `maintain.timeout_sec`입니다 |

## 임베딩과 재정렬

| 키 | 뜻 | 정본 |
| --- | --- | --- |
| `embed.url`, `embed.model` | 로컬 ollama 주소와 모델 | `config.json` |
| `embed.max_chars`, `embed.topn` | 입력 한도, 합칠 순위 개수 | `config.json` |
| `embed.rrf_k`, `embed.weights` | 순위를 합치는 상수와 `[낱말, 임베딩]` 비율 | `config.json` |
| `embed.timeout_sec`, `embed.query_timeout_sec`, `embed.keep_alive` | 대기 시간, 모델 유지 시간 | `config.json` |
| `rerank.*` | 재정렬 서버 주소, 모델 파일, 개수, 스레드 | `brain/conv.py`의 `CE_DEFAULTS` |

모델을 바꾸면 벡터를 새로 만듭니다. `localhost`가 아닌 주소는 받지 않습니다.

## 기록 (`record`)

정본은 `brain/record/__init__.py`의 `DEFAULTS`입니다. `night_hours`·`require_subscription`(`worker.py`), `retro_run`(`usage.py`), `blog`·`report`(`policy.py`), `hook_fail_file`(`hooks.py`)은 괄호 안 파일에 있습니다. `config.json`에 적은 키만 덮어씁니다.

| 키 | 뜻 |
| --- | --- |
| `llm_extract` | 모델 추출 스위치. 기본 꺼짐([모델 호출](../policy/model-calls.md)) |
| `axes`, `axis_hints`, `folder_axes` | 축 목록과 축을 고르는 단서 |
| `projects_glob`, `since`, `exclude_project_regex` | 수집할 대화, 기준 시각, 뺄 작업 폴더. 기준 시각보다 앞선 대화도 `retro_run.since`(기본 2026-01-01)부터 모읍니다 |
| `extract_mode`, `extract_model`, `segment_chars`, `overlap_chars` | 추출 방식과 구간 크기 |
| `max_attempts`, `retry_sec`, `run_max_sec` | 재시도와 회차 시간 상한 |
| `night_hours`, `daytime_docs`, `daytime_docs_max_sec` | 야간 창, 낮 문서 갱신 |
| `budget`, `retro_run`, `require_subscription` | 사용량 상한과 인증 조건 |
| `inject_mode`, `inject_candidate`, `inject_max`, `inject_threshold`, `inject_deadline_sec` | 질문에 붙일 관련 결정 고르기 |
| `start_inject_chars` | 세션 시작에 넣을 최대 글자 수 |
| `approval_signals`, `approval_max_chars` | 승인 표현 파일과 최대 길이 |
| `vectors`, `vector_dir` | 기록 벡터 사용과 위치 |
| `projection_vector_dir` | `inject_candidate`가 `W`일 때 쓰는 별도 벡터 위치. `vector_dir`과 달라야 하며 기본값은 없습니다 |
| `semantic_tick`, `semantic_dir`, `conv_days`, `conv_embed` | 대화 색인 증분과 범위 |
| `search_text` | 기록을 풀어 쓴 검색용 문장 생성 |
| `notion`, `notion_model`, `notion_batch`, `notion_skip_axes` | 노션 대상과 전송 |
| `allowlist`, `allowlist_append`, `uncertain_max_rounds`, `sent_stale_sec` | 쓰기 허용 목록, 작업자가 만든 페이지를 목록에 더할지, 결과 확인 |
| `policy`, `blog`, `report` | 노션에 게시할 문서 사본 |
| `backup`, `config_git` | 백업 위치와 보관 수, 설정 추적 |
| `review_model`, `review_overdue_days` | 주간 검토 |
| `db`, `lock`, `log`, `hook_fail_file` | 파일 위치 |

`audit`과 `maintain` 묶음의 키는 각각 `brain/audit.py`, `brain/maintain.py`의 `DEFAULTS`에 있습니다.

## 승인 표현 파일

`ops/approval-signals.txt`에 한 줄에 하나씩 적습니다. `re:`로 시작하면 정규식, `!re:`로 시작하면 제외할 정규식입니다.

## 환경 변수

| 변수 | 쓰임 |
| --- | --- |
| `BRAIN_REC_CONFIG` | `record` 설정을 덮어쓸 JSON 파일 |
| `BRAIN_HOOK_FAIL_FILE` | 훅 실패 기록 위치 |
| `BRAIN_ROOT` | 세션 훅이 쓸 저장소 위치. 없으면 훅 파일의 위치로 정합니다 |
| `CLAUDE_CODE_SESSION_ID` | `rec`가 인용을 찾을 세션. Claude Code가 넣습니다 |
| `SETTINGS`, `BACKUP_DIR` | `ops/register-hooks.sh`가 고칠 설정 파일과 백업 위치 |

## 파일 위치

| 위치 | 내용 |
| --- | --- |
| `~/.local/state/brain/record.db` | 기록 원본 |
| `~/.local/state/brain/backup/<날짜>/` | `records.json`, `record.db`, `manifest.json` |
| `~/.local/state/brain/record_vectors/` | 기록 벡터 |
| `~/.local/state/brain/record.log`, `hook-fail.txt` | 작업자 로그, 훅 실패 |
| `data/documents.json` → `data/documents-<세대>/` | 문서 색인. 조각, 낱말 통계, 벡터, `INDEX.md` |
| `data/conv/` | 대화 색인과 벡터 |
| `data/maintain/<날짜>/` | 정리 보고서와 스크립트 |
| `data/audit-<시각>.md`, `.json` | 문서 누락 보고서 |
| `data/record/` | 주간 검토와 가져오기 결과 |

`data/`는 git에 올리지 않습니다. 색인은 지워도 `index`·`conv-index`로 다시 만들 수 있지만 `record.db`는 원본이므로 지우지 않습니다.
