# 명령줄

명령과 인자, 바꾸는 것, 종료 코드를 다룹니다. 모든 명령에 `--help`가 있습니다.

## bin/brain

| 명령 | 인자 | 효과 |
| --- | --- | --- |
| `search <질문>` | `--mode bm25\|vec\|hybrid`, `-k 8`, `--source docs\|conv`, `--axis`, `--include-closed`, `--no-related`, `--json`, `--plain`, `--ce` | 읽기만. `--ce`는 재정렬 서버를 잠시 띄움 |
| `related <표시 ID나 경로>` | `-k 6`, `--json` | 읽기만 |
| `index` | `--embed` | 문서 색인을 새로 공개 |
| `embed` | `--records-only`, `--all` | 밀린 벡터를 채움. `--all`은 시간 상한 없이 전부 |
| `conv-index` | `--days 30`(0은 전부), `--embed`, `--estimate`, `--rate 5.0` | 대화 색인 재생성. `--estimate`는 색인을 만들지 않고 임베딩 예상 시간만 냄 |
| `reranker start\|stop\|status` | | 로컬 재정렬 서버 관리. `status`는 읽기만 |
| `claude-app-docs <내보내기> <출력>` | | 프로젝트와 메모리를 Markdown으로 변환 |
| `chunk-audit` | `--paths`, `--split-version 1\|2`, `--store <벡터> <명세>`, `--json` | 읽기만 |
| `eval` | `--regen` | 메모 검색 평가. 질문 파일이 없거나 `--regen`이면 질문을 모델로 만듦(`record.llm_extract=true` 필요) |
| `t4` | `--modes rg,bm25`, `--qs`, `--no-all`, `--tag` | 대화·기록 검색 평가. 기본 질문셋은 저장소에 없으므로 `--qs` 필수 |
| `dupes` | | 비슷한 메모 목록을 `data/dupes.md`에 씀 |
| `promote` | `--min-dirs 2`, `--limit 20` | 규칙 승격 제안을 씀. 모델 호출 |
| `audit` | `--transcript`나 `--latest` 중 하나(필수), `--since`, `--max-items 40` | 누락 보고서를 씀. 모델 호출 |
| `notify` | `--ack` | 새 정리 보고서 알림. `--ack`는 확인 표시 |

`--include-closed`는 문서 검색에서만 씁니다. `--source conv`와 함께 쓰면 오류입니다.

## bin/rec — 기록

`bin/rec <종류> --title … --content … --evidence …` 꼴입니다. 종류는 `결정`·`할일`·`지식`·`번복`·`철회`·`미결`입니다.

| 인자 | 쓰임 |
| --- | --- |
| `--axis` | 축. 생략하면 `미정` |
| `--next`, `--done` | 할 일의 다음 행동과 끝남 기준. 할 일에는 둘 다 필수 |
| `--quote` | 근거가 되는 사용자 말 |
| `--session`, `--message-uuid`, `--proposal-uuid` | 인용을 찾을 세션, 메시지, 답한 제안 |
| `--decider 오너\|허브\|없음` | 정한 쪽. `오너`는 사용자, `허브`는 AI 세션 |
| `--status 유효\|미확정` | 원하는 상태. `유효`는 확인을 통과해야 됨 |
| `--reason`, `--scope`, `--alternatives` | 이유, 적용 범위, 고려한 대안 |
| `--supersedes`, `--partial-remaining` | 대체할 결정, 일부 대체일 때 남은 범위 |
| `--related`, `--withdraw-reason` | 관련 결정, 철회 이유 |
| `--id` | 새로 만들지 않고 이미 있는 할 일의 조건을 고침. `--next`·`--done`·`--wait-date`·`--wait-until`과 함께 씀 |
| `--ktype`, `--remaining` | 지식의 종류, 남은 문제 |
| `--wait-date`, `--wait-until` | 할 일의 시작 날짜, 시작 조건 |
| `--doc`, `--doc-applied`, `--doc-evidence` | 함께 고칠 문서와 반영 근거. `--doc`은 반복 가능 |
| `--always` | 세션 시작 때 항상 넣음 |
| `--no-wake` | 기록만 하고 작업자를 깨우지 않음 |

```sh
bin/rec 결정 --title "배포는 저녁에 한다" --content "시험 통과 뒤 18시 이후" \
  --evidence "대화에서 정함" --decider 오너 --quote "배포는 저녁에 하자" --status 유효 --no-wake
```

## bin/recall — 찾기

`bin/recall <축> [낱말…]`. 등록하지 않은 축은 거부합니다.

| 인자 | 쓰임 |
| --- | --- |
| `--kind 결정\|할일\|지식` | 종류를 좁힘 |
| `--closed` | 닫힌 기록까지 |
| `--all`, `--limit 40` | 표시 범위 |
| `--note` | 지식(초안·검증됨)도 함께 보기 |

조회했다는 사실만 `lookups`에 남깁니다.

## bin/brain-rec — 관리

### 보기

| 명령 | 하는 일 |
| --- | --- |
| `status` | 작업자, 대기열, 확인할 일. 날짜가 된 할 일을 엽니다 |
| `show <ID>` | 기록 하나를 근거까지 |
| `history <낱말이나 결정 ID>` | 결정이 바뀐 순서와 이유 |
| `context <ID>` | 근거가 된 대화의 앞뒤. `--n 6`, `--more` |

### 상태 바꾸기

| 명령 | 하는 일 |
| --- | --- |
| `confirm <ID>` | `미확정` 결정을 확정. `--quote`와 대조하거나 `--decider 허브 --evidence` |
| `demote <ID,ID…> --reason` | `유효`를 `미확정`으로 되돌리고 검토를 `확인 필요`로. `--owner`는 검토 담당 |
| `supersede <옛 ID> --by <새 ID> --reason` | 대체. `--partial-remaining`을 주면 일부 대체 |
| `retract <ID> --reason` | 새 결정 없이 철회 |
| `set-axis <ID> <축>` | 축 고치기 |
| `wait <ID> --date\|--until\|--open` | 할 일을 기다림으로 두거나 다시 엶 |
| `done <ID> --evidence` · `drop <ID> --reason` | 할 일 끝내기, 하지 않고 닫기 |
| `note-verify <ID>` · `note-reject <ID> --reason` | 지식 검증, 반려. 반려의 `--by`는 정정본 |

### 처리 다시 하기

| 명령 | 하는 일 |
| --- | --- |
| `worker` | 작업자 한 회차. `--no-sync`, `--no-send`, `--no-extract` |
| `review` | 주간 검토. `--no-model`은 기계 점검만 |
| `unblock <ID,ID 또는 1-3> --reason` | 차단된 구간을 대기로 |
| `reextract <구간> --reason` | 구간을 다시 추출. `--keep-old`, `--five-hour-stop 50` |
| `retry-queue <번호> --reason` | 막힌 전송을 대기로. 바로 보내지는 않음 |
| `recheck-queue <번호> --reason` | `결과 미확인`의 조회 횟수를 되돌림 |
| `semantic-tick` | 대화 색인 증분 갱신 한 번. `--json`, `--fixture` |
| `search-text` | 검색용 문장 생성. 설정이 꺼져 있으면 `--enable`을 줄 때만 생성. `--dry-run`은 예상량만. 대상은 `--ids`, `--limit`, `--sample`·`--seed 1026`으로 좁히고 `--review-out`은 원문과 생성문을 새 파일에 저장 |

### 준비와 이전

| 명령 | 하는 일 |
| --- | --- |
| `init` | DB를 만들고 기준 시각을 정함. `--since`로 지정. 기준 시각보다 앞선 대화도 `record.retro_run.since`(기본 2026-01-01)부터 모으며, 막으려면 `record.retro_run.enabled`를 `false`로 둠 |
| `import-notion` | 노션 기록을 로컬로 가져옴. `--page-size 100`, `--no-bodies`, `--overwrite` |
| `reclassify` | 모은 메시지가 정말 사용자 말인지 다시 판별. `--apply`가 없으면 미리보기 |
| `reorder-mark` | 순서가 뒤바뀐 세션의 뒤 구간에 재추출 표시. `--apply`가 없으면 미리보기 |
| `fill-note-content` | 발행된 지식의 빈 '내용' 칸을 채움 |

## 모듈로 실행하는 것

| 명령 | 하는 일 |
| --- | --- |
| `python3 -m brain.maintain` | 정리 제안. `--dry-run`, `--auto`, `--max-calls 8` |
| `python3 -m brain.record.usage now` | 마지막으로 본 구독 사용률. 호출하지 않음 |
| `python3 -m brain.record.usage probe\|measure` | 작은 모델 호출로 사용률을 잼 |
| `python3 -m brain.inject_eval` | 관련 결정 주입 평가. `--questions`(필수), `--grid`나 `--config` 중 하나(필수). 합격 판정은 개발에 쓴 질문 번호와 문항 수에 맞춰져 있어 다른 질문셋으로는 통과하지 않으므로 점수만 참고합니다. 질문셋은 저장소에 없습니다 |
| `python3 -m brain.inject_hub build\|latency` | 주입용 별도 벡터 만들기, 주입 지연 재기. `--projection-dir`(필수). `latency`는 `--questions`와 `--grid`나 `--config` 중 하나도 필요 |
| `python3 -m brain.record.search_text_hub prepare\|fill\|compare\|build` | 기록 DB 사본으로 검색용 문장을 시험. `--db`, `--out`(필수). `fill`은 모델 호출. `compare`는 `--diagnostics`, `--question-ids`도 필요하고 `--tuning`의 기본 파일은 저장소에 없음 |

## 종료 코드

| 명령 | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `worker` | 성공 | 일부 실패, 거부, 인증 실패 | | 다른 작업자가 도는 중 |
| `review`, `semantic-tick` | 성공 | 실패 | | 다른 실행이 잠금을 가짐 |
| `rec` | 기록함 | 거부함. 빠진 칸을 출력 | 모르는 종류 | |
| `recall` | 조회함 | | 모르는 축이나 종류 | |
| `audit` | 누락 없음, 또는 모델 꺼짐 | 누락이 있거나 예산으로 건너뜀 | | |
| `promote`, 질문을 새로 만드는 `eval` | 성공 | | 모델 꺼짐 | |

- `brain-rec`·`rec`·`recall`은 `config.json`을 읽을 수 없으면 `설정 오류`를 내고 1로 끝납니다. `brain`과 `brain-rec semantic-tick`은 파이썬 오류로 끝납니다.
- 세션 훅은 실패해도 0으로 끝납니다.
