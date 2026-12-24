# brain

내 컴퓨터에 쌓인 문서와 AI 코딩 세션의 대화를 한 번에 검색하고, 대화에서 정한 결정·할 일·지식을 근거와 함께 기록하는 명령줄 도구입니다. "전에 이건 어떻게 하기로 했지?"를 파일을 뒤지지 않고 찾고, 다음 세션이 같은 결정을 다시 묻지 않게 합니다.

**하지 않는 것**

- 원본 문서와 대화 파일을 고치지 않습니다. 색인은 `data/`에, 기록은 `~/.local/state/brain/`에 따로 만듭니다.
- 기본 설정에서는 대화를 언어 모델에 보내 결정을 뽑지 않습니다(`record.llm_extract=false`).
- 정리 제안을 스스로 적용하지 않습니다. 제안 파일과, 직접 실행하는 보관·되돌리기 스크립트만 만듭니다.

**바깥으로 나가는 것** — 노션 대상을 설정하고 작업자가 돌면 검증된 지식과 지정한 문서의 사본을 노션에 보냅니다. 허용 목록에 없는 대상에는 보내지 않습니다([외부 전송 규칙](docs/policy/privacy.md)).

[설치와 첫 확인](#설치와-첫-확인) · [주요 명령](#주요-명령) · [정기 실행](#정기-실행) · [작동 방식](#작동-방식) · [문서](#문서-안내)

## 설치와 첫 확인

Python 3.9 이상이면 되고 외부 패키지는 없습니다. 훅과 정기 실행은 macOS와 Claude Code를 전제로 합니다.

1. 저장소를 받은 폴더에서 명령이 뜨는지 봅니다. 아무것도 바꾸지 않습니다.

   ```sh
   bin/brain --help
   ```

2. `config.json`의 `roots`를 내 문서 폴더로 바꿉니다(예: `[{"path": "~/notes", "axis": "notes"}]`). `files`는 비웁니다. 저장소에 든 값은 예시이므로 축 목록(`record.axes`·`axis_hints`·`folder_axes`)도 자기 것으로 바꾸고, 쓰지 않는 `claude_app_export`는 지웁니다. 목록에 없는 축으로 남긴 기록은 `미정`이 됩니다([설정 키](docs/api/config.md)).

   다음 값도 개인 값이므로 쓰기 전에 바꿉니다. `record.*`와 `maintain.*`은 코드에 든 기본값이라 `config.json`에 같은 키를 적어 덮어씁니다.

   | 키 | 바꿀 것 |
   | --- | --- |
   | `rules_doc` | 내 규칙 문서 경로 |
   | `memory_exclude_dir_regex`, `record.exclude_project_regex` | 색인과 수집에서 뺄 작업 폴더 |
   | `record.notion`, `record.notion_skip_axes` | 노션 데이터베이스와 보기 ID, 보내지 않을 축 |
   | `record.policy`, `record.blog`, `record.report` | 노션에 사본을 올릴 문서. 앞의 둘은 기본으로 켜져 있으니 쓰지 않으면 `enabled`를 `false`로 |
   | `maintain.project_aliases`, `maintain.ended_projects`, `maintain.other_home_paths`, `maintain.themes_file` | 정리 제안에 쓰는 프로젝트 이름과 경로 |

3. 빈 기록 DB를 만들고 문서를 색인한 뒤 검색합니다.

   ```sh
   bin/brain-rec init
   bin/brain index
   bin/brain search "배포" --no-related
   ```

   `경로:시작줄-끝줄`이 나오면 성공입니다.

   ```text
   ~/notes/deploy.md:3-6  [배포 순서]  0.39  운영 배포는 시험을 통과한 뒤 저녁에 한다.
   (via: bm25)
   ```

`via: bm25`는 낱말로만 찾았다는 뜻입니다. 뜻으로도 찾으려면 [ollama](https://ollama.com)를 켜고 `ollama pull bge-m3`(약 1.2GB) 뒤 `bin/brain embed --all`을 실행합니다.

## 주요 명령

| 명령 | 하는 일 | 효과 |
| --- | --- | --- |
| `bin/brain search "질문"` | 문서와 기록을 검색 | 읽기만 |
| `bin/brain search --source conv "질문"` | 대화 원문을 메시지 단위로 검색 | 읽기만 |
| `bin/brain related DEC-12` | 이어진 기록·문서·대화 보기 | 읽기만 |
| `bin/recall <축> [낱말]` | 한 주제의 결정과 열린 할 일 찾기 | 조회 이력만 남김 |
| `bin/brain-rec status` | 작업자 상태와 밀린 일 | 날짜가 된 '기다림' 할 일을 '열림'으로 바꿈 |
| `bin/rec 결정 --title … --content … --evidence …` | 결정·할 일·지식 기록 | 기록 추가, **작업자를 한 번 돌림**(정기 작업을 등록하지 않았어도 돎. `--no-wake`로 끔) |
| `bin/brain-rec confirm DEC-12 --quote "…"` | 원문과 대조해 결정 확정 | 기록 상태 변경 |
| `bin/brain index` · `embed` · `conv-index` | 문서·벡터·대화 색인 갱신 | `data/`에 새 색인 |
| `python3 -m brain.maintain --dry-run` | 중복 메모·깨진 경로 점검 | `data/maintain/`에 보고서 |

축은 프로젝트나 주제 이름입니다. 목록은 `record.axes` 설정에 있습니다. 전체 명령과 종료 코드는 [명령줄](docs/api/cli.md)에 있습니다.

## 정기 실행

손으로 쓰는 데 익숙해진 뒤 등록합니다. `jq`와 이미 있는 `~/.claude/settings.json`이 필요합니다. 노션을 쓰지 않으면 `config.json`의 `record`에 `"policy": {"enabled": false}, "blog": {"enabled": false}`를 먼저 넣습니다. 블로그는 기본으로 `~/docs/blog/초안/`과 `완성/`의 글을 모두 대상으로 삼으며 `record.blog.globs`로 바꿉니다. 먼저 바뀔 내용을 봅니다.

```sh
ops/register-hooks.sh --dry-run
```

`--dry-run`을 빼면 Claude Code 설정에 훅 5개를 넣고, `~/.claude` 설정을 로컬 git으로 추적하기 시작하고, 정기 작업 두 개를 등록한 뒤 작업자를 바로 한 번 돌립니다.

- 정기 작업은 기록 작업자(30분마다)와 주간 검토(월요일 09:00)입니다.
- `~/.claude`에 직접 만든 git 저장소가 이미 있으면 그대로 두고 자동 커밋도 하지 않습니다.
- 설정 파일은 바꾸기 전에 백업하고, 되돌리는 명령을 끝에 출력합니다. 되돌리면 설정 파일이 등록 직전 내용으로 돌아가므로 그 뒤에 바꾼 설정은 다시 넣어야 합니다. `~/.claude`의 git 폴더와 `~/.local/state/brain/`의 기록은 지우지 않습니다.
- 문서 정리 점검(매일 09:30)은 `ops/install.sh`로 따로 등록하고 `ops/uninstall.sh`로 해제합니다.

## 작동 방식

### 구성

```mermaid
flowchart LR
  subgraph SRC["원본 (읽기만)"]
    DOC["문서·메모 Markdown"]
    CHAT["대화 기록 jsonl"]
  end
  subgraph BRAIN["brain"]
    CLI["brain · rec · recall"]
    HOOK["세션 훅"]
    WORK["작업자 (30분마다)"]
    IDX[("문서·대화 색인<br/>data/")]
    DB[("기록 DB<br/>record.db")]
    BAK[("야간 백업")]
  end
  OLL["ollama bge-m3<br/>(로컬)"]
  NOT["노션"]
  DOC --> WORK
  CHAT --> WORK
  WORK --> IDX
  WORK --> DB
  WORK --> BAK
  WORK -->|"검증된 지식·문서 사본"| NOT
  WORK -->|임베딩| OLL
  CLI -->|검색| IDX
  CLI <-->|"기록·조회"| DB
  HOOK <-->|"관련 결정 주입·답 포착"| DB
```

기록의 원본은 `record.db` 하나이고 노션은 사본입니다. 구성 요소별 코드 위치는 [구조](docs/sa/overview.md)에 있습니다.

### 검색 순서

```mermaid
sequenceDiagram
  autonumber
  actor U as 사용자
  participant S as brain search
  participant I as 문서 색인
  participant R as 기록 DB
  participant O as ollama
  U->>S: 질문
  S->>I: 문서 조각 읽기
  S->>R: 지금 기록 읽기
  S->>S: 낱말 순위(BM25)
  opt 벡터와 ollama가 있을 때
    S->>O: 질문 임베딩
    O-->>S: 질문 벡터
    S->>S: 뜻 순위를 구해 두 순위를 합침(RRF)
  end
  S->>S: 같은 내용은 하나로 접기
  S-->>U: 경로와 줄 범위, 관련 기록, 검색 경로(via)
```

임베딩을 쓸 수 없으면 낱말 순위로만 찾습니다. 기록은 색인 시점이 아니라 검색할 때 DB에서 읽으므로 방금 남긴 결정도 나옵니다. 대화 검색의 차이는 [검색](docs/sa/search.md)에 있습니다.

### 결정 하나가 거치는 상태

```mermaid
stateDiagram-v2
  state "일부 대체" as Partial
  [*] --> 미확정 : rec 또는 작업자
  미확정 --> 유효 : 원문 인용 대조 또는 근거 확인
  유효 --> 미확정 : demote
  유효 --> Partial : 남은 범위를 두고 대체
  유효 --> 대체됨 : 새 결정이 대체
  Partial --> 대체됨 : 새 결정이 대체
  미확정 --> 철회됨 : retract
  유효 --> 철회됨 : retract
  Partial --> 철회됨 : retract
```

사용자가 정했다고 적은 결정은 인용이 실제 대화에 있을 때만 `유효`가 됩니다. 할 일·지식·전송 대기열의 상태는 [상태 흐름](docs/erd/state.md)에 있습니다.

### 왜 이렇게 만들었나

- **낱말과 뜻을 함께 씁니다** — 파일 이름이나 번호는 낱말이, 다르게 말한 질문은 임베딩이 잘 찾습니다.
- **로컬이 원본입니다** — 네트워크나 노션이 없어도 기록하고 찾습니다. 사본 전송이 실패해도 기록은 남습니다.
- **원문과 대조합니다** — 모델이나 도구가 "사용자가 정했다"고 잘못 적은 결정을 걸러 냅니다.
- **지우지 않고 상태를 바꿉니다** — 옛 결정이 왜 바뀌었는지 `history`로 따라갈 수 있습니다.
- **완성한 색인만 공개합니다** — 갱신 중에 멈춰도 직전 색인으로 검색합니다.

## 시험

```sh
python3 -m unittest discover -s tests
```

시험은 임시 폴더만 씁니다. 실제 기록 폴더나 `data/`에 쓰려고 하면 실패합니다.

## 문서 안내

| 질문 | 문서 |
| --- | --- |
| 무엇이 나가고 모델은 얼마나 부르나? | [외부 전송과 비밀](docs/policy/privacy.md) · [모델 호출](docs/policy/model-calls.md) |
| 결정은 언제 유효해지고 무엇을 덮어쓰지 않나? | [기록 규칙](docs/policy/records.md) |
| 코드는 어떻게 나뉘어 있나? | [구조](docs/sa/overview.md) |
| 작업자와 훅은 어떤 순서로 도나? | [작업자와 훅](docs/sa/run-flow.md) |
| 검색·점검·정리는 어떻게 도나? | [검색](docs/sa/search.md) · [점검과 정리](docs/sa/review-tools.md) |
| 표와 상태는? | [데이터](docs/erd/tables.md) · [상태 흐름](docs/erd/state.md) |
| 명령과 설정 키는? | [명령줄](docs/api/cli.md) · [설정과 파일](docs/api/config.md) |

## 만든 방법

방향과 결정은 제가 맡고, 구현과 검토에는 Claude Code와 Codex를 썼습니다.

## 라이선스

[MIT](LICENSE)입니다.
