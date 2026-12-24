# 상태 흐름

결정·할 일·지식과, 처리 중인 구간·전송 요청의 상태를 다룬다. 결정의 그림은 [README](../../README.md#결정-하나가-거치는-상태)에, 전이를 막는 조건은 [기록 규칙](../policy/records.md)에 있다.

## 결정

| 상태 | 뜻 | 검색과 주입 |
| --- | --- | --- |
| `미확정` | 기록했지만 아직 확인 전 | 포함하고 상태를 표시 |
| `유효` | 원문 인용이나 근거로 확인됨 | 포함 |
| `일부 대체` | 남은 범위만 효력이 있음 | 남은 범위만 포함 |
| `대체됨` | 새 결정으로 바뀜 | 제외 |
| `철회됨` | 없던 일로 함 | 제외 |

그림에는 주된 흐름만 있다. `미확정` 결정도 `supersede`로 바로 `대체됨`이나 `일부 대체`가 될 수 있다. 대체하는 새 결정은 `유효`나 `일부 대체`여야 한다.

## 할 일

```mermaid
%%{init: {"theme": "neutral"}}%%
stateDiagram-v2
  state "열림" as Open
  state "기다림" as Waiting
  state "끝남" as Done
  state "미실행 종결" as Dropped
  [*] --> Open : rec
  Open --> Waiting : wait에 날짜나 조건
  Waiting --> Open : 날짜가 됨 또는 wait --open
  Open --> Done : done에 근거
  Open --> Dropped : drop에 사유
  Waiting --> Dropped : drop에 사유
  Done --> Open : 연결한 GitHub 이슈가 다시 열림
```

- 날짜형은 한국 시간 기준으로 자동으로 열린다. 조건형은 직접 연다.
- 가져온 기록에는 `진행`·`막힘`·`검증 대기` 같은 옛 값이 있을 수 있고, 열린 상태로 다룬다.

## 지식

```mermaid
%%{init: {"theme": "neutral"}}%%
stateDiagram-v2
  state "초안" as Draft
  state "검증됨" as Verified
  state "반려" as Rejected
  [*] --> Draft
  Draft --> Verified : note-verify 또는 주간 검토
  Draft --> Rejected : note-reject 또는 주간 검토
  Verified --> Rejected : note-reject, 노션 발행 전만
```

`검증됨`이고 종류가 TIL·트러블슈팅·정책이면 야간에 노션으로 나간다.

## 검토 표시

상태와 별도로 모든 기록에 `검토` 칸이 있다. 값은 `없음`과 `확인 필요`이고, `확인 필요`에는 담당과 다음 행동을 함께 적는다.

## 대화 구간

```mermaid
%%{init: {"theme": "neutral"}}%%
stateDiagram-v2
  state "대기" as Pending
  state "추출 중" as Running
  state "성공" as Success
  state "실패" as Failed
  state "차단" as Blocked
  [*] --> Pending
  Pending --> Running
  Running --> Success
  Running --> Failed
  Failed --> Running : 다음 회차
  Failed --> Blocked : 시도 5회
  Blocked --> Pending : unblock
  Success --> Pending : reextract
```

## 노션 전송 요청

```mermaid
%%{init: {"theme": "neutral"}}%%
stateDiagram-v2
  state "대기" as Pending
  state "보냄" as Sent
  state "완료" as Done
  state "결과 미확인" as Unknown
  state "실패" as Failed
  state "차단" as Blocked
  state "검사 거부" as Rejected
  [*] --> Pending
  Pending --> Rejected : 필수 칸 검사
  Pending --> Sent
  Sent --> Done
  Sent --> Unknown : 응답 끊김
  Unknown --> Done : 기록 키로 찾음
  Sent --> Failed : 다시 해 볼 수 있는 실패
  Failed --> Pending : 600초 뒤
  Sent --> Blocked : 확정 거부 또는 시도 5회
  Pending --> Blocked : 대상이 바뀜
  Blocked --> Pending : retry-queue
  Rejected --> Pending : retry-queue
```

- 허용 목록 밖이면 `대상 거부`, 제외한 축이면 `노션 제외`로 남긴다.
- `결과 미확인`은 자동으로 다시 보내지 않는다. 중복 생성을 막기 위해서다.
