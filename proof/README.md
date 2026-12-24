# 증명기: 11×11 오목, 흑은 반드시 이길까?

황혼에서 유보해 둔 질문에 다시 도전하는 폴더다. 규칙은 자유 오목(5개 **이상** 이으면 승, 금수 없음)이고, 기존 코드와는 완전히 따로 돈다.

- **증명기**(`src/prove.cpp`): 흑의 필승 수순을 찾는다. 신경망의 도움을 받아 빠르지만, 틀릴 수 있다고 보고 믿지 않는다.
- **채점기**(`src/check.cpp`, `tools/check.py`): 증명기와 코드를 전혀 나누지 않는다. 오목 규칙만 알고, 백의 **모든** 응수를 직접 두어 보며 증명서를 확인한다.

> 이 폴더에서 "흑 필승"은 채점기를 통과한 것만 가리킨다. 증명기가 "못 찾음"이라고 한 것은 아무것도 뜻하지 않는다(백이 비긴다는 증거가 아니다).

## 지금까지의 결과

<!-- RESULTS -->

## 1분 확인

Windows(VS 2022 Build Tools):

```bat
cd proof
build.bat
build\prove11 --guide net\guide11.net --known books\11x11\f6-d4.book --cert d4.cert f6 d4
build\check d4.cert
```

Linux/WSL:

```bash
cd proof && ./build.sh
build/prove11 --guide net/guide11.net --known books/11x11/f6-d4.book --cert d4.cert f6 d4
build/check d4.cert
```

마지막 줄에 `VERIFIED`와 `claim: 11x11 freestyle, f6 d4, black to move: black wins`가 나오면 "1.f6 d4에서 흑이 반드시 이긴다"가 확인된 것이다. 파이썬 채점기(`python tools/check.py d4.cert --sample 300`)로 한 번 더 볼 수 있다.

좌표는 `열 글자 + 행 번호`다. `f6`은 11×11의 한가운데, `a1`은 왼쪽 위 구석이다.

## 새 국면을 직접 풀어 보기

```bash
build/prove11 --guide net/guide11.net --seconds 600 --threads 4 --book my.book --cert my.cert f6 e5
```

- 돌은 흑부터 둔 순서대로 적는다. 백의 필승을 찾으려면 `--white`를 붙인다.
- 시간이 다 되어 못 풀어도 `my.book`에 그때까지 증명한 조각이 남는다. 다음에 `--known my.book`으로 이어서 돌린다.

## 어떻게 동작하나

**1. 연속 위협 탐색** (`src/threat.hpp`). 흑이 "막지 않으면 바로 이기는 수"만 계속 두어 이기는 수순을 찾는다. 백은 그 위협과 관계있는 칸에만 응수하면 된다. 관계있는 칸의 모임을 *구역*이라 부르고, 구역 밖의 수는 같은 수순으로 진다는 것을 이용한다(`src/fours.hpp`에 증명이 적혀 있다).

**2. 조용한 수 탐색** (`src/quiet.hpp`). 위협이 아닌 준비 수까지 넣어 증명을 넓힌다. 흑은 한 수만 찾으면 되고 백은 모든 응수를 확인해야 하므로, "증명에 드는 비용"이 가장 적어 보이는 갈래부터 연다(증명수 탐색).

**3. 안내 신경망** (`src/guide.hpp`). 각 수를 증명하는 데 드는 일의 양을 예측하는 작은 신경망이다(합성곱 32채널 × 5블록, 약 10만 파라미터). 증명기가 스스로 푼 국면으로만 학습했다. **무엇부터 볼지만 정하므로, 신경망이 틀려도 증명이 틀리지는 않는다.** 느려질 뿐이다.

**4. 수첩과 증명서.** 수첩(`.book`)에는 조용한 수만 적혀 있어 작다. 증명서(`.cert`)에는 증명에 나오는 모든 국면과 흑의 수가 있고, 수첩에서 언제든 다시 만들 수 있다. 채점기가 보는 것은 증명서다.

**5. 채점.** 증명서의 한 줄은 "이 국면에서 흑은 여기에 둔다"이다. 채점기는 그 수를 둔 다음 백의 모든 응수를 하나씩 두어 보고, 흑이 (1) 연속 4로 이기거나 (2) 증명서의 다른 줄로 이어지거나 (3) 백이 그 수를 두지 않은 셈 치고 계속 두어도 이기는지 확인한다.

## 폴더

| 위치 | 내용 |
|---|---|
| `src/board.hpp`, `fours.hpp` | 판, 모양 찾기, 연속 4 탐색, 구역 이론 |
| `src/net.hpp`, `threat.hpp` | 위협 탐색과 그 순서를 정하는 학습된 표 |
| `src/guide.hpp`, `quiet.hpp` | 안내 신경망, 조용한 수 탐색 |
| `src/cert.hpp`, `certify.hpp` | 수첩과 증명서 |
| `src/prove.cpp`, `check.cpp` | 실행 프로그램: 증명기, 채점기 |
| `src/train.cpp`, `lessons.cpp`, `train_guide.cpp` | 학습: 위협 표, 신경망용 자료 만들기, 안내 신경망 |
| `tools/campaign.py` | 백의 응수마다 문제를 나누어 오래 돌리고, 이어서 돌리는 도구 |
| `tools/check.py` | 읽기 쉽게 쓴 두 번째 채점기 |
| `formal/` | 세 번째 채점기: 채점기가 옳다는 것 자체를 Coq로 증명했다 |
| `net/` | 학습된 표와 신경망 |
| `books/` | 채점기를 통과한 증명의 수첩 |
| `tests/` | `test_core.cpp`(모양·구역을 단순한 코드와 비교), `test_check.py`(채점기가 틀린 증명서를 거부하는지) |
