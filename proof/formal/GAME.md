# `Game.v` 읽는 법

이 증명에서 사람이 판단해야 하는 것은 하나다. **`Game.v`에 적힌 규칙이 우리가 아는 오목과 같은가?** 나머지는 Coq가 확인한다.
Coq를 몰라도 읽을 수 있게 앞부분을 차례대로 풀어 썼다. 옆에 [`Game.v`](Game.v)를 열어 두고 비교하며 읽으면 된다.

## 1. 판과 돌

```coq
Definition size : Z := 11.
Definition cell := (Z * Z)%type.
Inductive color := Black | White.
Definition board := cell -> option color.
```

- `Z`는 정수다. 판의 크기는 11이다.
- 칸(`cell`)은 정수 두 개, (행, 열)이다. 둘 다 0부터 10까지 센다. 정중앙 f6은 (5, 5)이고, 첫 수 f5는 (4, 5)다.
- 판(`board`)은 칸을 넣으면 그 칸에 무엇이 있는지 알려 주는 함수다. 답은 `Some Black`(흑돌), `Some White`(백돌), `None`(빈칸) 가운데 하나다.

```coq
Definition on_board (c : cell) : Prop := 0 <= fst c < size /\ 0 <= snd c < size.
Definition empty_board : board := fun _ => None.
Definition place (b : board) (c : cell) (x : color) : board := fun d => if same c d then Some x else b d.
Definition legal (b : board) (c : cell) : Prop := on_board c /\ b c = None.
```

- `on_board c`: 칸 c가 판 안에 있다. `fst`는 행, `snd`는 열, `/\`는 "그리고"다.
- `empty_board`: 어느 칸을 물어도 비어 있는 판.
- `place b c x`: 판 b의 칸 c에 색 x의 돌을 놓은 판. 다른 칸은 그대로다.
- `legal b c`: 칸 c에 둘 수 있다. 판 안에 있고 비어 있으면 된다. **조건이 이 둘뿐이라는 것이 "금수가 없다"는 뜻이다.**

## 2. 다섯

```coq
Definition along (c d : cell) (k : Z) : cell := (fst c + k * fst d, snd c + k * snd d).
Definition directions : list cell := [(0, 1); (1, 0); (1, 1); (1, -1)].
Definition five (b : board) (x : color) : Prop :=
  exists c d, In d directions /\ forall k, 0 <= k < 5 -> on_board (along c d k) /\ b (along c d k) = Some x.
```

- `along c d k`: 칸 c에서 방향 d로 k칸 간 곳.
- 방향은 가로 (0, 1), 세로 (1, 0), 내려가는 대각선 (1, 1), 올라가는 대각선 (1, -1)이다. 반대 방향은 따로 적지 않아도 된다. 다섯 개를 반대쪽 끝에서부터 세면 같은 줄이기 때문이다.
- `five b x`: 어떤 칸 c와 방향 d가 있어서(`exists`), c부터 그 방향으로 다섯 칸(k = 0, 1, 2, 3, 4)이 모두(`forall`) 판 안에 있고 모두 색 x의 돌이다.
- 여섯 개가 나란하면 그 안에 다섯 개가 있으므로 `five`가 참이다. **여섯 이상도 이기는 자유룰이라는 뜻이다.** "정확히 다섯"이라는 조건은 없다.

## 3. 반드시 이긴다

```coq
Inductive black_wins (b : board) : Prop :=
| wins_now : forall c, legal b c -> five (place b c Black) Black -> black_wins b
| wins_later : forall c, legal b c ->
    (exists r, legal (place b c Black) r) ->
    (forall r, legal (place b c Black) r -> ~ five (place (place b c Black) r White) White) ->
    (forall r, legal (place b c Black) r -> black_wins (place (place b c Black) r White)) ->
    black_wins b.
```

`black_wins b`는 "판 b에서 흑이 둘 차례일 때, 흑이 반드시 이길 수 있다"는 뜻이다. 이것이 참이 되는 길은 두 가지뿐이다.

**`wins_now`: 지금 이긴다.** 둘 수 있는 칸 c가 있고, 거기에 흑을 놓으면 다섯이 된다.

**`wins_later`: 나중에 이긴다.** 둘 수 있는 칸 c가 있고, 거기에 흑을 놓은 다음

1. 백이 둘 곳이 적어도 하나 남아 있다. 판이 꽉 차면 무승부이므로 그런 경우를 막는 조건이다.
2. 백이 어디에 두어도 백의 다섯은 생기지 않는다. (`~`는 "아니다")
3. 백이 어디에 두어도, 그 판에서 다시 흑이 반드시 이길 수 있다.

- **백의 응수를 하나도 빠뜨리지 않는다.** 둘 수 있는 모든 칸 r에 대해(`forall r`) 말하기 때문이다. 말이 안 되는 나쁜 수도 들어간다.
- **영원히 끌 수 없다.** `Inductive`라는 말이 "이 두 규칙을 유한 번 써서 얻는 것만 참"이라는 뜻이다. "언젠가는 이긴다"고 미루기만 하는 것은 참이 아니다.
- 흑의 수 c가 바로 다섯을 만드는 경우를 `wins_later`에서 따로 막지는 않았다. 그런 수가 있으면 `wins_now`로 이미 이긴 것이라 결과가 달라지지 않는다.

## 4. 전략

```coq
Definition strategy := list cell -> cell.
```

전략은 "백이 지금까지 둔 수의 목록을 넣으면 흑이 둘 칸을 알려 주는 함수"다. 필승 전략(`winning_strategy s b`)은 이런 뜻이다.

> 백이 어떤 수를 차례로 두든, 어떤 n이 있어서 n번째 전까지는 경기가 계속되고, n번째에는 흑이 전략대로 두어 다섯을 만든다.

"경기가 계속된다"(`goes_on`)에도 앞의 세 조건이 그대로 들어 있다. 흑의 수가 규칙에 맞고, 백이 둘 곳이 남아 있고, 백의 다섯이 생기지 않는다.
`black_wins`와 필승 전략이 정확히 같은 말이라는 것은 [`Value.v`](Value.v)의 `strategy_iff`가 증명한다. 그래서 둘 가운데 이해하기 쉬운 쪽을 읽으면 된다.

## 5. 정리

[`Main.v`](Main.v)의 정리는 이제 한 줄로 읽힌다.

```coq
Theorem first_player_wins : black_wins empty_board.
```

빈 판에서 흑이 둘 차례일 때, 흑은 반드시 이길 수 있다. `Theorem` 다음의 문장은 Coq가 증명을 끝까지 확인했을 때만 통과한다.

## 6. 스스로 확인해 볼 질문

읽은 뒤에 답을 먼저 생각해 보고 펼쳐 보면 좋다.

<details><summary>백이 흑보다 먼저 다섯을 만들면 어떻게 되나?</summary>

`wins_later`의 둘째 조건 때문에 그런 수순은 "반드시 이긴다"에 들어갈 수 없다. 흑이 이기려면 백이 다섯을 만들 기회를 한 번도 주지 않아야 한다.
</details>

<details><summary>백이 일부러 엉뚱한 곳에 두는 경우도 따졌나?</summary>

그렇다. `forall r`은 둘 수 있는 모든 칸이다. 좋은 수인지 나쁜 수인지 구별하지 않는다.
</details>

<details><summary>첫 수를 f5로 정한 것은 어디에 적혀 있나?</summary>

정리의 문장에는 없다. 정리는 "이기는 길이 있다"고만 말한다. f5는 증명 안에 있다(`Main.v`의 `black_wins_after_f5`).
</details>

<details><summary>판을 좌우로 뒤집으면 같다는 것은 믿어야 하나?</summary>

아니다. [`Symmetry.v`](Symmetry.v)에서 증명했다. 백의 응수 120가지를 65가지로 줄일 때만 쓴다.
</details>

<details><summary>흑이 돌을 놓을 칸이 없거나 이미 돌이 있는 칸에 두는 경우는?</summary>

흑의 수에도 `legal b c`가 붙어 있다. 규칙에 맞지 않는 수로는 이길 수 없다.
</details>

<details><summary>이 정의가 틀렸다면 Coq가 알려 주나?</summary>

아니다. Coq는 "이 정의대로라면 정리가 참"이라는 것만 확인한다. 정의가 오목과 같은지는 사람이 읽어야 한다. 이 프로젝트에서도 필승 전략의 첫 정의가 "판이 꽉 차는 경우"를 놓친 적이 있다. [`Examples.v`](Examples.v)에 정의를 시험해 보는 작은 예제를 모아 두었다.
</details>
