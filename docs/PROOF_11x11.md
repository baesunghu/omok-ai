# 11×11 오목은 먼저 두는 흑이 반드시 이긴다

이 증명은 2026-12-24에 저장소를 따로 만들어 옮겼다: **[gomoku-11x11-proof](https://github.com/baesunghu/gomoku-11x11-proof)**

> **정리.** 11×11 자유룰 오목의 빈 판에서, 먼저 두는 흑에게는 백이 어떻게 두어도 이기는 전략이 있다. 흑은 자기 돌을 많아야 39개 쓰고, 늦어도 77번째 수에 이긴다.

이기는 첫 수는 정중앙이 아니라 바로 옆 칸 f5다. 정중앙에 두어도 이기는지는 아직 모른다. 증명 검사 프로그램 Coq와 Lean으로 각각 확인했다. 이 분야의 연구자가 아직 검토하지는 않았다.

| 찾는 것 | 새 자리 |
|---|---|
| 보고서: 정리, 찾은 방법, 검증, 재현 방법 | [docs/REPORT.md](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/docs/REPORT.md) ([영어](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/docs/REPORT.en.md)) |
| 질문과 답 | [docs/QA.md](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/docs/QA.md) |
| 정중앙에서 시작하면 | [docs/CENTRE.md](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/docs/CENTRE.md) |
| 정의 읽는 법 | [formal/GAME.md](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/formal/GAME.md) |
| 남은 문제와 이어서 하는 법 | [NEXT.md](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/NEXT.md) |

옮기기 전의 파일은 [커밋 93cd569](https://github.com/baesunghu/omok-ai/tree/93cd569/proof)에 그대로 남아 있다.

## 이 프로젝트의 측정에는 어떤 뜻인가

래더의 "색별 성취" 방식은 11×11에서도 흑 필승이라는 추측에 기대어, 백의 무승부를 흑의 승리와 같은 성취로 셌다([NAPS 계보](NAPS_lineage.md), 10월 25일). **빈 판에서 시작하는 오목이라면 이 추측은 이제 정리다.**

다만 래더는 빈 판에서 시작하지 않는다. 흑의 첫 돌을 가운데 5×5의 25칸에 하나씩 놓고 백부터 둔다. 이 25칸 가운데 흑 필승으로 증명된 것은 정중앙에 바로 붙은 네 칸(f5, e6, g6, f7)이다. 나머지 21칸은 모른다. 정중앙은 오히려 백이 버틸 것 같다([정중앙 문서](https://github.com/baesunghu/gomoku-11x11-proof/blob/main/docs/CENTRE.md)).
그러니 "백의 무승부 = 흑의 승리"가 증명으로 뒷받침되는 것은 그 네 칸에서 시작한 판이다. 논문이나 발표에 쓸 때는 이 구별을 같이 적어야 한다.

## 작업하다가 본 것

증명을 만들면서 이 프로젝트의 다른 부분에서 본 것들이다. 고치지는 않았다.

- Rapfi끼리 둔 기준선도 위의 네 칸과 나머지를 나누어 다시 보면 좋다. 기록에 시작 칸이 남아 있다면 새로 둘 필요는 없다.
- 11×11에서는 Rapfi의 신경망 평가가 꺼진다. 가중치가 13×13부터 22×22까지만 있기 때문이다. 그래서 "대등점"은 Rapfi의 고전 평가와 비교한 값일 가능성이 크다. Rapfi 출력에 `Evaluator ... disabled`가 있는지 보면 확인된다.
- 메기 실험의 550판을 서로 독립으로 놓고 구간을 구했는데, 시드별 점수(58.8, 43.0, 44.5%)의 차이가 우연이라고 보기에는 크다. 시드를 단위로 하면 구간이 약 48.8 ± 21.6%p로 훨씬 넓다. "효과를 확인하지 못했다"는 결론은 그대로지만, 확신의 정도는 낮춰야 한다.
- MCTS-Solver의 "모든 자식이 지면 진 것"은 반경 2 안의 후보만 본다. 그래서 그 결과는 엄밀한 증명이 아니다.
