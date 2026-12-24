# Does Black win freestyle Gomoku on the 11×11 board?

Status: 24 December 2026. This is the short English version of the [Korean report](PROOF_11x11.md).
All programs, certificates and Coq files are in [`proof/`](../proof).

**Almost, but not quite answered.** Black starts in the centre (f6). The question is now down to two positions with four stones.

| White's first move | Result |
|---|---|
| not next to the centre stone (112 of 120 cells, 18 of 20 up to symmetry) | Black wins |
| next to it (e5 or f5, up to symmetry), then Black g5, White anything but one cell | Black wins |
| the two positions that remain, see the picture | **open** |

![The two open positions; the numbers give the order of the moves; Black is to move](images/11x11_open.svg)

If Black wins both positions, he wins 11×11 from the empty board. We cannot claim that. An engine that looks far ahead sees both positions as even, so a draw is quite possible.

## The theorems

They are proven in Coq, in [`proof/formal/Main.v`](../proof/formal/Main.v). Cells are (row, column), counted from 0, and the centre is (5, 5). The board f7 = (6, 5) is the mirror image of f5.

1. `black_wins_unless_white_touches`: if White's first stone is not one of the eight neighbours of the centre stone, Black can force a win.
2. `two_replies_are_left`: if Black also wins after f5 and after e5, he wins from the empty board.
3. `white_has_to_play_e7`: after 1.f6 e5 2.g5 and after 1.f6 f7 2.g5, Black can force a win against every reply except e7.
4. `two_positions_are_left`: if Black wins the positions f6 e5 g5 e7 and f6 f7 g5 e7, he wins from the empty board. (The converse is not claimed: another second or third move might win for Black.)

The rules are freestyle: five **or more** in a row win, there are no forbidden moves, and a full board is a draw. No opening restriction is used.

## What has to be trusted

- [`Game.v`](../proof/formal/Game.v), about one page: the rules and the definition of "Black can force a win".
- Coq 8.18, including its primitive integers and arrays, which do the computing.

The search programs, the neural networks and the certificates do not have to be trusted. The checker is written in Coq and proven sound there, and Coq itself has run it on all 20 certificates, 4.1 million moves of Black in total. For each move of Black it tries all replies of White, cell by cell. Two more checkers, in C++ and in Python, share no code with the prover or with each other. The C++ one has verified all 2,010,500 lines, the Python one 200 random lines of each certificate.

## How the proof was found

- **Threat search.** Proof-number search over moves that must be answered at once, with relevance zones: a reply outside the zone loses to the same attack.
- **Quiet moves.** A second proof-number search over all other moves of Black. A small network, trained only on positions that the prover had solved itself, predicts how expensive each branch will be.
- **Two levels for the hard positions.** The strong open-source engine [Rapfi](https://github.com/dhbloo/rapfi) names candidate moves and gives scores, and the prover decides. This is job-level proof-number search in the sense of Wu et al. (2010).

What is stored is small: 7,081 quiet moves in 20 files. Everything else is found again by the threat search when the certificate is rebuilt.

## How to check it

One case, a few minutes (Ubuntu 24.04, Coq 8.18):

```bash
sudo apt install coq python3
```

```bash
cd proof/formal && ./verify.sh f6-b1
```

All 20 cases and the four theorems, about an hour of processor time:

```bash
cd proof/formal && ./verify.sh
```

## The two open positions

This part is evidence, not proof. We let the engine score positions for one second each and always looked one move further at the end of the line that is best for both sides (`proof/tools/compass.py`). Zero is even, positive is good for Black.

| Position, Black to move | Proof | First score | Positions scored | Outcome |
|---|---|---|---|---|
| f6 e5 g5 **e7** | open | 114 | 1,228 | sinks to 2 |
| f6 e5 g5, then g6, f7, h4 or h7 | Black wins | 323 to 507 | 1 to 10 | the engine sees a forced win |
| f6 f7 g5 **e7** | open | 92 | 959 | sinks to 4 |
| f6 f7 g5, then h6, e6, e5 or h4 | Black wins | 291 to 386 | 2 to 37 | the engine sees a forced win |

White's other good replies lose quickly, while after e7 the score only goes towards zero. The engine's network was trained on boards of 13×13 and larger, and very long wins can escape it.

## Known results for other boards

- 7×7 and 8×8 are draws (Hsu, Ko, Hsueh and Wu, ICGA Journal, 2018).
- 15×15 is a win for Black (Allis, 1994).
- 13×13 is called a first-player win by the [ICGA](https://icga.org/icga/games/go-moku/). We have not seen the proof.
- For 9×9 to 12×12 and 14×14 we found no published result. We may have missed one, and we would be glad to hear about it.

## Who did what

The question and the demand for a rigorous check come from the owner of this repository. The programs, the Coq proofs and this text were written by an AI, Claude Code, on 24 December 2026.
