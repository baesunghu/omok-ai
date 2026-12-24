# Black wins freestyle Gomoku on the 11×11 board

Status: 24 December 2026. This is the short English version of the [Korean report](PROOF_11x11.md).
All programs, certificates and Coq files are in [`proof/`](../proof).

**On the 11×11 board the player who moves first can force a win in freestyle Gomoku.** The winning first move we found is not the centre f6 but a cell next to it, f5. Black chooses the first move, so one winning first move is enough; whether the centre wins as well is a separate question and still open.

**The statement itself is not new.** Chinese Gomoku players have written since at least 2016 that Black wins on 11×11 with a first move one cell off the centre, and that the centre does not win. We found these remarks only after our search had finished. We found no proof that others can check. What we add is a complete proof that anyone can check again, down to Coq.

The proof covers all 120 replies of White, 65 up to the mirror symmetry of the position after f5. It has been checked by three independent programs, the last of which is written and proven correct in Coq. It has not been reviewed by anyone in the field yet, and we would be glad to hear about earlier proofs.

![Black's first move f5, and his answer to each reply of White](images/11x11_f5.svg)

The black stone is the first move. The label of every other cell is Black's answer if White replies there.

## The theorems

They are proven in Coq, in [`proof/formal/Main.v`](../proof/formal/Main.v).

```coq
Theorem first_player_wins : black_wins empty_board.

Theorem first_player_has_a_winning_strategy : exists s, winning_strategy s empty_board.

Theorem second_player_cannot_hold : ~ holds White empty_board.
```

The first two say the same in two ways, by moves and by an explicit strategy; [`Value.v`](../proof/formal/Value.v) proves that the two definitions agree. The third says that White cannot even force a draw.

The rules are freestyle: five **or more** in a row win, there are no forbidden moves, and a full board is a draw. No opening restriction is used.

## What has to be trusted

- [`Game.v`](../proof/formal/Game.v), about one page: the rules and the definition of "Black can force a win".
- Coq 8.18, including its primitive integers and arrays, which do the computing.

The search programs, the neural networks and the certificates do not have to be trusted. The checker is written in Coq and proven sound there, and Coq itself has run it on all 65 certificates, 15,419,450 moves of Black in total. For each move of Black it tries all replies of White, cell by cell. Two more checkers, in C++ and in Python, share no code with the prover or with each other. The C++ one has verified all 7,610,995 lines, the Python one 200 random lines of each certificate.

Two mistakes were found and repaired on the way, and both are worth knowing. The C++ checker once read "all replies except these" too generously (the 65 certificates of this result have no exceptions). And the first definition of "winning strategy" would have counted a strategy that fills the board, which is a draw; the definition by moves was right. Coq cannot find a mistake of the second kind. That is why `Game.v` should be read by people; [`Examples.v`](../proof/formal/Examples.v) shows on small examples what its definitions say.

## How the proof was found

- **Threat search.** Proof-number search over moves that must be answered at once, with relevance zones: a reply outside the zone loses to the same attack.
- **Quiet moves.** A second proof-number search over all other moves of Black. A small network, trained only on positions that the prover had solved itself, predicts how expensive each branch will be.
- **Two levels for the hard positions.** The strong open-source engine [Rapfi](https://github.com/dhbloo/rapfi) names candidate moves and gives scores, and the prover decides. This is job-level proof-number search in the sense of Wu et al. (2010).
- **The right first move.** We began with the centre and got stuck after White's two contact replies. A best-first minimax search over engine scores, run on all first moves for half an hour, gave 269 points to f5, at most 80 to any other move and 18 to the centre (0 is an even game). The proof for f5 then took about 50 minutes on four processor cores.

What is stored is small: 24,000 quiet moves in 65 files. Everything else is found again by the threat search when the certificate is rebuilt.

## How to check it

One case, a few minutes (Ubuntu 24.04, Coq 8.18):

```bash
sudo apt install coq python3
```

```bash
cd proof/formal && ./verify.sh f5-a1
```

All 65 cases and the theorem, about one and a half hours on four cores:

```bash
cd proof/formal && ./verify.sh
```

## The centre as first move

This is what we know about 1.f6 ([`Centre.v`](../proof/formal/Centre.v), checked by Coq as well):

- If White's first stone does not touch the centre stone (112 of 120 cells), Black wins.
- If it does, Black plays g5, and every reply but one, e7, loses.
- That leaves two positions with four stones, f6 e5 g5 e7 and f6 f7 g5 e7 (Black to move). Both look like draws to the engine: along the best line for both sides the score sinks to zero. In 28 games that the engine played against itself from there, Black won only one, although he had ten times as much time (2 s against 0.2 s a move). From proven positions he won all 28 under the same conditions. This is evidence, not proof. It agrees with what the Chinese players say about the centre.

## What was known

For 11×11, in Chinese and without proofs, as far as we can tell:

- [an article copied to several sites](https://m.hantongwen.com/info/tiyu/201682/PWCQRNAZPWUY.shtml) (August 2016): on 11×11 White cannot stop Black's first move, but the centre does not win, because White defends with a diagonal contact move;
- [a blog post](https://lccurious.github.io/blog/2018/Black-First-Won/) (2018): the (11, 11, 5) game is a first-player win;
- [a video](https://www.bilibili.com/video/BV1xJ41187Mh/) (January 2020) with the title "11×11 board, Black wins (no forbidden moves)";
- [an answer on Zhihu](https://www.zhihu.com/question/52004780) (undated): strong engines find the win easily, the first move has to be one cell off the centre, and there is no rigorous proof that 10×10 is a draw.

We could read only the excerpts that a search engine shows, not the pages themselves.

For other boards:

- 7×7 and 8×8 are draws (Hsu, Ko, Hsueh, Wu and others, [ICGA Journal 2018](https://content.iospress.com/articles/icga-journal/icg180061) and [TCS 2020](https://ir.lib.nycu.edu.tw/handle/11536/154088?locale=en)).
- 15×15 is a win for Black (Allis, 1994). In 2026 several proofs in Lean 4 were announced on GitHub: [within 33 plies](https://github.com/imxiaoker/gomoku-15x15-proof), [within 33 plies, another author](https://github.com/UnknownGlyph/gomoku15-exact-bounds), [within 81 plies](https://github.com/ricolalemon/gomoku-15x15-lean).
- 13×13 is called a first-player win by the [ICGA](https://icga.org/icga/games/go-moku/). We have not seen the proof.
- For 9×9, 10×10, 12×12 and 14×14 we found no published proof. We may have missed one.

Together with the draws on 7×7 and 8×8, the theorem says that the smallest square board on which Black wins is 9×9, 10×10 or 11×11.

## Who did what

The question, the decision to concentrate on 11×11 and the demand for a rigorous check come from the owner of this repository. The programs, the Coq proofs and this text were written by an AI, Claude Code, on 24 December 2026.
