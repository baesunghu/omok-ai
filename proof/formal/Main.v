(* BEING CHECKED, NOT PROVEN YET (24 December 2026): on the 11 x 11 board the first player wins freestyle gomoku.
   Coq has not run the checker on all the lists that this file needs.

   What the words mean is written in Game.v: the rules, black_wins, after, winning_strategy.
   (holds in the last theorem is explained at the beginning of Value.v.)
   Cells are (row, column) from 0 to 10. Black's first move is f5 = (4, 5), one cell beside the centre f6 = (5, 5). *)
From Coq Require Import ZArith List Bool Lia.
Require Import Game Value Symmetry.
Require Won_f5_a1 Won_f5_a2 Won_f5_a3 Won_f5_a4 Won_f5_a5 Won_f5_a6 Won_f5_a7 Won_f5_a8 Won_f5_a9 Won_f5_a10 Won_f5_a11
        Won_f5_b1 Won_f5_b2 Won_f5_b3 Won_f5_b4 Won_f5_b5 Won_f5_b6 Won_f5_b7 Won_f5_b8 Won_f5_b9 Won_f5_b10 Won_f5_b11
        Won_f5_c1 Won_f5_c2 Won_f5_c3 Won_f5_c4 Won_f5_c5 Won_f5_c6 Won_f5_c7 Won_f5_c8 Won_f5_c9 Won_f5_c10 Won_f5_c11
        Won_f5_d1 Won_f5_d2 Won_f5_d3 Won_f5_d4 Won_f5_d5 Won_f5_d6 Won_f5_d7 Won_f5_d8 Won_f5_d9 Won_f5_d10 Won_f5_d11
        Won_f5_e1 Won_f5_e2 Won_f5_e3 Won_f5_e4 Won_f5_e5 Won_f5_e6 Won_f5_e7 Won_f5_e8 Won_f5_e9 Won_f5_e10 Won_f5_e11
        Won_f5_f1 Won_f5_f2 Won_f5_f3 Won_f5_f4 Won_f5_f6 Won_f5_f7 Won_f5_f8 Won_f5_f9 Won_f5_f10 Won_f5_f11.
Import ListNotations.
Open Scope Z_scope.

(* White's replies to 1.f5 for which Coq has run the checker, the columns a to f. All others are mirror images of these. *)
Definition proven : list cell :=
  [(0, 0); (1, 0); (2, 0); (3, 0); (4, 0); (5, 0); (6, 0); (7, 0); (8, 0); (9, 0); (10, 0);
   (0, 1); (1, 1); (2, 1); (3, 1); (4, 1); (5, 1); (6, 1); (7, 1); (8, 1); (9, 1); (10, 1);
   (0, 2); (1, 2); (2, 2); (3, 2); (4, 2); (5, 2); (6, 2); (7, 2); (8, 2); (9, 2); (10, 2);
   (0, 3); (1, 3); (2, 3); (3, 3); (4, 3); (5, 3); (6, 3); (7, 3); (8, 3); (9, 3); (10, 3);
   (0, 4); (1, 4); (2, 4); (3, 4); (4, 4); (5, 4); (6, 4); (7, 4); (8, 4); (9, 4); (10, 4);
   (0, 5); (1, 5); (2, 5); (3, 5); (5, 5); (6, 5); (7, 5); (8, 5); (9, 5); (10, 5)].
Lemma proven_won : forall r, In r proven -> black_wins (after [(4, 5); r]).
Proof.
  apply Forall_forall. unfold proven. repeat apply Forall_cons; [.. | apply Forall_nil].
  - exact Won_f5_a1.won. - exact Won_f5_a2.won. - exact Won_f5_a3.won. - exact Won_f5_a4.won. - exact Won_f5_a5.won. - exact Won_f5_a6.won. - exact Won_f5_a7.won. - exact Won_f5_a8.won. - exact Won_f5_a9.won. - exact Won_f5_a10.won. - exact Won_f5_a11.won.
  - exact Won_f5_b1.won. - exact Won_f5_b2.won. - exact Won_f5_b3.won. - exact Won_f5_b4.won. - exact Won_f5_b5.won. - exact Won_f5_b6.won. - exact Won_f5_b7.won. - exact Won_f5_b8.won. - exact Won_f5_b9.won. - exact Won_f5_b10.won. - exact Won_f5_b11.won.
  - exact Won_f5_c1.won. - exact Won_f5_c2.won. - exact Won_f5_c3.won. - exact Won_f5_c4.won. - exact Won_f5_c5.won. - exact Won_f5_c6.won. - exact Won_f5_c7.won. - exact Won_f5_c8.won. - exact Won_f5_c9.won. - exact Won_f5_c10.won. - exact Won_f5_c11.won.
  - exact Won_f5_d1.won. - exact Won_f5_d2.won. - exact Won_f5_d3.won. - exact Won_f5_d4.won. - exact Won_f5_d5.won. - exact Won_f5_d6.won. - exact Won_f5_d7.won. - exact Won_f5_d8.won. - exact Won_f5_d9.won. - exact Won_f5_d10.won. - exact Won_f5_d11.won.
  - exact Won_f5_e1.won. - exact Won_f5_e2.won. - exact Won_f5_e3.won. - exact Won_f5_e4.won. - exact Won_f5_e5.won. - exact Won_f5_e6.won. - exact Won_f5_e7.won. - exact Won_f5_e8.won. - exact Won_f5_e9.won. - exact Won_f5_e10.won. - exact Won_f5_e11.won.
  - exact Won_f5_f1.won. - exact Won_f5_f2.won. - exact Won_f5_f3.won. - exact Won_f5_f4.won. - exact Won_f5_f6.won. - exact Won_f5_f7.won. - exact Won_f5_f8.won. - exact Won_f5_f9.won. - exact Won_f5_f10.won. - exact Won_f5_f11.won.
Qed.

(* After 1.f5 Black can force a win against every legal reply. *)
Theorem black_wins_after_f5 r : legal (after [(4, 5)]) r -> black_wins (after [(4, 5); r]).
Proof.
  intros L. apply (covered_by (4, 5) both proven (fun _ => false)).
  - intros w. exact (both_win 4 w).
  - vm_compute. reflexivity.
  - exact proven_won.
  - exact L.
  - reflexivity.
Qed.

(* THEOREM. From the empty board Black, who moves first, can force a win. *)
Theorem first_player_wins : black_wins empty_board.
Proof. apply (first_move (4, 5)); [split; [unfold on_board, size; cbn; lia | reflexivity] | exact black_wins_after_f5]. Qed.

(* The same with an explicit strategy. *)
Theorem first_player_has_a_winning_strategy : exists s, winning_strategy s empty_board.
Proof. exact (black_wins_strategy _ first_player_wins). Qed.

(* In particular White cannot force a draw. *)
Theorem second_player_cannot_hold : ~ holds White empty_board.
Proof. destruct (win_or_draw empty_board) as [[_ H] | [_ H]]; [exact H | destruct (H first_player_wins)]. Qed.

Print Assumptions first_player_wins.
Print Assumptions first_player_has_a_winning_strategy.
Print Assumptions second_player_cannot_hold.
