(* The results. What the words mean is written in Game.v: the rules, black_wins, after, winning_strategy. (holds and can_win
   are in Value.v.) Cells are (row, column) from 0 to 10. The centre is (5, 5) = f6. *)
From Coq Require Import ZArith List Bool Lia.
Require Import Game Value Symmetry.
Require Won_f6_a1 Won_f6_b1 Won_f6_b2 Won_f6_c1 Won_f6_c2 Won_f6_c3 Won_f6_d1 Won_f6_d2 Won_f6_d3 Won_f6_d4
        Won_f6_e1 Won_f6_e2 Won_f6_e3 Won_f6_e4 Won_f6_f1 Won_f6_f2 Won_f6_f3 Won_f6_f4 Won_f6_e5_g5 Won_f6_f7_g5.
Import ListNotations.
Open Scope Z_scope.

(* White's first replies to 1.f6 for which Coq has run the checker, one of each group of symmetric ones *)
Definition proven : list cell :=
  [(0, 0); (0, 1); (1, 1); (0, 2); (1, 2); (2, 2); (0, 3); (1, 3); (2, 3); (3, 3);
   (0, 4); (1, 4); (2, 4); (3, 4); (0, 5); (1, 5); (2, 5); (3, 5)].
Lemma proven_won r : In r proven -> black_wins (after [(5, 5); r]).
Proof.
  unfold proven. cbn [In]. intros H.
  destruct H as [<- | H]; [exact Won_f6_a1.won |]. destruct H as [<- | H]; [exact Won_f6_b1.won |].
  destruct H as [<- | H]; [exact Won_f6_b2.won |]. destruct H as [<- | H]; [exact Won_f6_c1.won |].
  destruct H as [<- | H]; [exact Won_f6_c2.won |]. destruct H as [<- | H]; [exact Won_f6_c3.won |].
  destruct H as [<- | H]; [exact Won_f6_d1.won |]. destruct H as [<- | H]; [exact Won_f6_d2.won |].
  destruct H as [<- | H]; [exact Won_f6_d3.won |]. destruct H as [<- | H]; [exact Won_f6_d4.won |].
  destruct H as [<- | H]; [exact Won_f6_e1.won |]. destruct H as [<- | H]; [exact Won_f6_e2.won |].
  destruct H as [<- | H]; [exact Won_f6_e3.won |]. destruct H as [<- | H]; [exact Won_f6_e4.won |].
  destruct H as [<- | H]; [exact Won_f6_f1.won |]. destruct H as [<- | H]; [exact Won_f6_f2.won |].
  destruct H as [<- | H]; [exact Won_f6_f3.won |]. destruct H as [<- | H]; [exact Won_f6_f4.won |].
  destruct H.
Qed.

(* r is one of the eight cells around the centre *)
Definition touches_centre (r : cell) : Prop := Z.abs (fst r - 5) <= 1 /\ Z.abs (snd r - 5) <= 1.

(* THEOREM 1. Black starts in the centre. If White's first stone does not touch it, Black can force a win. *)
Theorem black_wins_unless_white_touches r :
  legal (after [(5, 5)]) r -> ~ touches_centre r -> black_wins (after [(5, 5); r]).
Proof.
  intros L T. apply (covered_by (5, 5) images proven (fun r => (Z.abs (fst r - 5) <=? 1) && (Z.abs (snd r - 5) <=? 1))).
  - exact images_win.
  - vm_compute. reflexivity.
  - exact proven_won.
  - exact L.
  - apply not_true_is_false. intros H. apply T. apply andb_true_iff in H. unfold touches_centre. lia.
Qed.

(* The same with an explicit strategy for Black. *)
Corollary strategy_unless_white_touches r :
  legal (after [(5, 5)]) r -> ~ touches_centre r -> exists s, winning_strategy s (after [(5, 5); r]).
Proof. intros L T. apply black_wins_strategy. now apply black_wins_unless_white_touches. Qed.

(* THEOREM 2. White's first stone is e5 = (4, 4) or f7 = (6, 5) (the same as f5, seen in a mirror), and Black plays
   g5 = (4, 6). Then White has one move that may hold, e7 = (6, 4): after every other reply Black can force a win. *)
Theorem white_has_to_play_e7 w r :
  w = (4, 4) \/ w = (6, 5) ->
  legal (after [(5, 5); w; (4, 6)]) r -> r <> (6, 4) ->
  black_wins (after [(5, 5); w; (4, 6); r]).
Proof.
  assert (N : forall r, r <> (6, 4) -> ~ In r [(6, 4)]) by (intros q H [E | []]; auto).
  intros [-> | ->] L H; [exact (Won_f6_e5_g5.others_lose r L (N r H)) | exact (Won_f6_f7_g5.others_lose r L (N r H))].
Qed.

(* THEOREM 3. For the first move in the centre two positions with four stones are left: if Black wins both, this move wins.
   (If he does not, another second or third move of his might still win: this is no equivalence.) *)
Theorem two_positions_are_left :
  black_wins (after [(5, 5); (4, 4); (4, 6); (6, 4)]) ->
  black_wins (after [(5, 5); (6, 5); (4, 6); (6, 4)]) ->
  forall r, legal (after [(5, 5)]) r -> black_wins (after [(5, 5); r]).
Proof.
  intros E F r L.
  assert (E1 : black_wins (after [(5, 5); (4, 4)])) by (apply Won_f6_e5_g5.enough; intros q [<- | []]; exact E).
  assert (F1 : black_wins (after [(5, 5); (6, 5)])) by (apply Won_f6_f7_g5.enough; intros q [<- | []]; exact F).
  apply (covered_by (5, 5) images ((6, 5) :: (4, 4) :: proven) (fun _ => false)).
  - exact images_win.
  - vm_compute. reflexivity.
  - intros w [<- | [<- | I]]; [exact F1 | exact E1 | now apply proven_won].
  - exact L.
  - reflexivity.
Qed.

(* THEOREM 4. What the game can be worth. Black can always force at least a draw. And either he can force a win, or White
   can force at least a draw, but not both: 11 x 11 is a win for Black or a draw. (This one needs no computer.) *)
Theorem win_for_black_or_draw :
  (exists c, legal empty_board c /\ holds Black (place empty_board c Black)) /\
  ((black_wins empty_board /\ ~ holds White empty_board) \/ (holds White empty_board /\ ~ black_wins empty_board)).
Proof. exact (conj black_holds (win_or_draw empty_board)). Qed.

Print Assumptions black_wins_unless_white_touches.
Print Assumptions white_has_to_play_e7.
Print Assumptions two_positions_are_left.
Print Assumptions win_for_black_or_draw.
