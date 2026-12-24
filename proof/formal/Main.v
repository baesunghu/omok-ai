(* The results. What the words mean is written in Game.v: the rules, black_wins, winning_strategy. (holds is in Value.v.)
   Cells are (row, column) from 0 to 10. The centre is (5, 5) = f6. *)
From Coq Require Import ZArith List Bool Lia.
Require Import Game Value Symmetry Except.
Require Won_a1 Won_b1 Won_b2 Won_c1 Won_c2 Won_c3 Won_d1 Won_d2 Won_d3 Won_d4 Won_e1 Won_e2 Won_e3 Won_e4 Won_f1 Won_f2 Won_f3 Won_f4 Won_e5_g5_e7 Won_f7_g5_e7.
Import ListNotations.
Open Scope Z_scope.

(* White's first replies for which Coq has run the checker, one of each group of symmetric ones *)
Definition proven : list cell :=
  [(0, 0); (0, 1); (1, 1); (0, 2); (1, 2); (2, 2); (0, 3); (1, 3); (2, 3); (3, 3);
   (0, 4); (1, 4); (2, 4); (3, 4); (0, 5); (1, 5); (2, 5); (3, 5)].
Lemma proven_won r : In r proven -> black_wins (opening r).
Proof.
  unfold proven. cbn [In]. intros H.
  destruct H as [<- | H]; [exact Won_a1.won |]. destruct H as [<- | H]; [exact Won_b1.won |].
  destruct H as [<- | H]; [exact Won_b2.won |]. destruct H as [<- | H]; [exact Won_c1.won |].
  destruct H as [<- | H]; [exact Won_c2.won |]. destruct H as [<- | H]; [exact Won_c3.won |].
  destruct H as [<- | H]; [exact Won_d1.won |]. destruct H as [<- | H]; [exact Won_d2.won |].
  destruct H as [<- | H]; [exact Won_d3.won |]. destruct H as [<- | H]; [exact Won_d4.won |].
  destruct H as [<- | H]; [exact Won_e1.won |]. destruct H as [<- | H]; [exact Won_e2.won |].
  destruct H as [<- | H]; [exact Won_e3.won |]. destruct H as [<- | H]; [exact Won_e4.won |].
  destruct H as [<- | H]; [exact Won_f1.won |]. destruct H as [<- | H]; [exact Won_f2.won |].
  destruct H as [<- | H]; [exact Won_f3.won |]. destruct H as [<- | H]; [exact Won_f4.won |].
  destruct H.
Qed.

(* r is one of the eight cells around the centre *)
Definition touches_centre (r : cell) : Prop := Z.abs (fst r - 5) <= 1 /\ Z.abs (snd r - 5) <= 1.

Lemma covered_by (l : list cell) (skip : cell -> bool) :
  forallb (fun r => same centre r || skip r || existsb (fun w => existsb (same r) (images w)) l) all_cells = true ->
  (forall w, In w l -> black_wins (opening w)) ->
  forall r, legal (place empty_board centre Black) r -> skip r = false -> black_wins (opening r).
Proof.
  intros A W r [B E] K. rewrite forallb_forall in A. specialize (A r (all_cells_spec r B)). rewrite K, orb_false_r in A.
  apply orb_true_iff in A. destruct A as [A | A].
  - exfalso. apply same_spec in A. subst r. unfold place in E. rewrite same_refl in E. discriminate.
  - apply existsb_exists in A. destruct A as (w & I & A). apply existsb_exists in A. destruct A as (q & Q & S).
    apply same_spec in S. subst q. exact (images_win w (W w I) r Q).
Qed.

(* THEOREM 1. Black starts in the centre. If White's first stone does not touch it, Black can force a win. *)
Theorem black_wins_unless_white_touches r :
  legal (place empty_board (5, 5) Black) r -> ~ touches_centre r ->
  black_wins (place (place empty_board (5, 5) Black) r White).
Proof.
  intros L T. apply (covered_by proven (fun r => (Z.abs (fst r - 5) <=? 1) && (Z.abs (snd r - 5) <=? 1))).
  - vm_compute. reflexivity.
  - exact proven_won.
  - exact L.
  - apply not_true_is_false. intros H. apply T. apply andb_true_iff in H. unfold touches_centre. lia.
Qed.

(* The same with an explicit strategy for Black. *)
Corollary strategy_unless_white_touches r :
  legal (place empty_board (5, 5) Black) r -> ~ touches_centre r ->
  exists s, winning_strategy s (place (place empty_board (5, 5) Black) r White).
Proof. intros L T. apply black_wins_strategy. now apply black_wins_unless_white_touches. Qed.

(* THEOREM 2. What is still open: only the replies f5 = (4, 5) and e5 = (4, 4), up to symmetry. If Black wins after both
   of them, he wins the game from the empty board. *)
Theorem two_replies_are_left :
  black_wins (place (place empty_board (5, 5) Black) (4, 5) White) ->
  black_wins (place (place empty_board (5, 5) Black) (4, 4) White) ->
  black_wins empty_board.
Proof.
  intros F E.
  assert (A : forall r, legal (place empty_board centre Black) r -> black_wins (opening r)).
  { intros r L. apply (covered_by ((4, 5) :: (4, 4) :: proven) (fun _ => false)).
    - vm_compute. reflexivity.
    - intros w [<- | [<- | I]]; [exact F | exact E | now apply proven_won].
    - exact L.
    - reflexivity. }
  apply wins_later with centre.
  - split; [unfold on_board, centre, size; cbn; lia | reflexivity].
  - exists (0, 0). split; [unfold on_board, size; cbn; lia | reflexivity].
  - intros r L (c & d & D & H).
    (* White has a single stone: five cells of a row cannot all be this one *)
    assert (H0 := proj2 (H 0 ltac:(lia))). assert (H1 := proj2 (H 1 ltac:(lia))). unfold place, empty_board in H0, H1.
    destruct (same r (along c d 0)) eqn:R0; [| destruct (same centre (along c d 0)); discriminate].
    destruct (same r (along c d 1)) eqn:R1; [| destruct (same centre (along c d 1)); discriminate].
    apply same_spec in R0, R1. pose proof (eq_trans (eq_sym R0) R1) as R. unfold along in R. injection R as Q1 Q2.
    unfold directions in D. cbn in D. destruct D as [<- | [<- | [<- | [<- | []]]]]; cbn in Q1, Q2; lia.
  - exact A.
Qed.

(* The board after the moves in l, Black first. *)
Fixpoint go_on (x : color) (b : board) (l : list cell) : board :=
  match l with
  | [] => b
  | c :: l => go_on (match x with Black => White | White => Black end) (place b c x) l
  end.
Definition after (l : list cell) : board := go_on Black empty_board l.

(* THEOREM 3. White's first stone is e5 = (4, 4) or f7 = (6, 5) (the same as f5, seen in a mirror), and Black plays
   g5 = (4, 6). Then White has one move that may hold, e7 = (6, 4): after every other reply Black can force a win. *)
Theorem white_has_to_play_e7 w r :
  w = (4, 4) \/ w = (6, 5) ->
  legal (after [(5, 5); w; (4, 6)]) r -> r <> (6, 4) ->
  black_wins (after [(5, 5); w; (4, 6); r]).
Proof. intros [-> | ->]; [exact (Won_e5_g5_e7.others_lose r) | exact (Won_f7_g5_e7.others_lose r)]. Qed.

(* THEOREM 4. So the question is down to two positions with four stones: if Black wins both, he wins the game from the
   empty board. (If he does not, another second move of his might still win: this is no equivalence.) *)
Theorem two_positions_are_left :
  black_wins (after [(5, 5); (4, 4); (4, 6); (6, 4)]) ->
  black_wins (after [(5, 5); (6, 5); (4, 6); (6, 4)]) ->
  black_wins empty_board.
Proof.
  intros E F. apply two_replies_are_left.
  - apply (images_win (6, 5) (Won_f7_g5_e7.enough F)). cbn. tauto.
  - exact (Won_e5_g5_e7.enough E).
Qed.

(* THEOREM 5. What the game can be worth. Black can always force at least a draw. And either he can force a win, or White
   can force at least a draw, but not both: 11 x 11 is a win for Black or a draw. (This one needs no computer.) *)
Theorem win_for_black_or_draw :
  (exists c, legal empty_board c /\ holds Black (place empty_board c Black)) /\
  ((black_wins empty_board /\ ~ holds White empty_board) \/ (holds White empty_board /\ ~ black_wins empty_board)).
Proof. exact (conj black_holds (win_or_draw empty_board)). Qed.

Print Assumptions black_wins_unless_white_touches.
Print Assumptions two_replies_are_left.
Print Assumptions white_has_to_play_e7.
Print Assumptions two_positions_are_left.
Print Assumptions win_for_black_or_draw.
