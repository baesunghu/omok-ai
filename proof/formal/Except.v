(* Black's first two moves are fixed as well, and one reply of White is left out: what it means when the checker accepts
   a list of moves for all the others. *)
From Coq Require Import ZArith List Bool Lia Uint63 PArray.
Require Import Game Bits Checker Symmetry Start.
Import ListNotations.
Open Scope uint63_scope.

Definition others (skip : int) : list int := filter (fun c => negb (c =? skip)) numbers.
Lemma others_in skip c : cell_no c -> c <> skip -> In c (others skip).
Proof. intros C N. unfold others. rewrite filter_In. split; [now apply numbers_in | now apply negb_true_iff, eqb_false_spec]. Qed.
Lemma others_out skip c : In c (others skip) -> cell_no c.
Proof. unfold others. rewrite filter_In. intros [I _]. exact (numbers_out c I). Qed.
Global Opaque others.

Strategy opaque [visit replies].
(* c: White's first move, x: Black's second move, skip: the reply that is left out (numbers of cells) *)
Definition accepts_but (moves : array int) (c x skip : int) : bool :=
  let b0 := mask0 60 lor mask0 x in let b1 := mask1 60 lor mask1 x in let d0 := mask0 c in let d1 := mask1 c in
  (x <? cells) && negb (mem (mask0 60) (mask1 60) x) && negb (mem d0 d1 x) &&
  some (replies (visit moves 100) b0 b1 d0 d1 (threes wins (b0 lxor ones) (b1 lxor ones) d0 d1) (others skip) [] start).

(* the position after three moves *)
Definition three (c x : cell) : board := place (opening c) x Black.

Section Accepted.
  Variable moves : array int.
  Variables c x skip : int.
  Hypothesis C : cell_no c.
  Hypothesis N : (c =? 60) = false.

  Lemma answers : accepts_but moves c x skip = true ->
    cell_no x /\ mem (mask0 60) (mask1 60) x = false /\ mem (mask0 c) (mask1 c) x = false /\
    forall r, free (mask0 60) (mask1 60) (mask0 c) (mask1 c) x r -> r <> skip ->
      black_wins (abs (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) (mask0 c lor mask0 r) (mask1 c lor mask1 r)).
  Proof.
    intros A. unfold accepts_but in A. rewrite !andb_true_iff, !negb_true_iff in A. destruct A as [[[X Xa] Xd] A].
    apply some_spec in A. destruct A as [st E]. split; [exact X |]. split; [exact Xa |]. split; [exact Xd |]. intros r F Nr.
    pose proof (fine_all c C) as G. apply orb_true_iff in G. destruct G as [G | G]; [congruence |]. apply (fine_good c C) in G.
    destruct (replies_sound _ (visit_sound moves 100) _ _ _ _ _ x G X Xa Xd (or_introl eq_refl) _ (others skip) (others_out skip) [] start st start_inv E) as [_ K].
    apply K; auto. apply others_in; auto. now destruct F.
  Qed.

  Hypothesis A : accepts_but moves c x skip = true.
  Let X : cell_no x := proj1 (answers A).
  Let Xa := proj1 (proj2 (answers A)).
  Let Xd := proj1 (proj2 (proj2 (answers A))).
  Let K := proj2 (proj2 (proj2 (answers A))).

  Lemma three_abs d : three (cell_of c) (cell_of x) d = abs (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) (mask0 c) (mask1 c) d.
  Proof.
    unfold three. rewrite (place_ext _ _ (cell_of x) Black (opening_abs c C N)). rewrite put_black by now apply cell_of_board.
    now rewrite number_cell_of.
  Qed.
  Lemma three_free r : legal (three (cell_of c) (cell_of x)) r -> free (mask0 60) (mask1 60) (mask0 c) (mask1 c) x (number r).
  Proof. intros L. apply (legal_ext _ _ _ three_abs), abs_legal in L. destruct L as (L1 & L2 & L3). split; auto. now apply number_cell. Qed.
  Lemma three_reply r : legal (three (cell_of c) (cell_of x)) r -> forall d, place (three (cell_of c) (cell_of x)) r White d =
    abs (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) (mask0 c lor mask0 (number r)) (mask1 c lor mask1 (number r)) d.
  Proof.
    intros L d. rewrite (place_ext _ _ r White three_abs). apply put_white; [now destruct L |]. now destruct (three_free r L) as (_ & H & _).
  Qed.

  (* every reply but one loses *)
  Theorem accepts_but_sound r : legal (three (cell_of c) (cell_of x)) r -> r <> cell_of skip ->
    black_wins (place (three (cell_of c) (cell_of x)) r White).
  Proof.
    intros L R. apply (black_wins_ext (abs (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) (mask0 c lor mask0 (number r)) (mask1 c lor mask1 (number r)))).
    - apply K; [now apply three_free |]. intros E. apply R. rewrite <- E. symmetry. apply cell_of_number. now destruct L.
    - intros d. symmetry. now apply three_reply.
  Qed.

  (* so Black wins after White's first move if he wins after that one reply *)
  Theorem one_reply_is_left : black_wins (place (three (cell_of c) (cell_of x)) (cell_of skip) White) -> black_wins (opening (cell_of c)).
  Proof.
    intros W. pose proof (fine_all c C) as G. apply orb_true_iff in G. destruct G as [G | G]; [congruence |]. apply (fine_good c C) in G.
    apply (black_wins_ext (abs (mask0 60) (mask1 60) (mask0 c) (mask1 c))); [| intros d; symmetry; now apply opening_abs].
    apply (step _ _ _ _ _ x G X Xa Xd (or_introl eq_refl)).
    - (* one of the first three cells is free, or the fourth *)
      assert (H : existsb (fun r => negb (mem (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) r) && negb (mem (mask0 c) (mask1 c) r)) numbers = true).
      { destruct (existsb _ numbers) eqn:E; auto. exfalso.
        assert (F : forall r, cell_no r -> mem (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) r = true \/ mem (mask0 c) (mask1 c) r = true).
        { intros r R. rewrite <- not_true_iff_false, existsb_exists in E.
          destruct (mem (mask0 60 lor mask0 x) _ r) eqn:E1; auto. destruct (mem (mask0 c) _ r) eqn:E2; auto. exfalso. apply E. exists r.
          split; [now apply numbers_in | now rewrite E1, E2]. }
        assert (Q : forall r, cell_no r -> r = 60 \/ r = x \/ r = c).
        { intros r R. destruct (F r R) as [H | H].
          - rewrite mem_put in H by auto. apply orb_true_iff in H. destruct H as [H | H]; [| right; left; now apply eqb_correct].
            left. rewrite mem_mask in H by (auto; now vm_compute). now apply eqb_correct.
          - right; right. rewrite mem_mask in H by auto. now apply eqb_correct. }
        (* three different cells cannot all be x or c *)
        assert (D : forall a b, (a =? b) = false -> a = b -> False) by (intros a b H; now apply eqb_false_spec).
        destruct (Q 0 eq_refl) as [Z | Z0]; [now apply (D 0 60) |]. destruct (Q 1 eq_refl) as [Z | Z1]; [now apply (D 1 60) |].
        destruct (Q 2 eq_refl) as [Z | Z2]; [now apply (D 2 60) |].
        assert (D1 : forall y, 0 = y -> 1 = y -> False) by (intros y H1 H2; apply (D 0 1 eq_refl); congruence).
        assert (D2 : forall y, 0 = y -> 2 = y -> False) by (intros y H1 H2; apply (D 0 2 eq_refl); congruence).
        assert (D3 : forall y, 1 = y -> 2 = y -> False) by (intros y H1 H2; apply (D 1 2 eq_refl); congruence).
        destruct Z0 as [Z0 | Z0], Z1 as [Z1 | Z1], Z2 as [Z2 | Z2]; eauto. }
      apply existsb_exists in H. destruct H as (r & I & H). apply andb_true_iff in H. rewrite !negb_true_iff in H. exists r.
      split; [now apply numbers_out | exact H].
    - intros r F. destruct (r =? skip) eqn:E.
      + apply eqb_correct in E. subst r. apply (black_wins_ext _ W). destruct F as (S & F).
        assert (L : legal (three (cell_of c) (cell_of x)) (cell_of skip)).
        { apply (legal_ext (abs (mask0 60 lor mask0 x) (mask1 60 lor mask1 x) (mask0 c) (mask1 c))); [intros d; symmetry; apply three_abs |].
          apply abs_legal. rewrite number_cell_of by exact S. split; [now apply cell_of_board | exact F]. }
        intros d. rewrite (three_reply _ L). now rewrite number_cell_of.
      + apply K; auto. now apply eqb_false_spec.
  Qed.
End Accepted.

Strategy expand [accepts_but].
