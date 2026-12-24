(* Turning or mirroring the board does not change who wins. If Black's first stone stays where it is, it is enough to look
   at one of several equivalent white replies: up to eight for the centre, up to two for the other cells of the middle column. *)
From Coq Require Import ZArith List Bool Lia.
Require Import Game.
Import ListNotations.
Open Scope Z_scope.

Definition mirror (c : cell) : cell := (fst c, 10 - snd c).
Definition swap (c : cell) : cell := (snd c, fst c).

Section Turn.
  (* a map of the board that is its own inverse and maps rows of five to rows of five *)
  Variable t : cell -> cell.
  Hypothesis inv : forall c, t (t c) = c.
  Hypothesis board : forall c, on_board c -> on_board (t c).
  Hypothesis rows : forall c d, In d directions -> (forall k, 0 <= k < 5 -> on_board (along c d k)) ->
    exists c' d', In d' directions /\ forall k, 0 <= k < 5 -> exists j, 0 <= j < 5 /\ along c' d' k = t (along c d j).

  Definition turned (b : Game.board) : Game.board := fun c => b (t c).
  Lemma turned_legal b c : legal b c -> legal (turned b) (t c).
  Proof. intros [H E]. split; [auto | unfold turned; now rewrite inv]. Qed.
  Lemma turned_legal_back b c : legal (turned b) c -> legal b (t c).
  Proof. intros [H E]. split; [auto | exact E]. Qed.
  Lemma turned_place b c x d : place (turned b) (t c) x d = turned (place b c x) d.
  Proof.
    unfold turned, place. destruct (same c (t d)) eqn:E.
    - apply same_spec in E. subst c. rewrite inv. now rewrite same_refl.
    - apply same_false in E. replace (same (t c) d) with false; auto. symmetry. apply same_false. intros <-. apply E. now rewrite inv.
  Qed.
  Lemma turned_five b x : five b x -> five (turned b) x.
  Proof.
    intros (c & d & D & H). destruct (rows c d D (fun k K => proj1 (H k K))) as (c' & d' & D' & R).
    exists c', d'. split; auto. intros k K. destruct (R k K) as (j & J & ->). destruct (H j J) as [H1 H2].
    split; auto. unfold turned. now rewrite inv.
  Qed.
  Lemma turned_five_back b x : five (turned b) x -> five b x.
  Proof. intros H. apply turned_five in H. apply (five_ext (turned (turned b))); auto. intros c. unfold turned. now rewrite inv. Qed.

  Theorem turned_wins b : black_wins b -> black_wins (turned b).
  Proof.
    induction 1 as [b c L F | b c L [r0 R0] N W IH].
    - apply wins_now with (t c); [now apply turned_legal |]. apply (five_ext (turned (place b c Black))).
      + intros d. symmetry. apply turned_place. + now apply turned_five.
    - assert (E : forall d, place (turned b) (t c) Black d = turned (place b c Black) d) by (intros; apply turned_place).
      assert (L2 : forall r, legal (place (turned b) (t c) Black) r -> legal (place b c Black) (t r)).
      { intros r R. apply turned_legal_back. apply (legal_ext _ _ _ E R). }
      assert (E2 : forall r d, place (place (turned b) (t c) Black) r White d = turned (place (place b c Black) (t r) White) d).
      { intros r d. rewrite (place_ext _ _ r White E). rewrite <- (inv r) at 1. apply turned_place. }
      apply wins_later with (t c); [now apply turned_legal | | |].
      + exists (t r0). apply (legal_ext (turned (place b c Black))); [intros; now rewrite E | now apply turned_legal].
      + intros r R F. apply (N _ (L2 r R)). apply turned_five_back. now apply (five_ext _ _ White (E2 r)).
      + intros r R. apply (black_wins_ext _ (IH _ (L2 r R))). intros d. now rewrite E2.
  Qed.
End Turn.

Lemma five_cases k : 0 <= k < 5 -> 0 <= 4 - k < 5. Proof. lia. Qed.
Lemma mirror_wins b : black_wins b -> black_wins (turned mirror b).
Proof.
  apply turned_wins.
  - intros [r q]. unfold mirror. cbn [fst snd]. f_equal. lia.
  - intros [r q]. unfold on_board, mirror, size. cbn [fst snd]. lia.
  - intros [r q] d D H. unfold directions in D. cbn in D. destruct D as [<- | [<- | [<- | [<- | []]]]].
    + exists (r, 10 - (q + 4)), (0, 1). split; [cbn; auto |]. intros k K. exists (4 - k). split; [lia |].
      unfold along, mirror. cbn [fst snd]. f_equal; lia.
    + exists (r, 10 - q), (1, 0). split; [cbn; auto |]. intros k K. exists k. split; [lia |].
      unfold along, mirror. cbn [fst snd]. f_equal; lia.
    + exists (r, 10 - q), (1, -1). split; [cbn; auto |]. intros k K. exists k. split; [lia |].
      unfold along, mirror. cbn [fst snd]. f_equal; lia.
    + exists (r, 10 - q), (1, 1). split; [cbn; auto |]. intros k K. exists k. split; [lia |].
      unfold along, mirror. cbn [fst snd]. f_equal; lia.
Qed.
Lemma swap_wins b : black_wins b -> black_wins (turned swap b).
Proof.
  apply turned_wins.
  - intros [r q]. reflexivity.
  - intros [r q]. unfold on_board, swap, size. cbn [fst snd]. lia.
  - intros [r q] d D H. unfold directions in D. cbn in D. destruct D as [<- | [<- | [<- | [<- | []]]]].
    + exists (q, r), (1, 0). split; [cbn; auto |]. intros k K. exists k. split; [lia |]. unfold along, swap. cbn [fst snd]. f_equal; lia.
    + exists (q, r), (0, 1). split; [cbn; auto |]. intros k K. exists k. split; [lia |]. unfold along, swap. cbn [fst snd]. f_equal; lia.
    + exists (q, r), (1, 1). split; [cbn; auto |]. intros k K. exists k. split; [lia |]. unfold along, swap. cbn [fst snd]. f_equal; lia.
    + exists (q + 4 * -1, r + 4), (1, -1). split; [cbn; auto |]. intros k K. exists (4 - k). split; [lia |].
      unfold along, swap. cbn [fst snd]. f_equal; lia.
Qed.

(* ---------- the position after Black's first move and White's reply ---------- *)
(* A first stone in the middle column stays where it is when the board is mirrored. *)
Lemma after_mirror x r : black_wins (after [(x, 5); r]) -> black_wins (after [(x, 5); mirror r]).
Proof.
  intros H. apply mirror_wins in H. apply (black_wins_ext _ H). intros [a b]. unfold turned, after, go_on, place, mirror, same, empty_board.
  destruct r as [y z]. cbn [fst snd].
  destruct (y =? a) eqn:E1, (z =? 10 - b) eqn:E2, (10 - z =? b) eqn:E3, (x =? a) eqn:E4, (5 =? 10 - b) eqn:E5, (5 =? b) eqn:E6; cbn; auto; lia.
Qed.
(* The centre also stays where it is when rows and columns are swapped. *)
Lemma after_swap r : black_wins (after [(5, 5); r]) -> black_wins (after [(5, 5); swap r]).
Proof.
  intros H. apply swap_wins in H. apply (black_wins_ext _ H). intros [a b]. unfold turned, after, go_on, place, swap, same, empty_board.
  destruct r as [y z]. cbn [fst snd].
  destruct (y =? b), (z =? a), (5 =? b), (5 =? a); cbn; auto.
Qed.

(* all cells that can be reached from r by mirroring and swapping *)
Definition images (r : cell) : list cell :=
  let m := mirror in let s := swap in
  [r; m r; s r; m (s r); s (m r); s (m (s r)); m (s (m r)); m (s (m (s r)))].
Lemma images_win r : black_wins (after [(5, 5); r]) -> forall q, In q (images r) -> black_wins (after [(5, 5); q]).
Proof.
  intros H q Q. unfold images in Q. cbn [In] in Q.
  destruct Q as [<- | [<- | [<- | [<- | [<- | [<- | [<- | [<- | []]]]]]]]];
    repeat first [apply after_mirror | apply after_swap]; exact H.
Qed.
