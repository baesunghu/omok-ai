(* What it means when the checker accepts a list of moves. The position is given by the numbers of its cells, 11 * row + column:
   a are the attacker's stones, d the defender's stones. Two kinds of lists:

   accepts        the attacker is to move;
   accepts_but    the attacker has just played x, and the list answers every reply but those in `skip`.

   The checker calls the attacker Black. If White is the attacker, it sees the board with the colours exchanged, and Value.v
   (exchanged) carries the result back. *)
From Coq Require Import ZArith List Bool Lia Uint63 PArray.
Require Import Game Value Bits Checker.
Import ListNotations.
Open Scope uint63_scope.

(* ---------- the start of the checker ---------- *)
Definition start : state := State (make 262144 []) 0.
Lemma start_inv : inv start.
Proof. intros i. unfold start. cbn [won]. rewrite get_make. constructor. Qed.
Definition some {A} (o : option A) : bool := match o with Some _ => true | None => false end.
Lemma some_spec {A} (o : option A) : some o = true -> exists x, o = Some x.
Proof. destruct o as [x |]; [now exists x | discriminate]. Qed.

(* a position with no cell used twice, no five of the defender and no four that he could complete: what visit_sound assumes *)
Definition fine (a0 a1 d0 d1 : int) : bool :=
  forallb (fun i => negb (mem a0 a1 i && mem d0 d1 i)) numbers &&
  forallb (fun w => existsb (fun i => mem (fst w) (snd w) i && negb (mem d0 d1 i)) numbers) wins &&
  (holes wins (d0 lxor ones) (d1 lxor ones) a0 a1 255 =? 255).
Lemma fine_good a0 a1 d0 d1 : fine a0 a1 d0 d1 = true -> good a0 a1 d0 d1 255.
Proof.
  intros F. unfold fine in F. rewrite !andb_true_iff in F. destruct F as [[F1 F2] F3]. rewrite forallb_forall in F1, F2. split.
  - intros i I M. specialize (F1 i (numbers_in i I)). rewrite M in F1. cbn in F1. now apply negb_true_iff in F1.
  - intros w W H. specialize (F2 w W). apply existsb_exists in F2. destruct F2 as (i & I & E). apply andb_true_iff in E. destruct E as [E1 E2].
    rewrite (H i (numbers_out i I) E1) in E2. discriminate.
  - intros w h W H. apply eqb_correct in F3.
    destruct (holes_spec d0 d1 a0 a1 wins (fun _ I => I) 255 (or_introl eq_refl)) as [[R _] | (_ & _ & A)].
    + rewrite F3 in R. exfalso. now apply eq_sym in R; apply differ in R.
    + rewrite <- F3. now apply (A w h).
Qed.

(* the two words of a set of cells, given by their numbers *)
Definition word0 (l : list int) : int := fold_right (fun c s => s lor mask0 c) 0 l.
Definition word1 (l : list int) : int := fold_right (fun c s => s lor mask1 c) 0 l.

(* all cells but those that are left out *)
Definition others (skip : list int) : list int := filter (fun c => negb (existsb (eqb c) skip)) numbers.
Lemma others_in skip c : cell_no c -> ~ In c skip -> In c (others skip).
Proof.
  intros C N. unfold others. rewrite filter_In. split; [now apply numbers_in |]. apply negb_true_iff, not_true_is_false. intros E.
  apply existsb_exists in E. destruct E as (s & I & E). apply eqb_correct in E. now subst s.
Qed.
Lemma others_out skip c : In c (others skip) -> cell_no c.
Proof. unfold others. rewrite filter_In. intros [I _]. exact (numbers_out c I). Qed.
Global Opaque others.

(* tells Coq not to start to run the checker while it compares terms in the proofs below *)
Strategy opaque [visit replies].

Definition accepts (moves : array int) (a d : list int) : bool :=
  let a0 := word0 a in let a1 := word1 a in let d0 := word0 d in let d1 := word1 d in
  fine a0 a1 d0 d1 && some (visit moves 100 a0 a1 d0 d1 255 start).
Definition accepts_but (moves : array int) (a d : list int) (x : int) (skip : list int) : bool :=
  let a0 := word0 a in let a1 := word1 a in let d0 := word0 d in let d1 := word1 d in
  let b0 := a0 lor mask0 x in let b1 := a1 lor mask1 x in
  fine a0 a1 d0 d1 && (x <? cells) && negb (mem a0 a1 x) && negb (mem d0 d1 x) &&
  some (replies (visit moves 100) b0 b1 d0 d1 (threes wins (b0 lxor ones) (b1 lxor ones) d0 d1) (others skip) [] start).

(* the boards before and after the attacker's move x *)
Definition before (a d : list int) : board := abs (word0 a) (word1 a) (word0 d) (word1 d).
Definition position (a d : list int) (x : int) : board := abs (word0 a lor mask0 x) (word1 a lor mask1 x) (word0 d) (word1 d).

(* ---------- comparing two boards by looking at all cells ---------- *)
Definition tidy (b : board) : Prop := forall c, ~ on_board c -> b c = None.
Definition stone (x : option color) : nat := match x with None => 0 | Some Black => 1 | Some White => 2 end.
Lemma stone_eq x y : Nat.eqb (stone x) (stone y) = true -> x = y.
Proof. now destruct x as [[] |], y as [[] |]. Qed.
Lemma same_boards b b' : tidy b -> tidy b' -> forallb (fun c => Nat.eqb (stone (b c)) (stone (b' c))) all_cells = true -> forall c, b c = b' c.
Proof.
  intros T T' A c. destruct (on_board_dec c) as [B | B]; [| now rewrite T, T'].
  apply stone_eq. exact (proj1 (forallb_forall _ _) A c (all_cells_spec c B)).
Qed.
Lemma abs_tidy a0 a1 d0 d1 : tidy (abs a0 a1 d0 d1).
Proof. intros c N. unfold abs. destruct (on_boardb c) eqn:E; auto. now apply on_boardb_spec in E. Qed.
Lemma go_on_tidy l : forall x b, tidy b -> forallb on_boardb l = true -> tidy (go_on x b l).
Proof.
  induction l as [| c l IH]; intros x b T L; [exact T |]. cbn [forallb] in L. apply andb_true_iff in L. destruct L as [L1 L2].
  cbn [go_on]. apply IH; auto. intros d N. unfold place. destruct (same c d) eqn:E; [| now apply T].
  apply same_spec in E. subst d. now apply on_boardb_spec in L1.
Qed.
Lemma after_tidy l : forallb on_boardb l = true -> tidy (after l).
Proof. now apply go_on_tidy. Qed.
Lemma exchange_tidy b : tidy b -> tidy (fun c => option_map other (b c)).
Proof. intros T c N. now rewrite T. Qed.

(* ---------- the attacker is to move ---------- *)
Theorem accepts_sound moves a d b : accepts moves a d = true -> (forall c, b c = before a d c) -> black_wins b.
Proof.
  intros A E. unfold accepts in A. apply andb_true_iff in A. destruct A as [G A]. apply fine_good in G. apply some_spec in A. destruct A as [st A].
  destruct (visit_sound moves 100 _ _ _ _ _ _ _ A G start_inv) as [W _]. apply (black_wins_ext _ W). intros c. symmetry. apply E.
Qed.

(* ---------- the defender is to move ---------- *)
Section Replies.
  Variable moves : array int.
  Variables a d : list int.
  Variable x : int.
  Variable skip : list int.
  Hypothesis A : accepts_but moves a d x skip = true.

  Lemma answers : good (word0 a) (word1 a) (word0 d) (word1 d) 255 /\ cell_no x /\
    mem (word0 a) (word1 a) x = false /\ mem (word0 d) (word1 d) x = false /\
    forall r, free (word0 a) (word1 a) (word0 d) (word1 d) x r -> ~ In r skip ->
      black_wins (abs (word0 a lor mask0 x) (word1 a lor mask1 x) (word0 d lor mask0 r) (word1 d lor mask1 r)).
  Proof.
    pose proof A as H. unfold accepts_but in H. rewrite !andb_true_iff, !negb_true_iff in H. destruct H as [[[[G X] Xa] Xd] H].
    apply fine_good in G. apply some_spec in H. destruct H as [st E]. split; [exact G |]. split; [exact X |]. split; [exact Xa |]. split; [exact Xd |].
    intros r F N.
    destruct (replies_sound _ (visit_sound moves 100) _ _ _ _ _ x G X Xa Xd (or_introl eq_refl) _ (others skip) (others_out skip) [] start st start_inv E) as [_ K].
    apply K; auto. apply others_in; auto. now destruct F.
  Qed.

  Lemma reply_free r : legal (position a d x) r -> free (word0 a) (word1 a) (word0 d) (word1 d) x (number r).
  Proof. intros L. apply abs_legal in L. destruct L as (L1 & L2 & L3). split; auto. now apply number_cell. Qed.
  Lemma reply_board r : legal (position a d x) r -> forall c, place (position a d x) r White c =
    abs (word0 a lor mask0 x) (word1 a lor mask1 x) (word0 d lor mask0 (number r)) (word1 d lor mask1 (number r)) c.
  Proof. intros L c. apply put_white; [now destruct L |]. now destruct (reply_free r L) as (_ & H & _). Qed.

  Lemma attacker_wins r : legal (position a d x) r -> ~ In r (map cell_of skip) -> black_wins (place (position a d x) r White).
  Proof.
    intros L N. destruct answers as (_ & _ & _ & _ & K).
    apply (black_wins_ext (abs (word0 a lor mask0 x) (word1 a lor mask1 x) (word0 d lor mask0 (number r)) (word1 d lor mask1 (number r)))).
    - apply K; [now apply reply_free |]. intros I. apply N. rewrite <- (cell_of_number r) by now destruct L. now apply in_map.
    - intros c. symmetry. now apply reply_board.
  Qed.

  (* Black is the attacker: he can force a win after every reply that is not left out, ... *)
  Theorem black_wins_others b : (forall c, b c = position a d x c) ->
    forall r, legal b r -> ~ In r (map cell_of skip) -> black_wins (place b r White).
  Proof.
    intros E r L N. apply (black_wins_ext (place (position a d x) r White)); [| apply place_ext; intros c; now rewrite E].
    apply attacker_wins; auto. now apply (legal_ext b).
  Qed.
  (* ... and before his move x as well, if he can after the ones that are left out. *)
  Theorem black_wins_before b : (forall c, b c = before a d c) ->
    existsb (fun r => negb (mem (word0 a lor mask0 x) (word1 a lor mask1 x) r) && negb (mem (word0 d) (word1 d) r)) numbers = true ->
    (forall r, In r (map cell_of skip) -> black_wins (place (place b (cell_of x) Black) r White)) -> black_wins b.
  Proof.
    intros E R W. destruct answers as (G & X & Xa & Xd & _). apply (black_wins_ext (before a d)); [| intros c; now rewrite E].
    assert (P : forall c, place b (cell_of x) Black c = position a d x c).
    { intros c. rewrite (place_ext _ _ (cell_of x) Black E). unfold before, position. rewrite put_black by now apply cell_of_board. now rewrite number_cell_of. }
    apply (step _ _ _ _ _ x G X Xa Xd (or_introl eq_refl)).
    - apply existsb_exists in R. destruct R as (r & I & R). apply andb_true_iff in R. rewrite !negb_true_iff in R. exists r.
      split; [now apply numbers_out | exact R].
    - intros r F. pose proof F as (C & F1 & F2).
      assert (L : legal (position a d x) (cell_of r)) by (apply abs_legal; rewrite number_cell_of by exact C; split; [now apply cell_of_board | auto]).
      apply (black_wins_ext (place (position a d x) (cell_of r) White)); [| intros c; rewrite reply_board by exact L; now rewrite number_cell_of].
      destruct (in_dec cell_eq_dec (cell_of r) (map cell_of skip)) as [I | N]; [| now apply attacker_wins].
      apply (black_wins_ext _ (W _ I)). intros c. now apply place_ext.
  Qed.

  (* White is the attacker, and the checker has seen the board with the colours exchanged. *)
  Theorem white_wins_others b : (forall c, b c = option_map other (position a d x c)) ->
    forall r, legal b r -> ~ In r (map cell_of skip) -> can_win White (place b r Black).
  Proof.
    intros E r [B L] N. apply (exchanged (place (position a d x) r White)).
    - apply attacker_wins; auto. split; auto. rewrite E in L. now destruct (position a d x r).
    - intros c. unfold place. destruct (same r c); [reflexivity | apply E].
  Qed.
End Replies.

Strategy expand [accepts accepts_but].
