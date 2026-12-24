(* What the game can be worth. No computing is needed for this: White can never force a win, so from the empty board either
   Black can force a win or both sides can force at least a draw, and exactly one of the two is true.

   The idea is John Nash's "strategy stealing": an extra stone never hurts, so a winning strategy for the second player
   could be used by the first player as well.

   At the end: the two ways of Game.v to say "Black can force a win" (black_wins and winning_strategy) agree. *)
From Coq Require Import ZArith List Bool Lia.
Require Import Game.
Import ListNotations.
Open Scope Z_scope.

Definition other (x : color) : color := match x with Black => White | White => Black end.

(* ---------- winning and holding, for both colours ---------- *)
(* x, to move on board b, can force a win. For Black this is black_wins of Game.v, see black_wins_iff. *)
Inductive can_win (x : color) (b : board) : Prop :=
| win_now : forall c, legal b c -> five (place b c x) x -> can_win x b
| win_later : forall c, legal b c ->
    (exists r, legal (place b c x) r) ->
    (forall r, legal (place b c x) r -> ~ five (place (place b c x) r (other x)) (other x)) ->
    (forall r, legal (place b c x) r -> can_win x (place (place b c x) r (other x))) ->
    can_win x b.

(* The opponent of x is to move on board b, and x can force at least a draw: no move c of the opponent makes five in a
   row; if the board is not full after c, x has the legal move `reply c`; and if that is not five in a row for x, then x
   can still force at least a draw. *)
Inductive holds (x : color) (b : board) : Prop :=
| hold : forall reply : cell -> cell,
    (forall c, legal b c -> ~ five (place b c (other x)) (other x)) ->
    (forall c, legal b c -> (exists r, legal (place b c (other x)) r) -> legal (place b c (other x)) (reply c)) ->
    (forall c, legal b c -> (exists r, legal (place b c (other x)) r) ->
       ~ five (place (place b c (other x)) (reply c) x) x -> holds x (place (place b c (other x)) (reply c) x)) ->
    holds x b.

(* ---------- simple facts ---------- *)
Lemma other_other x : other (other x) = x. Proof. now destruct x. Qed.
Lemma other_differs x : Some (other x) <> Some x. Proof. now destruct x. Qed.

Lemma black_wins_iff b : black_wins b <-> can_win Black b.
Proof. split; (induction 1; [eapply win_now + eapply wins_now | eapply win_later + eapply wins_later]; eauto). Qed.

Lemma can_win_moves x b : can_win x b -> exists c, legal b c.
Proof. intros [c L _ | c L _ _ _]; now exists c. Qed.

(* a row of x in b is a row of y in b', if all these stones are there *)
Lemma five_more b b' x y : (forall c, b c = Some x -> b' c = Some y) -> five b x -> five b' y.
Proof. intros E (c & d & I & H). exists c, d. split; auto. intros k K. destruct (H k K). auto. Qed.

(* The colours exchanged: if Black, to move, can force a win on b, White, to move, can force one on the same board with
   black stones for white ones and white stones for black ones. *)
Lemma exchanged b : black_wins b -> forall b', (forall c, b' c = option_map other (b c)) -> can_win White b'.
Proof.
  assert (P : forall b b' c x, (forall d, b' d = option_map other (b d)) -> forall d, place b' c (other x) d = option_map other (place b c x d)).
  { intros b0 b' c x E d. unfold place. now destruct (same c d). }
  assert (L : forall b b' c, (forall d, b' d = option_map other (b d)) -> (legal b' c <-> legal b c)).
  { intros b0 b' c E. unfold legal. rewrite E. destruct (b0 c) as [[] |]; cbn; intuition discriminate. }
  assert (F : forall b b' x, (forall d, b' d = option_map other (b d)) -> five b' (other x) -> five b x).
  { intros b0 b' x E. apply five_more. intros d H. rewrite E in H. destruct (b0 d) as [[] |], x; cbn in H; congruence. }
  assert (F' : forall b b' x, (forall d, b' d = option_map other (b d)) -> five b x -> five b' (other x)).
  { intros b0 b' x E. apply five_more. intros d H. now rewrite E, H. }
  induction 1 as [b c Lc W | b c Lc [r0 R0] N _ IH]; intros b' E; pose proof (P b b' c Black E) as E1; cbn [other] in E1.
  - apply win_now with c; [now apply (L b b' c E) | exact (F' _ _ Black E1 W)].
  - apply win_later with c; cbn [other].
    + now apply (L b b' c E).
    + exists r0. now apply (L _ _ r0 E1).
    + intros r Lr W. apply (L _ _ r E1) in Lr. apply (N r Lr). exact (F _ _ White (P _ _ r White E1) W).
    + intros r Lr. apply (L _ _ r E1) in Lr. apply (IH r Lr). exact (P _ _ r White E1).
Qed.

(* looking through a list *)
Lemma search {A} (P Q : A -> Prop) (D : forall a, {P a} + {Q a}) (l : list A) :
  {a | In a l /\ P a} + {forall a, In a l -> Q a}.
Proof.
  induction l as [| a l [[c [I H]] | H]].
  - right. intros a [].
  - left. exists c. split; [now right | exact H].
  - destruct (D a) as [Y | N]; [left; exists a; split; [now left | exact Y] | right; intros c [<- | I]; auto].
Defined.

Lemma five_dec b x : {five b x} + {~ five b x}.
Proof.
  set (stone := fun (c d : cell) k => on_board (along c d k) /\ b (along c d k) = Some x).
  assert (D : forall c d k, {~ stone c d k} + {stone c d k}).
  { intros c d k. unfold stone. destruct (on_board_dec (along c d k)); [| left; tauto].
    destruct (b (along c d k)) as [y |]; [| left; intros [_ E]; discriminate].
    destruct x, y; (right; split; [assumption | reflexivity]) || (left; intros [_ E]; discriminate). }
  destruct (search (fun p => forall k, 0 <= k < 5 -> stone (fst p) (snd p) k)
                   (fun p => ~ forall k, 0 <= k < 5 -> stone (fst p) (snd p) k)) with (l := list_prod all_cells directions)
    as [[[c d] [I H]] | A].
  - intros [c d]. cbn [fst snd]. destruct (search _ _ (D c d) [0; 1; 2; 3; 4]) as [[k [I N]] | A].
    + right. intros H. apply N, H. cbn in I. lia.
    + left. intros k K. apply A. cbn. lia.
  - left. exists c, d. split; [now apply in_prod_iff in I | exact H].
  - right. intros (c & d & I & H). apply (A (c, d)); [| exact H]. apply in_prod; [apply all_cells_spec | exact I].
    destruct (H 0) as [[B1 B2] _]; [lia |]. unfold along in B1, B2. cbn [fst snd] in B1, B2. split; lia.
Qed.

(* ---------- an extra stone never hurts ---------- *)
(* b' is at least as good for y as b is for x: the stones of x in b are stones of y in b', and the opponent of y has no
   stone in b' that the opponent of x does not have in b. (x = y: the same colours. x <> y: the colours are exchanged.) *)
Definition as_good (x y : color) (b b' : board) : Prop :=
  (forall c, b c = Some x -> b' c = Some y) /\ (forall c, b' c = Some (other y) -> b c = Some (other x)).

(* what is on cell d after a move: looks at every "is it this cell?" and closes the cases that cannot be *)
Ltac stones := repeat match goal with
  | H : same _ _ = true |- _ => apply same_spec in H; subst
  | H : place _ _ _ _ = _ |- _ => unfold place in H
  | |- place _ _ _ _ = _ => unfold place
  | H : context [if same ?c ?d then _ else _] |- _ => destruct (same c d) eqn:?
  | |- context [if same ?c ?d then _ else _] => destruct (same c d) eqn:?
  end; auto; try congruence;
  try (exfalso; match goal with H : Some (other ?z) = Some ?z |- _ => exact (other_differs z H)
                              | H : Some ?z = Some (other ?z) |- _ => exact (other_differs z (eq_sym H))
                              | H : ?o = Some (other ?z), K : ?o = Some ?z |- _ => exact (other_differs z (eq_trans (eq_sym H) K)) end).

Lemma never_worse x b : can_win x b -> forall y b', as_good x y b b' -> five b' y \/ can_win y b'.
Proof.
  assert (Two : forall y z : color, z = y \/ z = other y) by (intros [] []; auto).
  induction 1 as [b c [Bc L] F | b c [Bc L] [r0 R0] N _ IH]; intros y b' [G1 G2].
  - (* the move c wins at once *)
    destruct (b' c) as [z |] eqn:E.
    + left. apply (five_more (place b c x) b' x y); auto. intros d H. stones.
      destruct (Two y z) as [-> | ->]; [exact E | rewrite (G2 _ E) in L; discriminate].
    + right. apply win_now with c; [now split |]. apply (five_more (place b c x) _ x y); auto. intros d H. stones.
  - set (b1 := place b c x) in *.
    assert (F1 : ~ five b1 (other x)).
    { intros F. apply (N r0 R0). revert F. apply five_more. intros d H. stones. }
    destruct (b' c) as [z |] eqn:E.
    + (* y has a stone on c already: the opponent's reply is one move more for him, and that does not help him *)
      assert (z = y) as ->. { destruct (Two y z) as [-> | ->]; auto. rewrite (G2 _ E) in L. discriminate. }
      apply (IH r0 R0). split; intros d H; unfold b1 in *; stones.
    + (* y plays c as well *)
      right. set (b1' := place b' c y).
      assert (G1' : forall d, b1 d = Some x -> b1' d = Some y) by (unfold b1, b1'; intros d H; stones).
      assert (G2' : forall d, b1' d = Some (other y) -> b1 d = Some (other x)) by (unfold b1, b1'; intros d H; stones).
      destruct (five_dec b1' y) as [F | F]; [apply win_now with c; [now split | exact F] |].
      (* A reply r to it: a legal reply on b1 as well, or the opponent of x has a stone there. Then r0 takes its place. *)
      assert (K : forall r, legal b1' r -> exists r', legal b1 r' /\ as_good x y (place b1 r' (other x)) (place b1' r (other y)) /\
                                                       (r' = r \/ b1 r = Some (other x))).
      { clearbody b1 b1'. intros r [Br Lr]. destruct (b1 r) as [z |] eqn:Z.
        - destruct (Two x z) as [-> | ->]; [rewrite (G1' _ Z) in Lr; discriminate |].
          exists r0. split; [exact R0 |]. destruct R0 as [_ R0]. split; [split; intros d H; stones | now right].
        - exists r. split; [now split |]. split; [split; intros d H; stones | now left]. }
      assert (M1 : exists r, legal b1' r).
      { clearbody b1 b1'. destruct (IH r0 R0 y b1') as [F' | W]; [| now destruct F | exact (can_win_moves _ _ W)].
        split; intros d H; stones. }
      assert (M2 : forall r, legal b1' r -> ~ five (place b1' r (other y)) (other y)).
      { clearbody b1 b1'. intros r Lr F'. destruct (K r Lr) as (r' & L' & _ & [-> | S]).
        - apply (N r L'). revert F'. apply five_more. intros d H. stones.
        - apply F1. revert F'. apply five_more. intros d H. stones. }
      assert (M3 : forall r, legal b1' r -> can_win y (place b1' r (other y))).
      { clearbody b1 b1'. intros r Lr. destruct (K r Lr) as (r' & L' & G & _). destruct (IH r' L' y _ G) as [F' | W]; [| exact W].
        destruct F. revert F'. apply five_more. intros d H. stones. }
      exact (win_later y b' c (conj Bc E) M1 M2 M3).
Qed.

(* ---------- White cannot force a win ---------- *)
(* It cannot be that x, to move, can force a win and that his opponent can force a win against every move. *)
Lemma not_both x b : can_win x b ->
  ~ forall c, legal b c -> ~ five (place b c x) x /\ can_win (other x) (place b c x).
Proof.
  induction 1 as [b c L F | b c L R N _ IH]; intros O; destruct (O c L) as [A B]; [auto |].
  inversion B as [r Lr Fr | r Lr _ Nr Wr]; subst.
  - exact (N r Lr Fr).
  - apply (IH r Lr). intros d Ld. rewrite other_other in Nr, Wr. auto.
Qed.

Lemma centre_is_free : legal empty_board (5, 5).
Proof. split; [unfold on_board, size; cbn; lia | reflexivity]. Qed.

Lemma one_stone c x y : ~ five (place empty_board c x) y.
Proof.
  intros (a & d & D & H). destruct (H 0) as [_ H0]; [lia |]. destruct (H 1) as [_ H1]; [lia |]. unfold place, empty_board in H0, H1.
  destruct (same c (along a d 0)) eqn:R0; [| discriminate]. destruct (same c (along a d 1)) eqn:R1; [| discriminate].
  apply same_spec in R0, R1. pose proof (eq_trans (eq_sym R0) R1) as R. unfold along in R. injection R as Q1 Q2.
  unfold directions in D. cbn in D. destruct D as [<- | [<- | [<- | [<- | []]]]]; cbn in Q1, Q2; lia.
Qed.

Theorem white_cannot_win : ~ forall c, legal empty_board c -> can_win White (place empty_board c Black).
Proof.
  intros W. destruct (never_worse _ _ (W _ centre_is_free) Black empty_board) as [F | B].
  - split; intros d H; [stones; discriminate | discriminate].
  - destruct F as (c & d & _ & H). destruct (H 0) as [_ H0]; [lia | discriminate].
  - apply (not_both Black empty_board B). intros c L. split; [apply one_stone | exact (W c L)].
Qed.

(* ---------- one side can force a win, or the other side can hold ---------- *)
Lemma not_win_and_hold x b : can_win x b -> ~ holds (other x) b.
Proof.
  induction 1 as [b c L F | b c L R N _ IH]; intros [reply H1 H2 H3]; rewrite other_other in *.
  - exact (H1 c L F).
  - apply (IH (reply c) (H2 c L R)). apply H3; auto.
Qed.

Definition empties (b : board) : nat := length (filter (fun c => match b c with None => true | Some _ => false end) all_cells).
Lemma filter_less {A} (p q : A -> bool) l a :
  (forall c, q c = true -> p c = true) -> In a l -> p a = true -> q a = false -> (length (filter q l) < length (filter p l))%nat.
Proof.
  intros S I P Q.
  assert (Le : forall l, (length (filter q l) <= length (filter p l))%nat).
  { induction l0 as [| c l0 IH]; cbn; [lia |]. destruct (q c) eqn:E; [rewrite (S c E) | destruct (p c)]; cbn; lia. }
  induction l as [| c l IH]; [destruct I |]. cbn. destruct I as [-> | I].
  - rewrite P, Q. cbn. specialize (Le l). lia.
  - specialize (IH I). destruct (q c) eqn:E; [rewrite (S c E) | destruct (p c)]; cbn; lia.
Qed.
Lemma fewer b c x : legal b c -> (empties (place b c x) < empties b)%nat.
Proof.
  intros [B L]. apply (filter_less _ _ _ c); [| now apply all_cells_spec | now rewrite L | unfold place; now rewrite same_refl].
  intros d. unfold place. now destruct (same c d).
Qed.

Lemma decide x n : forall b, (empties b < n)%nat -> {can_win x b} + {holds (other x) b}.
Proof.
  induction n as [| n IH]; intros b M; [lia |].
  (* after the move c of x: a reply that saves the other side, or none does *)
  assert (answer : forall c, legal b c ->
    {r | In r all_cells /\ legal (place b c x) r /\ (five (place (place b c x) r (other x)) (other x) \/ holds (other x) (place (place b c x) r (other x)))} +
    {forall r, In r all_cells -> legal (place b c x) r ->
       ~ five (place (place b c x) r (other x)) (other x) /\ can_win x (place (place b c x) r (other x))}).
  { intros c L. apply search. intros r. destruct (legal_dec (place b c x) r) as [Lr | Lr]; [| right; tauto].
    destruct (five_dec (place (place b c x) r (other x)) (other x)) as [F | F]; [left; auto |].
    destruct (IH (place (place b c x) r (other x))) as [W | H]; [| right | left]; auto.
    pose proof (fewer _ _ x L). pose proof (fewer _ _ (other x) Lr). lia. }
  assert (moves : forall c, {exists r, legal (place b c x) r} + {~ exists r, legal (place b c x) r}).
  { intros c. destruct (search _ _ (legal_dec (place b c x)) all_cells) as [[r [_ L]] | H]; [left; now exists r | right].
    intros [r L]. exact (H r (all_cells_spec _ (proj1 L)) L). }
  set (good := fun c => legal b c /\ (five (place b c x) x \/ (exists r, legal (place b c x) r) /\
    forall r, legal (place b c x) r -> ~ five (place (place b c x) r (other x)) (other x) /\ can_win x (place (place b c x) r (other x)))).
  destruct (search good (fun c => ~ good c)) with (l := all_cells) as [[c [_ [L G]]] | A].
  - intros c. unfold good. destruct (legal_dec b c) as [L | L]; [| right; tauto].
    destruct (five_dec (place b c x) x) as [F | F]; [left; auto |].
    destruct (moves c) as [E | E]; [| right; tauto].
    destruct (answer c L) as [[r (_ & Lr & S)] | W].
    + right. intros [_ [F' | [_ H]]]; [auto |]. destruct (H r Lr) as [N C]. destruct S as [S | S]; [auto | exact (not_win_and_hold _ _ C S)].
    + left. split; auto. right. split; auto. intros r Lr. apply W; auto. apply all_cells_spec, Lr.
  - left. destruct G as [F | [E H]]; [now apply win_now with c | apply win_later with c; auto; intros r Lr; now apply H].
  - right. assert (B : forall c, legal b c -> ~ good c) by (intros c L; apply A, all_cells_spec, L).
    apply hold with (reply := fun c => match legal_dec b c with
      | left L => match answer c L with inleft (exist _ r _) => r | inright _ => c end | right _ => c end); rewrite other_other.
    + intros c L F. apply (B c L). split; auto.
    + intros c L E. destruct (legal_dec b c) as [L' | L']; [| tauto]. destruct (answer c L') as [[r (_ & Lr & _)] | W]; [exact Lr |].
      exfalso. apply (B c L). split; auto. right. split; auto. intros r Lr. apply W; auto. apply all_cells_spec, Lr.
    + intros c L E. destruct (legal_dec b c) as [L' | L']; [| tauto]. destruct (answer c L') as [[r (_ & Lr & S)] | W]; [tauto |].
      exfalso. apply (B c L). split; auto. right. split; auto. intros r Lr. apply W; auto. apply all_cells_spec, Lr.
Qed.

(* THEOREM. The game from the empty board is a win for Black or a draw: ... *)
(* ... Black can always force at least a draw, ... *)
Theorem black_holds : exists c, legal empty_board c /\ holds Black (place empty_board c Black).
Proof.
  destruct (search (fun c => legal empty_board c /\ holds Black (place empty_board c Black))
                   (fun c => legal empty_board c -> can_win White (place empty_board c Black))) with (l := all_cells) as [[c [_ H]] | H].
  - intros c. destruct (legal_dec empty_board c) as [L | L]; [| right; tauto].
    destruct (decide White _ (place empty_board c Black) (Nat.lt_succ_diag_r _)) as [W | W]; [right | left]; auto.
  - now exists c.
  - destruct white_cannot_win. intros c L. exact (H c (all_cells_spec _ (proj1 L)) L).
Qed.
(* ... and either Black can force a win, or White can force at least a draw, but not both. The same is true for every
   other board with Black to move. *)
Theorem win_or_draw b : (black_wins b /\ ~ holds White b) \/ (holds White b /\ ~ black_wins b).
Proof.
  destruct (decide Black _ b (Nat.lt_succ_diag_r _)) as [W | H]; [left | right]; (split; [now try apply black_wins_iff |]).
  - exact (not_win_and_hold _ _ W).
  - intros W. exact (not_win_and_hold _ _ (proj1 (black_wins_iff b) W) H).
Qed.

(* ---------- the two ways to say "Black can force a win" agree ---------- *)
(* If White can hold, every strategy s of Black fails: White's answers give a list of replies against which it does not win. *)
Lemma no_strategy b : holds White b -> forall s, exists w : nat -> cell, forall n,
  ~ ((forall m, (m < n)%nat -> playable s b (first w m) -> goes_on s b (first w m)) /\
     (playable s b (first w n) -> finishes s b (first w n))).
Proof.
  induction 1 as [b reply H1 H2 H3 IH]. intros s. cbn [other] in *.
  destruct (legal_dec b (s [])) as [L | L].
  - destruct (search _ _ (legal_dec (place b (s []) Black)) all_cells) as [[r0 [_ R0]] | E].
    + assert (R : exists r, legal (place b (s []) Black) r) by now exists r0.
      set (r := reply (s [])) in *. pose proof (H2 (s []) L R : legal (place b (s []) Black) r) as Lr.
      destruct (five_dec (place (place b (s []) Black) r White) White) as [F | F].
      * exists (fun _ => r). intros [| n] [G Z]; [exact (H1 _ L (proj2 (Z I))) |].
        destruct (G O) as (_ & _ & N); [lia | exact I | exact (N r Lr F)].
      * destruct (IH (s []) L R F (fun more => s (r :: more))) as [w Hw].
        exists (fun k => match k with O => r | S k => w k end). intros [| n] [G Z]; [exact (H1 _ L (proj2 (Z I))) |].
        apply (Hw n). split.
        -- intros m M P. specialize (G (S m)). rewrite first_S in G. apply G; [lia | exact (conj Lr P)].
        -- intros P. rewrite first_S in Z. exact (Z (conj Lr P)).
    + exists (fun _ => (0, 0)). intros [| n] [G Z]; [exact (H1 _ L (proj2 (Z I))) |].
      destruct (G O) as (_ & [r Lr] & _); [lia | exact I | exact (E r (all_cells_spec _ (proj1 Lr)) Lr)].
  - exists (fun _ => (0, 0)). intros [| n] [G Z]; [exact (L (proj1 (Z I))) |].
    destruct (G O) as [L' _]; [lia | exact I | exact (L L')].
Qed.
Theorem strategy_iff b : black_wins b <-> exists s, winning_strategy s b.
Proof.
  split; [apply black_wins_strategy |]. intros [s Hs]. destruct (win_or_draw b) as [[W _] | [H _]]; [exact W |]. exfalso.
  destruct (no_strategy b H s) as [w Hw]. destruct (Hs w) as [n Hn]. exact (Hw n Hn).
Qed.

Print Assumptions white_cannot_win.
Print Assumptions black_holds.
Print Assumptions win_or_draw.
Print Assumptions strategy_iff.
