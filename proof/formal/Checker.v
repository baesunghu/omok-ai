(* The checker, and the proof that it is right.

   [visit] plays out Black's strategy against every reply. Black's moves come from a list prepared by the prover (they
   are only suggestions); replies that lose to a series of fours are recognised by [replay]; positions that have been
   shown to be won are remembered. [visit_sound]: if visit accepts, then Black can force a win. *)
From Coq Require Import ZArith List Bool Lia Uint63 PArray.
Require Import Game Bits.
Import ListNotations.
Open Scope uint63_scope.
Open Scope array_scope.

(* ========== the programs ========== *)

(* Cells with which a side completes a row out of l. The side's stones are s, given by their complement n = s xor ones;
   o are the other side's stones. Result 255: none, 254: at least two different cells, otherwise the only one. *)
Fixpoint holes (l : list win) (n0 n1 o0 o1 acc : int) : int :=
  match l with
  | [] => acc
  | (w0, w1) :: r =>
    if (w0 land o0) lor (w1 land o1) =? 0 then
      let h := one (w0 land n0) (w1 land n1) in
      if h =? 255 then holes r n0 n1 o0 o1 acc
      else if (acc =? 255) || (acc =? h) then holes r n0 n1 o0 o1 h
      else 254
    else holes r n0 n1 o0 o1 acc
  end.
Definition holes_at (x s0 s1 o0 o1 : int) : int := holes through.[x] (s0 lxor ones) (s1 lxor ones) o0 o1 255.

(* Black, to move, plays the moves of line one after the other. Each has to make a four, which White has to stop.
   true: he gets two fours at once. must: the cell where White threatens to complete five, 255 if there is none. *)
Fixpoint replay (line : list int) (a0 a1 d0 d1 must : int) : bool :=
  match line with
  | [] => false
  | x :: rest =>
    if (x <? cells) && negb (mem a0 a1 x) && negb (mem d0 d1 x) && ((must =? 255) || (must =? x)) then
      let b0 := a0 lor mask0 x in let b1 := a1 lor mask1 x in
      let h := holes_at x b0 b1 d0 d1 in
      if h =? 254 then true
      else if h =? 255 then false
      else
        let e0 := d0 lor mask0 h in let e1 := d1 lor mask1 h in
        let mu := holes_at h e0 e1 b0 b1 in
        if mu =? 254 then false else replay rest b0 b1 e0 e1 mu
    else false
  end.

(* ---------- search for such a line; its result goes through replay, so nothing about it has to be proved ---------- *)
(* the two cells of a set of two cells, as 1 + x + 128 h; 0 if it has not exactly two cells *)
Definition two (y0 y1 : int) : int :=
  if y1 =? 0 then
    if y0 =? 0 then 0 else
    let i := tail0 y0 in let r := y0 lxor (1 << i) in
    if r =? 0 then 0 else let j := tail0 r in if r =? 1 << j then 1 + i + 128 * j else 0
  else
    let j := tail0 y1 in let r := y1 lxor (1 << j) in
    if y0 =? 0 then
      if r =? 0 then 0 else let k := tail0 r in if r =? 1 << k then 1 + (j + 63) + 128 * (k + 63) else 0
    else if r =? 0 then let i := tail0 y0 in if y0 =? 1 << i then 1 + i + 128 * (j + 63) else 0 else 0.
(* rows out of l where Black has three stones and White none *)
Fixpoint threes (l : list win) (n0 n1 d0 d1 : int) : list win :=
  match l with
  | [] => []
  | (w0, w1) :: r =>
    if (w0 land d0) lor (w1 land d1) =? 0 then
      if two (w0 land n0) (w1 land n1) =? 0 then threes r n0 n1 d0 d1 else (w0, w1) :: threes r n0 n1 d0 d1
    else threes r n0 n1 d0 d1
  end.
(* rows through a new black stone that makes a four with hole h: None if there is a second four, else the new threes *)
Fixpoint scan (l : list win) (n0 n1 d0 d1 h : int) : option (list win) :=
  match l with
  | [] => Some []
  | (w0, w1) :: r =>
    if (w0 land d0) lor (w1 land d1) =? 0 then
      let y0 := w0 land n0 in let y1 := w1 land n1 in
      let z := one y0 y1 in
      if z =? 255 then
        if two y0 y1 =? 0 then scan r n0 n1 d0 d1 h
        else match scan r n0 n1 d0 d1 h with None => None | Some l => Some ((w0, w1) :: l) end
      else if z =? h then scan r n0 n1 d0 d1 h else None
    else scan r n0 n1 d0 d1 h
  end.
Inductive plan := Now (x : int) | Later (l : list (int * int * list win)).
Definition try (a0 a1 d0 d1 must x h : int) : plan :=
  if (must =? 255) || (must =? x) then
    match scan through.[x] ((a0 lor mask0 x) lxor ones) ((a1 lor mask1 x) lxor ones) d0 d1 h with
    | None => Now x
    | Some l => Later [(x, h, l)]
    end
  else Later [].
Fixpoint plans (l : list win) (a0 a1 n0 n1 d0 d1 must : int) : plan :=
  match l with
  | [] => Later []
  | (w0, w1) :: r =>
    if (w0 land d0) lor (w1 land d1) =? 0 then
      let t := two (w0 land n0) (w1 land n1) in
      if t =? 0 then plans r a0 a1 n0 n1 d0 d1 must
      else
        let x := (t - 1) land 127 in let h := (t - 1) >> 7 in
        match try a0 a1 d0 d1 must x h with
        | Now y => Now y
        | Later p => match try a0 a1 d0 d1 must h x with
          | Now y => Now y
          | Later q => match plans r a0 a1 n0 n1 d0 d1 must with Now y => Now y | Later s => Later (p ++ q ++ s) end
          end
        end
    else plans r a0 a1 n0 n1 d0 d1 must
  end.
Definition finder := int -> int -> int -> int -> int -> int -> list win -> list int * int.
Fixpoint try_all (rec : finder) (ps : list (int * int * list win)) (n a0 a1 d0 d1 : int) (l : list win) : list int * int :=
  match ps with
  | [] => ([], n)
  | (x, h, l2) :: ps =>
    let b0 := a0 lor mask0 x in let b1 := a1 lor mask1 x in
    let e0 := d0 lor mask0 h in let e1 := d1 lor mask1 h in
    let mu := holes_at h e0 e1 b0 b1 in
    if mu =? 254 then try_all rec ps n a0 a1 d0 d1 l
    else let (line, n) := rec n b0 b1 e0 e1 mu (l2 ++ l) in
      match line with [] => try_all rec ps n a0 a1 d0 d1 l | _ => (x :: line, n) end
  end.
(* f: depth, n: number of positions that may still be looked at, l: rows with three black stones *)
Fixpoint find (f : nat) (n a0 a1 d0 d1 must : int) (l : list win) : list int * int :=
  match f with
  | O => ([], n)
  | S f =>
    if n =? 0 then ([], 0) else
    match plans l a0 a1 (a0 lxor ones) (a1 lxor ones) d0 d1 must with
    | Now x => ([x], n - 1)
    | Later ps => try_all (find f) ps (n - 1) a0 a1 d0 d1 l
    end
  end.

(* ---------- the main program ---------- *)
Definition entry := (int * int * int * int)%type.
(* won: a hash table of positions (Black to move) that have been shown to be won; next: how many suggestions are used up *)
Record state := State { won : array (list entry); next : int }.
Definition hash (a0 a1 d0 d1 : int) : int :=
  ((((a0 * 5871781006564002453 + a1) * 7046029254386353131 + d0) * 4354685564936845355 + d1) * 6385214778229236797) >> 45.
Definition is (a0 a1 d0 d1 : int) (e : entry) : bool :=
  match e with (x0, x1, y0, y1) => (x0 =? a0) && (d0 =? y0) && (x1 =? a1) && (d1 =? y1) end.
Definition known (st : state) (a0 a1 d0 d1 : int) : bool := existsb (is a0 a1 d0 d1) (won st).[hash a0 a1 d0 d1].
Definition add (st : state) (a0 a1 d0 d1 : int) : state :=
  let h := hash a0 a1 d0 d1 in State (won st).[h <- (a0, a1, d0, d1) :: (won st).[h]] (next st).

Definition numbers : list int := Eval vm_compute in upto 121.
Definition budget : int := 200.
Definition keep : nat := 3.

(* the first of the lines that works, moved to the front *)
Fixpoint use (before lines : list (list int)) (b0 b1 e0 e1 mu : int) : option (list (list int)) :=
  match lines with
  | [] => None
  | l :: r => if replay l b0 b1 e0 e1 mu then Some (l :: rev_append before r) else use (l :: before) r b0 b1 e0 e1 mu
  end.

Definition visitor := int -> int -> int -> int -> int -> state -> option state.
(* White answers (b, d) with c. l: rows with three black stones; lines: series of fours that worked against other replies *)
Definition reply (rec : visitor) (b0 b1 d0 d1 c : int) (l : list win) (lines : list (list int)) (st : state) : option (list (list int) * state) :=
  let e0 := d0 lor mask0 c in let e1 := d1 lor mask1 c in
  if known st b0 b1 e0 e1 then Some (lines, st) else
  let mu := holes_at c e0 e1 b0 b1 in
  if mu =? 254 then None else
  match use [] lines b0 b1 e0 e1 mu with
  | Some lines => Some (lines, st)
  | None =>
    let (line, _) := find 40 budget b0 b1 e0 e1 mu l in
    if replay line b0 b1 e0 e1 mu then Some (firstn keep (line :: lines), st)
    else match rec b0 b1 e0 e1 mu st with Some st => Some (lines, st) | None => None end
  end.
Fixpoint replies (rec : visitor) (b0 b1 d0 d1 : int) (l : list win) (cs : list int) (lines : list (list int)) (st : state) : option state :=
  match cs with
  | [] => Some st
  | c :: cs =>
    if mem b0 b1 c || mem d0 d1 c then replies rec b0 b1 d0 d1 l cs lines st
    else match reply rec b0 b1 d0 d1 c l lines st with
      | Some (lines, st) => replies rec b0 b1 d0 d1 l cs lines st
      | None => None
      end
  end.

Section Suggestions.
  Variable moves : array int.                       (* eight moves of seven bits in each number *)
  Definition suggestion (st : state) : int := (moves.[next st >> 3] >> ((next st land 7) * 7)) land 127.

  (* Black to move in (a, d); must as in replay. f bounds the number of rounds. *)
  Fixpoint visit (f : nat) (a0 a1 d0 d1 must : int) (st : state) : option state :=
    match f with
    | O => None
    | S f =>
      let m := suggestion st in
      let st := State (won st) (next st + 1) in
      if (m <? cells) && negb (mem a0 a1 m) && negb (mem d0 d1 m) && ((must =? 255) || (must =? m)) then
        let b0 := a0 lor mask0 m in let b1 := a1 lor mask1 m in
        let h := holes_at m b0 b1 d0 d1 in
        if h =? 254 then Some (add st a0 a1 d0 d1) else
        let l := threes wins (b0 lxor ones) (b1 lxor ones) d0 d1 in
        let after :=
          if h =? 255 then
            if forallb (fun c => mem b0 b1 c || mem d0 d1 c) numbers then None     (* full board *)
            else replies (visit f) b0 b1 d0 d1 l numbers [] st
          else match reply (visit f) b0 b1 d0 d1 h l [] st with Some (_, st) => Some st | None => None end in
        match after with Some st => Some (add st a0 a1 d0 d1) | None => None end
      else None
    end.
End Suggestions.

(* ========== the proof ========== *)

(* the row w lacks only the cell h to be full of stones s, and has no stone o *)
Definition hole (w : win) (s0 s1 o0 o1 h : int) : Prop :=
  cell_no h /\ mem (fst w) (snd w) h = true /\ mem s0 s1 h = false /\
  forall i, cell_no i -> mem (fst w) (snd w) i = true -> mem o0 o1 i = false /\ (mem s0 s1 i = true \/ i = h).

Lemma lor_zero x y : x lor y = 0 -> x = 0 /\ y = 0.
Proof.
  intros H. split; apply bit_ext; intros i; rewrite bit_0; pose proof (lor_spec x y i) as K; rewrite H, bit_0 in K;
    destruct (bit x i), (bit y i); cbn in K; congruence.
Qed.
Lemma differ : (254 : int) <> 255. Proof. now apply eqb_false_spec. Qed.
Lemma cell_not_255 h : cell_no h -> h <> 255. Proof. intros H ->. vm_compute in H. discriminate. Qed.
Lemma cell_not_254 h : cell_no h -> h <> 254. Proof. intros H ->. vm_compute in H. discriminate. Qed.

Lemma one_hole w s0 s1 o0 o1 : (fst w land o0) lor (snd w land o1) = 0 ->
  cell_no (one (fst w land (s0 lxor ones)) (snd w land (s1 lxor ones))) ->
  hole w s0 s1 o0 o1 (one (fst w land (s0 lxor ones)) (snd w land (s1 lxor ones))).
Proof.
  intros O H. set (h := one _ _) in *. pose proof (one_sound _ _ H) as [E0 E1]. fold h in E0, E1.
  assert (M : forall i, cell_no i -> mem (fst w) (snd w) i && negb (mem s0 s1 i) = (i =? h)).
  { intros i I. rewrite <- mem_not, <- mem_and, E0, E1 by auto. now apply mem_mask. }
  apply lor_zero in O. destruct O as [O0 O1]. pose proof (M h H) as Mh. rewrite eqb_refl in Mh. apply andb_true_iff in Mh.
  destruct Mh as [Mw Ms]. apply negb_true_iff in Ms. repeat split; auto.
  - intros. pose proof (mem_and (fst w) (snd w) o0 o1 i) as K. rewrite O0, O1, mem_zero, H1 in K. cbn in K. auto.
  - specialize (M i H0). rewrite H1 in M. cbn in M. destruct (mem s0 s1 i); [now left | right]. cbn in M. symmetry in M. now apply eqb_correct.
Qed.
Lemma hole_one w s0 s1 o0 o1 h : In w wins -> hole w s0 s1 o0 o1 h ->
  (fst w land o0) lor (snd w land o1) = 0 /\ one (fst w land (s0 lxor ones)) (snd w land (s1 lxor ones)) = h.
Proof.
  intros W (H & Hw & Hs & A). pose proof (wins_clean w W) as C. split.
  - destruct (words_ext (fst w land o0) (snd w land o1) 0 0) as [E0 E1]; [now apply clean_and | intros i _; apply bit_0 | |].
    + intros i I. rewrite mem_and, mem_zero. destruct (mem (fst w) (snd w) i) eqn:E; auto. cbn. now apply A.
    + rewrite E0, E1. apply lor0.
  - destruct (words_ext (fst w land (s0 lxor ones)) (snd w land (s1 lxor ones)) (mask0 h) (mask1 h)) as [E0 E1];
      [now apply clean_and | now apply clean_mask | |].
    + intros i I. rewrite mem_and, mem_not, mem_mask by auto. destruct (i =? h) eqn:E.
      * apply eqb_correct in E. subst i. now rewrite Hw, Hs.
      * destruct (mem (fst w) (snd w) i) eqn:Ew; auto. destruct (A i I Ew) as [_ [-> | ->]]; auto. now rewrite eqb_refl in E.
    + rewrite E0, E1. now apply one_complete.
Qed.

Lemma one_range y0 y1 : one y0 y1 <> 255 -> cell_no (one y0 y1).
Proof.
  unfold one. destruct (y1 =? 0), (y0 =? 0); try congruence.
  - destruct ((y0 =? 1 << tail0 y0) && (tail0 y0 <? 63)) eqn:E; [| congruence]. intros _. apply andb_true_iff in E. destruct E as [_ E].
    apply ltb_spec in E. apply ltb_spec. change (to_Z 63) with 63%Z in E. change (to_Z cells) with 121%Z. lia.
  - destruct ((y1 =? 1 << tail0 y1) && (tail0 y1 <? 58)) eqn:E; [| congruence]. intros _. apply andb_true_iff in E. destruct E as [_ E].
    revert E. generalize (tail0 y1). intros i E. apply (below 58 (fun i => i + 63 <? cells)); auto; now vm_compute.
Qed.

Section Holes.
  Variables s0 s1 o0 o1 : int.
  Let H (w : win) (h : int) := hole w s0 s1 o0 o1 h.
  Lemma holes_spec l : (forall w, In w l -> In w wins) -> forall acc, acc = 255 \/ cell_no acc ->
    let r := holes l (s0 lxor ones) (s1 lxor ones) o0 o1 acc in
    let from h := (h = acc /\ acc <> 255) \/ exists w, In w l /\ H w h in
    (r = 254 /\ exists h1 h2, h1 <> h2 /\ from h1 /\ from h2) \/
    ((r = 255 \/ cell_no r /\ from r) /\ (acc <> 255 -> r = acc) /\ forall w h, In w l -> H w h -> h = r).
  Proof.
    induction l as [| [w0 w1] l IH]; intros W acc A; cbn [holes].
    - right. split; [| split; [auto | intros w h []]]. destruct (eqb_spec acc 255) as [E1 E2]. destruct (acc =? 255) eqn:E.
      + left. auto. + right. destruct A as [-> | A]; [discriminate |]. split; auto. left. split; auto. now apply cell_not_255.
    - assert (Wl : forall w, In w l -> In w wins) by (intros; apply W; now right).
      assert (Ww : In (w0, w1) wins) by (apply W; now left).
      assert (Skip : (forall h, ~ H (w0, w1) h) ->
        let r := holes l (s0 lxor ones) (s1 lxor ones) o0 o1 acc in
        let from h := (h = acc /\ acc <> 255) \/ exists w, In w ((w0, w1) :: l) /\ H w h in
        (r = 254 /\ exists h1 h2, h1 <> h2 /\ from h1 /\ from h2) \/
        ((r = 255 \/ cell_no r /\ from r) /\ (acc <> 255 -> r = acc) /\ forall w h, In w ((w0, w1) :: l) -> H w h -> h = r)).
      { intros N. specialize (IH Wl acc A). cbn zeta in *.
        assert (Up : forall h, (h = acc /\ acc <> 255) \/ (exists w, In w l /\ H w h) -> (h = acc /\ acc <> 255) \/ exists w, In w ((w0, w1) :: l) /\ H w h).
        { intros h [K | (w & K1 & K2)]; [now left | right; exists w; split; [now right | auto]]. }
        destruct IH as [(E & h1 & h2 & D & F1 & F2) | (R & Q & All)].
        - left. split; auto. exists h1, h2. auto.
        - right. split; [| split; auto].
          + destruct R as [R | [R1 R2]]; [now left | right; auto].
          + intros w h [<- | I] K; [now apply N in K | now apply (All w h)]. }
      destruct ((w0 land o0) lor (w1 land o1) =? 0) eqn:O.
      2: { apply Skip. intros h K. destruct (hole_one _ _ _ _ _ _ Ww K) as [K1 _]. cbn [fst snd] in K1. rewrite K1 in O. discriminate. }
      apply eqb_correct in O. set (h := one (w0 land (s0 lxor ones)) (w1 land (s1 lxor ones))) in *.
      destruct (h =? 255) eqn:E.
      { apply Skip. intros k K. destruct (hole_one _ _ _ _ _ _ Ww K) as [_ K1]. cbn [fst snd] in K1. fold h in K1.
        apply eqb_correct in E. destruct K as [K _]. apply cell_not_255 in K. congruence. }
      assert (Hc : cell_no h) by (apply one_range; fold h; intros K; rewrite K in E; discriminate).
      assert (Hh : H (w0, w1) h) by (apply (one_hole (w0, w1)); auto).
      assert (Hu : forall k, H (w0, w1) k -> k = h).
      { intros k K. destruct (hole_one _ _ _ _ _ _ Ww K) as [_ K1]. symmetry. exact K1. }
      destruct ((acc =? 255) || (acc =? h)) eqn:E2.
      + specialize (IH Wl h (or_intror Hc)). cbn zeta in *.
        assert (Up : forall k, (k = h /\ h <> 255) \/ (exists w, In w l /\ H w k) -> (k = acc /\ acc <> 255) \/ exists w, In w ((w0, w1) :: l) /\ H w k).
        { intros k [[-> _] | (w & K1 & K2)]; right; [exists (w0, w1) | exists w]; split; auto; [now left | now right]. }
        destruct IH as [(R & h1 & h2 & D & F1 & F2) | (R & Q & All)].
        * left. split; auto. exists h1, h2. auto.
        * right. pose proof (Q (cell_not_255 _ Hc)) as Rh. split; [| split].
          -- destruct R as [R | [R1 R2]]; [now left | right; auto].
          -- intros N. rewrite Rh. apply orb_true_iff in E2. destruct E2 as [E2 | E2]; apply eqb_correct in E2; congruence.
          -- intros w k [<- | I] K; [rewrite Rh; now apply Hu | now apply (All w k)].
      + left. split; auto. apply orb_false_iff in E2. destruct E2 as [E2 E3]. exists acc, h. split; [now apply eqb_false_spec |]. split.
        * left. split; auto. now apply eqb_false_spec.
        * right. exists (w0, w1). split; [now left | auto].
  Qed.
End Holes.

Lemma holes_at_spec x s0 s1 o0 o1 : cell_no x ->
  let r := holes_at x s0 s1 o0 o1 in
  let from w h := In w wins /\ mem (fst w) (snd w) x = true /\ hole w s0 s1 o0 o1 h in
  (r = 254 /\ exists w1 w2 h1 h2, h1 <> h2 /\ from w1 h1 /\ from w2 h2) \/
  ((r = 255 \/ cell_no r /\ exists w, from w r) /\ forall w h, from w h -> h = r).
Proof.
  intros X. cbn zeta. unfold holes_at.
  destruct (holes_spec s0 s1 o0 o1 through.[x] (fun w I => proj1 (proj1 (through_in x w X) I)) 255 (or_introl eq_refl)) as [(R & h1 & h2 & D & F1 & F2) | (R & _ & A)].
  - left. split; auto. destruct F1 as [[_ F1] | (w1 & I1 & H1)]; [congruence |]. destruct F2 as [[_ F2] | (w2 & I2 & H2)]; [congruence |].
    exists w1, w2, h1, h2. split; auto. apply through_in in I1, I2; auto. tauto.
  - right. split.
    + destruct R as [R | [R1 [[_ R2] | (w & I & K)]]]; [now left | congruence |]. right. split; auto. exists w. apply through_in in I; auto. tauto.
    + intros w h (I & J & K). apply (A w h); auto. apply through_in; auto.
Qed.

(* ---------- positions ---------- *)
(* what is known when Black is to move: no cell has two stones, White has no five, and only the cell must completes one *)
Record good (a0 a1 d0 d1 must : int) : Prop := Good {
  apart : forall i, cell_no i -> mem a0 a1 i = true -> mem d0 d1 i = false;
  no_five : forall w, In w wins -> ~ (forall i, cell_no i -> mem (fst w) (snd w) i = true -> mem d0 d1 i = true);
  only : forall w h, In w wins -> hole w d0 d1 a0 a1 h -> h = must }.

Section Step.
  (* Black plays x in (a, d) *)
  Variables a0 a1 d0 d1 must x : int.
  Hypothesis G : good a0 a1 d0 d1 must.
  Hypothesis X : cell_no x.
  Hypothesis Xa : mem a0 a1 x = false.
  Hypothesis Xd : mem d0 d1 x = false.
  Hypothesis Xm : must = 255 \/ must = x.
  Let b0 := a0 lor mask0 x.
  Let b1 := a1 lor mask1 x.
  Definition free (r : int) : Prop := cell_no r /\ mem b0 b1 r = false /\ mem d0 d1 r = false.

  Lemma in_b i : cell_no i -> mem b0 b1 i = mem a0 a1 i || (i =? x).
  Proof. intros I. now apply mem_put. Qed.
  Lemma x_in_b : mem b0 b1 x = true. Proof. rewrite in_b by auto. now rewrite eqb_refl, orb_true_r. Qed.
  Lemma b_apart i : cell_no i -> mem b0 b1 i = true -> mem d0 d1 i = false.
  Proof.
    intros I H. rewrite in_b in H by auto. apply orb_true_iff in H. destruct H as [H | H]; [now apply (apart _ _ _ _ _ G) |].
    apply eqb_correct in H. now subst.
  Qed.

  (* no reply gives White five in a row *)
  Lemma no_white_five r : free r -> ~ five (abs b0 b1 (d0 lor mask0 r) (d1 lor mask1 r)) White.
  Proof.
    intros (R & Rb & Rd) F. apply white_five in F. destruct F as (w & W & F).
    assert (Q : forall i, cell_no i -> mem (fst w) (snd w) i = true -> mem d0 d1 i = true \/ i = r).
    { intros i I M. destruct (F i I M) as [_ K]. rewrite mem_put in K by auto. apply orb_true_iff in K.
      destruct K as [K | K]; [now left | right; now apply eqb_correct]. }
    destruct (mem (fst w) (snd w) r) eqn:Mr.
    - assert (K : r = must).
      { apply (only _ _ _ _ _ G w r W). repeat split; auto. destruct (F i) as [K _]; auto. rewrite in_b in K by auto. now apply orb_false_iff in K. }
      destruct Xm as [E | E]; subst r; rewrite E in *; [now vm_compute in R | rewrite x_in_b in Rb; discriminate].
    - apply (no_five _ _ _ _ _ G w W). intros i I M. destruct (Q i I M) as [K | ->]; [auto | congruence].
  Qed.

  (* the position after a reply that does not make two fours *)
  Lemma good_next r : free r -> holes_at r (d0 lor mask0 r) (d1 lor mask1 r) b0 b1 <> 254 ->
    good b0 b1 (d0 lor mask0 r) (d1 lor mask1 r) (holes_at r (d0 lor mask0 r) (d1 lor mask1 r) b0 b1).
  Proof.
    intros Fr N. pose proof Fr as (R & Rb & Rd). split.
    - intros i I M. rewrite mem_put by auto. rewrite (b_apart i I M). cbn. destruct (i =? r) eqn:E; auto. apply eqb_correct in E. congruence.
    - intros w W H. apply (no_white_five r Fr). pose proof (wins_out w W) as (c & d & D & B & ->). exists c, d. split; auto. intros k K. split; auto.
      pose proof (number_cell _ (B k K)) as I.
      assert (M : mem (fst (row c d)) (snd (row c d)) (number (along c d k)) = true) by (apply mem_row; auto; now exists k).
      unfold abs. rewrite (proj2 (on_boardb_spec _) (B k K)). specialize (H _ I M). rewrite H.
      destruct (mem b0 b1 (number (along c d k))) eqn:E; auto. pose proof (b_apart _ I E) as E2. rewrite mem_put, E2 in H by auto. cbn in H.
      apply eqb_correct in H. rewrite H in E. congruence.
    - intros w h W H. destruct (mem (fst w) (snd w) r) eqn:Mr.
      + destruct (holes_at_spec r (d0 lor mask0 r) (d1 lor mask1 r) b0 b1 R) as [[K _] | [_ K]]; [contradiction |]. apply (K w h). auto.
      + (* the four was there before: Black has just stopped it *)
        destruct H as (Hc & Hw & Hs & A). exfalso.
        assert (K : h = must).
        { apply (only _ _ _ _ _ G w h W). split; [auto | split; [auto | split]].
          - rewrite mem_put in Hs by auto. now apply orb_false_iff in Hs.
          - intros i I M. destruct (A i I M) as [K1 K2]. split.
            + rewrite in_b in K1 by auto. now apply orb_false_iff in K1.
            + destruct K2 as [K2 | K2]; [| now right]. rewrite mem_put in K2 by auto. apply orb_true_iff in K2.
              destruct K2 as [K2 | K2]; [now left |]. apply eqb_correct in K2. congruence. }
        destruct Xm as [E | E]; rewrite E in K; subst h; [now vm_compute in Hc |]. destruct (A x X Hw) as [K _]. rewrite x_in_b in K. discriminate.
  Qed.

  (* Black wins if he wins after every reply *)
  Lemma step : (exists r, free r) -> (forall r, free r -> black_wins (abs b0 b1 (d0 lor mask0 r) (d1 lor mask1 r))) ->
    black_wins (abs a0 a1 d0 d1).
  Proof.
    intros [r0 (R0 & R0b & R0d)] H. pose proof (cell_of_board x X) as Xb. pose proof (number_cell_of x X) as Xn.
    assert (E : forall c, place (abs a0 a1 d0 d1) (cell_of x) Black c = abs b0 b1 d0 d1 c).
    { intros c. rewrite put_black by auto. now rewrite Xn. }
    assert (L : forall r, legal (place (abs a0 a1 d0 d1) (cell_of x) Black) r -> free (number r)).
    { intros r K. apply (legal_ext _ _ _ E) in K. apply abs_legal in K. destruct K as (K1 & K2 & K3). split; auto. now apply number_cell. }
    assert (E2 : forall r, legal (place (abs a0 a1 d0 d1) (cell_of x) Black) r -> forall c,
      place (place (abs a0 a1 d0 d1) (cell_of x) Black) r White c = abs b0 b1 (d0 lor mask0 (number r)) (d1 lor mask1 (number r)) c).
    { intros r K c. rewrite (place_ext _ _ r White E). apply put_white; [now destruct K | now apply L]. }
    apply wins_later with (cell_of x).
    - apply abs_legal. rewrite Xn. auto.
    - exists (cell_of r0). apply (legal_ext (abs b0 b1 d0 d1)); [intros c; now rewrite E |]. apply abs_legal.
      rewrite number_cell_of by auto. split; [now apply cell_of_board | auto].
    - intros r K F. apply (no_white_five (number r) (L r K)). now apply (five_ext _ _ White (E2 r K)).
    - intros r K. apply (black_wins_ext _ (H _ (L r K))). intros c. now rewrite E2.
  Qed.

  (* a four with hole h wins against every reply except h *)
  Lemma four w h r : In w wins -> hole w b0 b1 d0 d1 h -> free r -> r <> h -> black_wins (abs b0 b1 (d0 lor mask0 r) (d1 lor mask1 r)).
  Proof.
    intros W (H & Hw & Hs & A) (R & Rb & Rd) N. pose proof (cell_of_board h H) as Hb. pose proof (number_cell_of h H) as Hn.
    apply wins_now with (cell_of h).
    - apply abs_legal. rewrite Hn. split; [auto | split; [auto |]]. rewrite mem_put by auto. destruct (A h H Hw) as [-> _]. cbn.
      apply eqb_false_spec. auto.
    - apply (five_ext (abs (b0 lor mask0 h) (b1 lor mask1 h) (d0 lor mask0 r) (d1 lor mask1 r)));
        [intros c; rewrite put_black by auto; now rewrite Hn |].
      apply (black_five _ _ _ _ w W). intros i I M. rewrite mem_put by auto. destruct (A i I M) as [_ [-> | ->]]; auto. rewrite eqb_refl. apply orb_true_r.
  Qed.
  Lemma hole_free w h : hole w b0 b1 d0 d1 h -> free h.
  Proof. intros (H & Hw & Hs & A). repeat split; auto. now apply A. Qed.
  Lemma double : holes_at x b0 b1 d0 d1 = 254 -> black_wins (abs a0 a1 d0 d1).
  Proof.
    intros E. destruct (holes_at_spec x b0 b1 d0 d1 X) as [(_ & w1 & w2 & h1 & h2 & N & (W1 & _ & H1) & (W2 & _ & H2)) | [[K | [K _]] _]].
    - apply step; [exists h1; now apply (hole_free w1) |]. intros r R. destruct (r =? h1) eqn:Q.
      + apply eqb_correct in Q. subst r. now apply (four w2 h2).
      + apply (four w1 h1); auto. now apply eqb_false_spec.
    - rewrite E in K. now apply differ in K.
    - rewrite E in K. now vm_compute in K.
  Qed.
  Lemma single h : holes_at x b0 b1 d0 d1 = h -> h <> 254 -> h <> 255 ->
    free h /\ (black_wins (abs b0 b1 (d0 lor mask0 h) (d1 lor mask1 h)) -> black_wins (abs a0 a1 d0 d1)).
  Proof.
    intros E N4 N5. destruct (holes_at_spec x b0 b1 d0 d1 X) as [[K _] | [[K | [K (w & W & _ & H)]] _]]; try congruence. rewrite E in *.
    split; [now apply (hole_free w) |]. intros Q. apply step; [exists h; now apply (hole_free w) |]. intros r R. destruct (r =? h) eqn:Z.
    - apply eqb_correct in Z. now subst.
    - apply (four w h); auto. now apply eqb_false_spec.
  Qed.
End Step.

Lemma move_test x a0 a1 d0 d1 must : (x <? cells) && negb (mem a0 a1 x) && negb (mem d0 d1 x) && ((must =? 255) || (must =? x)) = true ->
  cell_no x /\ mem a0 a1 x = false /\ mem d0 d1 x = false /\ (must = 255 \/ must = x).
Proof.
  rewrite !andb_true_iff, !negb_true_iff, orb_true_iff. intros [[[H1 H2] H3] [H4 | H4]]; apply eqb_correct in H4; auto.
Qed.

Theorem replay_sound line : forall a0 a1 d0 d1 must, good a0 a1 d0 d1 must -> replay line a0 a1 d0 d1 must = true -> black_wins (abs a0 a1 d0 d1).
Proof.
  induction line as [| x rest IH]; intros a0 a1 d0 d1 must G H; cbn [replay] in H; [discriminate |].
  destruct ((x <? cells) && _ && _ && _) eqn:T; [| discriminate]. apply move_test in T. destruct T as (X & Xa & Xd & Xm).
  destruct (holes_at x _ _ d0 d1 =? 254) eqn:E4; [apply eqb_correct in E4; now apply (double a0 a1 d0 d1 must x) |].
  destruct (holes_at x _ _ d0 d1 =? 255) eqn:E5; [discriminate |]. apply eqb_false_spec in E4, E5.
  destruct (single a0 a1 d0 d1 must x G X Xa Xd Xm _ eq_refl E4 E5) as [F K]. set (h := holes_at x _ _ d0 d1) in *.
  destruct (holes_at h _ _ _ _ =? 254) eqn:E6; [discriminate |]. apply eqb_false_spec in E6.
  apply K. apply (IH _ _ _ _ _ (good_next a0 a1 d0 d1 must x G X Xa Xd Xm h F E6) H).
Qed.

(* ---------- the table of won positions ---------- *)
Definition inv (st : state) : Prop := forall i, Forall (fun e => match e with (a0, a1, d0, d1) => black_wins (abs a0 a1 d0 d1) end) (won st).[i].
Lemma known_sound st a0 a1 d0 d1 : inv st -> known st a0 a1 d0 d1 = true -> black_wins (abs a0 a1 d0 d1).
Proof.
  intros I H. apply existsb_exists in H. destruct H as ([[[x0 x1] y0] y1] & H & E). unfold is in E. rewrite !andb_true_iff in E.
  destruct E as [[[E1 E2] E3] E4]. apply eqb_correct in E1, E2, E3, E4. subst x0 x1 y0 y1. pose proof (I (hash a0 a1 d0 d1)) as K. rewrite Forall_forall in K. apply (K _ H).
Qed.
Lemma add_inv st a0 a1 d0 d1 : inv st -> black_wins (abs a0 a1 d0 d1) -> inv (add st a0 a1 d0 d1).
Proof.
  intros I H i. unfold add. cbn [won]. destruct (hash a0 a1 d0 d1 =? i) eqn:E.
  - apply eqb_correct in E. subst i. set (h := hash a0 a1 d0 d1). destruct (h <? length (won st)) eqn:L.
    + rewrite get_set_same by auto. constructor; [exact H | apply I].
    + rewrite get_out_of_bounds by now rewrite length_set. rewrite default_set, <- (get_out_of_bounds _ (won st) h) by auto. apply I.
  - rewrite get_set_other by now apply eqb_false_spec. apply I.
Qed.

(* ---------- the main program ---------- *)
Lemma use_sound a0 a1 d0 d1 must lines : good a0 a1 d0 d1 must -> forall before r, use before lines a0 a1 d0 d1 must = Some r -> black_wins (abs a0 a1 d0 d1).
Proof.
  intros G. induction lines as [| l lines IH]; intros before r H; cbn [use] in H; [discriminate |].
  destruct (replay l a0 a1 d0 d1 must) eqn:E; [now apply (replay_sound l _ _ _ _ must) | now apply IH in H].
Qed.

Definition right (rec : visitor) : Prop := forall a0 a1 d0 d1 must st st',
  rec a0 a1 d0 d1 must st = Some st' -> good a0 a1 d0 d1 must -> inv st -> black_wins (abs a0 a1 d0 d1) /\ inv st'.

Section Replies.
  Variable rec : visitor.
  Hypothesis Rec : right rec.
  Variables a0 a1 d0 d1 must x : int.
  Hypothesis G : good a0 a1 d0 d1 must.
  Hypothesis X : cell_no x.
  Hypothesis Xa : mem a0 a1 x = false.
  Hypothesis Xd : mem d0 d1 x = false.
  Hypothesis Xm : must = 255 \/ must = x.
  Let b0 := a0 lor mask0 x.
  Let b1 := a1 lor mask1 x.
  Variable l : list win.

  Lemma reply_sound c lines st lines' st' : free a0 a1 d0 d1 x c -> inv st -> reply rec b0 b1 d0 d1 c l lines st = Some (lines', st') ->
    black_wins (abs b0 b1 (d0 lor mask0 c) (d1 lor mask1 c)) /\ inv st'.
  Proof.
    intros F I H. unfold reply in H. destruct (known st b0 b1 _ _) eqn:K.
    - inversion H; subst. split; auto. now apply (known_sound st').
    - destruct (holes_at c _ _ b0 b1 =? 254) eqn:E; [discriminate |]. apply eqb_false_spec in E.
      pose proof (good_next a0 a1 d0 d1 must x G X Xa Xd Xm c F E) as G2. fold b0 b1 in G2. destruct (use [] lines _ _ _ _ _) eqn:U.
      + inversion H; subst. split; auto. now apply (use_sound _ _ _ _ _ _ G2) in U.
      + destruct (find 40 budget _ _ _ _ _ l) as [line n]. destruct (replay line _ _ _ _ _) eqn:P.
        * inversion H; subst. split; auto. now apply (replay_sound line _ _ _ _ _ G2).
        * destruct (rec b0 b1 _ _ _ st) eqn:V; [| discriminate]. inversion H; subst. now apply (Rec _ _ _ _ _ _ _ V).
  Qed.
  Lemma replies_sound cs : (forall c, In c cs -> cell_no c) -> forall lines st st', inv st -> replies rec b0 b1 d0 d1 l cs lines st = Some st' ->
    inv st' /\ forall c, In c cs -> free a0 a1 d0 d1 x c -> black_wins (abs b0 b1 (d0 lor mask0 c) (d1 lor mask1 c)).
  Proof.
    induction cs as [| c cs IH]; intros Cs lines st st' I H; cbn [replies] in H.
    - inversion H; subst. split; auto. intros c [].
    - assert (Cs' : forall c, In c cs -> cell_no c) by (intros; apply Cs; now right).
      destruct (mem b0 b1 c || mem d0 d1 c) eqn:E.
      + destruct (IH Cs' _ _ _ I H) as [I' K]. split; auto. intros c' [<- | J] F; auto.
        destruct F as (_ & F1 & F2). fold b0 b1 in F1. now rewrite F1, F2 in E.
      + destruct (reply rec b0 b1 d0 d1 c l lines st) as [[lines1 st1] |] eqn:R; [| discriminate].
        apply orb_false_iff in E. assert (F : free a0 a1 d0 d1 x c) by (split; [apply Cs; now left | exact E]).
        destruct (reply_sound c lines st lines1 st1 F I R) as [W I1]. destruct (IH Cs' _ _ _ I1 H) as [I' K]. split; auto.
        intros c' [<- | J] F'; auto.
  Qed.
End Replies.

Lemma numbers_in c : cell_no c -> In c numbers.
Proof. intros C. replace numbers with (upto 121) by now vm_compute. apply upto_spec. apply ltb_spec in C. exact C. Qed.
Lemma numbers_out c : In c numbers -> cell_no c.
Proof. revert c. apply (proj1 (forallb_forall (fun c => c <? cells) numbers)). now vm_compute. Qed.

Lemma some_false (f : int -> bool) cs : forallb f cs = false -> exists c, In c cs /\ f c = false.
Proof.
  induction cs as [| c cs IH]; cbn; [discriminate |]. destruct (f c) eqn:E; cbn; intros H.
  - destruct (IH H) as (r & R & F). exists r. auto.
  - exists c. auto.
Qed.

Theorem visit_sound moves f : right (visit moves f).
Proof.
  induction f as [| f Rec]; intros a0 a1 d0 d1 must st st' H G I; cbn [visit] in H; [discriminate |].
  set (m := suggestion moves st) in *. set (st0 := State (won st) (next st + 1)) in *.
  assert (I0 : inv st0) by exact I.
  destruct ((m <? cells) && _ && _ && _) eqn:T; [| discriminate]. apply move_test in T. destruct T as (X & Xa & Xd & Xm).
  destruct (holes_at m _ _ d0 d1 =? 254) eqn:E4.
  { apply eqb_correct in E4. pose proof (double a0 a1 d0 d1 must m G X Xa Xd Xm E4) as W. inversion H; subst. split; auto. now apply add_inv. }
  apply eqb_false_spec in E4. set (l := threes wins _ _ d0 d1) in *.
  assert (Q : forall st1, (black_wins (abs a0 a1 d0 d1) /\ inv st1) -> Some (add st1 a0 a1 d0 d1) = Some st' -> black_wins (abs a0 a1 d0 d1) /\ inv st').
  { intros st1 [W I1] E. inversion E; subst. split; auto. now apply add_inv. }
  destruct (holes_at m _ _ d0 d1 =? 255) eqn:E5.
  - destruct (forallb _ numbers) eqn:Full; [discriminate |].
    destruct (replies (visit moves f) _ _ d0 d1 l numbers [] st0) as [st1 |] eqn:R; [| discriminate].
    destruct (replies_sound _ Rec a0 a1 d0 d1 must m G X Xa Xd Xm l numbers numbers_out [] st0 st1 I0 R) as [I1 K].
    apply (Q st1); auto. split; auto. apply (step a0 a1 d0 d1 must m G X Xa Xd Xm).
    + destruct (some_false _ _ Full) as (r & R1 & R2). exists r. apply orb_false_iff in R2. split; auto. now apply numbers_out.
    + intros r F. apply K; auto. now apply numbers_in, F.
  - apply eqb_false_spec in E5. destruct (single a0 a1 d0 d1 must m G X Xa Xd Xm _ eq_refl E4 E5) as [F K].
    destruct (reply (visit moves f) _ _ d0 d1 _ l [] st0) as [[lines st1] |] eqn:R; [| discriminate].
    destruct (reply_sound _ Rec a0 a1 d0 d1 must m G X Xa Xd Xm l _ _ _ _ _ F I0 R) as [W I1]. apply (Q st1); auto.
Qed.
