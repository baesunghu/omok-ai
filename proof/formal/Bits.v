(* Boards as machine words. Nothing here has to be trusted: every statement is proved. *)
From Coq Require Import ZArith List Bool Lia Uint63 PArray.
Require Import Game.
Import ListNotations.
Open Scope uint63_scope.
Open Scope array_scope.

(* ---------- finite checks over machine integers ---------- *)
Definition upto (n : nat) : list int := map (fun k => of_Z (Z.of_nat k)) (seq 0 n).
Lemma upto_spec n c : (to_Z c < Z.of_nat n)%Z -> In c (upto n).
Proof.
  intros H. apply in_map_iff. exists (Z.to_nat (to_Z c)). pose proof (to_Z_bounded c). split.
  - rewrite Z2Nat.id by lia. apply of_to_Z.
  - apply in_seq. lia.
Qed.
Lemma below (n : nat) (P : int -> bool) :
  forallb P (upto n) = true -> forall c, (c <? of_Z (Z.of_nat n)) = true -> (Z.of_nat n < wB)%Z -> P c = true.
Proof.
  intros H c C B. rewrite forallb_forall in H. apply H, upto_spec. apply ltb_spec in C.
  rewrite of_Z_spec, Z.mod_small in C by lia. exact C.
Qed.

(* ---------- sets of cells ---------- *)
(* Cell (r, q) has the number 11 r + q. The numbers 0..62 are bits of the first word, 63..120 bits of the second. *)
Definition cells : int := 121.
Definition mask0 (c : int) : int := if c <? 63 then 1 << c else 0.
Definition mask1 (c : int) : int := if c <? 63 then 0 else 1 << (c - 63).
Definition mem (s0 s1 c : int) : bool := if c <? 63 then bit s0 c else bit s1 (c - 63).
Notation cell_no c := ((c <? cells) = true).

Lemma cell_ind (P : int -> bool) : forallb P (upto 121) = true -> forall c, cell_no c -> P c = true.
Proof. intros H c C. apply (below 121); auto. now vm_compute. Qed.

Lemma mem_or s0 s1 t0 t1 i : mem (s0 lor t0) (s1 lor t1) i = mem s0 s1 i || mem t0 t1 i.
Proof. unfold mem. destruct (i <? 63); apply lor_spec. Qed.
Lemma mem_and s0 s1 t0 t1 i : mem (s0 land t0) (s1 land t1) i = mem s0 s1 i && mem t0 t1 i.
Proof. unfold mem. destruct (i <? 63); apply land_spec. Qed.
Definition ones : int := 9223372036854775807.
Lemma mem_not s0 s1 i : cell_no i -> mem (s0 lxor ones) (s1 lxor ones) i = negb (mem s0 s1 i).
Proof.
  intros I. assert (O : mem ones ones i = true) by (revert i I; apply cell_ind; now vm_compute).
  unfold mem in *. destruct (i <? 63); rewrite lxor_spec, O; now destruct (bit _ _).
Qed.
Lemma mem_mask c i : cell_no c -> cell_no i -> mem (mask0 c) (mask1 c) i = (i =? c).
Proof.
  intros C I. apply eqb_prop. revert i I. apply cell_ind. revert c C. apply cell_ind. now vm_compute.
Qed.
Lemma mem_put s0 s1 c i : cell_no c -> cell_no i -> mem (s0 lor mask0 c) (s1 lor mask1 c) i = mem s0 s1 i || (i =? c).
Proof. intros C I. now rewrite mem_or, mem_mask. Qed.
Lemma mem_zero i : mem 0 0 i = false. Proof. unfold mem. destruct (i <? 63); apply bit_0. Qed.

(* words are equal if they are the same set of cells and the second one has no bits beyond cell 120 *)
Definition clean (x : int) : Prop := forall i, (58 <=? i) = true -> bit x i = false.
Lemma words_ext x0 x1 y0 y1 : clean x1 -> clean y1 -> (forall i, cell_no i -> mem x0 x1 i = mem y0 y1 i) -> x0 = y0 /\ x1 = y1.
Proof.
  intros Cx Cy H. split; apply bit_ext; intros i.
  - destruct (i <? 63) eqn:E.
    + specialize (H i). unfold mem in H. rewrite E in H. apply H. apply ltb_spec in E. apply ltb_spec.
      change (to_Z 63) with 63%Z in E. change (to_Z cells) with 121%Z. lia.
    + rewrite !bit_M; auto; apply leb_spec; change (to_Z digits) with 63%Z;
        destruct (Z_le_dec 63 (to_Z i)) as [L | L]; auto;
        assert (i <? 63 = true) by (apply ltb_spec; change (to_Z 63) with 63%Z; lia); congruence.
  - destruct (58 <=? i) eqn:E; [now rewrite Cx, Cy |].
    assert (L : (to_Z i < 58)%Z).
    { destruct (Z_lt_dec (to_Z i) 58) as [L | L]; auto.
      assert (58 <=? i = true) by (apply leb_spec; change (to_Z 58) with 58%Z; lia). congruence. }
    pose proof (to_Z_bounded i) as B.
    assert (S : to_Z (i + 63) = (to_Z i + 63)%Z).
    { rewrite add_spec. change (to_Z 63) with 63%Z. apply Z.mod_small. change wB with 9223372036854775808%Z. lia. }
    specialize (H (i + 63)). unfold mem in H.
    assert (E2 : i + 63 <? 63 = false).
    { destruct (i + 63 <? 63) eqn:E2; auto. apply ltb_spec in E2. change (to_Z 63) with 63%Z in E2. lia. }
    assert (E3 : i + 63 - 63 = i).
    { apply to_Z_inj. rewrite sub_spec, S. change (to_Z 63) with 63%Z. rewrite Z.mod_small; lia. }
    rewrite E2, E3 in H. apply H. apply ltb_spec. rewrite S. change (to_Z cells) with 121%Z. lia.
Qed.
Lemma clean_and x y : clean x -> clean (x land y).
Proof. intros C i I. rewrite land_spec, C; auto. Qed.
Lemma clean_check x : forallb (fun k => negb (bit x (k + 58))) (upto 5) = true -> clean x.
Proof.
  intros H i I. apply leb_spec in I. change (to_Z 58) with 58%Z in I.
  destruct (Z_lt_dec (to_Z i) 63) as [L | L].
  - pose proof (below 5 _ H (i - 58)) as K. pose proof (to_Z_bounded i).
    assert (S : to_Z (i - 58) = (to_Z i - 58)%Z).
    { rewrite sub_spec. change (to_Z 58) with 58%Z. apply Z.mod_small. change wB with 9223372036854775808%Z in *. lia. }
    cbn beta in K. replace (i - 58 + 58) with i in K.
    + apply negb_true_iff, K; [| now vm_compute]. apply ltb_spec. rewrite S. change (to_Z (of_Z (Z.of_nat 5))) with 5%Z. lia.
    + apply to_Z_inj. rewrite add_spec, S. change (to_Z 58) with 58%Z. rewrite Z.mod_small; lia.
  - apply bit_M. apply leb_spec. change (to_Z digits) with 63%Z. lia.
Qed.
Lemma clean_mask c : cell_no c -> clean (mask1 c).
Proof. intros C. apply clean_check. revert c C. apply cell_ind. now vm_compute. Qed.

(* the only cell of a set; 255 if the set is empty or has more than one cell *)
Definition one (y0 y1 : int) : int :=
  if y1 =? 0 then
    if y0 =? 0 then 255 else let i := tail0 y0 in if (y0 =? 1 << i) && (i <? 63) then i else 255
  else if y0 =? 0 then let i := tail0 y1 in if (y1 =? 1 << i) && (i <? 58) then i + 63 else 255
  else 255.
Lemma one_sound y0 y1 : cell_no (one y0 y1) -> y0 = mask0 (one y0 y1) /\ y1 = mask1 (one y0 y1).
Proof.
  unfold one. destruct (y1 =? 0) eqn:E1; destruct (y0 =? 0) eqn:E0; try (intros H; vm_compute in H; discriminate).
  - apply eqb_correct in E1. destruct ((y0 =? 1 << tail0 y0) && (tail0 y0 <? 63)) eqn:E; [| intros H; vm_compute in H; discriminate].
    apply andb_true_iff in E. destruct E as [E L]. apply eqb_correct in E. intros _. unfold mask0, mask1. rewrite L. auto.
  - apply eqb_correct in E0. destruct ((y1 =? 1 << tail0 y1) && (tail0 y1 <? 58)) eqn:E; [| intros H; vm_compute in H; discriminate].
    apply andb_true_iff in E. destruct E as [E L]. apply eqb_correct in E. intros _.
    assert (K : (mask0 (tail0 y1 + 63) =? 0) && (mask1 (tail0 y1 + 63) =? 1 << tail0 y1) = true).
    { revert L. generalize (tail0 y1). intros i L. revert i L.
      assert (F : forallb (fun i => (mask0 (i + 63) =? 0) && (mask1 (i + 63) =? 1 << i)) (upto 58) = true) by now vm_compute.
      intros i L. apply (below 58 _ F i); auto. now vm_compute. }
    apply andb_true_iff in K. destruct K as [K0 K1]. apply eqb_correct in K0, K1. rewrite K0, K1. auto.
Qed.
Lemma one_complete h : cell_no h -> one (mask0 h) (mask1 h) = h.
Proof. intros H. apply eqb_correct. revert h H. apply cell_ind. now vm_compute. Qed.

(* ---------- numbers and coordinates ---------- *)
Definition number (c : cell) : int := of_Z (11 * fst c + snd c).
Definition cell_of (i : int) : cell := (to_Z i / 11, to_Z i mod 11)%Z.
Lemma number_Z c : on_board c -> to_Z (number c) = (11 * fst c + snd c)%Z.
Proof. unfold on_board, size. intros H. unfold number. rewrite of_Z_spec. apply Z.mod_small. change wB with 9223372036854775808%Z. lia. Qed.
Lemma number_cell c : on_board c -> cell_no (number c).
Proof. intros H. apply ltb_spec. rewrite number_Z by auto. unfold on_board, size in H. change (to_Z cells) with 121%Z. lia. Qed.
Lemma cell_of_number c : on_board c -> cell_of (number c) = c.
Proof.
  intros H. unfold cell_of. rewrite number_Z by auto. destruct c as [r q]. unfold on_board, size in H. cbn [fst snd] in *.
  f_equal; [rewrite Z.mul_comm, Z.div_add_l, Z.div_small | rewrite Z.mul_comm, Z.add_comm, Z.mod_add, Z.mod_small]; lia.
Qed.
Lemma cell_of_board i : cell_no i -> on_board (cell_of i).
Proof.
  intros H. apply ltb_spec in H. change (to_Z cells) with 121%Z in H. pose proof (to_Z_bounded i). unfold on_board, cell_of, size; cbn [fst snd].
  split; [split; [apply Z.div_pos | apply Z.div_lt_upper_bound]; lia | apply Z.mod_pos_bound; lia].
Qed.
Lemma number_cell_of i : cell_no i -> number (cell_of i) = i.
Proof.
  intros H. apply to_Z_inj. rewrite number_Z by now apply cell_of_board. unfold cell_of; cbn [fst snd]. symmetry. apply Z.div_mod. lia.
Qed.
Lemma number_inj c d : on_board c -> on_board d -> number c = number d -> c = d.
Proof. intros C D E. rewrite <- (cell_of_number c), <- (cell_of_number d), E; auto. Qed.

(* ---------- the rows of five cells ---------- *)
Definition win := (int * int)%type.
Definition five_steps : list Z := [0; 1; 2; 3; 4]%Z.
Definition row (c d : cell) : win :=
  fold_right (fun k s => (fst s lor mask0 (number (along c d k)), snd s lor mask1 (number (along c d k)))) (0, 0) five_steps.
Definition on_boardb (c : cell) : bool := ((0 <=? fst c) && (fst c <? size) && (0 <=? snd c) && (snd c <? size))%Z.
Lemma on_boardb_spec c : on_boardb c = true <-> on_board c.
Proof. unfold on_boardb, on_board. rewrite !andb_true_iff, !Z.leb_le, !Z.ltb_lt. tauto. Qed.
Definition starts : list (cell * cell) :=
  filter (fun p => on_boardb (along (fst p) (snd p) 4)) (list_prod all_cells directions).
Definition wins : list win := Eval vm_compute in map (fun p => row (fst p) (snd p)) starts.
Lemma wins_eq : wins = map (fun p => row (fst p) (snd p)) starts. Proof. now vm_compute. Qed.

Lemma steps_in k : (0 <= k < 5)%Z <-> In k five_steps.
Proof. unfold five_steps. cbn. lia. Qed.
Lemma along0 c d : along c d 0 = c.
Proof. destruct c. unfold along. cbn [fst snd]. f_equal; lia. Qed.
Lemma wins_in c d : In d directions -> (forall k, (0 <= k < 5)%Z -> on_board (along c d k)) -> In (row c d) wins.
Proof.
  intros D H. rewrite wins_eq. apply in_map_iff. exists (c, d). split; auto. apply filter_In. split.
  - apply in_prod; auto. apply all_cells_spec. rewrite <- (along0 c d). apply H. lia.
  - apply on_boardb_spec, H. cbn. lia.
Qed.
Lemma all_cells_board c : In c all_cells -> on_board c.
Proof.
  destruct c as [r q]. intros H. apply in_prod_iff in H. destruct H as [H1 H2]. unfold range in *.
  apply in_map_iff in H1, H2. destruct H1 as (n & <- & N), H2 as (m & <- & M). apply in_seq in N, M.
  unfold on_board, size; cbn [fst snd]. lia.
Qed.
Lemma wins_out w : In w wins -> exists c d, In d directions /\ (forall k, (0 <= k < 5)%Z -> on_board (along c d k)) /\ w = row c d.
Proof.
  rewrite wins_eq. intros H. apply in_map_iff in H. destruct H as ([c d] & <- & H). apply filter_In in H. cbn [fst snd] in *.
  destruct H as [H1 H2]. apply in_prod_iff in H1. destruct H1 as [C D]. exists c, d. split; auto. split; auto.
  apply all_cells_board in C. apply on_boardb_spec in H2. unfold on_board, along, size in *. cbn [fst snd] in *.
  intros k K. repeat (destruct D as [<- | D]; [cbn [fst snd] in *; lia |]). destruct D.
Qed.
Lemma mem_row c d i : (forall k, (0 <= k < 5)%Z -> on_board (along c d k)) -> cell_no i ->
  (mem (fst (row c d)) (snd (row c d)) i = true <-> exists k, (0 <= k < 5)%Z /\ i = number (along c d k)).
Proof.
  intros H I. unfold row, five_steps. cbn [fold_right fst snd].
  rewrite !mem_put by (auto; apply number_cell, H; lia). rewrite mem_zero. cbn [orb]. rewrite !orb_true_iff, !eqb_spec. split.
  - intros [[[[E | E] | E] | E] | E]; eexists; (split; [| exact E]); lia.
  - intros (k & K & E). assert (k = 0 \/ k = 1 \/ k = 2 \/ k = 3 \/ k = 4)%Z as Q by lia.
    destruct Q as [-> | [-> | [-> | [-> | ->]]]]; auto.
Qed.
Lemma wins_clean w : In w wins -> clean (snd w).
Proof.
  intros H. apply clean_check. revert w H. apply forallb_forall with (l := wins). now vm_compute.
Qed.

(* the rows through each cell *)
Definition rows_with (i : int) : list win := filter (fun w => mem (fst w) (snd w) i) wins.
Definition through : array (list win) := Eval vm_compute in fold_left (fun t i => t.[i <- rows_with i]) (upto 121) (make 121 []).
Fixpoint same_rows (a b : list win) : bool :=
  match a, b with
  | [], [] => true
  | (x0, x1) :: a, (y0, y1) :: b => (x0 =? y0) && (x1 =? y1) && same_rows a b
  | _, _ => false
  end.
Lemma same_rows_eq a : forall b, same_rows a b = true -> a = b.
Proof.
  induction a as [| [x0 x1] a IH]; intros [| [y0 y1] b]; cbn; try congruence. rewrite !andb_true_iff. intros [[H0 H1] H].
  apply eqb_correct in H0, H1. subst. f_equal. auto.
Qed.
Lemma through_spec i : cell_no i -> through.[i] = rows_with i.
Proof. intros I. apply same_rows_eq. revert i I. apply cell_ind. now vm_compute. Qed.
Lemma through_in i w : cell_no i -> (In w through.[i] <-> In w wins /\ mem (fst w) (snd w) i = true).
Proof. intros I. rewrite through_spec by auto. apply filter_In. Qed.

(* ---------- the board of two sets ---------- *)
(* a: Black's stones, d: White's stones *)
Definition abs (a0 a1 d0 d1 : int) : board := fun c =>
  if on_boardb c then
    if mem a0 a1 (number c) then Some Black else if mem d0 d1 (number c) then Some White else None
  else None.

Lemma abs_legal a0 a1 d0 d1 c : legal (abs a0 a1 d0 d1) c <-> on_board c /\ mem a0 a1 (number c) = false /\ mem d0 d1 (number c) = false.
Proof.
  unfold legal, abs. split.
  - intros [H E]. split; auto. apply on_boardb_spec in H. rewrite H in E. destruct (mem a0 a1 _); [discriminate |].
    destruct (mem d0 d1 _); [discriminate | auto].
  - intros (H & A & D). split; auto. apply on_boardb_spec in H. now rewrite H, A, D.
Qed.
Lemma put_black a0 a1 d0 d1 x c : on_board x ->
  place (abs a0 a1 d0 d1) x Black c = abs (a0 lor mask0 (number x)) (a1 lor mask1 (number x)) d0 d1 c.
Proof.
  intros X. unfold place, abs. destruct (same x c) eqn:E.
  - apply same_spec in E. subst c. rewrite (proj2 (on_boardb_spec x) X).
    rewrite mem_put by now apply number_cell. rewrite eqb_refl, orb_true_r. reflexivity.
  - apply same_false in E. destruct (on_boardb c) eqn:B; auto. apply on_boardb_spec in B.
    rewrite mem_put by now apply number_cell. replace (number c =? number x) with false; [now rewrite orb_false_r |].
    symmetry. apply eqb_false_spec. intros H. apply E. symmetry. now apply number_inj.
Qed.
Lemma put_white a0 a1 d0 d1 x c : on_board x -> mem a0 a1 (number x) = false ->
  place (abs a0 a1 d0 d1) x White c = abs a0 a1 (d0 lor mask0 (number x)) (d1 lor mask1 (number x)) c.
Proof.
  intros X A. unfold place, abs. destruct (same x c) eqn:E.
  - apply same_spec in E. subst c. rewrite (proj2 (on_boardb_spec x) X), A.
    rewrite mem_put by now apply number_cell. rewrite eqb_refl, orb_true_r. reflexivity.
  - apply same_false in E. destruct (on_boardb c) eqn:B; auto. apply on_boardb_spec in B.
    rewrite mem_put by now apply number_cell. replace (number c =? number x) with false; [now rewrite orb_false_r |].
    symmetry. apply eqb_false_spec. intros H. apply E. symmetry. now apply number_inj.
Qed.

(* a row full of black stones is a five of Black; a five of White is a row full of white stones *)
Lemma black_five a0 a1 d0 d1 w : In w wins -> (forall i, cell_no i -> mem (fst w) (snd w) i = true -> mem a0 a1 i = true) ->
  five (abs a0 a1 d0 d1) Black.
Proof.
  intros W H. apply wins_out in W. destruct W as (c & d & D & B & ->). exists c, d. split; auto. intros k K. split; auto.
  unfold abs. rewrite (proj2 (on_boardb_spec _) (B k K)). rewrite H; auto. { now apply number_cell, B. }
  apply mem_row; auto. { now apply number_cell, B. } now exists k.
Qed.
Lemma white_five a0 a1 d0 d1 : five (abs a0 a1 d0 d1) White ->
  exists w, In w wins /\ forall i, cell_no i -> mem (fst w) (snd w) i = true -> mem a0 a1 i = false /\ mem d0 d1 i = true.
Proof.
  intros (c & d & D & H). assert (B : forall k, (0 <= k < 5)%Z -> on_board (along c d k)) by (intros k K; now apply H).
  exists (row c d). split; [now apply wins_in |]. intros i I M. apply mem_row in M; auto. destruct M as (k & K & ->).
  destruct (H k K) as [_ E]. unfold abs in E. rewrite (proj2 (on_boardb_spec _) (B k K)) in E.
  destruct (mem a0 a1 _); [discriminate |]. destruct (mem d0 d1 _); [auto | discriminate].
Qed.
