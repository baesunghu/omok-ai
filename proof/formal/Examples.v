(* Small examples that show what the definitions of Game.v say. Nothing depends on this file: it is there for people who
   want to see that "five", "black_wins" and "winning_strategy" mean what they should. *)
From Coq Require Import ZArith List Bool Lia.
Require Import Game Value.
Import ListNotations.
Open Scope Z_scope.

(* five and legal as yes-or-no questions that Coq can compute *)
Definition stone_is (b : board) (x : color) (c : cell) : bool :=
  (0 <=? fst c) && (fst c <? size) && (0 <=? snd c) && (snd c <? size) &&
  match b c, x with Some Black, Black => true | Some White, White => true | _, _ => false end.
Definition is_five (b : board) (x : color) : bool :=
  existsb (fun p => forallb (fun k => stone_is b x (along (fst p) (snd p) k)) [0; 1; 2; 3; 4]) (list_prod all_cells directions).
Lemma stone_is_spec b x c : stone_is b x c = true <-> on_board c /\ b c = Some x.
Proof.
  unfold stone_is, on_board. rewrite !andb_true_iff, !Z.leb_le, !Z.ltb_lt.
  destruct (b c) as [[] |], x; intuition (discriminate || auto).
Qed.
Lemma is_five_spec b x : is_five b x = true <-> five b x.
Proof.
  unfold is_five, five. rewrite existsb_exists. split.
  - intros ([c d] & I & H). exists c, d. cbn [fst snd] in H. rewrite forallb_forall in H. split; [now apply in_prod_iff in I |].
    intros k K. apply stone_is_spec, H. cbn. lia.
  - intros (c & d & I & H). exists (c, d). split; [| apply forallb_forall; intros k K; apply stone_is_spec, H; cbn in K; lia].
    apply in_prod; [apply all_cells_spec | exact I]. destruct (H 0) as [[B1 B2] _]; [lia |].
    unfold along in B1, B2. cbn [fst snd] in B1, B2. split; lia.
Qed.
Lemma not_five b x : is_five b x = false -> ~ five b x.
Proof. intros E F. apply is_five_spec in F. congruence. Qed.
Definition is_legal (b : board) (c : cell) : bool := existsb (same c) all_cells && match b c with None => true | Some _ => false end.
Lemma is_legal_spec b c : legal b c <-> is_legal b c = true.
Proof.
  unfold is_legal. rewrite andb_true_iff, existsb_exists. split.
  - intros [B L]. rewrite L. split; [exists c; split; [now apply all_cells_spec | apply same_refl] | reflexivity].
  - intros [(d & I & E) L]. apply same_spec in E. subst d. split; [| now destruct (b c)].
    destruct c as [r q]. apply in_prod_iff in I. destruct I as [I J]. unfold range in I, J. rewrite in_map_iff in I, J.
    destruct I as (n & <- & N), J as (m & <- & M). rewrite in_seq in N, M. unfold on_board, size. cbn [fst snd]. lia.
Qed.

Definition black_stones (l : list cell) : board := fold_right (fun c b => place b c Black) empty_board l.
Definition white_stones (l : list cell) (b : board) : board := fold_right (fun c b => place b c White) b l.

(* ---------- five ---------- *)
Example across : five (black_stones [(0, 0); (0, 1); (0, 2); (0, 3); (0, 4)]) Black.              (* a row, at the edge *)
Proof. apply is_five_spec. now vm_compute. Qed.
Example down : five (black_stones [(6, 10); (7, 10); (8, 10); (9, 10); (10, 10)]) Black.          (* a column *)
Proof. apply is_five_spec. now vm_compute. Qed.
Example falling : five (black_stones [(3, 3); (4, 4); (5, 5); (6, 6); (7, 7)]) Black.             (* a diagonal *)
Proof. apply is_five_spec. now vm_compute. Qed.
Example rising : five (black_stones [(4, 0); (3, 1); (2, 2); (1, 3); (0, 4)]) Black.              (* the other diagonal *)
Proof. apply is_five_spec. now vm_compute. Qed.
Example six : five (black_stones [(5, 2); (5, 3); (5, 4); (5, 5); (5, 6); (5, 7)]) Black.         (* six win as well: freestyle *)
Proof. apply is_five_spec. now vm_compute. Qed.
Example four : ~ five (black_stones [(0, 0); (0, 1); (0, 2); (0, 3)]) Black.                      (* four are not enough *)
Proof. apply not_five. now vm_compute. Qed.
Example a_gap : ~ five (black_stones [(0, 0); (0, 1); (0, 2); (0, 4); (0, 5)]) Black.             (* nor five with a gap *)
Proof. apply not_five. now vm_compute. Qed.
Example mixed : ~ five (white_stones [(0, 2)] (black_stones [(0, 0); (0, 1); (0, 3); (0, 4)])) Black.  (* nor with a white one *)
Proof. apply not_five. now vm_compute. Qed.
Example round_the_edge : ~ five (black_stones [(0, 8); (0, 9); (0, 10); (1, 0); (1, 1)]) Black.   (* a row ends at the edge *)
Proof. apply not_five. now vm_compute. Qed.

(* ---------- black_wins ---------- *)
(* Black, to move, has four in a row and a free cell at one end: he wins at once. *)
Example completes_four : black_wins (white_stones [(1, 0); (1, 1); (1, 2); (1, 3)] (black_stones [(0, 0); (0, 1); (0, 2); (0, 3)])).
Proof.
  apply wins_now with (0, 4).
  - split; [unfold on_board, size; cbn; lia | reflexivity].
  - apply is_five_spec. now vm_compute.
Qed.

(* White has four in a row with both ends free, and Black, to move, has no four: Black cannot force a win. *)
Definition open_four : board := white_stones [(5, 3); (5, 4); (5, 5); (5, 6)] (black_stones [(0, 0); (0, 2); (0, 4)]).
Example too_late : ~ black_wins open_four.
Proof.
  destruct (win_or_draw open_four) as [[_ H] | [_ H]]; [exfalso; apply H | exact H].
  (* White's answer to c: one end of the four, or the other end if c is there *)
  set (answer := fun c => if same c (5, 2) then (5, 7) else (5, 2)).
  assert (A : forallb (fun c => negb (is_legal open_four c) ||
      negb (is_five (place open_four c Black) Black) && is_legal (place open_four c Black) (answer c) &&
      is_five (place (place open_four c Black) (answer c) White) White) all_cells = true) by now vm_compute.
  rewrite forallb_forall in A.
  assert (B : forall c, legal open_four c -> ~ five (place open_four c Black) Black /\
    legal (place open_four c Black) (answer c) /\ five (place (place open_four c Black) (answer c) White) White).
  { intros c L. specialize (A c (all_cells_spec _ (proj1 L))). apply is_legal_spec in L. rewrite L in A. cbn [negb orb] in A.
    apply andb_true_iff in A. destruct A as [A A3]. apply andb_true_iff in A. destruct A as [A1 A2]. apply negb_true_iff in A1.
    split; [now apply not_five | split; [now apply is_legal_spec | now apply is_five_spec]]. }
  apply hold with (reply := answer); intros c L; destruct (B c L) as (B1 & B2 & B3); auto.
  intros _ N. destruct (N B3).
Qed.

(* A full board is a draw: Black, to move, cannot force a win any more ... *)
Example full_board b : (forall c, on_board c -> b c <> None) -> ~ black_wins b.
Proof. intros F [c [B L] _ | c [B L] _ _ _]; exact (F c B L). Qed.
(* ... and a move that fills the board without five in a row does not win either. *)
Example last_move b c : legal b c -> (forall d, on_board d -> d <> c -> b d <> None) -> ~ five (place b c Black) Black -> ~ black_wins b.
Proof.
  intros L F N. assert (O : forall d, legal b d -> d = c).
  { intros d [B E]. destruct (cell_eq_dec d c) as [D | D]; [exact D | destruct (F d B D E)]. }
  intros [d D W | d D [r [Br Lr]] _ _]; rewrite (O d D) in *; [exact (N W) |].
  unfold place in Lr. destruct (same c r) eqn:S; [discriminate |]. apply (F r Br); [| exact Lr]. intros ->. now rewrite same_refl in S.
Qed.
(* The same for strategies: filling the board is not winning. (An earlier version of winning_strategy got this wrong.) *)
Example last_move_strategy b c : legal b c -> (forall d, on_board d -> d <> c -> b d <> None) -> ~ five (place b c Black) Black ->
  ~ exists s, winning_strategy s b.
Proof. intros L F N H. exact (last_move b c L F N (proj2 (strategy_iff b) H)). Qed.
