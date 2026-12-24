(* What it means when the checker accepts a list of moves for one white reply to Black's first move in the centre. *)
From Coq Require Import ZArith List Bool Lia Uint63 PArray.
Require Import Game Bits Checker Symmetry.
Import ListNotations.
Open Scope uint63_scope.

Definition start : state := State (make 262144 []) 0.
Definition some {A} (o : option A) : bool := match o with Some _ => true | None => false end.
Lemma some_spec {A} (o : option A) : some o = true -> exists x, o = Some x.
Proof. destruct o as [x |]; [now exists x | discriminate]. Qed.

(* c: number of the cell of White's first move; 60 is the centre, where Black's first stone lies *)
Definition accepts (moves : array int) (c : int) : bool := some (visit moves 100 (mask0 60) (mask1 60) (mask0 c) (mask1 c) 255 start).

Lemma start_inv : inv start.
Proof. intros i. unfold start. cbn [won]. rewrite get_make. constructor. Qed.

(* the position after the first two moves satisfies the assumptions of visit_sound: checked for all 120 replies *)
Definition fine (c : int) : bool :=
  negb (c =? 60) &&
  forallb (fun i => negb (mem (mask0 60) (mask1 60) i && mem (mask0 c) (mask1 c) i)) numbers &&
  forallb (fun w => existsb (fun i => mem (fst w) (snd w) i && negb (mem (mask0 c) (mask1 c) i)) numbers) wins &&
  (holes wins (mask0 c lxor ones) (mask1 c lxor ones) (mask0 60) (mask1 60) 255 =? 255).
Lemma fine_good c : cell_no c -> fine c = true -> good (mask0 60) (mask1 60) (mask0 c) (mask1 c) 255.
Proof.
  intros C F. unfold fine in F. rewrite !andb_true_iff in F. destruct F as [[[F0 F1] F2] F3]. rewrite forallb_forall in F1, F2. split.
  - intros i I M. specialize (F1 i (numbers_in i I)). rewrite M in F1. cbn in F1. now apply negb_true_iff in F1.
  - intros w W H. specialize (F2 w W). apply existsb_exists in F2. destruct F2 as (i & I & E). apply andb_true_iff in E. destruct E as [E1 E2].
    rewrite (H i (numbers_out i I) E1) in E2. discriminate.
  - intros w h W H. apply eqb_correct in F3.
    destruct (holes_spec (mask0 c) (mask1 c) (mask0 60) (mask1 60) wins (fun _ I => I) 255 (or_introl eq_refl)) as [[R _] | (_ & _ & A)].
    + rewrite F3 in R. exfalso. now apply eq_sym in R; apply differ in R.
    + rewrite <- F3. now apply (A w h).
Qed.
Lemma all_fine : forallb (fun c => (c =? 60) || fine c) (upto 121) = true.
Proof. vm_cast_no_check (eq_refl true). Qed.
Lemma fine_all c : cell_no c -> (c =? 60) || fine c = true.
Proof. exact (cell_ind (fun c => (c =? 60) || fine c) all_fine c). Qed.

(* the two words after the first two moves describe the opening *)
Lemma centre_on : on_board centre.
Proof. unfold on_board, centre, size; cbn; lia. Qed.
Lemma opening_first d : place empty_board centre Black d = abs (mask0 60) (mask1 60) 0 0 d.
Proof.
  transitivity (place (abs 0 0 0 0) centre Black d).
  - unfold place. destruct (same centre d); auto. unfold abs, empty_board. now rewrite !mem_zero; destruct (on_boardb d).
  - rewrite put_black by exact centre_on. change (number centre) with 60. now rewrite !lor0.
Qed.
Lemma opening_abs c : cell_no c -> (c =? 60) = false -> forall d, opening (cell_of c) d = abs (mask0 60) (mask1 60) (mask0 c) (mask1 c) d.
Proof.
  intros C N d. unfold opening. rewrite (place_ext _ _ (cell_of c) White opening_first). rewrite put_white.
  - rewrite number_cell_of by exact C. now rewrite !lor0.
  - now apply cell_of_board.
  - rewrite number_cell_of by exact C. rewrite mem_mask by (auto; now vm_compute). exact N.
Qed.

Lemma visit_start moves f c st : cell_no c -> (c =? 60) = false ->
  visit moves f (mask0 60) (mask1 60) (mask0 c) (mask1 c) 255 start = Some st -> black_wins (opening (cell_of c)).
Proof.
  intros C N E. pose proof (fine_all c C) as F. apply orb_true_iff in F. destruct F as [F | F]; [congruence |].
  destruct (visit_sound moves f _ _ _ _ _ _ _ E (fine_good c C F) start_inv) as [W _].
  apply (black_wins_ext _ W). intros d. symmetry. now apply opening_abs.
Qed.

(* tells Coq what to look at first when it compares terms, so that it never starts to run the checker while checking this proof *)
Strategy expand [accepts].
Strategy opaque [visit].
Theorem accepts_sound moves c : cell_no c -> (c =? 60) = false -> accepts moves c = true -> black_wins (opening (cell_of c)).
Proof. intros C N H. apply some_spec in H. destruct H as [st E]. exact (visit_start moves 100 c st C N E). Qed.
