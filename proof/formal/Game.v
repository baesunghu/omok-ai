(* Freestyle gomoku on an 11 x 11 board: the rules, and what "Black can force a win" means.

   This file is the complete meaning of the theorems in Main.v. To believe them you have to read this file and to trust
   Coq; nothing else in this project (prover, networks, certificates, search code) can make a wrong statement true. *)
From Coq Require Import ZArith List Bool Lia.
Import ListNotations.
Open Scope Z_scope.

(* ---------- the rules ---------- *)
Definition size : Z := 11.
Definition cell := (Z * Z)%type.                                  (* (row, column), both counted from 0 *)
Inductive color := Black | White.
Definition board := cell -> option color.                         (* None: no stone *)

Definition on_board (c : cell) : Prop := 0 <= fst c < size /\ 0 <= snd c < size.
Definition empty_board : board := fun _ => None.
Definition same (c d : cell) : bool := (fst c =? fst d) && (snd c =? snd d).
Definition place (b : board) (c : cell) (x : color) : board := fun d => if same c d then Some x else b d.

(* the k-th cell of the row that starts in c and runs in direction d *)
Definition along (c d : cell) (k : Z) : cell := (fst c + k * fst d, snd c + k * snd d).
Definition directions : list cell := [(0, 1); (1, 0); (1, 1); (1, -1)].

(* five in a row: five neighbouring cells of one row, column or diagonal carry stones of colour x.
   Six or more in a row contain five, so they win as well (freestyle). *)
Definition five (b : board) (x : color) : Prop :=
  exists c d, In d directions /\ forall k, 0 <= k < 5 -> on_board (along c d k) /\ b (along c d k) = Some x.

Definition legal (b : board) (c : cell) : Prop := on_board c /\ b c = None.

(* the board after the moves in l, Black first *)
Fixpoint go_on (x : color) (b : board) (l : list cell) : board :=
  match l with
  | [] => b
  | c :: l => go_on (match x with Black => White | White => Black end) (place b c x) l
  end.
Definition after (l : list cell) : board := go_on Black empty_board l.

(* Black, to move on board b, can force a win: there is a legal move c after which either Black has five in a row, or
   White has at least one legal reply (a full board would be a draw), no reply gives White five in a row, and after
   every reply Black, to move again, can force a win. "Inductive" makes sure that the win comes after finitely many moves. *)
Inductive black_wins (b : board) : Prop :=
| wins_now : forall c, legal b c -> five (place b c Black) Black -> black_wins b
| wins_later : forall c, legal b c ->
    (exists r, legal (place b c Black) r) ->
    (forall r, legal (place b c Black) r -> ~ five (place (place b c Black) r White) White) ->
    (forall r, legal (place b c Black) r -> black_wins (place (place b c Black) r White)) ->
    black_wins b.

(* ---------- the same with an explicit strategy ---------- *)
(* A strategy tells Black's next move from the replies White has made so far (oldest first). *)
Definition strategy := list cell -> cell.

(* The board after the replies ws, Black to move, when Black follows s from board b. *)
Fixpoint board_after (s : strategy) (b : board) (ws : list cell) : board :=
  match ws with
  | [] => b
  | w :: rest => board_after (fun more => s (w :: more)) (place (place b (s []) Black) w White) rest
  end.
(* ws can be played: every reply is legal at its time. *)
Fixpoint playable (s : strategy) (b : board) (ws : list cell) : Prop :=
  match ws with
  | [] => True
  | w :: rest => legal (place b (s []) Black) w /\ playable (fun more => s (w :: more)) (place (place b (s []) Black) w White) rest
  end.
(* Black's next move is legal and makes five in a row. *)
Definition finishes (s : strategy) (b : board) (ws : list cell) : Prop :=
  legal (board_after s b ws) (s ws) /\ five (place (board_after s b ws) (s ws) Black) Black.
(* The game goes on after Black's next move: it is legal, White has at least one legal reply to it (the board is not full,
   that would be a draw), and no legal reply gives White five in a row. *)
Definition goes_on (s : strategy) (b : board) (ws : list cell) : Prop :=
  legal (board_after s b ws) (s ws) /\
  (exists r, legal (place (board_after s b ws) (s ws) Black) r) /\
  forall r, legal (place (board_after s b ws) (s ws) Black) r -> ~ five (place (place (board_after s b ws) (s ws) Black) r White) White.

(* s wins against everything White can do: for every infinite list of replies w 0, w 1, w 2, ... there is a round n such
   that, as long as White's replies are legal, the game goes on before round n and Black makes five in a row in round n.
   Value.v proves that Black has such a strategy exactly when black_wins holds. *)
Definition first (w : nat -> cell) (n : nat) : list cell := map w (seq 0 n).
Definition winning_strategy (s : strategy) (b : board) : Prop :=
  forall w : nat -> cell, exists n : nat,
    (forall m, (m < n)%nat -> playable s b (first w m) -> goes_on s b (first w m)) /\
    (playable s b (first w n) -> finishes s b (first w n)).

(* ---------- lemmas about the rules ---------- *)
Lemma same_spec c d : same c d = true <-> c = d.
Proof.
  destruct c as [r q], d as [r' q']; unfold same; cbn. rewrite andb_true_iff, !Z.eqb_eq.
  split; [intros [-> ->]; reflexivity | intros H; inversion H; auto].
Qed.
Lemma same_refl c : same c c = true. Proof. now apply same_spec. Qed.
Lemma same_false c d : same c d = false <-> c <> d.
Proof. rewrite <- same_spec. destruct (same c d); split; congruence. Qed.
Lemma cell_eq_dec (c d : cell) : {c = d} + {c <> d}.
Proof. destruct (same c d) eqn:E; [left; now apply same_spec | right; now apply same_false]. Defined.

Lemma five_ext b b' x : (forall c, b c = b' c) -> five b x -> five b' x.
Proof. intros E (c & d & I & H). exists c, d. split; auto. intros k K. rewrite <- E. auto. Qed.
Lemma legal_ext b b' c : (forall c, b c = b' c) -> legal b c -> legal b' c.
Proof. intros E [H1 H2]. split; auto. now rewrite <- E. Qed.
Lemma place_ext b b' c x : (forall c, b c = b' c) -> forall d, place b c x d = place b' c x d.
Proof. intros E d. unfold place. now destruct (same c d). Qed.

(* boards with the same stones have the same value *)
Lemma black_wins_ext b : black_wins b -> forall b', (forall c, b c = b' c) -> black_wins b'.
Proof.
  induction 1 as [b c L F | b c L [r0 R0] N W IH]; intros b' E.
  - apply wins_now with c; [now apply (legal_ext b) | now apply (five_ext (place b c Black)), F; apply place_ext].
  - pose proof (fun d => eq_sym (place_ext b b' c Black E d)) as E1.
    apply wins_later with c; [now apply (legal_ext b) | exists r0; apply (legal_ext (place b c Black)); auto | |];
      intros r R; pose proof (legal_ext _ _ _ E1 R) as R'.
    + intros F. apply (N r R'). apply (five_ext (place (place b' c Black) r White)); auto. now apply place_ext.
    + apply (IH r R'). apply place_ext. auto.
Qed.

(* ---------- from the definition by moves to an explicit strategy ---------- *)
(* finite choice: one strategy for each of the finitely many cells *)
Lemma choose (P : cell -> strategy -> Prop) (l : list cell) :
  (forall c, In c l -> exists s, P c s) -> exists S : cell -> strategy, forall c, In c l -> P c (S c).
Proof.
  induction l as [| a l IH]; intros H.
  - exists (fun _ _ => (0, 0)). intros c [].
  - destruct IH as [S HS]; [intros c I; apply H; now right |]. destruct (H a) as [s Hs]; [now left |].
    exists (fun c => if cell_eq_dec c a then s else S c). intros c I. destruct (cell_eq_dec c a) as [-> | N]; auto.
    destruct I as [-> | I]; [congruence | auto].
Qed.
Definition range : list Z := map Z.of_nat (seq 0 11).
Definition all_cells : list cell := list_prod range range.
Lemma all_cells_spec c : on_board c -> In c all_cells.
Proof.
  destruct c as [r q]. unfold on_board, size; cbn [fst snd]. intros [H1 H2]. apply in_prod; apply in_map_iff.
  - exists (Z.to_nat r). split; [lia | apply in_seq; lia].
  - exists (Z.to_nat q). split; [lia | apply in_seq; lia].
Qed.

Lemma first_S w n : first w (S n) = w O :: first (fun k => w (S k)) n.
Proof. unfold first. cbn. f_equal. rewrite <- seq_shift, map_map. reflexivity. Qed.

Lemma on_board_dec c : {on_board c} + {~ on_board c}.
Proof.
  unfold on_board. destruct (Z_le_dec 0 (fst c)), (Z_lt_dec (fst c) size), (Z_le_dec 0 (snd c)), (Z_lt_dec (snd c) size);
    (left; lia) || (right; lia).
Defined.
Lemma legal_dec b c : {legal b c} + {~ legal b c}.
Proof.
  unfold legal. destruct (on_board_dec c); [| right; tauto]. destruct (b c); [right; intros []; congruence | left; auto].
Defined.

(* If Black can force a win, he has a winning strategy. (Value.v has the other direction.) *)
Theorem black_wins_strategy b : black_wins b -> exists s, winning_strategy s b.
Proof.
  induction 1 as [b c L F | b c L R N W IH].
  - exists (fun _ => c). intros w. exists O. split; [intros m M; lia | intros _; split; assumption].
  - set (after := fun r => place (place b c Black) r White) in *.
    destruct (choose (fun r s => legal (place b c Black) r -> winning_strategy s (after r)) all_cells) as [S HS].
    { intros r _. destruct (legal_dec (place b c Black) r) as [H | H].
      - destruct (IH r H) as [s Hs]. exists s. auto.
      - exists (fun _ => c). tauto. }
    exists (fun ws => match ws with [] => c | r :: rest => S r rest end).
    intros w. destruct (legal_dec (place b c Black) (w O)) as [H | H].
    + destruct (HS (w O) (all_cells_spec _ (proj1 H)) H (fun k => w (Datatypes.S k))) as [n Hn].
      destruct Hn as [Hm Hf]. exists (Datatypes.S n). split.
      * intros [| m] M P; [split; [exact L | split; [exact R | exact N]] |].
        rewrite first_S in P |- *. destruct P as [_ P]. apply (Hm m); [lia | exact P].
      * rewrite first_S. intros [_ P]. exact (Hf P).
    + exists 1%nat. split; [| intros [P _]; contradiction].
      intros m M _. replace m with O by lia. split; [exact L | split; [exact R | exact N]].
Qed.
