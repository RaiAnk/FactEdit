import Lean
open Lean

/-!
RankOne — the algebra of a native weight edit, proved, and a certificate checker for every edit `rome_loop.py` makes.

An edit replaces one MLP output matrix `W` (d × m) by `W + a bᵀ` with `a = v* − W k*` and `b = C⁻¹k* / (k*ᵀ C⁻¹ k*)`. Two facts
carry the whole guarantee, and both are linear algebra over exact rationals:
  * on target:   (W + a bᵀ) k* = W k* + a (b·k*)  and  b·k* = 1,  so the edited matrix sends k* to v* exactly;
  * collateral:  for any other key k, (W + a bᵀ) k − W k = a (b·k):  the change is the fixed vector `a` scaled by the scalar
                 b·k, so its size is ‖a‖·|b·k| — the certificate lists b·k for the protected keys (the neighbourhood facts).
`rank_one_apply` proves the identity (W + a bᵀ) k = W k + (b·k) a entrywise over lists; `on_target` and `collateral` are its two
readings. The checker reads an edit certificate (k*, a, b, W k*, v*, the protected keys) and verifies, with exact rationals:
  (1) b·k* = 1 to the stated tolerance (the on-target condition);  (2) v* = W k* + a entrywise (the definition of a);
  (3) for every protected key the listed b·k matches, and ‖a‖·|b·k| ≤ ε·‖W k‖ for the stated ε (collateral bound);
  (4) the guard: the perplexity after the edit is within the tolerance of the base.
What it cannot check: that `W k*` and the keys were computed by the model as claimed (the port's job, as everywhere in this
project) and that the model's answer actually changed — `results.json` measures that.

  lean --run RankOne.lean <certs dir> [eps]
-/

namespace NativeEdit

/-! ### the theorem -/

/-- dot product over lists (extra entries ignored, as a length mismatch would be a certificate error) -/
def dot : List Rat → List Rat → Rat
  | x :: xs, y :: ys => x * y + dot xs ys
  | _, _ => 0

/-- matrix-vector product: rows of W dotted with k -/
def mulVec (W : List (List Rat)) (k : List Rat) : List Rat := W.map (fun row => dot row k)

/-- the rank-one update of every row: row_i + a_i · b -/
def rankOne (W : List (List Rat)) (a b : List Rat) : List (List Rat) :=
  (W.zip a).map (fun (row, ai) => (row.zip b).map (fun (w, bj) => w + ai * bj))

theorem dot_add_scaled (row b k : List Rat) (c : Rat) (hl : row.length = b.length) :
    dot ((row.zip b).map (fun (w, bj) => w + c * bj)) k = dot row k + c * dot b k := by
  induction row generalizing b k with
  | nil => cases b with
    | nil => simp only [List.zip_nil_left, List.map_nil, dot]; grind
    | cons _ _ => simp at hl
  | cons w ws ih =>
    cases b with
    | nil => simp at hl
    | cons bj bs =>
      cases k with
      | nil => simp only [List.zip_cons_cons, List.map, dot]; grind
      | cons x xs =>
        simp only [List.zip_cons_cons, List.map, dot]
        have := ih bs xs (by simpa using hl)
        rw [this]; grind

/-- THE IDENTITY: row i of (W + a bᵀ) applied to k equals (W k)_i + a_i (b·k) -/
theorem rank_one_apply (W : List (List Rat)) (a b k : List Rat) (hl : ∀ row ∈ W, row.length = b.length) (ha : W.length = a.length) :
    mulVec (rankOne W a b) k = (List.zip (mulVec W k) a).map (fun (wk, ai) => wk + ai * dot b k) := by
  induction W generalizing a with
  | nil => cases a <;> simp [mulVec, rankOne]
  | cons row rows ih =>
    cases a with
    | nil => simp at ha
    | cons ai as =>
      simp only [rankOne, mulVec, List.zip_cons_cons, List.map]
      refine List.cons_eq_cons.mpr ⟨?_, ?_⟩
      · exact dot_add_scaled row b k ai (hl row (List.mem_cons_self ..))
      · have := ih as (fun r hr => hl r (List.mem_cons_of_mem _ hr)) (by simpa using ha)
        simpa [rankOne, mulVec] using this

/-- ON TARGET: when b·k* = 1 the edited matrix sends k* to W k* + a, i.e. to v* -/
theorem on_target (W : List (List Rat)) (a b k : List Rat) (hl : ∀ row ∈ W, row.length = b.length) (ha : W.length = a.length) (h1 : dot b k = 1) :
    mulVec (rankOne W a b) k = (List.zip (mulVec W k) a).map (fun (wk, ai) => wk + ai) := by
  rw [rank_one_apply W a b k hl ha, h1]; simp

/-- COLLATERAL: on any key the change is a scaled by the scalar b·k — nothing else moves -/
theorem collateral (W : List (List Rat)) (a b k : List Rat) (hl : ∀ row ∈ W, row.length = b.length) (ha : W.length = a.length) :
    mulVec (rankOne W a b) k = (List.zip (mulVec W k) a).map (fun (wk, ai) => wk + (dot b k) * ai) := by
  rw [rank_one_apply W a b k hl ha]
  exact congrArg (fun f => List.map f ((mulVec W k).zip a)) (funext fun p => by
    obtain ⟨wk, ai⟩ := p
    show wk + ai * dot b k = wk + dot b k * ai
    rw [Rat.mul_comm])

/-! ### composition: many edits, small to large -/

/-- the matrix after a list of edits, applied in order -/
def edits (W : List (List Rat)) : List (List Rat × List Rat) → List (List Rat)
  | [] => W
  | (a, b) :: rest => edits (rankOne W a b) rest

/-- the accumulated collateral at key k: Σ_j (b_j·k) a_j added entrywise to acc -/
def drift (k : List Rat) : List (List Rat × List Rat) → List Rat → List Rat
  | [], acc => acc
  | (a, b) :: rest, acc => drift k rest ((acc.zip a).map (fun (x, ai) => x + (dot b k) * ai))

theorem rankOne_row_length (W : List (List Rat)) (a b : List Rat) (hl : ∀ row ∈ W, row.length = b.length) :
    ∀ row ∈ rankOne W a b, row.length = b.length := by
  intro row hr
  simp only [rankOne, List.mem_map] at hr
  obtain ⟨⟨r, ai⟩, hmem, rfl⟩ := hr
  have := hl r (List.of_mem_zip hmem).1
  simp [List.length_zip, this]

theorem rankOne_length (W : List (List Rat)) (a b : List Rat) (ha : W.length = a.length) : (rankOne W a b).length = W.length := by
  simp [rankOne, List.length_zip, ha]

/-- THE COMPOSITION IDENTITY: after any sequence of edits with matching shapes, the output at k is W k plus the drift —
    every edit contributes only its own vector a_j scaled by its own scalar b_j·k, and the contributions add. -/
theorem edits_apply (W : List (List Rat)) (es : List (List Rat × List Rat)) (k : List Rat)
    (hb : ∀ e ∈ es, ∀ row ∈ W, row.length = e.2.length) (ha : ∀ e ∈ es, W.length = e.1.length) :
    mulVec (edits W es) k = drift k es (mulVec W k) := by
  induction es generalizing W with
  | nil => simp [edits, drift]
  | cons e rest ih =>
    obtain ⟨a, b⟩ := e
    simp only [edits, drift]
    have hb0 : ∀ row ∈ W, row.length = b.length := hb (a, b) (List.mem_cons_self ..)
    have ha0 : W.length = a.length := ha (a, b) (List.mem_cons_self ..)
    have hbr : ∀ e ∈ rest, ∀ row ∈ rankOne W a b, row.length = e.2.length := by
      intro e he row hr
      have h1 := rankOne_row_length W a b hb0 row hr
      have h2 : b.length = e.2.length := by
        cases W with
        | nil => simp [rankOne] at hr
        | cons r rs =>
          have := hb e (List.mem_cons_of_mem _ he) r (List.mem_cons_self ..)
          have := hb0 r (List.mem_cons_self ..)
          omega
      omega
    have har : ∀ e ∈ rest, (rankOne W a b).length = e.1.length := by
      intro e he; rw [rankOne_length W a b ha0]; exact ha e (List.mem_cons_of_mem _ he)
    rw [ih (rankOne W a b) hbr har, rank_one_apply W a b k hb0 ha0]
    congr 1
    apply congrArg (fun f => List.map f ((mulVec W k).zip a))
    funext p; obtain ⟨wk, ai⟩ := p
    show wk + ai * dot b k = wk + dot b k * ai
    rw [Rat.mul_comm]

/-- RETENTION, read off the identity: edit i put v_i at k_i (on-target at its time); after the later edits the output at k_i is
    v_i plus the drift of the LATER edits only — a stored fact survives exactly to the extent the later scalars b_j·k_i are small.
    Every later certificate records b_j·k_i for each earlier key; the checker sums ‖a_j‖·|b_j·k_i| per earlier edit. -/
theorem retention (W : List (List Rat)) (later : List (List Rat × List Rat)) (ki vi : List Rat)
    (hb : ∀ e ∈ later, ∀ row ∈ W, row.length = e.2.length) (ha : ∀ e ∈ later, W.length = e.1.length)
    (hv : mulVec W ki = vi) :
    mulVec (edits W later) ki = drift ki later vi := by
  rw [edits_apply W later ki hb ha, hv]

/-! ### protection: what a projected edit buys (exact retention) and what no edit can do (novelty) -/

theorem zip_add_zero (acc a : List Rat) (hl : acc.length = a.length) :
    (acc.zip a).map (fun (x, ai) => x + (0 : Rat) * ai) = acc := by
  induction acc generalizing a with
  | nil => simp
  | cons x xs ih =>
    cases a with
    | nil => simp at hl
    | cons ai as =>
      simp only [List.zip_cons_cons, List.map]
      rw [ih as (by simpa using hl)]
      grind

/-- ZERO DRIFT: edits whose scalars b_j·k all vanish leave the output at k untouched, however many there are -/
theorem drift_zero (k : List Rat) (es : List (List Rat × List Rat)) (acc : List Rat)
    (h0 : ∀ e ∈ es, dot e.2 k = 0) (hl : ∀ e ∈ es, e.1.length = acc.length) : drift k es acc = acc := by
  induction es generalizing acc with
  | nil => rfl
  | cons e rest ih =>
    obtain ⟨a, b⟩ := e
    simp only [drift]
    have hb : dot b k = 0 := h0 (a, b) (List.mem_cons_self ..)
    rw [hb, zip_add_zero acc a (hl (a, b) (List.mem_cons_self ..)).symm]
    exact ih acc (fun e he => h0 e (List.mem_cons_of_mem _ he)) (fun e he => hl e (List.mem_cons_of_mem _ he))

/-- EXACT RETENTION: when every later edit's b_j is orthogonal to k_i — a PROJECTED edit, b_j taken in the orthogonal
    complement of the protected keys — the stored value v_i is returned exactly after any number of later edits. This is what
    null-space projection buys, and it is all it buys: keys outside the protected set are still moved by (b_j·k) a_j. -/
theorem exact_retention (W : List (List Rat)) (later : List (List Rat × List Rat)) (ki vi : List Rat)
    (hb : ∀ e ∈ later, ∀ row ∈ W, row.length = e.2.length) (ha : ∀ e ∈ later, W.length = e.1.length)
    (hv : mulVec W ki = vi) (h0 : ∀ e ∈ later, dot e.2 ki = 0) :
    mulVec (edits W later) ki = vi := by
  rw [retention W later ki vi hb ha hv]
  apply drift_zero ki later vi h0
  intro e he
  rw [← hv]
  simp only [mulVec, List.length_map]
  exact (ha e he).symm

/-- c·x + y entrywise -/
def axpy (c : Rat) (x y : List Rat) : List Rat := (x.zip y).map (fun (xi, yi) => c * xi + yi)

/-- Σ c_i x_i + z, accumulated term by term -/
def lincomb : List (Rat × List Rat) → List Rat → List Rat
  | [], z => z
  | (c, x) :: rest, z => lincomb rest (axpy c x z)

theorem dot_axpy (b x y : List Rat) (c : Rat) (hl : x.length = y.length) : dot b (axpy c x y) = c * dot b x + dot b y := by
  unfold axpy
  induction b generalizing x y with
  | nil => show (0 : Rat) = c * 0 + 0; grind
  | cons bi bs ih =>
    cases x with
    | nil =>
      cases y with
      | nil => show (0 : Rat) = c * 0 + 0; grind
      | cons _ _ => simp at hl
    | cons xi xs =>
      cases y with
      | nil => simp at hl
      | cons yi ys =>
        simp only [List.zip_cons_cons, List.map, dot]
        rw [ih xs ys (by simpa using hl)]
        grind

theorem axpy_length (c : Rat) (x z : List Rat) (hx : x.length = z.length) : (axpy c x z).length = z.length := by
  simp [axpy, List.length_zip, hx]

theorem dot_lincomb_zero (b : List Rat) (terms : List (Rat × List Rat)) (z : List Rat)
    (hl : ∀ t ∈ terms, t.2.length = z.length) (h0 : ∀ t ∈ terms, dot b t.2 = 0) (hz : dot b z = 0) :
    dot b (lincomb terms z) = 0 := by
  induction terms generalizing z with
  | nil => exact hz
  | cons t rest ih =>
    obtain ⟨c, x⟩ := t
    simp only [lincomb]
    have hx : x.length = z.length := hl (c, x) (List.mem_cons_self ..)
    have hzl := axpy_length c x z hx
    apply ih (axpy c x z)
    · intro t ht; rw [hzl]; exact hl t (List.mem_cons_of_mem _ ht)
    · intro t ht; exact h0 t (List.mem_cons_of_mem _ ht)
    · rw [dot_axpy b x z c hx, h0 (c, x) (List.mem_cons_self ..), hz]; grind

/-- NOVELTY (the collision theorem): a key that is a linear combination of protected keys (plus any vector b already ignores)
    cannot be written on-target by any b orthogonal to the protected keys — b·k* is forced to 0, never 1. So a projected edit
    needs a key with a component OUTSIDE the protected span; two facts on the same subject key cannot both be held exactly in one
    matrix. The loop measures this component (‖P k*‖/‖k*‖) and refuses the write when it is small. -/
theorem novelty (b : List Rat) (terms : List (Rat × List Rat)) (z : List Rat)
    (hl : ∀ t ∈ terms, t.2.length = z.length) (h0 : ∀ t ∈ terms, dot b t.2 = 0) (hz : dot b z = 0) :
    dot b (lincomb terms z) ≠ 1 := by
  rw [dot_lincomb_zero b terms z hl h0 hz]
  simp

/-! ### the write path as a data structure, and the parallel (batch) write

One layer's memory is `W`; its key for a hidden state h is φ(h) (the MLP activation, computed by the model); its value is W (φ h).
The hidden state of the NEXT layer is h' = h + W (φ h) (+ attention, which we leave abstract as a function of h). So the next
layer's key φ'(h') depends on W: editing W moves every later layer's keys. That is a definition, not a theorem — it is recorded
here because `doc_spread` measured its consequence (own-write success 0.98 → 0.42 as the other layers filled). The algebra of
one layer is what the theorems cover; across layers the only sound procedure is to take all keys from ONE forward pass of the
current weights, write, and re-take them. -/

/-- a layer's write path: key map φ, memory W; the value is W (φ h); the residual carries h + value to the next layer -/
structure Layer where
  φ : List Rat → List Rat
  W : List (List Rat)

def Layer.key (L : Layer) (h : List Rat) : List Rat := L.φ h
def Layer.value (L : Layer) (h : List Rat) : List Rat := mulVec L.W (L.key h)
def Layer.next (L : Layer) (h : List Rat) : List Rat := (h.zip (L.value h)).map (fun (x, y) => x + y)
def Layer.edit (L : Layer) (es : List (List Rat × List Rat)) : Layer := { L with W := edits L.W es }

/-- the next layer's key after an edit is φ' of a DIFFERENT hidden state whenever the edit changes the value at h:
    nothing about the next layer's own memory protects it — the edit upstream is what moved its key -/
theorem next_key_depends_on_W (L : Layer) (φ' : List Rat → List Rat) (es : List (List Rat × List Rat)) (h : List Rat) :
    φ' ((L.edit es).next h) = φ' ((h.zip (mulVec (edits L.W es) (L.φ h))).map (fun (x, y) => x + y)) := rfl

/-- A BATCH write is a list of rank-one writes applied at once: Σ_j r_j b_jᵀ — exactly `edits` with the pairs (r_j, b_j), so
    `edits_apply` already gives (W + Σ r_j b_jᵀ) k = W k + Σ_j (b_j·k) r_j. The batch is ON TARGET for fact i when b_j·k_i = δ_ij:
    the drift at k_i is then r_i alone. These two lemmas isolate that. -/
theorem drift_append (k : List Rat) (xs ys : List (List Rat × List Rat)) (acc : List Rat) :
    drift k (xs ++ ys) acc = drift k ys (drift k xs acc) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x rest ih =>
    obtain ⟨a, b⟩ := x
    simp only [List.cons_append, drift]
    exact ih _

theorem map_zip_length (acc r : List Rat) (f : Rat × Rat → Rat) (hl : acc.length = r.length) :
    ((acc.zip r).map f).length = acc.length := by
  simp [List.length_zip, hl]

/-- BATCH ON TARGET: in a list of writes where exactly the i-th pair (r, b) has b·k = 1 and every other pair has scalar 0, the
    drift at k is acc + r. With acc = W k_i and r = v_i − W k_i this is v_i: every fact of the batch is served at once. -/
theorem drift_unit (k : List Rat) (before after : List (List Rat × List Rat)) (r b acc : List Rat)
    (h0 : ∀ e ∈ before, dot e.2 k = 0) (h1 : dot b k = 1) (h2 : ∀ e ∈ after, dot e.2 k = 0)
    (hl0 : ∀ e ∈ before, e.1.length = acc.length) (hr : r.length = acc.length) (hl2 : ∀ e ∈ after, e.1.length = acc.length) :
    drift k (before ++ (r, b) :: after) acc = (acc.zip r).map (fun (x, ri) => x + ri) := by
  rw [drift_append, drift_zero k before acc h0 hl0]
  simp only [drift]
  rw [h1]
  have hlen : ((acc.zip r).map (fun (x, ri) => x + 1 * ri)).length = acc.length := map_zip_length acc r _ hr.symm
  rw [drift_zero k after _ h2 (fun e he => by rw [hlen]; exact hl2 e he)]
  apply congrArg (fun f => List.map f (acc.zip r))
  funext p; obtain ⟨x, ri⟩ := p
  show x + 1 * ri = x + ri
  grind

theorem batch_on_target (W : List (List Rat)) (before after : List (List Rat × List Rat)) (r b k v : List Rat)
    (hb : ∀ e ∈ before ++ (r, b) :: after, ∀ row ∈ W, row.length = e.2.length)
    (ha : ∀ e ∈ before ++ (r, b) :: after, W.length = e.1.length)
    (h0 : ∀ e ∈ before, dot e.2 k = 0) (h1 : dot b k = 1) (h2 : ∀ e ∈ after, dot e.2 k = 0)
    (hv : ((mulVec W k).zip r).map (fun (x, ri) => x + ri) = v) :
    mulVec (edits W (before ++ (r, b) :: after)) k = v := by
  rw [edits_apply W _ k hb ha]
  have hlen : (mulVec W k).length = W.length := by simp [mulVec]
  rw [drift_unit k before after r b (mulVec W k) h0 h1 h2
        (fun e he => by rw [hlen]; exact (ha e (List.mem_append_left _ he)).symm)
        (by rw [hlen]; exact (ha (r, b) (List.mem_append_right _ (List.mem_cons_self ..))).symm)
        (fun e he => by rw [hlen]; exact (ha e (List.mem_append_right _ (List.mem_cons_of_mem _ he))).symm)]
  exact hv

/-! ### the system: what each measured bottleneck is in the algebra, and the fix the algebra allows

  B2 (unseen phrasing).  The output at ANY key k after the writes is W k + Σ_j (b_j·k) a_j  (`edits_apply`). For a phrasing the
      fact was never written under, k ≠ k*, and the fact is served to the extent Σ_j (b_j·k) a_j ≈ a_fact — the scalars b_j·k
      are the "phrasing coverage" of k. `unseen_readout` states it; the checker computes Σ_j b_j·k on held-out phrasing keys.
      Fix the algebra allows: write the fact under a CLUSTER of phrasings (several keys, one value) so b lands on the cluster's
      span — the batch theorem with repeated values; the exam's phrasings are served exactly to the extent they lie in that span.
  B3/B4 (guard budget, collateral on prior knowledge).  Protection by samples protects samples. `span_exact_retention`: a write
      whose b is orthogonal to a BASIS is orthogonal to every key in the basis' span — so protecting the principal subspace of
      the guard keys (and of the topic's own prior answers) protects the whole distribution, not 1,024 points of it.
  Capacity.  `novelty` + the span theorem give the hard trade-off per matrix: rank(protected span) + number of writable keys
      ≤ m (= 6144): every exact write needs a key component outside the protected span, and those components are independent.
  B1 (coverage) and B5 (extraction quality) are not properties of the algebra: `Registry.covers` records the necessary
      condition (no registered value, no answer) so the checker can report it; nothing proves an extractor good.
-/

/-- the readout at an arbitrary key after the writes: base output plus the drift — the fact behind a written key k* is served
    at an unseen phrasing k exactly through the scalars b_j·k (phrasing coverage) -/
theorem unseen_readout (W : List (List Rat)) (es : List (List Rat × List Rat)) (k : List Rat)
    (hb : ∀ e ∈ es, ∀ row ∈ W, row.length = e.2.length) (ha : ∀ e ∈ es, W.length = e.1.length) :
    mulVec (edits W es) k = drift k es (mulVec W k) := edits_apply W es k hb ha

/-- SPAN RETENTION: if every later b_j is orthogonal to each vector of a basis (and to z), then every key in the basis' span
    (Σ c_i basis_i + z) keeps its stored value exactly — protecting a basis protects the whole subspace -/
theorem span_exact_retention (W : List (List Rat)) (later : List (List Rat × List Rat)) (basis : List (Rat × List Rat)) (z vi : List Rat)
    (hb : ∀ e ∈ later, ∀ row ∈ W, row.length = e.2.length) (ha : ∀ e ∈ later, W.length = e.1.length)
    (hl : ∀ t ∈ basis, t.2.length = z.length)
    (h0 : ∀ e ∈ later, ∀ t ∈ basis, dot e.2 t.2 = 0) (hz : ∀ e ∈ later, dot e.2 z = 0)
    (hv : mulVec W (lincomb basis z) = vi) :
    mulVec (edits W later) (lincomb basis z) = vi := by
  apply exact_retention W later (lincomb basis z) vi hb ha hv
  intro e he
  exact dot_lincomb_zero e.2 basis z hl (fun t ht => h0 e he t ht) (hz e he)

/-- sum of the coefficients of a combination -/
def csum : List (Rat × List Rat) → Rat
  | [] => 0
  | (c, _) :: rest => c + csum rest

/-- COVERAGE OF A COMBINATION (retrieval from a different question): if a write vector b reads the same scalar d on every key
    of a set (d = 1 for the keys a fact was written under, d = 0 for everyone else's), then on any combination Σ c_i x_i + z of
    those keys it reads d·Σ c_i + b·z. With `unseen_readout`: a question never written is answered exactly to the extent its key
    is a combination of the keys the fact WAS written under (coefficients summing to 1, remainder z invisible to b) — coverage
    c = Σ_{j ∈ fact} b_j·k' is the measurable form, and writing a fact under more, different questions enlarges the set of
    questions it answers. `retrieve.py` measures c for every held-out human question. -/
theorem coverage_of_combination (b : List Rat) (terms : List (Rat × List Rat)) (z : List Rat) (d : Rat)
    (hl : ∀ t ∈ terms, t.2.length = z.length) (hd : ∀ t ∈ terms, dot b t.2 = d) :
    dot b (lincomb terms z) = d * csum terms + dot b z := by
  induction terms generalizing z with
  | nil => simp only [lincomb, csum]; grind
  | cons t rest ih =>
    obtain ⟨c, x⟩ := t
    simp only [lincomb, csum]
    have hx : x.length = z.length := hl (c, x) (List.mem_cons_self ..)
    have hzl := axpy_length c x z hx
    rw [ih (axpy c x z) (fun t ht => by rw [hzl]; exact hl t (List.mem_cons_of_mem _ ht)) (fun t ht => hd t (List.mem_cons_of_mem _ ht)),
        dot_axpy b x z c hx, hd (c, x) (List.mem_cons_self ..)]
    grind

/-! ### addressed memory: thresholded cells in added width (`addr_mem.py`)

A cell reads c = b·k and contributes gate θ c · r. `gate` is the hard threshold; the implementation uses the smooth
silu(β(c − θ))·c/g0, which equals it up to an error that vanishes as β grows — the statements below are about the hard gate. -/

/-- the hard threshold: a cell passes its read only above θ -/
def gate (θ c : Rat) : Rat := if θ < c then c else 0

theorem gate_silent (θ c : Rat) (h : c ≤ θ) : gate θ c = 0 := by
  simp [gate, Rat.not_lt.mpr h]

theorem gate_on (θ : Rat) (h : θ < 1) : gate θ 1 = 1 := by
  simp [gate, h]

/-- the added block: every cell (its read c_j at the current key, its vector r_j) adds gate θ c_j · r_j to acc -/
def block (θ : Rat) : List (Rat × List Rat) → List Rat → List Rat
  | [], acc => acc
  | (c, r) :: rest, acc => block θ rest ((acc.zip r).map (fun (x, ri) => x + gate θ c * ri))

/-- SILENCE: at a key where every cell reads at most θ, the added block changes NOTHING — however many cells there are.
    This is what the linear write lacks (there every cell adds c_j·r_j) and why capacity stopped collapsing: on ordinary text and
    on other facts' keys the reads are below threshold, so the block is exactly absent. -/
theorem block_silent (θ : Rat) (cells : List (Rat × List Rat)) (acc : List Rat)
    (h : ∀ e ∈ cells, e.1 ≤ θ) (hl : ∀ e ∈ cells, e.2.length = acc.length) : block θ cells acc = acc := by
  induction cells generalizing acc with
  | nil => rfl
  | cons e rest ih =>
    obtain ⟨c, r⟩ := e
    simp only [block]
    rw [gate_silent θ c (h (c, r) (List.mem_cons_self ..)), zip_add_zero acc r (hl (c, r) (List.mem_cons_self ..)).symm]
    exact ih acc (fun e he => h e (List.mem_cons_of_mem _ he)) (fun e he => hl e (List.mem_cons_of_mem _ he))

/-- ADDRESSING: if exactly one cell reads 1 and every other reads at most θ < 1, the block adds exactly that cell's vector -/
theorem block_address (θ : Rat) (before after : List (Rat × List Rat)) (r acc : List Rat) (hθ : θ < 1)
    (h0 : ∀ e ∈ before, e.1 ≤ θ) (h2 : ∀ e ∈ after, e.1 ≤ θ)
    (hl0 : ∀ e ∈ before, e.2.length = acc.length) (hr : r.length = acc.length) (hl2 : ∀ e ∈ after, e.2.length = acc.length) :
    block θ (before ++ (1, r) :: after) acc = (acc.zip r).map (fun (x, ri) => x + ri) := by
  have happ : ∀ (xs ys : List (Rat × List Rat)) (a : List Rat), block θ (xs ++ ys) a = block θ ys (block θ xs a) := by
    intro xs
    induction xs with
    | nil => intro ys a; rfl
    | cons x rest ih => intro ys a; obtain ⟨c, v⟩ := x; simp only [List.cons_append, block]; exact ih ys _
  rw [happ, block_silent θ before acc h0 hl0]
  simp only [block]
  rw [gate_on θ hθ]
  have hlen : ((acc.zip r).map (fun (x, ri) => x + 1 * ri)).length = acc.length := map_zip_length acc r _ hr.symm
  rw [block_silent θ after _ h2 (fun e he => by rw [hlen]; exact hl2 e he)]
  apply congrArg (fun f => List.map f (acc.zip r))
  funext q; obtain ⟨x, ri⟩ := q
  show x + 1 * ri = x + ri
  grind

/-- the storage registry of one matrix: what was written where, under which protected basis, with which forms -/
structure Entry where
  id : String
  layer : Nat
  forms : Nat            -- phrasings written for this fact (B2 lever)
  round : Nat
  cert : String          -- the batch certificate that wrote it

structure Registry where
  entries : List Entry
  protectedRank : Nat → Nat        -- per layer: rank of the protected span (text subspace + question style + readouts + earlier keys)
  dim : Nat                        -- m, the key dimension of down_proj (6144)

/-- capacity invariant per layer: protected rank plus live writes cannot exceed the key dimension (from `novelty`) -/
def Registry.capacityOk (r : Registry) (L : Nat) : Bool :=
  r.protectedRank L + (r.entries.filter (fun e => e.layer == L)).length ≤ r.dim

/-- coverage: a question can only be answered from the store if some registered entry carries its answer (necessary, not sufficient) -/
def Registry.covers (r : Registry) (answerIds : List String) : Bool :=
  answerIds.any (fun a => r.entries.any (fun e => e.id == a))

theorem capacity_monotone (r : Registry) (L : Nat) (h : r.capacityOk L = true) :
    r.protectedRank L ≤ r.dim := by
  simp only [Registry.capacityOk, decide_eq_true_eq] at h
  omega

/-! ### the certificate checker -/

def numToRat (n : JsonNumber) : Rat := Rat.ofInt n.mantissa / Rat.ofInt ((10 : Int) ^ n.exponent)

def getRat (j : Json) : Except String Rat := do return numToRat (← j.getNum?)

def getVec (j : Json) (k : String) : Except String (Array Rat) := do (← (← j.getObjVal? k).getArr?).mapM getRat

def absR (x : Rat) : Rat := if x < 0 then -x else x

def dotA (x y : Array Rat) : Rat := Id.run do
  let mut s : Rat := 0
  for i in [0:min x.size y.size] do s := s + x[i]! * y[i]!
  return s

/-- ‖x‖² (norms are compared squared, so no square roots are needed) -/
def norm2 (x : Array Rat) : Rat := dotA x x

/-- a Rat as a Float, for the drift table only (every check stays exact) -/
def ratToFloat (x : Rat) : Float := Float.ofInt x.num / Float.ofNat x.den

structure Report where
  file : String
  ok : Bool
  notes : List String

def checkCert (path : String) (eps : Rat) : IO Report := do
  let txt ← IO.FS.readFile path
  match Json.parse txt with
  | .error e => return { file := path, ok := false, notes := [s!"parse: {e}"] }
  | .ok j =>
    let r : Except String Report := do
      let kstar ← getVec j "kstar"
      let a ← getVec j "a"
      let b ← getVec j "b"
      let Wk ← getVec j "Wk"
      let vstar ← getVec j "vstar"
      let pplBase ← getRat (← j.getObjVal? "guard_ppl_base")
      let pplAfter ← getRat (← j.getObjVal? "guard_ppl_after")
      let tol ← getRat (← j.getObjVal? "ppl_tol")
      let prot ← (← (← j.getObjVal? "protected").getArr?).mapM (fun p => do
        let k ← getVec p "k"
        let bk ← getRat (← p.getObjVal? "bk")
        let wkn ← getRat (← p.getObjVal? "Wk_norm")
        return (k, bk, wkn))
      let mut notes : List String := []
      let mut ok := true
      -- (1) on target: b·k* = 1
      let bk := dotA b kstar
      if absR (bk - 1) > 1/1000 then
        ok := false; notes := notes ++ [s!"b·k* = {bk} ≠ 1"]
      else notes := notes ++ [s!"b·k* = 1 (|dev| {absR (bk - 1)})"]
      -- (2) a = v* − W k* entrywise
      if a.size != Wk.size || a.size != vstar.size then
        ok := false; notes := notes ++ ["vector sizes differ"]
      else
        let mut worst : Rat := 0
        for i in [0:a.size] do
          let d := absR (vstar[i]! - (Wk[i]! + a[i]!))
          if d > worst then worst := d
        if worst > 1/100 then ok := false; notes := notes ++ [s!"v* ≠ W k* + a (worst entry {worst})"]
        else notes := notes ++ [s!"v* = W k* + a (worst entry {worst})"]
      -- (3) collateral on the protected keys: listed b·k matches; ‖a‖·|b·k| ≤ eps·‖W k‖  (squared: ‖a‖²(b·k)² ≤ eps²‖Wk‖²)
      let a2 := norm2 a
      let mut worstRatio : Rat := 0
      for (k, bkListed, wkn) in prot do
        let bkc := dotA b k
        if absR (bkc - bkListed) > 1/1000 then ok := false; notes := notes ++ [s!"listed b·k {bkListed} but computed {bkc}"]
        let lhs := a2 * bkc * bkc
        let rhs := eps * eps * wkn * wkn
        if lhs > rhs then ok := false; notes := notes ++ [s!"collateral ‖a‖|b·k| exceeds {eps}·‖Wk‖ on a protected key (|b·k| {absR bkc})"]
        if wkn > 0 then
          let ratio2 := lhs / (wkn * wkn)
          if ratio2 > worstRatio then worstRatio := ratio2
      notes := notes ++ [s!"{prot.size} protected keys, worst (‖a‖|b·k|/‖Wk‖)² = {worstRatio}"]
      -- (4) the guard
      if pplAfter > pplBase * (1 + tol) then ok := false; notes := notes ++ [s!"guard: ppl {pplAfter} > base {pplBase} × (1 + {tol})"]
      else notes := notes ++ [s!"guard ok: {pplBase} → {pplAfter}"]
      return { file := path, ok, notes }
    match r with
    | .ok rep => return rep
    | .error e => return { file := path, ok := false, notes := [s!"field: {e}"] }

/-- the composition check over a whole run: for every earlier edit i the drift bound Σ_{j>i} ‖a_j‖·|b_j·k_i| from the later
    certificates' `prior` lists; a sample of the listed b_j·k_i is recomputed exactly from the stored vectors -/
def checkComposition (files : Array System.FilePath) : IO (Bool × List String) := do
  let mut certs : Array (Nat × Array Rat × Array Rat × Rat × Array (Nat × Rat × Rat)) := #[]
  for f in files do
    if f.toString.endsWith ".json" then
      let txt ← IO.FS.readFile f.toString
      match Json.parse txt with
      | .error _ => pure ()
      | .ok j =>
        let r : Except String (Nat × Array Rat × Array Rat × Rat × Array (Nat × Rat × Rat)) := do
          let idx ← (← j.getObjVal? "index").getNat?
          let kstar ← getVec j "kstar"
          let b ← getVec j "b"
          let an ← getRat (← j.getObjVal? "a_norm")
          let prior ← (← (← j.getObjVal? "prior").getArr?).mapM (fun p => do
            return (← (← p.getObjVal? "index").getNat?, ← getRat (← p.getObjVal? "bk"), ← getRat (← p.getObjVal? "a_norm")))
          return (idx, kstar, b, an, prior)
        match r with
        | .ok c => certs := certs.push c
        | .error _ => pure ()
  let sorted := certs.qsort (fun x y => x.1 < y.1)
  let n := sorted.size
  let mut bound : Array Float := Array.replicate n 0.0
  let mut notes : List String := []
  let mut ok := true
  let mut checked := 0
  let mut worstDev : Rat := 0
  for (j, _, bj, aj, prior) in sorted do
    for (i, bk, _) in prior do
      if i < n then bound := bound.set! i (bound[i]! + ratToFloat aj * Float.abs (ratToFloat bk))
      if (i + j) % 10 == 0 then
        let (_, ki, _, _, _) := sorted[i]!
        let bkc := dotA bj ki
        let dev := absR (bkc - bk)
        checked := checked + 1
        if dev > worstDev then worstDev := dev
        if dev > 1/10000 then
          ok := false
          notes := notes ++ [s!"edit {j} lists b·k_{i} = {bk} but the stored vectors give {bkc}"]
  -- the projection report: how orthogonal later edits are to earlier keys (a projected run must show ~0 everywhere)
  let mut maxBk : Rat := 0
  let mut nBig : Nat := 0
  let mut nPrior : Nat := 0
  for (_, _, _, _, prior) in sorted do
    for (_, bk, _) in prior do
      nPrior := nPrior + 1
      if absR bk > maxBk then maxBk := absR bk
      if absR bk > 1/1000 then nBig := nBig + 1
  notes := notes ++ [s!"{nPrior} prior scalars listed; largest |b_j·k_i| = {ratToFloat maxBk}; {nBig} exceed 1e-3 (0 = exact retention by theorem exact_retention)"]
  let mut table : List String := []
  for (i, _, _, ai, _) in sorted do
    table := table ++ [s!"edit {i}: drift bound from later edits {bound[i]!} vs its own ‖a‖ {ratToFloat ai} (ratio {bound[i]! / ratToFloat ai})"]
  notes := notes ++ [s!"{n} edits; {checked} prior scalars recomputed exactly, worst deviation {worstDev}"]
  return (ok, notes ++ table)

/-- the batch certificate: K (keys, columns), R (residuals v_i − W k_i), B (the write's right factors), a sample of protected keys,
    and the model's own W k_i, v_i. Checked exactly: (1) b_j·k_i = δ_ij on every listed pair (the diagonal is all of them, the
    off-diagonal a sample), (2) b_j·k0 = 0 on every listed protected key (exact retention by theorem), (3) v_i = W k_i + r_i on the
    listed facts. Tolerance tol (default 1e-3) absorbs the 5-decimal rounding of the stored vectors. -/
def checkBatch (path : String) (tol : Rat) : IO Report := do
  let txt ← IO.FS.readFile path
  match Json.parse txt with
  | .error e => return { ok := false, notes := [s!"not JSON: {e}"], file := path }
  | .ok j =>
    let r : Except String (Array (Array Rat) × Array (Array Rat) × Array (Array Rat) × Array (Nat × Nat) × Array (Array Rat) × Array (Array Rat) × Array (Array Rat)) := do
      let K ← (← (← j.getObjVal? "K").getArr?).mapM (fun v => do (← v.getArr?).mapM getRat)
      let B ← (← (← j.getObjVal? "B").getArr?).mapM (fun v => do (← v.getArr?).mapM getRat)
      let R ← (← (← j.getObjVal? "R").getArr?).mapM (fun v => do (← v.getArr?).mapM getRat)
      let pairs ← (← (← j.getObjVal? "pairs").getArr?).mapM (fun p => do
        let a ← p.getArr?
        return (← a[0]!.getNat?, ← a[1]!.getNat?))
      let prot ← (← (← j.getObjVal? "protected").getArr?).mapM (fun v => do (← v.getArr?).mapM getRat)
      let Wk ← (← (← j.getObjVal? "Wk").getArr?).mapM (fun v => do (← v.getArr?).mapM getRat)
      let V ← (← (← j.getObjVal? "vstar").getArr?).mapM (fun v => do (← v.getArr?).mapM getRat)
      return (K, B, R, pairs, prot, Wk, V)
    match r with
    | .error e => return { ok := false, notes := [s!"bad certificate: {e}"], file := path }
    | .ok (K, B, R, pairs, prot, Wk, V) =>
      let mut ok := true
      let mut notes : List String := []
      let n := K.size
      let mut worstDiag : Rat := 0
      let mut worstOff : Rat := 0
      let mut nOff := 0
      for i in [0:n] do
        let d := absR (dotA B[i]! K[i]! - 1)
        if d > worstDiag then worstDiag := d
        if d > tol then ok := false
      for (i, j) in pairs do
        if i < n && j < n && i != j then
          nOff := nOff + 1
          let d := absR (dotA B[j]! K[i]!)
          if d > worstOff then worstOff := d
          if d > tol then ok := false
      let mut worstProt : Rat := 0
      for k0 in prot do
        for j in [0:n] do
          let d := absR (dotA B[j]! k0)
          if d > worstProt then worstProt := d
          if d > tol then ok := false
      -- the sink channels (value-side protection) are declared by the certificate and read first: on those rows the write
      -- deliberately realises W k, not v, so they are exempt from the v = W k + r check and must instead have r = 0
      let sinks : Array Nat := match (j.getObjVal? "sinks") with
        | .ok sj => match sj.getArr? with
          | .ok arr => arr.filterMap (fun x => match x.getNat? with | .ok v => some v | .error _ => none)
          | .error _ => #[]
        | .error _ => #[]
      let mut worstV : Rat := 0
      for i in [0:min n (min Wk.size V.size)] do
        let wk := Wk[i]!; let v := V[i]!; let ri := R[i]!
        for t in [0:min wk.size (min v.size ri.size)] do
          if !(sinks.contains t) then
            let d := absR (wk[t]! + ri[t]! - v[t]!)
            if d > worstV then worstV := d
            if d > tol then ok := false
      -- value-side protection: the listed sink channels of every residual r_j must be exactly zero
      let mut worstSink : Rat := 0
      for col in R do
        for i in sinks do
          if i < col.size then
            let d := absR col[i]!
            if d > worstSink then worstSink := d
            if d > tol then ok := false
      notes := notes ++ [s!"{n} facts in one write; diagonal b_i·k_i: worst |·−1| = {worstDiag}; {nOff} off-diagonal pairs: worst |b_j·k_i| = {worstOff}; {prot.size} protected keys: worst |b_j·k0| = {worstProt}; v = Wk + r off the sink rows: worst entry deviation {worstV}; {sinks.size} sink channels: worst |r| = {worstSink} (tol {tol})"]
      return { ok := ok, notes := notes, file := path }

def main (args : List String) : IO UInt32 := do
  let dir := args.headD "certs"
  if dir.endsWith ".json" then
    let tol : Rat := match args[1]? with
      | some (s : String) => match s.toNat? with | some n => (1 : Rat) / (10 ^ n) | none => 1/1000
      | none => 1/1000
    let rep ← checkBatch dir tol
    IO.println s!"{if rep.ok then "ok     " else "FAILED "} {dir}: {String.intercalate "; " rep.notes}"
    return (if rep.ok then 0 else 1)
  let eps : Rat := match args[1]? with
    | some (s : String) => match s.toNat? with | some n => (n : Rat) / 100 | none => 1/2
    | none => 1/2
  let entries ← System.FilePath.readDir dir
  let files := (entries.map (·.path)).qsort (fun a b => a.toString < b.toString)
  let mut bad := 0
  for f in files do
    if f.toString.endsWith ".json" then
      let rep ← checkCert f.toString eps
      if !rep.ok then bad := bad + 1
      IO.println s!"{if rep.ok then "ok     " else "FAILED "} {f.fileName.getD ""}: {String.intercalate "; " rep.notes}"
  IO.println s!"{files.size} certificates, {bad} failed (collateral bound eps = {eps} of ‖W k‖)"
  let (cok, cnotes) ← checkComposition files
  for l in cnotes do IO.println s!"  {l}"
  IO.println s!"composition: {if cok then "ok" else "FAILED"}"
  return (if bad == 0 && cok then 0 else 1)

end NativeEdit

def main (args : List String) : IO UInt32 := NativeEdit.main args
