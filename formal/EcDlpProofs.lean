/-
  EcDlpProofs.lean — Scoped core arithmetic & algebraic soundness proofs
  for ecdlp-live-toolkit (Lean 4 + core Std/Init only; no Mathlib required).

  Status: Draft (not type-checked on authoring host because `lean` was not installed).
  See formal/README.md for runnable verification (`python3 formal/verify_field_ptx.py`).
-/

namespace EcDlpProofs

/-- Crandall prime for ecdlp-96: p = 2^96 - 17. -/
def P96 : Nat := 2 ^ 96 - 17

/-- `red1_32` correctness: for x < 2^96, x + 17 >= 2^96 iff x >= P96,
    and in that case (x + 17) - 2^96 = x - P96 = x % P96. -/
theorem red1_32_correct (x : Nat) (hx : x < 2 ^ 96) :
    (if x + 17 ≥ 2 ^ 96 then (x + 17) - 2 ^ 96 else x) = x % P96 := by
  unfold P96 at *
  split
  · rename_i hge
    have hp : 2 ^ 96 - 17 ≤ x := by omega
    have hlt : x - (2 ^ 96 - 17) < 2 ^ 96 - 17 := by omega
    have hmod : x % (2 ^ 96 - 17) = x - (2 ^ 96 - 17) := by
      calc x % (2 ^ 96 - 17)
        _ = ((2 ^ 96 - 17) + (x - (2 ^ 96 - 17))) % (2 ^ 96 - 17) := by congr 1; omega
        _ = (x - (2 ^ 96 - 17)) % (2 ^ 96 - 17) := Nat.add_mod_left _ _
        _ = x - (2 ^ 96 - 17) := Nat.mod_eq_of_lt hlt
    omega
  · rename_i hlt
    have hxp : x < 2 ^ 96 - 17 := by omega
    rw [Nat.mod_eq_of_lt hxp]

/-- `fsub32` non-borrow bound: for 0 <= x < y < P96, 2^96 + x - y >= 18 > 17
    and subtracting 17 yields P96 + x - y < P96. -/
theorem fsub32_borrow_exact (x y : Nat) (hx : x < P96) (hy : y < P96) (hxy : x < y) :
    (2 ^ 96 + x - y) ≥ 18 ∧ (2 ^ 96 + x - y) - 17 = P96 + x - y := by
  unfold P96 at *
  omega

/-- Single Crandall fold identity: lo + hi * 2^96 ≡ lo + 17 * hi (mod P96). -/
theorem crandall_fold_mod (lo hi : Nat) :
    (lo + hi * 2 ^ 96) % P96 = (lo + hi * 17) % P96 := by
  have h2 : 2 ^ 96 = P96 + 17 := by
    unfold P96
    omega
  calc
    (lo + hi * 2 ^ 96) % P96
        = (lo + hi * (P96 + 17)) % P96 := by rw [h2]
    _ = ((lo + hi * 17) + P96 * hi) % P96 := by
          congr 1; rw [Nat.mul_add, Nat.mul_comm hi P96]; omega
    _ = (lo + hi * 17) % P96 := by
          rw [Nat.add_mul_mod_self_left]

/-- `C_2` antisymmetric folding identity: swapping a split ideal pair negates
    its contribution v_anti(p, r) = log(p, r) - log(p, p - r). -/
theorem c2_antisym_neg (l1 l2 : Int) :
    l2 - l1 = -(l1 - l2) := by
  omega

/-- `OneMissTable` algebraic elimination soundness over `Int`:
    if b1 + c1 * lq = lz and b2 + c2 * lq = lz, then (c1 - c2) * lq = b2 - b1. -/
theorem one_miss_diff (b1 b2 c1 c2 lq lz : Int)
    (h1 : b1 + c1 * lq = lz) (h2 : b2 + c2 * lq = lz) :
    (c1 - c2) * lq = b2 - b1 := by
  calc
    (c1 - c2) * lq = c1 * lq - c2 * lq := Int.sub_mul c1 c2 lq
    _ = (lz - b1) - (lz - b2) := by
          have hc1 : c1 * lq = lz - b1 := by omega
          have hc2 : c2 * lq = lz - b2 := by omega
          rw [hc1, hc2]
    _ = b2 - b1 := by omega

end EcDlpProofs
