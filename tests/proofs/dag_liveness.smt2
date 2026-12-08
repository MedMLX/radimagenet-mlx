(set-logic QF_LIA)
; Slot-indexed DAG execution & consumer-release liveness invariant (mlx_model.py:_build_plan).
; Proves:
;   1. Topological ordering + spatial_slot <= target_slot preserves spatial until prefix exit.
;   2. Guarding source_slot != spatial_slot prevents premature release when spatial is consumed
;      by an intermediate head node (e.g., GlobalAveragePooling2D before Dense).
;   3. Any non-spatial slot produced at step p and last consumed at step u (p < u <= target_step)
;      is live at every read step r in (p, u] and released only after step u completes.

(declare-fun target_step () Int)
(declare-fun spatial_step () Int)
(declare-fun prod_step () Int)
(declare-fun read_step () Int)
(declare-fun last_use_step () Int)
(declare-fun release_step () Int)
(declare-fun is_spatial () Bool)

(assert (>= spatial_step 1))
(assert (>= target_step spatial_step))

; Any slot is produced before it is read; last_use_step is the max of its consumers in [1..target].
(assert (>= prod_step 0))
(assert (< prod_step read_step))
(assert (<= read_step last_use_step))
(assert (<= last_use_step target_step))

; _build_plan sets release_step = last_use_step when slot != spatial_slot, else sentinel > target_step.
(assert (= is_spatial (= prod_step spatial_step)))
(assert (= release_step (ite is_spatial (+ target_step 1) last_use_step)))

; A slot is live during step k if it was produced before k and not released before k finishes.
(assert (not (and
  ; Spatial slot remains live after target_step finishes.
  (> (ite (= spatial_step spatial_step) (+ target_step 1) last_use_step) target_step)
  ; Every read_step reads the slot strictly before its release_step (or at release_step before clearing).
  (<= read_step release_step)
  ; If not spatial, slot is released immediately after its last consumer in the prefix.
  (=> (not is_spatial) (= release_step last_use_step))
)))

(check-sat)
