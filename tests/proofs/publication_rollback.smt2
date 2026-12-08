(set-logic QF_LIA)
; Atomic publication & reverse-order rollback invariant (commits 7c1cc57 / e8af53b).
; States per role: 0 = absent, 1 = prior artifact, 2 = newly staged artifact.
; Roles: 0 = features, 1 = spatial_features, 2 = predictions, 3 = metadata.

(declare-fun init0 () Int)
(declare-fun init1 () Int)
(declare-fun init2 () Int)
(declare-fun init3 () Int)
(assert (or (= init0 0) (= init0 1)))
(assert (or (= init1 0) (= init1 1)))
(assert (or (= init2 0) (= init2 1)))
(assert (or (= init3 0) (= init3 1)))

(declare-fun sel_all () Bool)
(declare-fun has_cls () Bool)

; Whether each role is written (true) or removed if stale (false).
(declare-fun w0 () Bool)
(declare-fun w1 () Bool)
(declare-fun w2 () Bool)
(declare-fun w3 () Bool)
(assert (= w0 true))
(assert (= w1 sel_all))
(assert (= w2 (and sel_all has_cls)))
(assert (= w3 true))

; Target state after applying role step: 2 if written, 0 if removed.
(declare-fun next0 () Int)
(declare-fun next1 () Int)
(declare-fun next2 () Int)
(declare-fun next3 () Int)
(assert (= next0 (ite w0 2 0)))
(assert (= next1 (ite w1 2 0)))
(assert (= next2 (ite w2 2 0)))
(assert (= next3 (ite w3 2 0)))

; Step at which failure occurs: -1 = success; 0..3 = step index that raises before completion.
(declare-fun fail_step () Int)
(assert (<= -1 fail_step))
(assert (<= fail_step 3))

; Forward mutation up to fail_step, followed by reverse rollback over changed steps.
(declare-fun mid0 () Int)
(declare-fun mid1 () Int)
(declare-fun mid2 () Int)
(declare-fun mid3 () Int)
(assert (= mid0 (ite (or (= fail_step -1) (> fail_step 0)) next0 init0)))
(assert (= mid1 (ite (or (= fail_step -1) (> fail_step 1)) next1 init1)))
(assert (= mid2 (ite (or (= fail_step -1) (> fail_step 2)) next2 init2)))
(assert (= mid3 (ite (or (= fail_step -1) (> fail_step 3)) next3 init3)))

(declare-fun final0 () Int)
(declare-fun final1 () Int)
(declare-fun final2 () Int)
(declare-fun final3 () Int)
(assert (= final0 (ite (= fail_step -1) mid0 (ite (> fail_step 0) init0 mid0))))
(assert (= final1 (ite (= fail_step -1) mid1 (ite (> fail_step 1) init1 mid1))))
(assert (= final2 (ite (= fail_step -1) mid2 (ite (> fail_step 2) init2 mid2))))
(assert (= final3 (ite (= fail_step -1) mid3 (ite (> fail_step 3) init3 mid3))))

(assert (not (and
  (=> (= fail_step -1)
      (and (= final0 (ite w0 2 0))
           (= final1 (ite w1 2 0))
           (= final2 (ite w2 2 0))
           (= final3 (ite w3 2 0))))
  (=> (>= fail_step 0)
      (and (= final0 init0)
           (= final1 init1)
           (= final2 init2)
           (= final3 init3)))
)))

(check-sat)
