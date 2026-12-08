(set-logic QF_LIA)
; TensorFlow SAME spatial padding invariants for radimagenet_mlx.mlx_model._same_padding_widths.
; Proves nonnegativity, odd-pixel-after placement, full window coverage, and output size match
; across positive spatial sizes S, kernel widths K, and strides T in {1, 2, 3, 4}.

(declare-fun S () Int)
(declare-fun K () Int)
(declare-fun T () Int)
(declare-fun O () Int)
(declare-fun OT () Int)
(declare-fun O1T () Int)
(declare-fun needed () Int)
(declare-fun total () Int)
(declare-fun before () Int)
(declare-fun after () Int)
(declare-fun padded () Int)

(assert (>= S 1))
(assert (>= K 1))
(assert (or (= T 1) (= T 2) (= T 3) (= T 4)))

(assert (= O (ite (= T 1) S
             (ite (= T 2) (div (+ S 1) 2)
             (ite (= T 3) (div (+ S 2) 3)
                          (div (+ S 3) 4))))))
(assert (= OT (ite (= T 1) O
              (ite (= T 2) (* 2 O)
              (ite (= T 3) (* 3 O)
                           (* 4 O))))))
(assert (= O1T (- OT T)))

(assert (= needed (+ O1T K)))
(assert (= total (ite (> (- needed S) 0) (- needed S) 0)))
(assert (= before (div total 2)))
(assert (= after (- total before)))
(assert (= padded (+ before S after)))

(assert (not (and
  (>= O 1)
  (< O1T S)
  (<= S OT)
  (>= before 0)
  (>= after 0)
  (<= 0 (- after before))
  (<= (- after before) 1)
  (>= padded (+ O1T K))
  (=> (> total 0)
      (= (+ (ite (= T 1) (- padded K)
            (ite (= T 2) (div (- padded K) 2)
            (ite (= T 3) (div (- padded K) 3)
                         (div (- padded K) 4))))
            1)
         O))
)))

(check-sat)
