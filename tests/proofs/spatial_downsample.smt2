(set-logic QF_LIA)
; Architectural spatial downsampling and minimum_size invariants from graph.py:ARCHITECTURES.
; Proves:
;   1. ResNet50 (S >= 32): five ceil(S/2) stages keep spatial size >= 1.
;   2. DenseNet121 (S >= 32): two ceil(S/2) + three floor(S/2) stages keep spatial size >= 1.
;   3. InceptionV3 & InceptionResNetV2 (S >= 75): seven-stage VALID chain keeps spatial size >= 1.
;   4. Tightness: S = 74 collapses Inception output spatial size to 0.

; --- ResNet50 ---
(declare-fun r0 () Int)
(declare-fun r1 () Int)
(declare-fun r2 () Int)
(declare-fun r3 () Int)
(declare-fun r4 () Int)
(declare-fun r5 () Int)
(assert (>= r0 32))
(assert (= r1 (div (+ r0 1) 2)))
(assert (= r2 (div (+ r1 1) 2)))
(assert (= r3 (div (+ r2 1) 2)))
(assert (= r4 (div (+ r3 1) 2)))
(assert (= r5 (div (+ r4 1) 2)))

; --- DenseNet121 ---
(declare-fun d0 () Int)
(declare-fun d1 () Int)
(declare-fun d2 () Int)
(declare-fun d3 () Int)
(declare-fun d4 () Int)
(declare-fun d5 () Int)
(assert (>= d0 32))
(assert (= d1 (div (+ d0 1) 2)))
(assert (= d2 (div (+ d1 1) 2)))
(assert (= d3 (div d2 2)))
(assert (= d4 (div d3 2)))
(assert (= d5 (div d4 2)))

; --- InceptionV3 / InceptionResNetV2 ---
(declare-fun i0 () Int)
(declare-fun i1 () Int)
(declare-fun i2 () Int)
(declare-fun i3 () Int)
(declare-fun i4 () Int)
(declare-fun i5 () Int)
(declare-fun i6 () Int)
(declare-fun i7 () Int)
(assert (>= i0 75))
(assert (= i1 (div (- i0 1) 2)))
(assert (= i2 (- i1 2)))
(assert (= i3 (div (- i2 1) 2)))
(assert (= i4 (- i3 2)))
(assert (= i5 (div (- i4 1) 2)))
(assert (= i6 (div (- i5 1) 2)))
(assert (= i7 (div (- i6 1) 2)))

; --- Tightness witness at S = 74 ---
(declare-fun t0 () Int)
(declare-fun t1 () Int)
(declare-fun t2 () Int)
(declare-fun t3 () Int)
(declare-fun t4 () Int)
(declare-fun t5 () Int)
(declare-fun t6 () Int)
(declare-fun t7 () Int)
(assert (= t0 74))
(assert (= t1 (div (- t0 1) 2)))
(assert (= t2 (- t1 2)))
(assert (= t3 (div (- t2 1) 2)))
(assert (= t4 (- t3 2)))
(assert (= t5 (div (- t4 1) 2)))
(assert (= t6 (div (- t5 1) 2)))
(assert (= t7 (div (- t6 1) 2)))

(assert (not (and
  (>= r5 1)
  (>= d5 1)
  (>= i1 1) (>= i2 1) (>= i3 1) (>= i4 1) (>= i5 1) (>= i6 1) (>= i7 1)
  (= t7 0)
)))

(check-sat)
