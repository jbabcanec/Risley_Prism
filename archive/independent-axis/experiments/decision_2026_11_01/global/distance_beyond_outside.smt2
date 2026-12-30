(set-logic QF_NRA)
(declare-fun d_W () Real)
(assert (= d_W (+ 126 (/ 1 1000))))
(assert (or (< d_W 124) (> d_W 126)))
