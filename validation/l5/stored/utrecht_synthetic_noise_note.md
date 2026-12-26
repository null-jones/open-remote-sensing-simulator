# A wrong figure in `utrecht_synthetic.json`

`noise_median_relative_before_blur` there (4.8 % at 560 nm, 7.5 % at 840 nm) is wrong: about 16
times too high. ORSS's noise layer is already a fraction of the radiance, and the script divided it
by the radiance a second time. The other numbers of that file do not depend on it and are
unchanged. The second picture's figures are in `utrecht_synthetic_2.json`.
