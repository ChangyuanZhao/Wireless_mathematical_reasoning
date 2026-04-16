"""
Label: s02_fda_range_angle
Scenario: Frequency Diverse Array (FDA) radar — joint range-angle estimation.
"""

LABEL = "s02_fda_range_angle"

SCENARIO = """
## FDA Radar — CRB for Joint Range-Angle Estimation

### Signal Model
A Frequency Diverse Array with M elements. Element m transmits at frequency:
  f_m = f_c + m*Delta_f,   m = 0,...,M-1  (Delta_f << f_c)

After narrowband approximation the steering vector is:
  [a(R,theta)]_m = exp(j*m*(psi - xi*R))

where:
  psi = 2*pi*d*f_c*sin(theta)/c        (angle-dependent phase, psi' = d(psi)/d(theta))
  xi  = 4*pi*Delta_f/c                 (range-frequency coupling coefficient)

Observation model:
  r = alpha * a(R,theta) + n,   n ~ CN(0, sigma^2*I_M)

Parameters to estimate: [theta, R]
Known: alpha, sigma^2, f_c, d, Delta_f, c, M

### Tool: Slepian-Bangs Formula
  F_ij = (2*|alpha|^2/sigma^2) * Re[ (da/dtheta_i)^H (da/dtheta_j) ]

### Task
Derive the Fisher information matrix for joint estimation of [theta, R] for the FDA
observation model above, and obtain the corresponding CRBs.

Then consider a second independent snapshot with frequency increment Delta_f2 != Delta_f.
Derive the combined information matrix and the CRBs after fusion.

You may choose your own derivation path and intermediate variables. Keep the expressions
exact; finite-index sums may be represented in polynomial form in M.

### Required outputs (report all of these in DERIVED JSON)
  F_theta_theta, F_RR, F_theta_R,
  det_F,
  F_comb_11, F_comb_12, F_comb_22,
  det_F_comb,
  CRB_theta, CRB_R
"""
