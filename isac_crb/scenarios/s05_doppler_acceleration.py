"""
Label: s05_doppler_acceleration
Scenario: Higher-order Doppler — CRB for joint velocity and acceleration estimation
from a coherent pulse train with quadratic phase model.
"""

LABEL = "s05_doppler_acceleration"

SCENARIO = """
## Higher-Order Doppler — CRB for Joint Velocity and Acceleration

### Signal Model
A radar transmits L coherent pulses. The received baseband signal at pulse l is:

  y_l = alpha * s * exp(j*omega_v*l*T_r + j*omega_a*(l*T_r)^2) + n_l,
  n_l ~ CN(0, sigma^2) i.i.d.,   l = 0,...,L-1

where:
  omega_v = 4*pi*v/lambda   (linear Doppler phase rate)
  omega_a = 4*pi*a/lambda   (quadratic acceleration phase rate)
  T_r: pulse repetition interval
  |alpha| = |s| = 1

Parameters to estimate: [omega_v, omega_a]
Known: L, T_r, sigma^2

### Tool: Slepian-Bangs Formula
  F_ij = (2/sigma^2) * Re[ sum_{l=0}^{L-1} conj(d(mu_l)/d(theta_i)) * d(mu_l)/d(theta_j) ]

### Task
Derive the 2x2 Fisher information matrix for joint estimation of [omega_v, omega_a]
from the coherent pulse train model above, and obtain the corresponding CRBs.

You may use any intermediate representation of the phase or mean signal that you find
useful. Keep exact symbolic expressions; finite-index sums may be written in polynomial
form in L and T_r.

### Required outputs (report all of these in DERIVED JSON)
  F_vv, F_aa, F_va,
  det_F,
  CRB_omega_v, CRB_omega_a
"""
