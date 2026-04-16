"""
Label: s01_nearfield_ula
Scenario: Near-field ULA, joint angle-range estimation via spherical wavefront model.
"""

LABEL = "s01_nearfield_ula"

SCENARIO = """
## Near-Field ULA — CRB for Joint Angle and Range Estimation

### Signal Model
A ULA with M antennas (spacing d, reference at m=0) receives a narrowband signal
from a near-field point source at angle theta and range R.

Under the second-order spherical wavefront expansion, the steering vector is:
  [a(R,theta)]_m = exp(j*(2*pi/lambda)*[m*d*sin(theta) - (m*d)^2*cos^2(theta)/(2*R)]),
  m = 0,...,M-1

Observation model:
  r = alpha * a(R,theta) * s + n,   n ~ CN(0, sigma^2 * I_M)

Parameters to estimate: [theta, R]
Known: alpha (|alpha| = 1), sigma^2, lambda, d, M, s (|s|^2 = 1)

### Tool: Slepian-Bangs Formula
For r = alpha*a*s + n with n ~ CN(0, sigma^2*I):
  F_ij = (2*|alpha|^2/sigma^2) * Re[ (da/dtheta_i)^H (da/dtheta_j) ]
Since all phase derivatives are real, this simplifies to:
  F_ij = (2/sigma^2) * sum_{m=0}^{M-1} (d phi_m/d theta_i) * (d phi_m/d theta_j)

### Task
Starting from the steering phase or steering vector, derive the 2x2 Fisher information
matrix for the parameter pair [theta, R] under the model above, and then derive the
corresponding CRBs.

You may introduce any intermediate quantities you find useful, but do not assume
additional identities beyond what is stated in the scenario. Symbolic results should
remain exact; finite-index sums may be kept in polynomial form in M.

### Required outputs (report all of these in DERIVED JSON)
  d_phi_m_d_theta, d_phi_m_d_R,
  F_theta_theta, F_RR, F_theta_R,
  det_F, CRB_theta, CRB_R
"""
