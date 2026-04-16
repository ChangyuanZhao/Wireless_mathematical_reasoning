"""
Label: s04_3d_nearfield_localization
Scenario: Near-field UPA localization — simplified 2x2 FIM for range and elevation.
"""

LABEL = "s04_3d_nearfield_localization"

SCENARIO = """
## Near-Field UPA — CRB for Range and Elevation

### Signal Model
A 2D UPA lies in the xy-plane with element indices
  p = 0,...,M_x-1,   q = 0,...,M_y-1
and spacing d = lambda/2.

The target has range R, elevation theta, and known azimuth phi_a.
We estimate only the parameter pair [R, theta].

For element (p,q), define the projected index
  L_pq = p*cos(phi_a) + q*sin(phi_a)

Under the second-order near-field expansion, the phase is
  psi_pq = -kappa*cos(theta)*L_pq + (kappa*d/(2*R))*Q_pq

where
  Q_pq = p**2 + q**2 - cos(theta)**2 * L_pq**2

Observation model:
  r_pq = alpha * exp(j*psi_pq) + n_pq,
  n_pq ~ CN(0, sigma^2)

Known: alpha (through alpha_sq = |alpha|^2), sigma^2, kappa, d, M_x, M_y, phi_a.

### Useful derivatives (given)
Use the identities below directly:

  dpsi_dR = -(kappa*d/(2*R**2)) * Q_pq

  dpsi_dtheta = kappa*sin(theta)*L_pq
                + (kappa*d/R)*sin(theta)*cos(theta)*L_pq**2

### Tool: Slepian-Bangs Formula
Since only the phase depends on the unknown parameters,

  F_ij = (2*alpha_sq/sigma_sq) *
         sum_{p=0}^{M_x-1} sum_{q=0}^{M_y-1}
         (dpsi_pq/deta_i) * (dpsi_pq/deta_j)

for eta = [R, theta].

### Task
Using the provided phase model and derivative identities, derive the 2x2 Fisher
information matrix for [R, theta], its determinant, and the corresponding CRBs.

Keep the expressions symbolic and exact. Finite sums may be reduced to polynomial
form in M_x and M_y, but do not introduce unnecessary auxiliary variables.

### Required outputs (report all of these in DERIVED JSON)
  dpsi_dR, dpsi_dtheta,
  F_RR, F_tt, F_Rt,
  det_F,
  CRB_R, CRB_theta
"""
