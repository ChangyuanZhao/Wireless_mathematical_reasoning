"""
Label: s03_clutter_limited_crb
Scenario: Clutter-limited radar — CRB for angle estimation with colored noise.
Simplified to scalar inner products only (no explicit matrix construction).
"""

LABEL = "s03_clutter_limited_crb"

SCENARIO = """
## Clutter-Limited Radar — CRB for Angle Estimation

### Signal Model
A ULA with M antennas (spacing d = lambda/2, elements m = 0,...,M-1).
Target at theta_t, one clutter scatterer at theta_c = theta_t (collocated).

  [a(theta)]_m = exp(j*pi*m*sin(theta)),   m = 0,...,M-1
  [da(theta)/d(theta)]_m = j*pi*m*cos(theta) * exp(j*pi*m*sin(theta))

Parameter to estimate: theta_t.
Known: sigma^2, gamma, M.  |alpha| = |s| = 1.

### FIM — scalar formula (Sherman-Morrison already applied)
For C = sigma^2*I + gamma*a_c*a_c^H, the Sherman-Morrison formula gives:

  F_theta_theta = (2/sigma^2) * A - (2*gamma / (sigma^2 * (sigma^2 + gamma*M))) * B

where A and B are real scalar sums (both evaluated at theta_c = theta_t):

  A = sum_{m=0}^{M-1} (pi*m*cos(theta_t))^2
    = pi^2 * cos(theta_t)^2 * sum_{m=0}^{M-1} m^2

  B = (sum_{m=0}^{M-1} pi*m*cos(theta_t))^2
    = pi^2 * cos(theta_t)^2 * (sum_{m=0}^{M-1} m)^2

Note: ||a_c||^2 = M because each element has magnitude 1.

### Task
Using the scalar FIM expression above, derive the clutter-limited Fisher information for
theta_t and the corresponding CRB. Also derive the clutter-free benchmark bound obtained
when the clutter term is removed.

You may introduce any intermediate scalar sums or helper quantities you find useful, but
keep the final expressions exact. Finite sums may be reduced to polynomial form in M.

### Required outputs (report all of these in DERIVED JSON)
  A_sum, B_sum, A, B,
  F_theta_theta,
  CRB_theta_t, CRB_free
"""
