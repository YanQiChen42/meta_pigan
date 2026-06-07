import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def carve_model(diameter, h, Vi,
                rho_t=7830.0, Y_t=235e6, rho_p=17700.0,
                E=206e9, nu=0.20, n_val=0.22, mu=0.02):
    """Carve-style penetration model wrapper.

    Parameters
    - diameter: fragment diameter (m)
    - h: plate thickness (m)
    - Vi: impact velocity (m/s)
    - rho_t: target density (kg/m^3)
    - Y_t: target yield strength (Pa)
    - rho_p: projectile density (kg/m^3)

    Returns tuple (Vbl, Vr) where Vr is residual velocity (m/s).
    """
    a = diameter / 2.0
    # follow original script formulas but accept parameters
    E = float(E)
    Y = float(Y_t)

    gamma = np.sqrt((2 * (1 + nu) * Y) / (np.sqrt(3) * E))

    As = (2.0/3.0) * (1 + np.log(2 * E / (3 * Y)))
    Bs = 0.5 * ((1 + np.log(2)) / (1 - nu) + gamma**2 - 2 * np.log(gamma) - 1)

    alpha_s = np.pi * (a**2) * Y * As * (1 + mu * np.pi / 2)
    beta_s = np.pi * (a**2) * rho_t * Bs * (0.5 + mu * np.pi / 8)

    m = (4.0/3.0) * rho_p * np.pi * (a**3)

    # ballistic limit
    Vbl = np.sqrt((alpha_s / beta_s) * (np.exp((2 * beta_s * h) / m) - 1))

    if Vi <= Vbl:
        Vr = 0.0
    else:
        Vr_sq = (Vi**2 + alpha_s/beta_s) * np.exp(-(2 * beta_s * h) / m) - (alpha_s/beta_s)
        Vr = float(np.sqrt(max(0, Vr_sq)))

    return float(Vbl), Vr


def shijie_model(diameter, h, Vi,
                 rho_t=7830.0, rho_p=17500.0,
                 tau0=2.1e8, n=0.18, Cv=452.0,
                 alpha=7.0e-4, beta=0.9, D=1.0e4, q=5.0):
    """Shijie-style shear-energy model wrapper.

    Returns residual velocity Vr (m/s).
    """
    a = diameter / 2.0
    # follow script: H_global corresponded to plate thickness in examples
    H_global = float(h)
    # local H used for plug mass in original script (used 4e-3); use h/2 as reasonable proxy
    H_local = max(h / 2.0, 1e-6)

    M = (4.0/3.0) * np.pi * (a**3) * rho_p
    m = rho_t * np.pi * (a**2) * (0.5 * H_local)
    gamma_f = ((1 - n) / n) * (H_global / (2 * a))

    def shear_integrand(gamma, V0):
        gamma_dot_m = ((1 - n) / n) * (M / (M + m)) * (V0 / a)
        rate_factor = 1 + (gamma_dot_m / D)**(1 / q)
        C = (alpha * beta / (rho_t * Cv)) * rate_factor * (tau0 / (n + 1))
        return (gamma**n) * rate_factor * np.exp(-C * (gamma**(n + 1)))

    def get_E_shear(V0):
        integral_val, _ = quad(shear_integrand, 0, gamma_f, args=(V0,))
        coeff = (2 * np.pi * n * tau0 * (a**2) * H_global / (1 - n))
        return coeff * integral_val

    KE0 = 0.5 * M * (Vi**2)
    E = get_E_shear(Vi)
    if KE0 > E:
        Vr = float(np.sqrt(2.0 * (KE0 - E) / M))
    else:
        Vr = 0.0

    return Vr


def xie_zhangjian_model(diameter, h, theta_deg, Vi,
                         rho_t=7783.0, rho_p=17700.0,
                         sig_st=1540e6, sig_sp=955e6):
    """Wrapper around Zhang & Jian (simplified) model.

    Returns tuple (v50, Vr).
    """
    from math import cos
    theta_rad = np.radians(theta_deg)
    d = float(diameter)
    h_d_ratio = h / d
    sec_theta = 1.0 / np.cos(theta_rad)

    term_material = ((rho_t / rho_p)**0.7) * ((sig_st / sig_sp)**0.15)

    if 0.56 <= h_d_ratio <= 1.00:
        v50 = 1001 * (h_d_ratio**0.96) * term_material * (sec_theta**0.98)
    elif 1.00 < h_d_ratio <= 2.00:
        v50 = 1022 * (h_d_ratio**1.23) * term_material * (sec_theta**0.85)
    else:
        v50 = 1022 * (h_d_ratio**1.23) * term_material * (sec_theta**0.85)

    if Vi > v50:
        Vr = float(np.sqrt(max(0.0, Vi**2 - v50**2)))
    else:
        Vr = 0.0

    return float(v50), Vr
