# -*- coding: utf-8 -*-
"""Table 2 of the paper: grid-refinement metrics for the 2-D Green's function
validation. Reads rev_ana_<scheme>_<n>.npz produced by run_greens_function.py
for scheme in {weno5, mrweno5} and n in {100, 200, 300}, and prints, for every
receiver (r = 0.3, 0.6): peak ratio, cross-correlation arrival-time error and
relative L2 error in the main-pulse window.
Usage:  python compute_greens_metrics.py
"""
import numpy as np

f0 = 6.25

def analytic(tA, r, f0, c=1.0):
    """2-D Green's function of the acoustic equation for a temporal Ricker
    point source, evaluated by numerical integration (see Section 5.3)."""
    def ricker(t):
        tau = np.pi * f0 * (t - 1.0 / f0)
        return (1 - 2 * tau ** 2) * np.exp(-tau ** 2)
    def dricker(t):
        tau = np.pi * f0 * (t - 1.0 / f0)
        return -2 * np.pi ** 2 * f0 ** 2 * (t - 1.0 / f0) * (3 - 2 * tau ** 2) * np.exp(-tau ** 2)
    nu = 3000
    tmask = tA > r / c + 1e-12
    pA = np.zeros_like(tA)
    tv = tA[tmask]
    u = np.linspace(0, 1, nu)[None, :]
    u0 = np.arccosh(c * tv / r)[:, None]
    uu = u * u0
    integ = np.trapezoid(dricker(tv[:, None] - (r / c) * np.cosh(uu)), dx=u0 / nu, axis=1)
    bnd = ricker(np.zeros(1))[0] * c / np.sqrt(c ** 2 * tv ** 2 - r ** 2)
    pA[tmask] = (integ + bnd) / (2 * np.pi * c ** 2)
    return pA

def load(scheme, n):
    d = np.load(f'rev_ana_{scheme}_{n}.npz')
    return d['t'], d['rec_r03'], d['rec_r06'], d['r']

print(f"{'scheme':10s} {'n':>4s} {'r':>5s} {'peak ratio':>10s} {'t-error':>9s} {'L2 main-pulse %':>15s}")
for scheme in ('weno5', 'mrweno5'):
    for n in (100, 200, 300):
        t, r03, r06, rr = load(scheme, n)
        dt = t[1] - t[0]
        for col, rec in enumerate((r03, r06)):
            r = float(rr[col])
            pA = analytic(t, r, f0)
            win = (t >= r + 0.1) & (t <= r + 0.55)
            pr = np.abs(rec[win]).max() / np.abs(pA[win]).max()
            a = rec[win] - rec[win].mean(); b = pA[win] - pA[win].mean()
            xc = np.correlate(a, b, 'full')
            lag = np.argmax(xc) - (len(b) - 1)
            terr = abs(lag) * dt
            l2 = np.sqrt(np.mean((rec - pA)[win] ** 2)) / np.sqrt(np.mean(pA[win] ** 2))
            print(f"{scheme:10s} {n:4d} {r:5.2f} {pr:10.3f} {terr:9.4f} {l2*100:15.2f}")
