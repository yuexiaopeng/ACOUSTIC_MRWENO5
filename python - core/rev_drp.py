# -*- coding: utf-8 -*-
"""Verify the phase-velocity error of the linearized fifth-order upwind scheme
(identical to linearized MR-WENO5/WENO5-JS) at theta = 0.4*pi."""
import numpy as np

def symbol_upwind5(th):
    F = (1/30)*np.exp(-2j*th) - (13/60)*np.exp(-1j*th) + 47/60 \
        + (9/20)*np.exp(1j*th) - (1/20)*np.exp(2j*th)
    return -1j*(1-np.exp(-1j*th))*F

def symbol_cd(th, order):
    if order == 2: return np.sin(th)
    return (8*np.sin(th)-np.sin(2*th))/6

for frac in (0.3, 0.4, 0.5):
    th = frac*np.pi
    w5 = symbol_upwind5(th)
    err5 = abs(np.real(w5)/th - 1)*100
    err2 = abs(symbol_cd(th,2)/th - 1)*100
    err4 = abs(symbol_cd(th,4)/th - 1)*100
    print(f'theta={frac}pi ({2/frac:.1f} ppw): upwind5 phase error {err5:.3f}%, CD4 {err4:.3f}%, CD2 {err2:.3f}%')
