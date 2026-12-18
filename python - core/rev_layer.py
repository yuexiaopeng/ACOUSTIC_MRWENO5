# -*- coding: utf-8 -*-
"""Grid-refinement runs for the layered-model reflection test (Section 5.6).
Usage: python rev_layer.py <n> <scheme> <mode: layered|homo|image>"""
import numpy as np, time, sys
from td_weno5 import Weno5Acoustic2D, ricker_spatial

n = int(sys.argv[1]); scheme = sys.argv[2]; mode = sys.argv[3]
f0 = 6.25; lam0 = 1.0 / f0; tEnd = 0.6
s = Weno5Acoustic2D(n, n, bc='sponge', Na=20, alphaA=10.0, CFL=0.4, scheme=scheme)
X, Y = np.meshgrid(s.x, s.y)
cmax = 1.0
if mode == 'layered':
    rho = np.ones((n, n)); c = np.ones((n, n))
    low = Y < 0.2
    rho[low] = 1.25; c[low] = 2.0
    s.rho, s.c, s.K = rho, c, rho * c ** 2
    ys = 0.5; cmax = 2.0
elif mode == 'homo':
    ys = 0.5
else:
    ys = -0.1
U = [ricker_spatial(X, Y, 0.0, ys, lam0), np.zeros((n, n)), np.zeros((n, n))]
dt = s.CFL * s.dx / cmax; nt = int(np.ceil(tEnd / dt)); dt = tEnd / nt
eta = s.make_sponge(dt)
ir = np.argmin(np.abs(s.x)); jr = np.argmin(np.abs(s.y - 0.3))
rec = np.zeros(nt + 1); rec[0] = U[0][jr, ir]
t0w = time.time()
for it in range(1, nt + 1):
    U = s.step(U, dt, eta)
    rec[it] = U[0][jr, ir]
print(f'{scheme}/{mode} n={n}: nt={nt}, {time.time()-t0w:.1f}s', flush=True)
np.savez(f'rev_layer_{scheme}_{mode}_{n}.npz', t=np.arange(nt + 1) * dt, rec=rec)
print('saved', flush=True)
