# -*- coding: utf-8 -*-
"""Grid-refinement runs for the 2-D Green's function validation (Table 2).
Usage: python rev_ana.py <n> <scheme>   archives rev_ana_<scheme>_<n>.npz"""
import numpy as np, time, sys
from td_weno5 import Weno5Acoustic2D

n = int(sys.argv[1]); scheme = sys.argv[2]
f0 = 6.25; tEnd = 0.85
s = Weno5Acoustic2D(n, n, bc='sponge', Na=20, alphaA=10.0, CFL=0.4, scheme=scheme)
U = [np.zeros((n, n)) for _ in range(3)]
is_ = np.argmin(np.abs(s.x)); js = np.argmin(np.abs(s.y))
src = (js, is_, 1.0, f0, 1.0 / f0)
dt = s.CFL * s.dx; nt = int(np.ceil(tEnd / dt)); dt = tEnd / nt
eta = s.make_sponge(dt)
ij = {'r03': (np.argmin(np.abs(s.y)), np.argmin(np.abs(s.x - 0.3))),
      'r06': (np.argmin(np.abs(s.y)), np.argmin(np.abs(s.x - 0.6)))}
rr = {k: float(np.hypot(s.x[v[1]], s.y[v[0]])) for k, v in ij.items()}
rec = {k: np.zeros(nt + 1) for k in ij}
t0w = time.time()
for it in range(1, nt + 1):
    U = s.step(U, dt, eta, t=(it - 1) * dt, src=src)
    for k in rec:
        rec[k][it] = U[0][ij[k][0], ij[k][1]]
print(f'{scheme} n={n}: nt={nt}, {time.time()-t0w:.1f}s', flush=True)
np.savez(f'rev_ana_{scheme}_{n}.npz', t=np.arange(nt + 1) * dt,
         r=np.array([rr['r03'], rr['r06']]),
         rec_r03=rec['r03'], rec_r06=rec['r06'])
print('saved', flush=True)
