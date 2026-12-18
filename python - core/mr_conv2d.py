# -*- coding: utf-8 -*-
"""2-D convergence test of MR-WENO5 (phase-shifted standing wave, so that no
wave-field extremum is exactly aligned with the grid), compared with WENO5-JS.
Results are archived to mr_conv2d.npz."""
import numpy as np, time, sys
from td_weno5 import Weno5Acoustic2D

nList = [int(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else [20, 40, 80, 160]
tEnd = 0.1
res = {}
for scheme in ['weno5', 'mrweno5']:
    errP, errU = [], []
    for n in nList:
        t0 = time.time()
        s = Weno5Acoustic2D(n, n, bc='periodic', Na=0, scheme=scheme)
        X, Y = np.meshgrid(s.x, s.y)
        om = 2 * np.sqrt(2) * np.pi
        fx, fy = 0.37, 0.13
        Sx = lambda V: np.sin(2 * np.pi * (V - fx))
        Sy = lambda V: np.sin(2 * np.pi * (V - fy))
        U = [Sx(X) * Sy(Y), np.zeros((n, n)), np.zeros((n, n))]
        dt = s.dx ** (5 / 3)
        nt = int(np.ceil(tEnd / dt)); dt = tEnd / nt
        eta = np.ones((n, n))
        for it in range(nt):
            U = s.step(U, dt, eta)
        pEx = Sx(X) * Sy(Y) * np.cos(om * tEnd)
        uEx = -(np.sqrt(2) / 2) * np.cos(2 * np.pi * (X - fx)) * Sy(Y) * np.sin(om * tEnd)
        ep = np.sqrt(np.mean((U[0] - pEx) ** 2)); eu = np.sqrt(np.mean((U[1] - uEx) ** 2))
        errP.append(ep); errU.append(eu)
        print(f'{scheme:8s} n={n:4d}  L2(p)={ep:.4e}  L2(u)={eu:.4e}  ({time.time()-t0:.1f}s)', flush=True)
    res[scheme] = (np.array(errP), np.array(errU))

np.savez('mr_conv2d.npz', n=np.array(nList),
         js_p=res['weno5'][0], js_u=res['weno5'][1],
         mr_p=res['mrweno5'][0], mr_u=res['mrweno5'][1])

print('\n=== convergence table ===')
for scheme in ['weno5', 'mrweno5']:
    ep, eu = res[scheme]
    print(f'-- {scheme} --')
    print('  n      L2(p)      ord     L2(u)      ord')
    for k, n in enumerate(nList):
        if k == 0:
            print(f'{n:4d}  {ep[k]:.4e}   ---   {eu[k]:.4e}   ---')
        else:
            print(f'{n:4d}  {ep[k]:.4e}  {np.log2(ep[k-1]/ep[k]):5.2f}  '
                  f'{eu[k]:.4e}  {np.log2(eu[k-1]/eu[k]):5.2f}')
