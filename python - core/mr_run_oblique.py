# -*- coding: utf-8 -*-
"""MR-WENO5 oblique-incidence plane-wave absorbing-boundary test (same
parameters as td_verify3c_oblique.py).
Usage: python mr_run_oblique.py ref | python mr_run_oblique.py <Na-list>"""
import numpy as np, time, sys
from td_weno5 import Weno5Acoustic2D

f0 = 6.25; lam0 = 1.0 / f0; T = 1.8
m = 8
sth = m * lam0 / 2.0; cth = np.sqrt(1 - sth ** 2)
theta = np.degrees(np.arcsin(sth))
print(f'incidence angle theta = {theta:.2f} deg')

def run_oblique(nx, Lx, Na, ny=100, Ly=2.0):
    s = Weno5Acoustic2D(nx, ny, Lx=Lx, Ly=Ly, bc='mix', Na=Na, alphaA=10.0,
                        CFL=0.4, scheme='mrweno5')
    X, Y = np.meshgrid(s.x, s.y)
    sC = -0.31
    sg = X * cth + Y * sth - sC
    arg = np.pi ** 2 * sg ** 2 / lam0 ** 2
    p0 = (1 - 2 * arg) * np.exp(-arg)
    U = [p0, p0 * cth, p0 * sth]
    dt = s.CFL * s.dx; nt = int(np.ceil(T / dt)); dt = T / nt
    eta = s.make_sponge(dt, axis='x')
    ir = np.argmin(np.abs(s.x - 0.61)); jr = np.argmin(np.abs(s.y - 0.0))
    rec = np.zeros(nt + 1); rec[0] = U[0][jr, ir]
    for it in range(1, nt + 1):
        U = s.step(U, dt, eta)
        rec[it] = U[0][jr, ir]
    return np.arange(nt + 1) * dt, rec

if sys.argv[1] == 'ref':
    t0w = time.time()
    tRef, recRef = run_oblique(300, 6.0, 0)
    print(f'reference solution done in {time.time()-t0w:.1f}s', flush=True)
    np.savez('mr_oblique_ref.npz', tRef=tRef, recRef=recRef)
else:
    d = np.load('mr_oblique_ref.npz')
    tRef, recRef = d['tRef'], d['recRef']
    pkRef = np.abs(recRef).max()
    early = tRef <= 1.0
    t1 = tRef[np.argmax(np.abs(recRef[early]))] + 0.3
    print(f'reflection window [{t1:.3f}, {T}]')
    print(' Na    R(%)')
    for Na in [int(a) for a in sys.argv[1].split(',')]:
        t, rec = run_oblique(100, 2.0, Na)
        recI = np.interp(t, tRef, recRef)
        late = t >= t1
        Rk = np.abs(rec[late] - recI[late]).max() / pkRef
        np.savez(f'mr_oblique_{Na}.npz', t=t, rec=rec)
        print(f'{Na:3d}  {100*Rk:8.3f}', flush=True)
