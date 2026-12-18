# -*- coding: utf-8 -*-
"""Time-domain MR-WENO5 acoustic modeling on the Marmousi2 model (same
parameters as td_verify6_marm.py). Checkpoint restart via mr_marm_ckpt.npz;
final results archived to mr_marm_result.npz."""
import numpy as np, time, os
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from td_weno5 import Weno5Acoustic2D

d = loadmat('marm2vp.mat')
v_full = np.asarray(d['marmvp'], dtype=np.float64) * 1000.0
dec = 10
dx = dz = 1.25 * dec
ix0, ix1 = int(8000 / dx), int(11000 / dx) + 1
iz0, iz1 = 0, int(2500 / dz) + 1
v = v_full[::dec, ::dec][iz0:iz1, ix0:ix1].copy()
v = gaussian_filter(v, sigma=1.5)
nzo, nxo = v.shape
print(f'model {nxo}x{nzo}, dx={dx} m, v: {v.min():.0f}~{v.max():.0f} m/s', flush=True)

s = Weno5Acoustic2D(nxo, nzo, Lx=nxo * dx, Ly=nzo * dz, bc='sponge', Na=20,
                    alphaA=40.0, CFL=0.4, scheme='mrweno5')
s.c = v.copy(); s.rho = np.full_like(v, 1000.0); s.K = s.rho * s.c ** 2
cmax = v.max()
dt = s.CFL * dx / cmax
T = 0.8; nt = int(np.ceil(T / dt)); dt = T / nt
print(f'dt={dt*1000:.3f} ms, nt={nt}', flush=True)

f0 = 15.0; t0 = 1.2 / f0
isx = np.argmin(np.abs(s.x))
js = 22
jr = 22
src = (js, isx, 1.0e6, f0, t0)
eta = s.make_sponge(dt)

CKPT = 'mr_marm_ckpt.npz'
snap_times = [0.25, 0.5, 0.8]
if os.path.exists(CKPT):
    d0 = np.load(CKPT)
    U = [d0['p'], d0['u'], d0['vv']]
    it_start = int(d0['it'])
    gather = d0['gather']
    snaps = {f's{i}': d0[f's{i}'] for i in range(3) if f's{i}' in d0}
    print(f'resuming from checkpoint it={it_start}', flush=True)
else:
    U = [np.zeros((nzo, nxo)) for _ in range(3)]
    it_start = 0
    gather = np.zeros((0, nxo))
    snaps = {}

recs = [row for row in gather] if gather.size else []
t0w = time.time()
BUDGET = 230.0
it = it_start
while it < nt:
    U = s.step(U, dt, eta, t=it * dt, src=src)
    it += 1
    recs.append(U[0][jr, :].copy())
    for k, ts in enumerate(snap_times):
        if f's{k}' not in snaps and it * dt >= ts - 0.5 * dt:
            snaps[f's{k}'] = U[0].copy()
    if it % 50 == 0:
        el = time.time() - t0w
        print(f'  it={it}/{nt}, t={it*dt:.3f}, max|p|={np.abs(U[0]).max():.2e}, elapsed {el:.0f}s', flush=True)
        np.savez(CKPT, p=U[0], u=U[1], vv=U[2], it=it,
                 gather=np.array(recs) if recs else np.zeros((0, nxo)), **snaps)
        if el > BUDGET:
            print('time budget exhausted; checkpoint saved, exiting', flush=True)
            raise SystemExit(0)

gather = np.array(recs)
np.savez('mr_marm_result.npz', gather=gather, x=s.x, z=s.y, v=v, dt=dt, **snaps)
if os.path.exists(CKPT):
    os.remove(CKPT)
print('mr_marm_result.npz saved')
