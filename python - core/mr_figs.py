# -*- coding: utf-8 -*-
"""Figure generation for the MR-WENO5 paper. Usage: python mr_figs.py cn|en
Chinese-labelled figures are saved as mr_fig_*.pdf/png; English-labelled
figures are saved to paper_en_td_mr/fig_*.png"""
import numpy as np, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

LANG = sys.argv[1] if len(sys.argv) > 1 else 'cn'
cjk = None
for f in font_manager.fontManager.ttflist:
    if any(k in f.name for k in ('CJK', 'Hei', 'YaHei')):
        cjk = f.name; break
plt.rcParams['font.sans-serif'] = ([cjk] if (cjk and LANG == 'cn') else []) + ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = '.' if LANG == 'cn' else 'paper_en_td_mr'
os.makedirs(OUT, exist_ok=True)
PFX = 'mr_fig' if LANG == 'cn' else 'fig'

def L(cn, en):
    return cn if LANG == 'cn' else en

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'{OUT}/{PFX}_{name}.png', dpi=150)
    if LANG == 'cn':
        fig.savefig(f'{OUT}/{PFX}_{name}.pdf')
    plt.close(fig)
    print(f'{OUT}/{PFX}_{name} generated', flush=True)

# ---------- fig_conv: convergence curves ----------
d = np.load('mr_conv2d.npz')
n, js_p, mr_p = d['n'], d['js_p'], d['mr_p']
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.loglog(n, js_p, 'rs--', lw=1.4, ms=6, label='WENO5-JS')
ax.loglog(n, mr_p, 'bo-', lw=1.4, ms=6, label='MR-WENO5')
ax.loglog(n, 3e-1 * n.astype(float) ** -5, 'k:', lw=1.2, label=L('斜率 -5', 'slope $-5$'))
ax.set(xlabel='N', ylabel=L(r'$L_2$ 误差 ($p$)', r'$L_2$ error ($p$)'))
ax.legend(); ax.grid(alpha=0.4, which='both')
save(fig, 'conv')

# ---------- fig_snap: homogeneous-medium snapshots ----------
d = np.load('mr_homo_snaps.npz')
x, y = d['x'], d['y']
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
vmax = 0.6
for ax, ts in zip(axes.flat, [0.0, 0.125, 0.25, 0.375]):
    key = f's{ts}' if ts > 0 else 's0.0'
    snap = d[key]
    im = ax.pcolormesh(x, y, snap, cmap='seismic', vmin=-vmax, vmax=vmax, shading='auto')
    ax.set_title(f't = {ts:.3f}'); ax.set_aspect('equal')
    ax.set_xlabel('x'); ax.set_ylabel('y'); fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle(L('均匀介质空间Ricker子波传播（MR-WENO5, 200×200）',
               'Spatial Ricker wavelet propagation (MR-WENO5, 200×200)'))
save(fig, 'snap')

# ---------- fig_ana: comparison with the analytical solution ----------
f0 = 6.25
def analytic(tA, r, f0, c=1.0):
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

dJ = np.load('td_ana_data.npz')
dM = np.load('mr_ana_data_200.npz')
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for col, rk in enumerate(['r03', 'r06']):
    tM, rM = dM['t200'], dM['rec200_' + rk]; r = float(dM['r200'][col])
    tJ, rJ = dJ['t200'], dJ['rec200_' + rk]
    pA = analytic(tM, r, f0)
    ax = axes[0, col]
    ax.plot(tM, pA, 'k-', lw=1.8, label=L('解析解', 'Analytical'))
    ax.plot(tJ, rJ, 'b--', lw=1.1, label='WENO5-JS')
    ax.plot(tM, rM, 'r-', lw=1.0, alpha=0.85, label='MR-WENO5')
    ax.set(xlabel='t', ylabel='p',
           title=L(f'({"ab"[col]}) 接收点 r={r:.1f} 波形', f'({"ab"[col]}) Trace at r={r:.1f}'))
    ax.legend(); ax.grid(alpha=0.4)
    ax = axes[1, col]
    eJ = np.abs(rJ - pA); eM = np.abs(rM - pA)
    ax.semilogy(tM, eJ + 1e-16, 'b--', lw=1.1, label='WENO5-JS')
    ax.semilogy(tM, eM + 1e-16, 'r-', lw=1.1, label='MR-WENO5')
    nrm = np.abs(pA).max()
    win = (tM >= r + 0.1) & (tM <= r + 0.55)
    l2J = np.sqrt(np.mean((rJ - pA)[win] ** 2)) / np.sqrt(np.mean(pA[win] ** 2))
    l2M = np.sqrt(np.mean((rM - pA)[win] ** 2)) / np.sqrt(np.mean(pA[win] ** 2))
    print(f'r={r:.2f}: JS max relative error {eJ.max()/nrm*100:.2f}%, MR {eM.max()/nrm*100:.2f}% | '
          f'main-pulse-window L2 relative error: JS {l2J*100:.2f}%, MR {l2M*100:.2f}%')
    ax.set(xlabel='t', ylabel=L('绝对误差', 'Absolute error'),
           title=L(f'({"cd"[col]}) 与解析解的误差（r={r:.1f}）',
                   f'({"cd"[col]}) Error vs analytical (r={r:.1f})'))
    ax.legend(); ax.grid(alpha=0.4)
save(fig, 'ana')

# ---------- fig_layered: layered medium ----------
dS = np.load('td_layered_snaps.npz')  # WENO5-JS snapshots (same model)
dML = np.load('mr_layered_layered.npz')
tM, DM = np.load('mr_layered_diff.npy')
tJ, DJ = np.load('td_layered_diff.npy')
tIM, recIM = np.load('mr_image_rec.npy')
Rth = 3 / 7
x, y = dS['x'], dS['y']
X, Y = np.meshgrid(x, y)
cmod = np.ones_like(X); cmod[Y < 0.2] = 2.0
fig = plt.figure(figsize=(13, 8))
ax = fig.add_subplot(2, 2, 1)
im = ax.pcolormesh(x, y, cmod, cmap='jet', shading='auto')
ax.set(xlabel='x', ylabel='y', title=L('(a) 层状介质速度模型', '(a) Layered velocity model'))
fig.colorbar(im, ax=ax, shrink=0.85, label='c')
ax = fig.add_subplot(2, 2, 2)
snap = dML['s0.45']; vm = np.abs(snap).max() * 0.5
im = ax.pcolormesh(x, y, snap, cmap='seismic', vmin=-vm, vmax=vm, shading='auto')
ax.axhline(0.2, color='k', lw=0.8, ls='--')
ax.set(xlabel='x', ylabel='y', title=L('(b) MR-WENO5 波场快照 t=0.45', '(b) MR-WENO5 snapshot, t=0.45'))
fig.colorbar(im, ax=ax, shrink=0.85)
ax = fig.add_subplot(2, 2, 3)
ax.plot(tJ, DJ, 'b--', lw=1.1, label='WENO5-JS')
ax.plot(tM, DM, 'r-', lw=1.1, label='MR-WENO5')
ax.set(xlabel='t', ylabel='p', xlim=(0.1, 0.6),
       title=L('(c) 差分法分离的反射波记录', '(c) Reflected wave (differenced)'))
ax.legend(); ax.grid(alpha=0.4)
ax = fig.add_subplot(2, 2, 4)
ax.plot(tM, DM, 'r-', lw=1.2, label=L('MR-WENO5 反射波', 'MR-WENO5 reflected'))
ax.plot(tIM, recIM * Rth, 'k:', lw=1.4, label=L('镜像源×$R_{th}$', 'image source×$R_{th}$'))
ax.set(xlabel='t', ylabel='p', xlim=(0.25, 0.6),
       title=L('(d) 反射波与镜像源×$R_{th}$ 对比', '(d) Reflected vs image×$R_{th}$'))
ax.legend(); ax.grid(alpha=0.4)
save(fig, 'layered')

# ---------- fig_marm: Marmousi2 ----------
dM = np.load('mr_marm_result.npz')
dJ = np.load('td_marm_result.npz')
x, z, v, dt = dM['x'], dM['z'], dM['v'], float(dM['dt'])
zz = (z - z.min()) / 1000.0
fig = plt.figure(figsize=(12, 14))
ax = fig.add_subplot(4, 2, 1)
im = ax.pcolormesh(x / 1000, zz, v, cmap='jet', shading='auto')
ax.plot(x[np.argmin(np.abs(x))] / 1000, zz[22], 'r*', ms=13)
ax.set(xlabel='x (km)', ylabel='z (km)',
       title=L('(a) Marmousi2 速度模型（裁剪区段）', '(a) Marmousi2 model (cropped)'))
ax.invert_yaxis(); fig.colorbar(im, ax=ax, shrink=0.85, label='c (m/s)')
for k, ts in enumerate([0.25, 0.5, 0.8]):
    ax = fig.add_subplot(4, 2, 2 + k)
    snap = dM[f's{k}']; vm = np.abs(snap).max() * 0.4
    im = ax.pcolormesh(x / 1000, zz, snap, cmap='seismic', vmin=-vm, vmax=vm, shading='auto')
    ax.set(xlabel='x (km)', ylabel='z (km)',
           title=L(f'({"bcd"[k]}) MR-WENO5 波场快照 t={ts} s',
                   f'({"bcd"[k]}) MR-WENO5 snapshot, t={ts} s'))
    ax.invert_yaxis(); fig.colorbar(im, ax=ax, shrink=0.85)
gM, gJ = dM['gather'], dJ['gather']
tg = np.arange(gM.shape[0]) * dt
for k, (g, lab) in enumerate([(gM, 'MR-WENO5'), (gJ, 'WENO5-JS')]):
    ax = fig.add_subplot(4, 2, 5 + k)
    vm = np.abs(g).max() * 0.3
    im = ax.pcolormesh(x / 1000, tg, g, cmap='seismic', vmin=-vm, vmax=vm, shading='auto')
    ax.set(xlabel='x (km)', ylabel='t (s)',
           title=L(f'({"ef"[k]}) {lab} 单炮记录（z=0.28 km）',
                   f'({"ef"[k]}) {lab} shot gather (z=0.28 km)'))
    ax.invert_yaxis(); fig.colorbar(im, ax=ax, shrink=0.85)
ax = fig.add_subplot(4, 1, 4)
itr = np.argmin(np.abs(x - (x.min() + 0.75 * (x.max() - x.min()))))
ax.plot(tg, gJ[:, itr] / np.abs(gJ).max(), 'b--', lw=1.0, label='WENO5-JS')
ax.plot(tg, gM[:, itr] / np.abs(gM).max(), 'r-', lw=0.9, alpha=0.85, label='MR-WENO5')
ax.set(xlabel='t (s)', ylabel=L('归一化振幅', 'Normalized amplitude'),
       title=L(f'(g) 单道对比（x={x[itr]/1000:.2f} km）',
               f'(g) Trace comparison (x={x[itr]/1000:.2f} km)'))
ax.legend(); ax.grid(alpha=0.4)
save(fig, 'marm')
print('all figures done')
