# -*- coding: utf-8 -*-
"""Generate the vector PDF figures (English labels) for the C&G paper:
1) fig_drp.pdf (data-independent, drawn directly here);
2) the remaining figures: a patched variant of mr_figs.py is derived and
   written to mr_figs_cag.py, which outputs PDF files to paper_cag_mr/."""
import numpy as np, io, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['axes.unicode_minus'] = False

OUT = 'paper_cag_mr'
os.makedirs(OUT, exist_ok=True)

# ---------- fig_drp.pdf ----------
theta = np.linspace(1e-5, np.pi, 4000)
kCD2 = np.sin(theta)
kCD4 = (8*np.sin(theta)-np.sin(2*theta))/6
F = (1/30)*np.exp(-2j*theta) - (13/60)*np.exp(-1j*theta) + 47/60 + (9/20)*np.exp(1j*theta) - (1/20)*np.exp(2j*theta)
kW = -1j*(1-np.exp(-1j*theta))*F
cW = np.real(kW)/theta; cC2 = kCD2/theta; cC4 = kCD4/theta
reW, imW = np.real(kW), np.imag(kW)
AW = np.ones_like(theta); m = np.abs(reW) > 1e-12
AW[m] = np.exp(2*np.pi*imW[m]/reW[m]); AW = np.clip(AW, 1e-16, 1)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
ax[0].plot(theta/np.pi, cW, 'b-', lw=1.6, label='WENO5')
ax[0].plot(theta/np.pi, cC4, 'r--', lw=1.4, label='CD4')
ax[0].plot(theta/np.pi, cC2, 'k:', lw=1.7, label='CD2')
ax[0].axhline(1, color='0.5', lw=0.8)
ax[0].set(xlabel=r'$\theta/\pi$', ylabel=r'$c_{\rm num}/c$', ylim=(0, 1.1))
ax[0].legend(loc='lower left'); ax[0].grid(alpha=0.4); ax[0].set_title('(a) Dispersion')
ax[1].semilogy(theta/np.pi, AW, 'b-', lw=1.6, label='WENO5')
ax[1].semilogy(theta/np.pi, np.ones_like(theta), 'r--', lw=1.4, label='CD4')
ax[1].semilogy(theta/np.pi, np.ones_like(theta), 'k:', lw=1.7, label='CD2')
ax[1].set(xlabel=r'$\theta/\pi$', ylabel=r'$A(\theta)$', ylim=(1e-8, 1.1))
ax[1].legend(loc='lower left'); ax[1].grid(alpha=0.4); ax[1].set_title('(b) Dissipation')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_drp.pdf'); plt.close(fig)
print('fig_drp.pdf done', flush=True)

# ---------- derive mr_figs.py -> English PDF figures into paper_cag_mr ----------
src = io.open('mr_figs.py', encoding='utf-8').read()
src = src.replace("OUT = '.' if LANG == 'cn' else 'paper_en_td_mr'",
                  "OUT = '.' if LANG == 'cn' else 'paper_cag_mr'")
src = src.replace("""    fig.savefig(f'{OUT}/{PFX}_{name}.png', dpi=150)
    if LANG == 'cn':
        fig.savefig(f'{OUT}/{PFX}_{name}.pdf')""",
                  """    fig.savefig(f'{OUT}/{PFX}_{name}.pdf')""")
io.open('mr_figs_cag.py', 'w', encoding='utf-8', newline='').write(src)
print('mr_figs_cag.py written', flush=True)
