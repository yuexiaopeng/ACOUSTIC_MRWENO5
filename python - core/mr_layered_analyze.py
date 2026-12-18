# -*- coding: utf-8 -*-
"""Reflection-coefficient analysis of the MR-WENO5 layered-model runs,
compared with the WENO5-JS results."""
import numpy as np

Rth = 3 / 7
dL = np.load('mr_layered_layered.npz'); dH = np.load('mr_layered_homo.npz')
dI = np.load('mr_layered_image.npz')
tL, recL = dL['t'], dL['rec']
recH = np.interp(tL, dH['t'], dH['rec'])
D = recL - recH
w = (tL >= 0.32) & (tL <= 0.55)
tI, recI = dI['t'], dI['rec']
wi = (tI >= 0.32) & (tI <= 0.55)
Ar = np.abs(D[w]).max(); Ai = np.abs(recI[wi]).max()
ratio = Ar / Ai
print(f'MR: reflected peak={Ar:.4e} image peak={Ai:.4e} ratio={ratio:.4f} '
      f'(R_th={Rth:.4f}, deviation {100*abs(ratio-Rth)/Rth:.2f}%)')
np.save('mr_layered_diff.npy', np.vstack([tL, D]))
np.save('mr_layered_rec.npy', np.vstack([tL, recL]))
np.save('mr_image_rec.npy', np.vstack([tI, recI]))

# Existing WENO5-JS results
tJ, DJ = np.load('td_layered_diff.npy')
tIJ, recIJ = np.load('td_image_rec.npy')
wJ = (tJ >= 0.32) & (tJ <= 0.55)
wIJ = (tIJ >= 0.32) & (tIJ <= 0.55)
ArJ = np.abs(DJ[wJ]).max(); AiJ = np.abs(recIJ[wIJ]).max()
print(f'JS: reflected peak={ArJ:.4e} image peak={AiJ:.4e} ratio={ArJ/AiJ:.4f} '
      f'(deviation {100*abs(ArJ/AiJ-Rth)/Rth:.2f}%)')
