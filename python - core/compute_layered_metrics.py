# -*- coding: utf-8 -*-
"""Layered-model reflection-coefficient metrics (Section 5.6 of the paper).
The reflected amplitude is measured by the difference method: a run with the
interface ('layered') minus a homogeneous run ('homo'), normalised by the
incident amplitude measured from an image-source run ('image').
Reads rev_layer_<scheme>_<mode>_<n>.npz produced by run_layered.py for
scheme in {weno5, mrweno5}, mode in {layered, homo, image}, n in {200, 300}.
Usage:  python compute_layered_metrics.py
"""
import numpy as np

Rth = 3 / 7  # theoretical reflection coefficient for the 1500/3500 m/s contrast

def metric(tag, fL, fH, fI):
    dL = np.load(fL); dH = np.load(fH); dI = np.load(fI)
    tL, recL = dL['t'], dL['rec']
    recH = np.interp(tL, dH['t'], dH['rec'])
    D = recL - recH
    w = (tL >= 0.32) & (tL <= 0.55)
    tI, recI = dI['t'], dI['rec']
    wi = (tI >= 0.32) & (tI <= 0.55)
    ratio = np.abs(D[w]).max() / np.abs(recI[wi]).max()
    print(f'{tag}: ratio = {ratio:.4f}  (R_th = {Rth:.4f}, deviation '
          f'{100 * abs(ratio - Rth) / Rth:.2f}%)')

for scheme in ('weno5', 'mrweno5'):
    for n in (200, 300):
        metric(f'{scheme:8s} n={n}',
               f'rev_layer_{scheme}_layered_{n}.npz',
               f'rev_layer_{scheme}_homo_{n}.npz',
               f'rev_layer_{scheme}_image_{n}.npz')
