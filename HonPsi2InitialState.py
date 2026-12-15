from numpy.fft import fft, ifft
import sys
from scipy.io import savemat
import numpy as np


def HonPsi2InitialState(psi, P2, Potential, ReducedMass, eMin, DeltaE):
    """H acting on psi for propagetion with imag time: t=i\thau """

    psi = psi.reshape(-1, 1)

    TPsi_sigma = (ifft(P2.reshape(-1, 1) * fft(psi, axis=0), axis=0) / (2 * ReducedMass))  # kinetic part calculation
    PotentialPsi = (psi * Potential)

    HFreePsi = TPsi_sigma + PotentialPsi

    HPsiNormalize = 2 * (HFreePsi - eMin * psi) / DeltaE - psi

    if np.isnan(HPsiNormalize).any():
        data = {'HPsiNormalize': HPsiNormalize, 'HFreePsi': HFreePsi, 'psi': psi, 'TPsi_sigma': TPsi_sigma,'PotentialPsi':PotentialPsi,'P2':P2,'ReducedMass':ReducedMass}
        savemat('initialState.mat', data)
        sys.exit('HOn initial image prop got nan')

    return HPsiNormalize
