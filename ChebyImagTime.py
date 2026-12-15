import numpy as np
import scipy.special as sci
import sys
from scipy.io import savemat

from HonPsi2InitialState import HonPsi2InitialState

def ChebyImagTime(psi, eMax, eMin, P2, Potential, ReducedMass, tau):
    """expanding exp(-tau * H) or exp(iHt) when t in imagery.When H is equal to kinetic part plus potential part.
    The kinetic is calculating by fourier method and the potential is given by the metric "Potential"."""

    DeltaE = eMax - eMin
    b_x = 0.5*DeltaE*tau
    b_exp = np.exp(tau*(0.5*DeltaE+eMin))

    N = 0
    b = sci.iv(N, b_x[0])*b_exp  # the coefficient of the expansion
    phi_k = psi.reshape(-1, 1)
    xi = phi_k*b
    if np.isnan(phi_k).any():
        data = {'b': b, 'psi': psi, 'N': N, 'phi_k': phi_k}
        savemat('initialState.mat', data)
        sys.exit('initial image prop got nan blabla')

    N = 1
    b = (2*np.power(-1, N) * sci.iv(N, b_x[0]) * b_exp)
    phi_j = HonPsi2InitialState(phi_k, P2, Potential, ReducedMass, eMin, DeltaE)
    phi_N = phi_j
    xi = xi + phi_N.reshape(-1, 1) * b
    if np.isnan(phi_j).any():
        data = {'b': b, 'psi': psi, 'N': N, 'phi_k': phi_k,'phi_j':phi_j}
        savemat('initialState.mat', data)
        sys.exit('initial image prop got nan blabla')

    while np.abs(b) > 1e-16:
        N = N + 1
        b = (2*np.power(-1, N)*sci.iv(N, b_x[0]) * b_exp)
        phi_N = 2*HonPsi2InitialState(phi_j, P2, Potential, ReducedMass, eMin, DeltaE) - phi_k
        xi = xi + phi_N.reshape(-1, 1) * b
        phi_k = phi_j
        phi_j = phi_N

        if np.isnan(phi_j).any():
            data = {'b': b, 'phi_j': phi_j, 'N': N,'phi_N':phi_N,'phi_k':phi_k}
            savemat('initialState.mat', data)
            sys.exit('initial image prop got nan')

    etha = xi

    return etha
