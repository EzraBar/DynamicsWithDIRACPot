import numpy as np
import sys
from scipy.io import savemat

from ChebyImagTime import ChebyImagTime
from HonPsi2InitialState import HonPsi2InitialState


def PropagationImagTime(GrandPotential, ReducedMass, r, P2):

    dr = r[2] - r[1]

    tau = 5e-2

    eMin = min(GrandPotential)
    eMax = 0

    psiR_0 = (np.random.rand(np.shape(r)[0], 1) * np.exp(-0.05*max(r)*(r-max(r)/2) ** 2))

    phi1 = psiR_0/np.sqrt((psiR_0.conj().T @ (psiR_0 * (r**2))) * dr)
    if np.isnan(phi1).any():
        sys.exit('initial ges is nan')
    Change = np.array([1])
    E = [0]

    while Change[-1] > 5e-11:
        phi2 = ChebyImagTime(phi1, eMax, eMin, P2, GrandPotential, ReducedMass, tau)
        #if len(E) % 1e1 == 0:
        if np.isnan(phi2).any():
            data = {'E': E, 'phi1': phi1, 'phi2': phi2, "psiR_0": psiR_0}
            savemat('initialState.mat', data)
            sys.exit('initial image prop got nan')
        if np.size(E)>100000:
            sys.exit('didnt find ground state')
        phi2 = phi2/np.sqrt((phi2.conj().T @ (phi2)) * dr)
        Hpsi = HonPsi2InitialState(phi2, P2, GrandPotential, ReducedMass, eMin, (eMax-eMin)/2)
        E = np.append(E, np.abs((phi2.conj().T @ (Hpsi)) * dr))
        Change = np.append(Change, abs((E[-2]-E[-1])/2))

        phi1 = phi2
    phi1 = np.abs(phi1)
    return phi1
