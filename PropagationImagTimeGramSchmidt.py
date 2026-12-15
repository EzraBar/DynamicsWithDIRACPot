import numpy as np
import sys
from scipy.io import savemat

from ChebyImagTime import ChebyImagTime
from HonPsi2InitialState import HonPsi2InitialState

def PropagationImagTimeGramSchmidt(GrandPotential, ReducedMass, r, xsi):

    """
        :param ReducedMass   : The reduced mass of the molecular [scalar]
        :param GrandPotential: The ground electronic state potential [vector][nX1]
        :param r             : The vector of distance [vector][nX1]
        :param xsi           : number of eigenstate return [scalar]
    """

    GrandPotential = GrandPotential.reshape(-1, 1)
    r = r.reshape(-1, 1)

    n = np.shape(r)[0]  # number of grid points
    dr = r[1] - r[0]
    Pr = (2 * np.pi / (n * dr)) * np.concatenate((np.arange(0, n / 2 + 1), np.arange(-n / 2 + 1, 0)))
    P2 = Pr ** 2

    tau = 5e-2

    eMin = min(GrandPotential)
    eMax = max(GrandPotential)

    psi = np.zeros((n, xsi))

    for ii in range(0, xsi):
        psiR_0 = (np.random.rand(np.shape(r)[0], 1) * np.exp(-0.05*max(r)*(r-max(r)/2) ** 2))

        phi1 = psiR_0/np.sqrt((psiR_0.conj().T @ (psiR_0 * (r**2))) * dr)
        if np.isnan(phi1).any():
            sys.exit('initial ges is nan')
        Change = np.array([1])
        E = [0]

        while Change[-1] > 5e-16:
            phi2 = ChebyImagTime(phi1, eMax, eMin, P2, GrandPotential, ReducedMass, tau)
            #if len(E) % 1e1 == 0:
            if np.isnan(phi2).any():
                data = {'E': E, 'phi1': phi1, 'phi2': phi2, "psiR_0": psiR_0}
                savemat('initialState.mat', data)
                sys.exit('initial image prop got nan')
            if np.size(E)>100000:
                sys.exit('didnt find ground state')
            phi2 = phi2/np.sqrt((phi2.conj().T @ (phi2)) * dr)
            for xi in range(0, ii):
                psiN = psi[:, xi]
                phi2 = phi2 - (psiN.conj().T @ phi2) *dr * psiN.reshape(-1, 1)
                phi2 = phi2 / np.sqrt((phi2.conj().T @ (phi2)) * dr)
            phi2 = phi2 / np.sqrt((phi2.conj().T @ (phi2)) * dr)
            Hpsi = HonPsi2InitialState(phi2, P2, GrandPotential, ReducedMass, eMin, (eMax-eMin)/2)
            E = np.append(E, np.abs((phi2.conj().T @ (Hpsi)) * dr))
            Change = np.append(Change, abs((E[-2]-E[-1])/2))

            phi1 = phi2
            phi1 = np.abs(phi1)*(-(-1+(phi1<0))+(phi1>0)-1)
        psi[:, ii] = phi1[:, 0]

    return psi, Change
