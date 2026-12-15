import numpy as np
from scipy.fft import fft, ifft


def HFree(psi_sigma, P2, ReducedMass, Potential, SO, CC, jmSigmaOmegaPi, Hpsi, StartPsi):
    """calculation of free Hamiltonian kinetic and potential terms including the SO coupling and CC JS."""

    TPsi_sigma = ifft(P2[:, : np.shape(psi_sigma)[1]] * fft(psi_sigma, axis=0),
                      axis=0) / (2 * ReducedMass)  # kinetic part calculation

    # potential part calculation
    PotentialPsi_sigma = psi_sigma * Potential

    # SO coupling from the term SzLz
    SOCouplingSzLz = np.sqrt(1 / 3) * (SO @
                                       (jmSigmaOmegaPi[2, :np.shape(psi_sigma)[1]] *
                                        (jmSigmaOmegaPi[3, :np.shape(psi_sigma)[1]] -
                                         jmSigmaOmegaPi[2, :np.shape(psi_sigma)[1]]).reshape(1, -1))) * psi_sigma

    psi_sigmaSplit = np.array_split(psi_sigma, 4, axis=1)
    COCouplingSJ = CC * np.concatenate(
        (psi_sigmaSplit[1], psi_sigmaSplit[0], psi_sigmaSplit[3], psi_sigmaSplit[2]), axis=1) * np.sqrt(
        jmSigmaOmegaPi[0, :np.shape(psi_sigma)[1]] * (jmSigmaOmegaPi[0, :np.shape(psi_sigma)[1]] + 1) - 0.75)

    # Free Hamiltonian of state Sigma + the SO coupling
    Hpsi[:, StartPsi: StartPsi + np.shape(Potential)[1]] += \
        TPsi_sigma + PotentialPsi_sigma + SOCouplingSzLz + COCouplingSJ
    return Hpsi
