import numpy as np
from numpy.fft import fft
from couplingElements import couplingElements
from HFree import HFree


def HOnPsi(psi, P2, Potential, Field, muCos, muSin, ReducedMass, eMin, DeltaE, SurfaceCase, cosThetaJp, cosThetaJm,
           sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO, CC,
           jmSigmaOmegaPi, initialIndex):
    """Acting with the full Hamiltonian on the wavefunction. Used in the Chebyshev expansion
    input variables:
    :parameter psi: the start wavefunction[r X (j, m)]- psi = [psi1; psi2;...]
    :parameter P2: momentum squared.
    :parameter Potential: the potential of each electronic state, the third dimension is the different of each
                            electronic state.
    :parameter Field: the filed strength on the specific time step.
    :parameter muCos: dipole moment when acting on specific surface when the coupling is due to cos
    :parameter muSin: dipole moment when acting on specific surface when the coupling is due to sin
    :parameter ReducedMass: the reduced mass of the molecular
    :parameter eMin: the minimum energy that the expansion take into account
    :parameter DeltaE: the energy different that the expansion take into account
    :parameter SurfaceCase: give the information on state the potentials are Pi/Sigma U/G
    :parameter cosThetaJp: the coefficient of cos coupling   J creation                     size - [1 J]
    :parameter cosThetaJm: the coefficient of cos coupling   J annihilation                 size - [1 J]
    :parameter sinThetaUpJn: the coefficient of sin coupling- J creation M non              size - [1 J]
    :parameter sinThetaUpJm: the coefficient of sin coupling- J creation M annihilation     size - [1 J]
    :parameter sinThetaUpJp: the coefficient of sin coupling- J creation M creation         size - [1 J]
    :parameter sinThetaDownJm: the coefficient of sin coupling- J annihilation M non        size - [1 J]
    :parameter sinThetaDownJn: the coefficient of sin coupling- J annihilation M annihilation    size - [1 J]
    :parameter sinThetaDownJp: the coefficient of sin coupling- J annihilation M creation   size - [1 J]
    :parameter SO: Spin Orbital interaction                                                 size - [r,1]
    :parameter CC:
    :parameter jmSigmaOmegaPi: the matrix that present the basis order of the angular momentum data Pi.
    :parameter initialIndex: initial index for each electronic state on the wavefunction state
    """

    N_Potential = len(Potential)

    Hpsi = np.zeros(np.shape(psi), dtype=complex)

    """calculation for each electronic state"""
    for Sigma in range(0, N_Potential):

        StartPsi = initialIndex[Sigma]

        psi_sigma = psi[:, StartPsi: (StartPsi + np.shape(Potential[Sigma])[1])]  # psi at the state Sigma

        Hpsi = HFree(psi_sigma, P2, ReducedMass, Potential[Sigma], SO[Sigma, Sigma], CC[Sigma, Sigma],
                     jmSigmaOmegaPi, Hpsi, StartPsi)

        Hpsi = couplingElements(psi_sigma, Hpsi, Field, Sigma, SurfaceCase, initialIndex, N_Potential, Potential,
                                jmSigmaOmegaPi, muCos, muSin, cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm,
                                sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO, CC)

    HPsiNormalize = 2*(Hpsi-eMin*psi)/DeltaE-psi

    return HPsiNormalize


def HOnPsiFlat(psi, psiFlat, P2, Potential, Field, muCos, muSin, muFlat, ReducedMass, eMin, DeltaE, SurfaceCase,
               cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn,
               sinThetaDownJp, SO, CC, jmSigmaOmegaPi, initialIndex):
    """Acting with the full Hamiltonian on the wavefunction. Used in the Chebyshev expansion
    input variables:
    :param psiFlat:
    :parameter psi: the start wavefunction[r X (j, m)]- psi = [psi1; psi2;...]
    :parameter P2: momentum squared.
    :parameter Potential: the potential of each electronic state, the third dimension is the different of each
                            electronic state.
    :parameter Field: the filed strength on the specific time step.
    :parameter muCos: dipole moment when acting on specific surface when the coupling is due to cos
    :parameter muSin: dipole moment when acting on specific surface when the coupling is due to sin
    :parameter muFlat: dipole moment to the additional surface
    :parameter ReducedMass: the reduced mass of the molecular
    :parameter eMin: the minimum energy that the expansion take into account
    :parameter DeltaE: the energy different that the expansion take into account
    :parameter SurfaceCase: give the information on state the potentials are Pi/Sigma U/G
    :parameter cosThetaJp: the coefficient of cos coupling   J creation                     size - [1 J]
    :parameter cosThetaJm: the coefficient of cos coupling   J annihilation                 size - [1 J]
    :parameter sinThetaUpJn: the coefficient of sin coupling- J creation M non              size - [1 J]
    :parameter sinThetaUpJm: the coefficient of sin coupling- J creation M annihilation     size - [1 J]
    :parameter sinThetaUpJp: the coefficient of sin coupling- J creation M creation         size - [1 J]
    :parameter sinThetaDownJm: the coefficient of sin coupling- J annihilation M non        size - [1 J]
    :parameter sinThetaDownJn: the coefficient of sin coupling- J annihilation M annihilation    size - [1 J]
    :parameter sinThetaDownJp: the coefficient of sin coupling- J annihilation M creation   size - [1 J]
    :parameter SO: Spin Orbital interaction                                                 size - [r,1]
    :parameter CC:
    :parameter jmSigmaOmegaPi: the matrix that present the basis order of the angular momentum data.
    :parameter initialIndex: initial index for each electronic state on the wavefunction state
    """

    N_Potential = len(Potential)

    Hpsi = np.zeros(np.shape(psi), dtype=complex)
    HpsiFlat = np.zeros(np.shape(psiFlat), dtype=complex)

    """calculation for each electronic state"""
    for Sigma in range(0, N_Potential):

        StartPsi = initialIndex[Sigma]
        PotentialShape = np.shape(Potential[Sigma])[1]
        psi_sigma = psi[:, StartPsi: (StartPsi + np.shape(Potential[Sigma])[1])]  # psi at the state Sigma
        psiFlat_sigma = psiFlat[:, StartPsi: (StartPsi + np.shape(Potential[Sigma])[1])]  # psi Flat at the state Sigma

        """calculation of free Hamiltonian kinetic and potential terms including the SO coupling and CC JS."""
        Hpsi = HFree(psi_sigma, P2, ReducedMass, Potential[Sigma], SO[Sigma, Sigma], CC[Sigma, Sigma],
                     jmSigmaOmegaPi, Hpsi, StartPsi)

        TPsiFlat_sigma = np.fft.ifft(P2[:, : np.shape(psiFlat_sigma)[1]] *      # kinetic part calculation
                                     np.fft.fft(psiFlat_sigma, axis=1), axis=1) / (2 * ReducedMass)
        PotentialPsiFlat_sigma = psiFlat_sigma * Potential[Sigma]  # potential part calculation

        # Free Hamiltonian of state Flat-Sigma
        HpsiFlat[:, StartPsi: StartPsi + PotentialShape] += TPsiFlat_sigma + PotentialPsiFlat_sigma

        Hpsi[:, StartPsi: StartPsi + PotentialShape] += (muFlat[Sigma] @
                                                         np.ones((1, np.shape(psi_sigma)[1]))) * psiFlat_sigma

        HpsiFlat[:, StartPsi: StartPsi + np.shape(Potential[Sigma])[1]] += \
            (muFlat[Sigma] @ np.ones((1, np.shape(psi_sigma)[1]))) * psi_sigma

        Hpsi = couplingElements(psi_sigma, Hpsi, Field, Sigma, SurfaceCase, initialIndex, N_Potential, Potential,
                                jmSigmaOmegaPi, muCos, muSin, cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm,
                                sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO, CC)

    HPsiNormalize = 2*(Hpsi-eMin*psi)/DeltaE-psi
    HPsiFlatNormalize = 2*(HpsiFlat-eMin*psiFlat)/DeltaE-psiFlat

    return HPsiNormalize, HPsiFlatNormalize
