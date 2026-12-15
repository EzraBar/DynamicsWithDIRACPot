import numpy as np
import scipy.special as sci

from HOnPsi import HOnPsi
from HOnPsi import HOnPsiFlat


def ChebyFun(psi, P2, Potential, Field, muCos, muSin, ReducedMass, eMin, eMax, t, SurfaceCase, cosThetaJp, cosThetaJm,
             sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO, CC,
             jmSigmaOmegaPi, initialIndex):

    DeltaE = eMax - eMin
    b_x = 0.5 * DeltaE * t
    b_exp = np.exp(1j * t * (0.5 * DeltaE + eMin))

    N = 0
    b = sci.jv(N, b_x)*b_exp  # the coefficient of the expansion
    phi_k = psi
    xi = phi_k * b

    N = 1
    b = 2 * np.power(1j, N) * sci.jv(N, b_x) * b_exp
    phi_j = HOnPsi(phi_k, P2, Potential, Field, muCos, muSin, ReducedMass, eMin, DeltaE, SurfaceCase, cosThetaJp,
                   cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp,
                   SO, CC, jmSigmaOmegaPi, initialIndex)
    phi_N = phi_j
    xi += phi_N * b

    while np.abs(b) > 1e-18:

        N = N + 1
        b = 2 * np.power(1j, N) * sci.jv(N, b_x) * b_exp
        phi_N = 2 * HOnPsi(phi_j, P2, Potential, Field, muCos, muSin, ReducedMass, eMin, DeltaE, SurfaceCase,
                           cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm,
                           sinThetaDownJn, sinThetaDownJp, SO, CC, jmSigmaOmegaPi, initialIndex) - phi_k
        xi += phi_N * b
        phi_k = phi_j
        phi_j = phi_N

    etha = xi

    return etha


def ChebyFlatFun(psi, PsiFlat, P2, Potential, Field, muCos, muSin, muFlat, ReducedMass, eMin, eMax, t, SurfaceCase,
                 cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn,
                 sinThetaDownJp, SO, CC, jmSigmaOmegaPi, initialIndex):

    DeltaE = eMax - eMin
    b_x = 0.5 * DeltaE * t
    b_exp = np.exp(1j * t * (0.5 * DeltaE + eMin))

    N = 0
    b = np.array([sci.jv(N, b_x)], dtype=complex)*b_exp  # the coefficient of the expansion
    phi_k = psi
    phiFlat_k = PsiFlat
    xi = phi_k * b
    xiFlat = phiFlat_k * b

    N = 1
    b = 2 * np.power(1j, N) * sci.jv(N, b_x) * b_exp
    [phi_j, phiFlat_j] = HOnPsiFlat(phi_k, phiFlat_k, P2, Potential, Field, muCos, muSin, muFlat, ReducedMass, eMin,
                                    DeltaE, SurfaceCase, cosThetaJp, cosThetaJm, sinThetaUpJn,  sinThetaUpJm,
                                    sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO, CC,
                                    jmSigmaOmegaPi, initialIndex)
    phi_N = phi_j
    phiFlat_N = phiFlat_j
    xi += phi_N * b
    xiFlat += phiFlat_N * b

    while np.abs(b) > 1e-16:
        N = N + 1
        b = 2 * np.power(1j, N) * sci.jv(N, b_x) * b_exp
        [phiN, phiFlatN] = HOnPsiFlat(phi_j, phiFlat_j, P2, Potential, Field, muCos, muSin, muFlat,
                                      ReducedMass, eMin, DeltaE, SurfaceCase, cosThetaJp, cosThetaJm, sinThetaUpJn,
                                      sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO,
                                      CC, jmSigmaOmegaPi, initialIndex)
        phi_N = 2 * phiN - phi_k
        phiFlat_N = 2 * phiFlatN - phiFlat_k
        xi += phi_N * b
        xiFlat += phiFlat_N * b
        phi_k = phi_j  
        phiFlat_k = phiFlat_j
        phi_j = phi_N
        phiFlat_j = phiFlat_N

    etha = xi
    ethaFlat = xiFlat

    return etha, ethaFlat
