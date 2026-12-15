import numpy as np
from d_wigner_metrix import d_wigner_metrix


def observables(j, m, PsiFlatMomentum, r, Momentum, Lambda, jIndexStart):

    n = np.shape(r)[0]
    dP = Momentum[1]-Momentum[0]

    DistributionTimeSum = np.zeros((n // 2, n // 2), dtype=complex)
    norm = 0

    for xi in range(0, np.shape(j)[0]):
        PsiJMP = PsiFlatMomentum[:, xi + jIndexStart]
        PsiJMP = PsiJMP.reshape(-1, 1)
        norm += (PsiJMP.conj().T*(Momentum**2))  @ PsiJMP * dP

    xi = 0
    while xi <= np.shape(j)[0]-1:
        sumPsiPTheta = np.zeros((n // 2, n // 2))
        mNow = m[xi]
        lNow = Lambda[xi]

        while xi <= np.shape(j)[0]-1 and mNow == m[xi] and lNow == Lambda[xi]:
            if j[xi] >= np.abs(Lambda[xi]):
                [Dj_m_lambda, Theta] = d_wigner_metrix(j[xi], m[xi], Lambda[xi], n // 2)

                psiP = PsiFlatMomentum[:, jIndexStart+xi]
                psiPPulse = psiP[(np.shape(psiP)[0] // 2):]

                psiPTheta = psiPPulse.reshape(-1, 1) @ Dj_m_lambda.conj().reshape(1, -1)
                sumPsiPTheta = sumPsiPTheta + psiPTheta

            xi = xi + 1

        DistributionTimeSum = DistributionTimeSum + (np.abs(sumPsiPTheta*np.conjugate(sumPsiPTheta)))

    MomentumPlus = np.concatenate((Momentum[1:n // 2], np.zeros(1)), axis=0)
    Pr = MomentumPlus.reshape(-1, 1) @ np.ones((1, np.shape(Theta)[0]))
    ThetaR = Theta.reshape(-1, 1) @ np.ones((1, np.shape(Theta)[0]))

    x = Pr * np.cos(ThetaR.T)
    y = Pr * np.sin(ThetaR.T)

    return x, y, norm, DistributionTimeSum


def observed_dt(psiFlat, dr, NormExcited, Operator):

    OpFlatten = Operator.flatten()
    expExcitedN = psiFlat.conj().T @ (OpFlatten * psiFlat) * dr / NormExcited
    expExcitedN2 = psiFlat.conj().T @ ((OpFlatten ** 2) * psiFlat) * dr / NormExcited
    return expExcitedN, expExcitedN2
