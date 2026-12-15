import numpy as np


def couplingElements(psi_sigma, Hpsi, Field, Sigma, SurfaceCase, initialIndex, N_Potential, Potential, jmSigmaOmegaPi,
                     muCos, muSin, cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp,
                     sinThetaDownJm, sinThetaDownJn, sinThetaDownJp, SO, CC):

    ZerosPsiJ = np.zeros((np.shape(psi_sigma)[0], 1))  # zeros vector for transition calculation

    if SurfaceCase[Sigma][0] == 'Sigma':

        for SurfaceCouple in (np.concatenate((range(0, Sigma), range(Sigma + 1, N_Potential)))):

            StartPsiCoupling = initialIndex[int(SurfaceCouple)]

            if SurfaceCouple<Sigma:
                Field = np.conjugate(Field)

            CosPsi = np.zeros((np.shape(Potential[SurfaceCouple])), dtype=complex)
            sinPsi = np.concatenate((CosPsi, CosPsi), axis=1)

            # Cos transition coefficient calculation
            CosPsi[:, : np.shape(psi_sigma)[1]] = Field * (np.concatenate(
                (ZerosPsiJ, psi_sigma[:, :-1] *
                 (muCos[Sigma, SurfaceCouple] @
                  cosThetaJp[:, :np.shape(psi_sigma)[1] - 1])), axis=1) +
                                                           np.concatenate((
                                                               (psi_sigma[:, 1:] *
                                                                (muCos[Sigma, SurfaceCouple]  @
                                                                 cosThetaJm[:, 1:np.shape(psi_sigma)[1]])),
                                                               ZerosPsiJ), axis=1))

            # Sin Up transition coefficient calculation
            sinPsi[:, : (np.shape(psi_sigma)[1] * 2)] = Field * (np.concatenate(
                (ZerosPsiJ, (psi_sigma[:, :-1] *
                             (muSin[Sigma, SurfaceCouple] @ sinThetaUpJp[:, :np.shape(psi_sigma)[1] - 1])),
                 ZerosPsiJ,
                 (psi_sigma[:, :-1] * (muSin[Sigma, SurfaceCouple] @
                                       sinThetaUpJp[:, :np.shape(psi_sigma)[1] - 1]))),
                axis=1) + np.concatenate(
                ((psi_sigma[:, 1:] * (muSin[Sigma, SurfaceCouple] @
                                      sinThetaUpJm[:, 1:np.shape(psi_sigma)[1]])),
                 ZerosPsiJ,
                 (psi_sigma[:, 1:] * (muSin[Sigma, SurfaceCouple] *
                                      sinThetaUpJm[:, np.shape(psi_sigma)[1] + 1:])),
                 ZerosPsiJ), axis=1) + np.concatenate(
                (psi_sigma * (muSin[Sigma, SurfaceCouple] @ sinThetaUpJn[:, :np.shape(psi_sigma)[1]]),
                 psi_sigma * (muSin[Sigma, SurfaceCouple] @ sinThetaUpJn[:, np.shape(psi_sigma)[1]:])), axis=1))

            ZerosFill = np.zeros((np.shape(Potential[Sigma])[0], int(np.shape(jmSigmaOmegaPi)[1]//4)))

            # Spin Orbit coupling : L-S+ and L+S- terms
            SOCoupling = np.concatenate(
                (ZerosFill, np.sqrt(1/3) *
                 (SO[Sigma, SurfaceCouple] @ np.ones((1, int(np.shape(jmSigmaOmegaPi)[1]//2)))) * psi_sigma,
                 ZerosFill), axis=1)

            # Coriolis coupling SL terms
            CCouplingSL = np.concatenate(
                (ZerosFill,
                 (CC[Sigma, SurfaceCouple] @ np.ones((1, int(np.shape(jmSigmaOmegaPi)[1] // 2)))) * psi_sigma,
                 ZerosFill), axis=1)

            # Coriolis coupling JL terms
            CCouplingJL = CC[Sigma, SurfaceCouple] @ \
                          np.sqrt(jmSigmaOmegaPi[0, :] * (jmSigmaOmegaPi[0, :] + 1) - 0.75).reshape(1, -1) * \
                          np.concatenate((psi_sigma, psi_sigma), axis=1)

            Hpsi[:, StartPsiCoupling:StartPsiCoupling + np.shape(Potential[SurfaceCouple])[1]] += \
                CosPsi[:, :np.shape(Potential[SurfaceCouple])[1]] + \
                sinPsi[:, :np.shape(Potential[SurfaceCouple])[1]] + \
                SOCoupling[:, :np.shape(Potential[SurfaceCouple])[1]] +\
                CCouplingSL[:, :np.shape(Potential[SurfaceCouple])[1]] + \
                CCouplingJL[:, :np.shape(Potential[SurfaceCouple])[1]]

    else:
        for SurfaceCouple in (np.concatenate((range(0, Sigma), range(Sigma + 1, N_Potential)))):

            StartPsiCoupling = initialIndex[int(SurfaceCouple)]
            if SurfaceCouple<Sigma:
                Field = np.conjugate(Field)

            CosPsi = np.zeros((np.shape(Potential[Sigma])), dtype=complex)
            sinPsi = np.zeros((np.shape(Potential[SurfaceCouple])), dtype=complex)
            SOCouplingM = np.zeros((np.shape(Potential[Sigma])), dtype=complex)
            SOCouplingP = np.zeros((np.shape(Potential[Sigma])), dtype=complex)
            CCouplingSLP = np.zeros((np.shape(Potential[Sigma])), dtype=complex)
            CCouplingSLM = np.zeros((np.shape(Potential[Sigma])), dtype=complex)

            # Cos transition coefficient calculation
            CosPsi[:, : np.shape(psi_sigma)[1]] = Field * (np.concatenate(
                (ZerosPsiJ, psi_sigma[:, :-1] *
                 (muCos[Sigma, SurfaceCouple] @
                  cosThetaJp[:, :np.shape(psi_sigma)[1] - 1])), axis=1) +
                                                           np.concatenate((
                                                               (psi_sigma[:, 1:] *
                                                                (muCos[Sigma, SurfaceCouple]  @
                                                                 cosThetaJm[:, 1:np.shape(psi_sigma)[1]])),
                                                               ZerosPsiJ), axis=1))
            # Sin Down transition coefficient calculation
            sinPsi[:, : np.shape(psi_sigma)[1] // 2] = \
                Field * \
                (np.concatenate((ZerosPsiJ, (psi_sigma[:, :int(np.shape(psi_sigma)[1] // 2 - 1)]
                                             * (muSin[Sigma, SurfaceCouple] @
                                                sinThetaDownJp[:, :int(np.shape(psi_sigma)[1] // 2 - 1)]))),
                                axis=1) +
                 np.concatenate((ZerosPsiJ, (psi_sigma[:, int(np.shape(psi_sigma)[1] // 2):-1] *
                                             (muSin[Sigma, SurfaceCouple] @
                                              sinThetaDownJp[:, int(np.shape(psi_sigma)[1] // 2): -1]))),
                                axis=1) +
                 np.concatenate(((psi_sigma[:, 1:int(np.shape(psi_sigma)[1] // 2)] *
                                  (muSin[Sigma, SurfaceCouple] @
                                   sinThetaDownJm[:, 1: int(np.shape(psi_sigma)[1] // 2)])), ZerosPsiJ),
                                axis=1) +
                 np.concatenate(((psi_sigma[:, 1 + int(np.shape(psi_sigma)[1] // 2):] *
                                  (muSin[Sigma, SurfaceCouple] *
                                   sinThetaDownJm[:, int(np.shape(psi_sigma)[1] // 2 + 1):])), ZerosPsiJ),
                                axis=1)
                 + psi_sigma[:, :int(np.shape(psi_sigma)[1] // 2)] *
                 (muSin[Sigma, SurfaceCouple] @ sinThetaDownJn[:, :int(np.shape(psi_sigma)[1] // 2)]) +
                 psi_sigma[:, int(np.shape(psi_sigma)[1] // 2):] *
                 (muSin[Sigma, SurfaceCouple] @ sinThetaDownJn[:, (np.shape(psi_sigma)[1] // 2):]))

            sinPsi = np.concatenate(
                (sinPsi, np.zeros((len(sinPsi), np.shape(Potential[SurfaceCouple])[1] - np.shape(sinPsi)[1]))),
                axis=1)

            SOCouplingP[:, :np.shape(psi_sigma)[1]] = \
                np.sqrt(1/3) * (SO[Sigma, SurfaceCouple] @
                                (1 * (0.5 == np.abs(jmSigmaOmegaPi[2, :np.shape(psi_sigma)[1]]+1)).reshape(1, -1))) \
                * psi_sigma  # SO coupling term

            SOCouplingM[:, :np.shape(psi_sigma)[1]] = \
                np.sqrt(1 / 3) * (SO[Sigma, SurfaceCouple] @
                                  (1*(0.5 == np.abs(jmSigmaOmegaPi[2, :np.shape(psi_sigma)[1]]-1)).reshape(1, -1))) \
                * psi_sigma  # SO coupling term

            # removes all columns with all zero
            SOCoupling = \
                SOCouplingP[:, np.shape(SOCouplingP)[1] // 4: 3 * np.shape(SOCouplingP)[1] // 4] + \
                SOCouplingM[:, np.shape(SOCouplingP)[1] // 4: 3 * np.shape(SOCouplingP)[1] // 4]

            SOCoupling = np.concatenate(
                (SOCoupling, np.zeros((np.shape(SOCoupling)[0], np.shape(Potential[SurfaceCouple])[1] -
                                       np.shape(SOCoupling)[1]))), axis=1)

            CCouplingSLP[:, :np.shape(psi_sigma)[1]] = \
                (CC[Sigma, SurfaceCouple] @
                 (1 * (0.5 == np.abs(jmSigmaOmegaPi[2, :np.shape(psi_sigma)[1]] + 1)).reshape(1, -1))) \
                * psi_sigma  # CC coupling term from LS

            CCouplingSLM[:, :np.shape(psi_sigma)[1]] = \
                (CC[Sigma, SurfaceCouple] @
                 (1 * (0.5 == np.abs(jmSigmaOmegaPi[2, :np.shape(psi_sigma)[1]] - 1)).reshape(1, -1))) \
                * psi_sigma  # CC coupling term from LS

            CCouplingSL = CCouplingSLP[:, np.shape(SOCouplingP)[1] // 4: 3 * np.shape(SOCouplingP)[1] // 4] + \
                          CCouplingSLM[:, np.shape(SOCouplingP)[1] // 4: 3 * np.shape(SOCouplingP)[1] // 4]

            CCouplingSL = np.concatenate(
                (CCouplingSL, np.zeros((np.shape(CCouplingSL)[0], np.shape(Potential[SurfaceCouple])[1] -
                                       np.shape(CCouplingSL)[1]))), axis=1)

            # CC coupling term from JL
            CCouplingJL = (CC[Sigma, SurfaceCouple] @
                           (np.sqrt(jmSigmaOmegaPi[0, :np.shape(SOCouplingP)[1] // 2] *
                                    (jmSigmaOmegaPi[0, :np.shape(SOCouplingP)[1] // 2] + 1) - 0.75)).reshape(1, -1)) *\
                          (psi_sigma[:, :np.shape(SOCouplingP)[1] // 2] + psi_sigma[:, np.shape(SOCouplingP)[1] // 2:])
            CCouplingJL = np.concatenate(
                (CCouplingJL, np.zeros((np.shape(CCouplingJL)[0], np.shape(Potential[SurfaceCouple])[1] -
                                        np.shape(CCouplingJL)[1]))), axis=1)

            Hpsi[:, StartPsiCoupling:StartPsiCoupling + np.shape(Potential[SurfaceCouple])[1]] += \
                CosPsi[:, :np.shape(Potential[SurfaceCouple])[1]] + \
                sinPsi[:, :np.shape(Potential[SurfaceCouple])[1]] + \
                SOCoupling[:, :np.shape(Potential[SurfaceCouple])[1]] +\
                CCouplingSL[:, :np.shape(Potential[SurfaceCouple])[1]] + \
                CCouplingJL[:, :np.shape(Potential[SurfaceCouple])[1]]
    return Hpsi
