import numpy as np
import sys
import os.path
from scipy.fft import fft

from Cheby import ChebyFun
from observables import observed_dt


def SPDynamic(ReducedMass, PsiGround_0, P2, Potential, Field, dt_au, r, muCos, muSin, SurfaceCase, cosThetaJp,
              cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm, sinThetaDownJn, sinThetaDownJp,
              SO, CC, jmSigmaOmegaPi, RDis):
    """
    :param ReducedMass: the reduced mass of the molecular                               size - [1]
    :param PsiGround_0: the starting wavefunction the size depend on J start            size - [r,(Omega;J;M),pot num]
    :param P2: momentum square                                                          size - same as psi
    :param Potential: specific electronic potential                                     size - [r,J,number of potential]
    :param Field: Field                                                                 size - [1]
    :param dt_au: the delta t need to be at au                                          size - [1]
    :param r: the distance vector basis                                                 size - [1]
    :param muCos: dipole when acting on specific surface when the coupling is due to cos   size - [r,potential number]
    :param muSin: dipole when acting on specific surface when the coupling is due to sin   size - [r,potential number]
    :param SurfaceCase: give the information on state the potentials are Pi/Sigma U/G          size - [2,num of pot]
    :param cosThetaJp: the coefficient of cos coupling   J creation                     size - [1 J]
    :param cosThetaJm: the coefficient of cos coupling   J annihilation                 size - [1 J]
    :param sinThetaUpJn: the coefficient of sin coupling- J creation M non              size - [1 J]
    :param sinThetaUpJm: the coefficient of sin coupling- J creation M annihilation     size - [1 J]
    :param sinThetaUpJp: the coefficient of sin coupling- J creation M creation         size - [1 J]
    :param sinThetaDownJm: the coefficient of sin coupling- J annihilation M non        size - [1 J]
    :param sinThetaDownJn: the coefficient of sin coupling- J annihilation M annihilation    size - [1 J]
    :param sinThetaDownJp: the coefficient of sin coupling- J annihilation M creation   size - [1 J]
    :param SO: Spin Orbital interaction                                                 size - [r,1]
    :param CC:
    :param jmSigmaOmegaPi:
    :param RDis
    :return: 
    """

    # PsiGround_0 is the wavefunction on the ground state only here the wavefunction is expanding, add the wavefunction
    # on the other potential.

    Psi = PsiGround_0
    initialIndex =np.concatenate((np.array([0]), np.array([np.shape(Potential[0])[1]])))
    dr = r[1] - r[0]
    n = np.shape(r)[0]

    for xsi in range(1, len(Potential)):
        Psi = np.concatenate((Psi, np.zeros((np.shape(Potential[xsi])))), 1)
        initialIndex = np.concatenate((initialIndex, np.array([initialIndex[-1]+np.shape(Potential[xsi])[1]])))
    initialIndex[-1] = initialIndex[-1]+1
    """initialization of the grids for the flat part and the check part:"""

    """max energy and lower energy"""
    eMax = 0.25
    eMin = np.nanmin((Potential[0]))

    """time step counter """
    etha = 0
    xsi = 0  # flat counter
    PsiPast = Psi

    """initiation of the vectors of the expectation values"""
    NormPsi = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=complex).reshape(-1, 2)
    NormExcited = np.array([1, 0, 0, 0], dtype=complex).reshape(-1, 1)
    JexpExcitedN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    J2expExcitedN =np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    J2expectationN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    JexpectationN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    R2expExcitedN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    RexpExcitedN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    R2expectationN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    RexpectationN = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)
    JDistribution = np.zeros_like(Psi[0, :], dtype=complex).reshape(-1, 1)


    """ 2D wavefunction basis of the J - the total angular momentum"""
    j2d = np.ones((np.shape(P2)[0], 1))@jmSigmaOmegaPi[0, :].reshape(1, -1)
    j0_zise = np.size(Psi,1)/12

    """Norm at the end of the field change each time step until the pules end"""
    NormEndField = np.array([0, 0, 0], dtype=complex).reshape(-1, 1)

    """The saved wavefunction for calculation after the dynamic"""
    PsiFlatMomentum = np.zeros((np.shape(Psi)), dtype=complex)
    normR = np.array([0, 0, 0, 0], dtype=complex).reshape(-1, 1)

    dt_start = dt_au

    """!!!!!! need to be remove!!!!!!!"""
    PsiSave = np.zeros((2454, 96, 2000), dtype=complex)

    """checking if there is a file with stating dynamics"""
    if os.path.isfile('StateIntermediate.npz'):
        print('load backup file')
        loaded = np.load('StateIntermediate.npz')
        etha = loaded['etha']
        PsiPast = loaded['PsiPast']
        NormPsi = loaded['NormPsi']
        normR = loaded['normR']
        NormExcited = loaded['NormExcited']
        JexpectationN = loaded['JexpectationN']
        J2expectationN = loaded['J2expectationN']
        R2expectationN = loaded['R2expectationN']
        RexpectationN = loaded['RexpectationN']
        JDistribution = loaded['JDistribution']
        PsiFlatMomentum = loaded['PsiFlatMomentum']
        xsi = loaded['xsi']
        PsiFuture = PsiPast

    """time propagation"""
    # while loop of the time propagation stop after the pulse end and the norm on the excited state is low from 1e-8
    # or less than the norm at field end time
    while ((etha < np.shape(Field)[0]) or
           ((any(np.abs(NormPsi[1:, -1].reshape(-1, 1)) > np.abs(normR[1:]) * 1e-1)) and
            any(np.abs(NormPsi[1:, -1].reshape(-1, 1)) > 1e-6) and
           ((sum(NormPsi[:, -2])-sum(NormPsi[:, -1])) > 1e-7 or sum(NormPsi[1:, -1].reshape(-1, 1)) > 5e-5))) and \
            (etha < 2e0 * np.shape(Field)[0] or np.max(np.abs(PsiPast[-2200:, :])) > 5e-5) and \
            (sum(NormPsi[:, - 1])>0.1 or etha<np.shape(Field)[0]):

        # get the filed size in the current step.
        if etha < (np.shape(Field)[0]):
            fieldT = Field[etha]
        else:
            fieldT = 0
            dt_au = 3 * dt_start  # 4
            eMin = -0.05
            if np.equal(np.mod(etha, 1000), 0):
                np.savez_compressed('StateIntermediate', etha=etha, PsiPast=PsiPast, NormPsi=NormPsi, normR=normR,
                                    NormExcited=NormExcited, JexpectationN=JexpectationN, J2expectationN=J2expectationN,
                                    R2expectationN=R2expectationN, RexpectationN=RexpectationN,
                                    JDistribution=JDistribution, PsiFlatMomentum=PsiFlatMomentum, xsi=xsi)
                print('etha saved: '+str(etha))

        PsiFuture = ChebyFun(PsiPast, P2, Potential, fieldT, muCos, muSin, ReducedMass, eMin, eMax, dt_au, SurfaceCase,
                             cosThetaJp, cosThetaJm, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp, sinThetaDownJm,
                             sinThetaDownJn, sinThetaDownJp, SO, CC, jmSigmaOmegaPi, initialIndex)

        for ii in range(0, len(Potential)):

            PsiExcited = PsiFuture[:, initialIndex[ii]: initialIndex[ii + 1]]
            PsiFlatMomentum[:, initialIndex[ii]: initialIndex[ii + 1]] = \
                np.exp(-1j * P2[:, 0: initialIndex[ii + 1]-initialIndex[ii]] / (2 * ReducedMass)) * \
                PsiFlatMomentum[:, initialIndex[ii]: initialIndex[ii + 1]]

            if np.max(np.abs(PsiExcited[RDis+500:, :])) > np.max(np.abs(PsiExcited))/10:

                PsiFlatMomentum[:, initialIndex[ii]: initialIndex[ii + 1]] += fft(
                    np.concatenate((np.zeros_like(PsiFuture[:RDis,  initialIndex[ii]: initialIndex[ii+1]]),
                                    PsiPast[RDis:,  initialIndex[ii]: initialIndex[ii+1]])), axis=0)/n

                PsiExcitedFlatten = (np.concatenate((
                    np.zeros_like(PsiFuture[:RDis,  initialIndex[ii]: initialIndex[ii+1]]),
                    PsiFuture[RDis:,  initialIndex[ii]: initialIndex[ii+1]]))).flatten()

                normR[ii] += (PsiExcitedFlatten.conj().T @ PsiExcitedFlatten) * dr

                PsiFuture[RDis:, initialIndex[ii]: initialIndex[ii + 1]] = 0

                xsi +=1

            # if np.max(np.abs(PsiExcited[-200:, :])) > 1e-5:
            #
            #     PsiFlatMomentum[:, initialIndex[ii]: initialIndex[ii + 1]] += fft(np.concatenate(
            #         (np.zeros_like(PsiFuture[:n-600, initialIndex[ii]: initialIndex[ii+1]]),
            #          PsiFuture[n-600:, initialIndex[ii]: initialIndex[ii+1]])), axis=0) / n
            #
            #     PsiExcitedFlatten = (np.concatenate(
            #         (np.zeros_like(PsiFuture[:n-600, initialIndex[ii]: initialIndex[ii + 1]]),
            #          PsiFuture[n-600:, initialIndex[ii]: initialIndex[ii + 1]]))).flatten()
            #
            #     normR[ii] += (PsiExcitedFlatten.conj().T @ PsiExcitedFlatten) * dr
            #     PsiFuture[n-600:, :] = np.zeros_like(PsiFuture[n-600:, :])
            #     print('Etha: ' + str(etha) + ' - The wavefunction '+ str(ii) +
            #           ' have a population at the end of the grid! Total norm: '+str(np.sum(NormExcited)))
            #
            #     xsi += 1

            PsiExcited = PsiFuture[:, initialIndex[ii]: initialIndex[ii + 1]]

            PsiExcitedFlatten = PsiExcited.flatten()
            NormExcited[ii] = (PsiExcitedFlatten.conj().T @ PsiExcitedFlatten) * dr

            [JexpExcitedII, J2expExcitedII] = \
                observed_dt(PsiExcitedFlatten, dr, NormExcited[ii], j2d[:, :np.shape(Potential[ii])[1]])
            JexpExcitedN[ii] = JexpExcitedII
            J2expExcitedN[ii] = J2expExcitedII

            [RexpExcitedII, R2expExcitedII] = \
                observed_dt(PsiExcitedFlatten, dr, NormExcited[ii], r * np.ones((1, np.shape(Potential[ii])[1])))
            RexpExcitedN[ii] = RexpExcitedII
            R2expExcitedN[ii] = R2expExcitedII

        NormPsi = np.append(NormPsi, NormExcited, axis=1)
        # print('Norm at Etha: ' +str(etha)+ 'is - ' + str(np.sum(NormExcited)))
        JexpectationN = np.append(JexpectationN, JexpExcitedN, axis=1)
        J2expectationN = np.append(J2expectationN, J2expExcitedN, axis=1)

        RexpectationN = np.append(RexpectationN, RexpExcitedN, axis=1)
        R2expectationN = np.append(R2expectationN, R2expExcitedN, axis=1)

        JDistribution = np.append(JDistribution, np.sum(np.abs(PsiFuture) ** 2, 0).reshape(-1, 1), axis=1)

        if (np.abs(1 - np.sum(NormPsi[:, -1])) > 1e-8 and xsi == 0) or np.isnan(PsiFuture).any():
            sys.exit('The norm error of the wavefunction is bigger than 1e-8 or nan')

        etha = etha + 1
        PsiPast = PsiFuture

        """!!!!!! need to be remove!!!!!!!"""
        # if np.equal(np.mod(etha, 3), 0):
        #     PsiSave[:, :, round(etha/3)] = PsiFuture

    print('Calculating the dynamic is finished', flush=True)
    print('(etha < np.shape(Field)[0]):  ' + str((etha < np.shape(Field)[0])))
    print('(any(np.abs(NormExcited[1:]) > np.abs(normR[1:]) * 5e-2)):    '+
          str((any(np.abs(NormExcited[1:]) > np.abs(normR[1:]) * 5e-2))))
    print('any(np.abs(NormExcited[1:]) > 1e-6):   '+str(any(np.abs(NormExcited[1:]) > 1e-6)))
    print('(sum(NormPsi[:, -2])-sum(NormPsi[:, -1])) > 1e-7:   '+str((sum(NormPsi[:, -2])-sum(NormPsi[:, -1])) > 1e-7))
    print('sum(NormExcited[1:]) > 5e-5:   '+str(sum(NormExcited[1:]) > 5e-5))
    print('np.max(np.abs(PsiPast[-2200:, :])) > 5e-5:  '+str(np.max(np.abs(PsiPast[-2200:, :])) > 5e-5))
    print('etha:  '+str(etha))

    PsiGround = PsiFuture[:, :np.shape(Potential[0])[1]]

    return PsiFlatMomentum, PsiGround, NormPsi, JexpectationN, J2expectationN, RexpectationN, R2expectationN, normR,\
           JDistribution

