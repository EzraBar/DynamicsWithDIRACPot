# This file is the main file for the calculating the dynamic
# The program calculating the initial state using imag time propagation.
# The file that needed for running:
# 1. Cheby.py                - include to scrips of the Chebyshev (without and with flat grid)
# 2. ChebyImagTime.py        - include the Chebyshev scrip for imag propagation
# 3. couplingElements.py     - calculating the coupling elements action of Psi
# 4. d_wigner_metrix.py      - calculating the D Wigner metrix
# 5. dataR120N.mat           - include ro-data of the grid, potential and coupling
# 6. FieldFun.py             - calculating the filed pulse
# 7. HFree.py                - action of the Kinetic and Potential terms including the SO coupling and CC JS
# 8. HOnPsi.py               - include the action of the Hamiltonian on Psi
# 9. HonPsi2InitialState.py  - include the action of Hamiltonian on Psi (only the ground state)
# 10. observables.py         - scip of calculating the observables.
# 11. PotentialSurface.py    - creat the potentials and coupling
# 12. PropagationImagTime.py - include the imag propagation scrip
# 13.SPDynamic.py            - include the dynamic scrip and calculation of observables during the dynamic


import numpy as np
from scipy.io import savemat
import sys

from PotentialSurface import PotentialSurface
from FieldFun import FieldFunc
from SPDynamic import SPDynamic
from PropagationImagTime import PropagationImagTime
from observables import observables

from sympy.physics.wigner import wigner_3j
from sympy import sqrt, Rational as R

def dip_elem(j, m, O, jp, mp, Op, q):
    """<j' m' Ω'| D^1_{0q} | j m Ω> for normalized symmetric-top states (Condon–Shortley)."""
    j, m, O, jp, mp, Op = map(R, (2*j, 2*m, 2*O, 2*jp, 2*mp, 2*Op))
    j, m, O, jp, mp, Op = j/2, m/2, O/2, jp/2, mp/2, Op/2
    val = (-1)**(mp - Op) * sqrt((2*j + 1)*(2*jp + 1)) \
          * wigner_3j(j, 1, jp, -m, 0, mp) * wigner_3j(j, 1, jp, -O, q, Op)
    return float(val)

"""
                                                        Field data
"""

sigma = 3e1
t0 = 4.5*sigma
dt = 5e-2
t = np.arange(0, 10*sigma, dt)
I0 = 7e14
LightWavelength = 800e-9
chirpedRate = 00e-9

# calculate the field plus returns the field and dt at atomic unit
Field, dt_au = FieldFunc(I0, sigma, t0, t, LightWavelength) #, chirpedRate)

"""
                                        The electronic state to this calculation
"""
SurfaceCase = dict()
SurfaceCase[0] = ['Sigma', 'U']
SurfaceCase[1] = ['Sigma', 'G']  # Pi
SurfaceCase[2] = ['Pi', 'G']
SurfaceCase[3] = ['Pi', 'U']

"""
                                                         Coupling case
"""
SOcoupling = True
Ccoupling = True


PsiFlat = list()
NormFlat = list()
x = list()
y = list()
FullDistribution = list()

"""
                                                     Initiate program grid
"""

jStartThisRun = 4.5
mStartThisRun = 4.5
OmegaStartThisRun = 0.5

Jmax = jStartThisRun+7

j0 = np.arange(np.abs(abs(mStartThisRun)), Jmax + 1)
m0 = mStartThisRun * np.ones(np.shape(j0))

#
jSigma = np.tile(j0, 2)
mSigma = np.tile(m0, 2)
SigmaSigma = np.concatenate((0.5 * np.ones_like(j0), -0.5 * np.ones_like(j0)))
OmegaSigma = SigmaSigma
jmSigmaOmegaSigma = np.stack((jSigma, mSigma, SigmaSigma, OmegaSigma))

jPi = np.tile(j0, 4)
mPi = np.tile(m0, 4)
SigmaPi = np.tile(np.concatenate((0.5 * np.ones_like(j0), -0.5 * np.ones_like(j0))), 2)
OmegaPi = np.concatenate((1.5 * np.ones_like(j0), 0.5 * np.ones_like(j0),
                          -0.5 * np.ones_like(j0), -1.5 * np.ones_like(j0)))
jmSigmaOmegaPi = np.stack((jPi, mPi, SigmaPi, OmegaPi))

"""
                                                    Calculating the potential 
"""

muCos, muSin, Potential, r, ReducedMass, SO, CC, PhotoPotential = PotentialSurface(jmSigmaOmegaSigma, jmSigmaOmegaPi,
                                                                                   SurfaceCase, SOcoupling, Ccoupling)

cosThetaJpSigma = np.zeros(np.shape(jSigma))
cosThetaJmSigma = np.zeros(np.shape(jSigma))
sinThetaUpJm0 = np.zeros(np.shape(jSigma))
sinThetaUpJp1 = np.zeros(np.shape(jSigma))
sinThetaUpJn2 = np.zeros(np.shape(jSigma))

# for xsi in range(0, np.shape(jSigma)[0]):
#     if not jSigma[xsi] == np.max(jSigma):
#         cosThetaJpSigma[xsi] = dip_elem(jSigma[xsi], mSigma[xsi], OmegaSigma[xsi],
#                                         jSigma[xsi] + 1, mSigma[xsi], OmegaSigma[xsi], 0)
#         sinThetaUpJp1[xsi]   = dip_elem(jSigma[xsi], mSigma[xsi], OmegaSigma[xsi],
#                                         jSigma[xsi] + 1, mSigma[xsi], OmegaSigma[xsi] + 1, -1)
#     else:
#         cosThetaJpSigma[xsi] = 0
#         sinThetaUpJp1[xsi]   = 0
#
#     if jSigma[xsi] - 1 < abs(mSigma[xsi]):          # no j-1 state in the basis
#         cosThetaJmSigma[xsi] = 0
#         sinThetaUpJm0[xsi]   = 0
#     else:
#         cosThetaJmSigma[xsi] = dip_elem(jSigma[xsi], mSigma[xsi], OmegaSigma[xsi],
#                                         jSigma[xsi] - 1, mSigma[xsi], OmegaSigma[xsi], 0)
#         sinThetaUpJm0[xsi]   = dip_elem(jSigma[xsi], mSigma[xsi], OmegaSigma[xsi],
#                                         jSigma[xsi] - 1, mSigma[xsi], OmegaSigma[xsi] + 1, -1)
#
#     sinThetaUpJn2[xsi] = dip_elem(jSigma[xsi], mSigma[xsi], OmegaSigma[xsi], jSigma[xsi], mSigma[xsi], OmegaSigma[xsi] + 1, -1)


for xsi in range(0, np.shape(jSigma)[0]):
    if not jSigma[xsi] == np.max(jSigma):

        cosThetaJpSigma[xsi] = np.sqrt((jSigma[xsi] - mSigma[xsi]+1) * (jSigma[xsi] + mSigma[xsi]+1)) \
                      / ((2 * jSigma[xsi] + 1) * (2 * jSigma[xsi] + 3))

        sinThetaUpJp1[xsi] = np.sqrt(
            ((jSigma[xsi] + 2) * (jSigma[xsi] - mSigma[xsi] + 1) * (jSigma[xsi] + mSigma[xsi] + 1)) /
            (2 * (2 * jSigma[xsi] + 1) * (2 * jSigma[xsi] + 3) * (jSigma[xsi] + 1) * (2 * jSigma[xsi] + 1) *
             (2 * jSigma[xsi] + 3)))  # 12.12.19 - checked!
    else:
        cosThetaJpSigma[xsi] = 0

        sinThetaUpJp1[xsi] = 0

    if jSigma[xsi] == 0.5 and np.abs(mSigma[xsi]) == 0.5:
        cosThetaJmSigma[xsi] = 0
        sinThetaUpJm0[xsi] = 0
        sinThetaUpJn2[xsi] = 0

    else:
        cosThetaJmSigma[xsi] = np.sqrt((jSigma[xsi] - mSigma[xsi]) * (jSigma[xsi] + mSigma[xsi])) \
                      / ((2 * jSigma[xsi] + 1) * (2 * jSigma[xsi] - 1))

        sinThetaUpJm0[xsi] = np.sqrt(((jSigma[xsi] - mSigma[xsi]) *
                                      (jSigma[xsi] + mSigma[xsi]) * (jSigma[xsi] - 1)) /
                                     (2*jSigma[xsi] * (2*jSigma[xsi] + 1) * (2*jSigma[xsi] - 1) *
                                      (2*jSigma[xsi] + 1) * (2 * jSigma[xsi] - 1)))  # 12.12.19 checked!

        sinThetaUpJn2[xsi] = np.sqrt((np.power(mSigma[xsi], 2)) /
                                     (2 * jSigma[xsi] * (2 * jSigma[xsi] + 1) * (2 * jSigma[xsi] + 1) *
                                      (jSigma[xsi] + 1)))  # 12.12.19 -checked!


cosThetaJmSigma = np.concatenate((cosThetaJmSigma, cosThetaJmSigma)).reshape(1, -1)
cosThetaJpSigma = np.concatenate((cosThetaJpSigma, cosThetaJpSigma)).reshape(1, -1)

sinThetaUpJp = np.concatenate((-sinThetaUpJp1, - sinThetaUpJp1)).reshape(1, -1)
sinThetaUpJn = np.concatenate((-sinThetaUpJn2, sinThetaUpJn2)).reshape(1, -1)
sinThetaUpJm = np.concatenate((sinThetaUpJm0, sinThetaUpJm0)).reshape(1, -1)

sinThetaDownJp = np.concatenate((np.delete(sinThetaUpJm0, 0), np.zeros(1),
                                 np.delete(sinThetaUpJm0, 0), np.zeros(1))).reshape(1, -1)
sinThetaDownJn = np.concatenate((- sinThetaUpJn2, sinThetaUpJn2)).reshape(1, -1)
sinThetaDownJm = -np.concatenate((np.zeros(1), np.delete(sinThetaUpJp1, np.shape(sinThetaUpJp1)[0]-1), np.zeros(1),
                                  np.delete(sinThetaUpJp1, np.shape(sinThetaUpJp1)[0]-1))).reshape(1, -1)

""" 
                                                     the momentum grid 
"""
n = np.shape(r)[0]  # number of grid points
dr = r[1] - r[0]
Pr = (2 * np.pi / (n * dr)) * np.concatenate((np.arange(0, n/2+1), np.arange(-n/2+1, 0)))
Pr2 = np.tile(Pr**2, (np.shape(jPi)[0], 1))
P2 = Pr2.transpose()

"""
                                                    Initial wavefunction
"""
PsiTheta = np.zeros((np.shape(jSigma.reshape(1, -1))))
jIndex = np.where((jSigma == jStartThisRun))
OmegaIndex = np.where(OmegaSigma == OmegaStartThisRun)
mIndex = np.where(mSigma == mStartThisRun)

IndexStart = np.intersect1d(jIndex, np.intersect1d(OmegaIndex, mIndex))
PsiTheta[0, IndexStart] = 1

print('Calculating the initial state Psi_R using Imag time propagation method', flush=True)

# psiR_0 = PropagationImagTimeGramSchmidt(Potential[0][:, IndexStart], ReducedMass, r, 2)
psiR_0 = PropagationImagTime(Potential[0][:, IndexStart], ReducedMass, r, P2[:, 0])

Psi_0 = psiR_0.reshape(-1, 1) @ PsiTheta
if np.abs(np.max(psiR_0)) > 10 or np.isnan(psiR_0).any():
    sys.exit('The initial wavefunction is incorrect')

""" 
                                                            dynamic scrip 
"""

print('Calculating the dynamic is started', flush=True)

[PsiFlatMomentum, PsiGround, NormEtha,  JexpectationN,
 J2expectationN, RexpectationN, R2expectationN, normR, JDistribution] = \
    SPDynamic(ReducedMass, Psi_0, P2, Potential, Field, dt_au,
              r, muCos, muSin, SurfaceCase, cosThetaJpSigma,
              cosThetaJmSigma, sinThetaUpJn, sinThetaUpJm, sinThetaUpJp,
              sinThetaDownJm, sinThetaDownJn, sinThetaDownJp,
              SO, CC, jmSigmaOmegaPi, int(n/2))

"""
                                                Calculating the Observables
"""
jIndexStart = 0
surfaceCheck = 0
FullDistribution = list()
norm = np.array([], dtype=complex)
Distribution = np.zeros((np.shape(psiR_0)[0]//2, np.shape(psiR_0)[0]//2), dtype=complex)

while jIndexStart < np.shape(PsiFlatMomentum)[1]:

    if SurfaceCase[surfaceCheck][0] == 'Sigma':
        print('Calculate surface number:'+str(surfaceCheck)+' - Sigma', flush=True)
        [x, y, normI, DistributionI] = observables(jSigma, mSigma, PsiFlatMomentum, r, Pr, OmegaSigma, jIndexStart)
        jIndexStart = jIndexStart + np.shape(jSigma)[0]
    else:
        print('Calculate surface number:'+str(surfaceCheck)+' - Pi', flush=True)
        [x, y, normI, DistributionI] = observables(jPi, mPi, PsiFlatMomentum, r, Pr, OmegaPi, jIndexStart)
        jIndexStart = jIndexStart + np.shape(jPi)[0]

    norm = np.concatenate((norm.reshape(-1, 1), np.array(normI).reshape(-1, 1)), axis=0)
    Distribution = np.dstack((Distribution, DistributionI))

    PsiFlatJ = np.sum(np.abs(PsiFlatMomentum) ** 2, 0)

    surfaceCheck = surfaceCheck + 1

print('saving the data', flush=True)

"""
                                                    Saving the data
"""
data = {'x': x, 'y': y, 'norm': norm, 'DistributionI': Distribution, 'JexpectationN': JexpectationN,
        'J2expectationN': J2expectationN, 'PsiGround': PsiGround, 'NormEtha': NormEtha, 'RexpectationN': RexpectationN,
        'R2expectationN': R2expectationN, 'normR': normR, 'JDistribution': JDistribution, 'PsiFlatJ': PsiFlatJ}
fileName = 'ObservablesJs'+str(jStartThisRun)+'Ms'+str(mStartThisRun)+'Omega'+str(OmegaStartThisRun)+'.mat'
savemat(fileName, data)
if np.isnan(Distribution).any():
    data1 = {'PsiFlat': PsiFlat}
    savemat('PsiFlat.mat', data1)
