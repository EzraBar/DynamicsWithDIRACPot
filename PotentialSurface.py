import os
import numpy as np
import scipy.io as sio

"""
     Creating the potential surface for the dynamics
"""

# ---------------------------------------------------------------------------------------------
# New FS-CCSDT data (Dec 2026): three text files on one equally spaced grid (4864 points,
# R = 0.8 + 0.025*i bohr), all in atomic units. LoadNewData() returns a dict with the SAME keys
# and the SAME conventions as the old dataR120N.mat, so PotentialSurface() below is unchanged
# except for the line that loads the data.
# ---------------------------------------------------------------------------------------------
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
POT_FILE = 'potentials_equal_grid_pad64.dat'   # R | Sigma_u (X) | Pi_g | Sigma_g | Pi_u   (Hartree)
SO_FILE = 'so_equal_grid_exp404_pad64.dat'     # R | A_u/2 | W_u | A_g/2 | W_g          (Hartree)
DIP_FILE = 'dipoles_equal_grid_pad64.dat'      # R | d(Sg-Su) | d(Pg-Pu) | d(Su-Pg) | d(Sg-Pu)  (a.u.)
OLD_MAT_FILE = 'dataR120N.mat'                 # only for the Coriolis L factors (CCL*), not in the new data


def LoadNewData(data_dir=DATA_DIR):
    col = lambda a, j: a[:, j].reshape(-1, 1)   # (n, 1) column, as loadmat gives
    pot = np.loadtxt(os.path.join(data_dir, POT_FILE))
    so = np.loadtxt(os.path.join(data_dir, SO_FILE))
    dip = np.loadtxt(os.path.join(data_dir, DIP_FILE))
    r = pot[:, 0]
    if not (np.array_equal(r, so[:, 0]) and np.array_equal(r, dip[:, 0])):
        raise ValueError('the three data files are not on the same R grid')

    data = {'r': r.reshape(-1, 1),
            # potentials (Hartree, zero = F + F- limit)
            'SigmaUau': col(pot, 1), 'PiGau': col(pot, 2), 'SigmaGau': col(pot, 3), 'PiUau': col(pot, 4),
            # spin-orbit, in the OLD .mat convention: SOPi.. = -A/2 (> 0, -> 134.7 cm-1), SOSigma..Pi.. = W (> 0)
            'SOPiuPiu': -col(so, 1), 'SOSigmauPiu': col(so, 2),
            'SOPigPig': -col(so, 3), 'SOSigmagPig': col(so, 4),
            # transition dipoles; perpendicular = one Cartesian component. The new files use the opposite
            # overall sign for both perpendicular columns; flipping both matches the old .mat signs
            # (relative signs, and so the physics, are the same either way).
            'muSigmaGSigmaU': col(dip, 1), 'muPiGPiU': col(dip, 2),
            'muPiGSigmaU': -col(dip, 3), 'muSigmaGPiU': -col(dip, 4)}

    # Coriolis L factors are not part of the new calculation: take them from the old .mat,
    # interpolated onto the new grid (constant beyond the old grid ends; -> 1 at large R).
    old = sio.loadmat(os.path.join(data_dir, OLD_MAT_FILE))
    r_old = old['r'].ravel()
    for k in ('CCLSigmagPig', 'CCLSigmauPiu'):
        data[k] = np.interp(r, r_old, old[k].ravel()).reshape(-1, 1)
    return data


def PotentialSurface(jmSigmaOmegaSigma, jmSigmaOmegaPi, SurfaceCase, SOcoupling, Ccoupling):
    #     load the data
    # PotentialData = sio.loadmat('dataR120N.mat')     # old data set
    PotentialData = LoadNewData()                      # new FS-CCSDT data (Dec 2026)

    r = PotentialData['r']
    n = np.shape(r)[0]
    ReducedMass = 17316 #PotentialData['ReducedMass']
    B = np.zeros((n, 1))

    PotentialsSur = {'SigmaUau': PotentialData['SigmaUau'], 'SigmaGau': PotentialData['SigmaGau'],
                     'PiUau': PotentialData['PiUau'], 'PiGau': PotentialData['PiGau']}

    """calculating the rotational kinetic energy that will be add to the potential."""
    PotentialJSigma = np.zeros((n, np.shape(jmSigmaOmegaSigma)[1]))
    PotentialJPi = np.zeros((n, np.shape(jmSigmaOmegaPi)[1]))
    Potential = dict()

    # log for all the r for calculating only for r>re
    for xi in range(n-1, -1, -1):
        if r[xi] < 2.5:
            B[xi, :] = B[xi + 1, :]
            PotentialJSigma[xi, :] = PotentialJSigma[xi + 1, :]
            PotentialJPi[xi, :] = PotentialJPi[xi + 1, :]
        else:
            PotentialJSigma[xi, :] = (1. / (2 * ReducedMass * r[xi]**2)) * (jmSigmaOmegaSigma[0, :] *
                                                                            (jmSigmaOmegaSigma[0, :] + 1) + 3.5 -
                                                                            2 * jmSigmaOmegaSigma[3, :] *
                                                                            jmSigmaOmegaSigma[2, :] -
                                                                            2 * jmSigmaOmegaSigma[3, :] ** 2 -
                                                                            2 * jmSigmaOmegaSigma[2, :] ** 2)
            PotentialJPi[xi, :] = (1. / (2 * ReducedMass * r[xi]**2)) * (jmSigmaOmegaPi[0, :] *
                                                                         (jmSigmaOmegaPi[0, :] + 1) + 5.5 -
                                                                         jmSigmaOmegaPi[2, :]**2 -
                                                                         jmSigmaOmegaPi[3, :]**2 -
                                                                         (jmSigmaOmegaPi[3, :] -
                                                                         jmSigmaOmegaPi[2, :])**2)
            B[xi, :] = (1. / (2 * ReducedMass * r[xi]**2))
    for ii in range(0, len(SurfaceCase)):
        if SurfaceCase[ii][0] == 'Sigma':
            if SurfaceCase[ii][1] == 'U':
                Potential[ii] = np.tile(PotentialsSur['SigmaUau'], (1, np.shape(jmSigmaOmegaSigma)[1])) + \
                                PotentialJSigma
            else:
                Potential[ii] = np.tile(PotentialsSur['SigmaGau'], (1, np.shape(jmSigmaOmegaSigma)[1])) + \
                                PotentialJSigma
        else:
            if SurfaceCase[ii][1] == 'U':
                Potential[ii] = np.tile(PotentialsSur['PiUau'], (1, np.shape(jmSigmaOmegaPi)[1])) + PotentialJPi
            else:
                Potential[ii] = np.tile(PotentialsSur['PiGau'], (1, np.shape(jmSigmaOmegaPi)[1])) + PotentialJPi

    PhotoIonizationPotential = 21*np.exp(-1.657*r)+0.1633

    """ calculating the transition dipole moment"""

    muCos = {}
    muSin = {}

    SO = {}
    CC = {}

    for ii in range(0, len(SurfaceCase)):  # initial state
        for ff in range(0, len(SurfaceCase)):  # final state
            if not SurfaceCase[ii][1] == SurfaceCase[ff][1]:
                if SurfaceCase[ii][0] == SurfaceCase[ff][0]:
                    if SurfaceCase[ii][0] == 'Sigma':
                        muCos[ii, ff] = PotentialData['muSigmaGSigmaU']
                        muSin[ii, ff] = np.zeros((n, 1))
                    else:
                        muCos[ii, ff] = PotentialData['muPiGPiU']
                        muSin[ii, ff] = np.zeros((n, 1))
                elif SurfaceCase[ii][0] == 'Sigma':
                    if SurfaceCase[ii][1] == 'G':
                        muSin[ii, ff] = PotentialData['muSigmaGPiU']
                        muCos[ii, ff] = np.zeros((n, 1))
                    else:
                        muSin[ii, ff] = PotentialData['muPiGSigmaU']
                        muCos[ii, ff] = np.zeros((n, 1))
                else:
                    if SurfaceCase[ii][1] == 'G':
                        muSin[ii, ff] = PotentialData['muPiGSigmaU']
                        muCos[ii, ff] = np.zeros((n, 1))
                    else:
                        muSin[ii, ff] = PotentialData['muSigmaGPiU']
                        muCos[ii, ff] = np.zeros((n, 1))
                SO[ii, ff] = np.zeros((n, 1))
                CC[ii, ff] = np.zeros((n, 1))
            else:
                if SurfaceCase[ii][0] == SurfaceCase[ff][0]:
                    if SurfaceCase[ii][0] == 'Pi':
                        if SurfaceCase[ii][1] == 'G':
                            SO[ii, ff] = float(SOcoupling) * PotentialData['SOPigPig']
                            CC[ii, ff] = float(Ccoupling) * B  # np.zeros((n, 1))
                        else:
                            SO[ii, ff] = float(SOcoupling) * PotentialData['SOPiuPiu']  # was -: same sign as Pi_g (H_Pi = E_Pi - A/2 in both blocks)
                            CC[ii, ff] = float(Ccoupling) * B  # np.zeros((n, 1))
                    else:
                        SO[ii, ff] = np.zeros((n, 1))
                        CC[ii, ff] = np.zeros((n, 1))
                else:
                    if SurfaceCase[ii][1] == 'G':
                        SO[ii, ff] = float(SOcoupling) * PotentialData['SOSigmagPig']
                        CC[ii, ff] = float(Ccoupling) * B * PotentialData['CCLSigmagPig']  # np.zeros((n, 1))
                    else:
                        SO[ii, ff] = float(SOcoupling) * PotentialData['SOSigmauPiu']
                        CC[ii, ff] = float(Ccoupling)*B * PotentialData['CCLSigmauPiu']  # np.zeros((n, 1))
                muCos[ii, ff] = np.zeros((n, 1))
                muSin[ii, ff] = np.zeros((n, 1))

    return muCos, muSin, Potential, r, ReducedMass, SO, CC, PhotoIonizationPotential
