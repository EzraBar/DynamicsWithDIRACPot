import numpy as np

"""
     Creating the field vector
"""
def FieldFunc(I0, sigma, t0, t, LightWavelength,chirpedRate=None):
    """ 
    constants
    """
    CLight_si = 2.99792458e8
    mu0 = 4e-7*np.pi
    EF_si2au = 5.14220652e11
    I0 = I0*1e4


    E0 = np.sqrt(2 * mu0 * CLight_si * I0) / EF_si2au

    t_au = t[0:(np.shape(t)[0]-1):1]/2.418884326509e-2
    t0_au = t0 / 2.418884326509e-2
    dt_au = t_au[1] - t_au[0]
    sigma_au = sigma / 2.418884326509e-2


    if chirpedRate is None:
        FrequencyColor_si = CLight_si / LightWavelength
        FrequencyColor_au = FrequencyColor_si / 6.57968e15
        FrequencyVec_au = FrequencyColor_au * np.ones_like(t_au)
    else:
        LightWavelengthVec = LightWavelength * np.ones_like(t_au) + chirpedRate*t_au/np.size(t_au)
        FrequencyColorVec_si = CLight_si / LightWavelengthVec
        FrequencyVec_au = FrequencyColorVec_si / 6.57968e15

    # Field = 0.5*E0 * np.exp(-(np.power((t_au - t0_au), 2)) / (2 * np.power(sigma_au, 2))) * np.exp(1j*FrequencyVec_au * t_au)
    Field = E0 * np.exp(-(np.power((t_au - t0_au), 2)) / (2 * np.power(sigma_au, 2))) * np.cos(FrequencyVec_au * t_au)
    return Field, dt_au
