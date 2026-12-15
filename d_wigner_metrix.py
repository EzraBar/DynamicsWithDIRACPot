from scipy.special import eval_jacobi
from numpy import cos, sin, sqrt, pi, linspace, isnan
from math import factorial


def d_wigner_metrix(J, M, Lambda, NTheta):
    fact = 1

    if M < 0:
        M = -M
        Lambda = -Lambda
        fact = fact * (-1) ** (M - Lambda)

    theta = linspace(1e-9, pi, NTheta)

    # if M - Lambda < M + Lambda:
    #     M, Lambda = Lambda, Mf
    #     fact = fact * (-1) ** (M - Lambda)

    # geet the corresponding Jacobi polynomials
    P = eval_jacobi(int(J - M), int(M - Lambda), int(M + Lambda), cos(theta))
    if isnan(P).any():
        M, Lambda = Lambda, M
        fact = fact * (-1) ** (M - Lambda)
        P = eval_jacobi(int(J - M), int(M - Lambda), int(M + Lambda), cos(theta))

    C1 = (factorial(int(J + M)) * factorial(int(J - M))) / (factorial(int(J + Lambda)) * factorial(int(J - Lambda)))
    C2 = cos(theta / 2)
    C3 = sin(theta / 2)

    Dj_m_lambda = fact * sqrt(C1) * (C2 ** (M + Lambda)) * (C3 ** (M - Lambda)) * P

    return Dj_m_lambda, theta
