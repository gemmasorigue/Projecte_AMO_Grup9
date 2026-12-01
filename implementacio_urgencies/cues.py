"""Teoria de cues del model: funcions pures, sense lectura de fitxers.

Aquest mòdul és l'única implementació de la fórmula d'espera (M/M/c amb
prioritats no preemptives, Cobham) i del càlcul de la dotació mínima. El
fan servir genera_dades.py, optimitzacio.py i els scripts d'anàlisi.
Totes les unitats de temps són hores.
"""
from math import factorial
import numpy as np


def espera(l, c, mu, p, prioritats=True):
    """Espera mitjana en cua (hores) per a cadascun dels nivells de triatge.

    l          : taxa d'arribada (pacients/h)
    c          : nombre de servidors (professionals)
    mu         : taxa de servei per servidor (pacients/h)
    p          : proporció de pacients de cada nivell (suma 1, nivell 1 = màxima prioritat)
    prioritats : True -> cua amb prioritats (Erlang C + Cobham);
                 False -> FIFO (mateixa espera per a tots els nivells)

    Retorna un vector de len(p) valors; np.inf si el sistema és inestable (l >= c*mu).
    """
    if l >= c * mu:
        return np.full(len(p), np.inf)
    a = l / mu                      # càrrega ofertada
    rho = a / c                     # utilització
    q = a**c / factorial(c) / (1 - rho)
    prob_espera = q / (sum(a**n / factorial(n) for n in range(c)) + q)   # Erlang C
    if not prioritats:
        return np.full(len(p), prob_espera / (c * mu - l))
    sigma = np.r_[0, np.cumsum(p) * rho]
    return prob_espera / (c * mu) / ((1 - sigma[:-1]) * (1 - sigma[1:]))


def servidors_minims(l, c_max, mu, p, limits, prioritats=True):
    """Menor c <= c_max que compleix tots els límits d'espera per nivell."""
    for c in range(1, c_max + 1):
        if np.all(espera(l, c, mu, p, prioritats) <= limits):
            return c
    raise ValueError(f'Cap c <= {c_max} compleix els límits per a l = {l:.2f} pacients/h')


def dotacio_minima(lam, p, mu, cap, delta, limits, prioritats=True):
    """Dotació mínima (matriu 2 x 24) que compleix límits i continuïtat cíclica.

    Primer es pren, per a cada etapa i hora, el mínim local que compleix els
    límits. Després es puja el que calgui perquè la diferència entre hores
    consecutives (cíclicament) no superi delta, repetint fins a l'estabilitat.
    """
    mu, cap, delta = (np.asarray(x) for x in (mu, cap, delta))
    n = np.array([[servidors_minims(l, cap[i], mu[i], p, limits, prioritats) for l in lam]
                  for i in range(2)])
    while True:
        anterior = n.copy()
        veins = np.maximum(np.roll(n, 1, axis=1), np.roll(n, -1, axis=1))
        n = np.maximum(n, veins - delta[:, None])
        if np.array_equal(n, anterior):
            break
    if np.any(n > cap[:, None]):
        raise ValueError('La continuïtat cíclica obliga a superar la capacitat màxima')
    return n
