"""Simulació d'esdeveniments discrets de les dues etapes (triatge i metge).

Reutilitza la mateixa lògica i el mateix ordre de nombres aleatoris que
genera_dades.py, de manera que amb la llavor 42 reprodueix exactament
episodis_sintetics.csv. La diferència és que aquí la llavor i la dotació
de personal són paràmetres, i es poden simular diversos escenaris.
"""
from heapq import heappush, heappop
import numpy as np

MINUTS_HORA = 60.0
MINUTS_DIA = 1440.0


def genera_arribades(lam_hora, p_nivell, mu, dies, llavor):
    """Genera els episodis d'un període de `dies` dies.

    lam_hora : arribades/h per a cada hora del dia (24 valors)
    p_nivell : probabilitats dels 5 nivells de triatge
    mu       : [mu_triatge, mu_metge] en pacients/h
    Retorna (arribada_min, nivell, servei_triatge_min, servei_metge_min).
    """
    rng = np.random.default_rng(llavor)
    files = []
    for dia in range(dies):
        for hora, l in enumerate(lam_hora):
            for _ in range(rng.poisson(l)):
                files.append((
                    dia * MINUTS_DIA + hora * MINUTS_HORA + rng.uniform(0, MINUTS_HORA),
                    int(rng.choice(np.arange(1, 6), p=p_nivell)),
                    rng.exponential(60 / mu[0]),
                    rng.exponential(60 / mu[1]),
                ))
    files.sort()
    arr = np.array(files)
    return arr[:, 0], arr[:, 1].astype(int), arr[:, 2], arr[:, 3]


def simula_etapa(arribades, durades, personal_hora, prioritat):
    """Cua amb prioritat no preemptiva i dotació que canvia cada hora.

    Els serveis en curs no es cancel·len quan baixa la dotació.
    Retorna (inicis, finals) en minuts.
    """
    ordre = np.argsort(arribades)
    i = 0
    cua, ocupats = [], []
    inicis = np.zeros(len(arribades))
    finals = inicis.copy()
    limit_hora = MINUTS_HORA
    while i < len(ordre) or cua or ocupats:
        propera_arribada = arribades[ordre[i]] if i < len(ordre) else np.inf
        proper_final = ocupats[0][0] if ocupats else np.inf
        t = min(propera_arribada, proper_final, limit_hora)
        while ocupats and ocupats[0][0] <= t:
            heappop(ocupats)
        while i < len(ordre) and arribades[ordre[i]] <= t:
            j = ordre[i]
            heappush(cua, (prioritat[j], arribades[j], int(j)))
            i += 1
        if t == limit_hora:
            limit_hora += MINUTS_HORA
        servidors = personal_hora[int(t // MINUTS_HORA) % 24]
        while cua and len(ocupats) < servidors:
            _, _, j = heappop(cua)
            inicis[j] = t
            finals[j] = t + durades[j]
            heappush(ocupats, (finals[j], j))
    return inicis, finals


def simula_urgencies(arribada, nivell, servei_triatge, servei_metge, personal):
    """Simula triatge i primera visita. personal = array (2, 24).

    Retorna espera_triatge i espera_metge (minuts) per episodi.
    """
    ini_t, fi_t = simula_etapa(arribada, servei_triatge, personal[0], nivell)
    ini_m, _ = simula_etapa(fi_t, servei_metge, personal[1], nivell)
    return ini_t - arribada, ini_m - fi_t
