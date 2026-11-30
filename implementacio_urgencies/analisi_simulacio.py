"""Compara l'espera analítica (M/M/c amb prioritats) amb la simulada.

Per a cada escenari (A_base, J_mateix_cost_base, D_optimitzat) simula
N_REPLIQUES períodes de 28 dies amb llavors diferents i calcula la mitjana
i l'interval de confiança al 95% (t de Student) de l'espera per etapa i nivell.
Dins de cada rèplica els tres escenaris veuen exactament els mateixos pacients
(nombres aleatoris comuns), de manera que les diferències entre escenaris no
són soroll de mostreig.

Requereix haver executat abans: genera_dades.py i optimitzacio.py.
Executar: python analisi_simulacio.py
"""
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

import optimitzacio as model
import simulacio

CARPETA = Path(__file__).resolve().parent
RESULTATS = CARPETA / 'resultats'
GRAFICS = RESULTATS / 'grafics'
GRAFICS.mkdir(parents=True, exist_ok=True)

ESCENARIS = ['A_base', 'J_mateix_cost_base', 'D_optimitzat']
LLAVOR_INICIAL = 42      # la rèplica 0 reprodueix episodis_sintetics.csv
N_REPLIQUES = 20
# Les dades es generen amb la taxa TEÒRICA (com genera_dades.py); el model
# d'optimització usa la taxa observada d'una mostra concreta (llavor 42).
LAMBDA_GENERACIO = model.h.lambda_teorica.to_numpy()
DIES = 28
ETAPES = ['triatge', 'metge']


def carrega_dotacions():
    """Llegeix personal_horari.csv i retorna {escenari: array (2, 24)}."""
    personal = pd.read_csv(RESULTATS / 'personal_horari.csv')
    dotacions = {}
    for esc in ESCENARIS:
        d = personal[personal.escenari == esc].sort_values('hora')
        dotacions[esc] = np.vstack([d.infermeria.to_numpy(), d.metges.to_numpy()])
    return dotacions


def mitjanes_per_nivell(nivell, espera_triatge, espera_metge):
    """Espera mitjana (min) per nivell: matriu (2 etapes, 5 nivells)."""
    res = np.zeros((2, 5))
    for k in range(1, 6):
        mascara = nivell == k
        res[0, k - 1] = espera_triatge[mascara].mean()
        res[1, k - 1] = espera_metge[mascara].mean()
    return res


def executa_repliques(dotacions):
    """Retorna {escenari: array (N, 2, 5)} i {escenari: array (N, 2)} amb
    [espera mitjana global, Z ponderat] de cada rèplica."""
    per_nivell = {e: [] for e in ESCENARIS}
    globals_ = {e: [] for e in ESCENARIS}
    for r in range(N_REPLIQUES):
        arribada, nivell, s_tri, s_met = simulacio.genera_arribades(
            LAMBDA_GENERACIO, model.p, model.mu, DIES, LLAVOR_INICIAL + r)
        for esc in ESCENARIS:
            e_tri, e_met = simulacio.simula_urgencies(
                arribada, nivell, s_tri, s_met, dotacions[esc])
            per_nivell[esc].append(mitjanes_per_nivell(nivell, e_tri, e_met))
            total = e_tri + e_met
            globals_[esc].append([total.mean(), np.mean(model.w[nivell - 1] * total)])
    return ({e: np.array(v) for e, v in per_nivell.items()},
            {e: np.array(v) for e, v in globals_.items()})


def mitjana_i_ic(mostres, eix=0):
    """Mitjana i semiamplada de l'IC95% (t de Student) al llarg de l'eix."""
    n = mostres.shape[eix]
    mitjana = mostres.mean(axis=eix)
    semi = stats.t.ppf(0.975, n - 1) * mostres.std(axis=eix, ddof=1) / np.sqrt(n)
    return mitjana, semi


def construeix_taules(per_nivell, globals_):
    analitic = pd.read_csv(RESULTATS / 'esperes_nivell.csv')
    resum = pd.read_csv(RESULTATS / 'resum.csv').set_index('escenari')
    limits_min = model.limits * 60
    files, files_globals = [], []
    for esc in ESCENARIS:
        mitjana, semi = mitjana_i_ic(per_nivell[esc])
        a = analitic[analitic.escenari == esc].sort_values('nivell')
        analitic_etapa = {'triatge': a.triatge_min.to_numpy(), 'metge': a.metge_min.to_numpy()}
        for i, etapa in enumerate(ETAPES):
            for k in range(5):
                ana = analitic_etapa[etapa][k]
                files.append({
                    'escenari': esc, 'etapa': etapa, 'nivell': k + 1,
                    'analitic_min': ana,
                    'simulat_min': mitjana[i, k],
                    'simulat_ic95_min': semi[i, k],
                    'diferencia_pct': 100 * (mitjana[i, k] - ana) / ana,
                    'analitic_dins_ic': abs(mitjana[i, k] - ana) <= semi[i, k],
                    'limit_min': limits_min[k],
                    'simulat_compleix_limit': bool(mitjana[i, k] <= limits_min[k]),
                })
        g_mitjana, g_semi = mitjana_i_ic(globals_[esc])
        for j, (nom, clau) in enumerate([('espera_mitjana_min', 'espera_mitjana_min'),
                                         ('Z_ponderat_min', 'Z_ponderat_min')]):
            files_globals.append({
                'escenari': esc, 'indicador': nom,
                'analitic': resum.loc[esc, clau],
                'simulat': g_mitjana[j], 'simulat_ic95': g_semi[j],
            })
    return pd.DataFrame(files), pd.DataFrame(files_globals)


def grafic_comparatiu(taula):
    """Espera total (triatge + metge) per nivell: analítica vs simulada."""
    fig, eixos = plt.subplots(1, len(ESCENARIS), figsize=(13, 4), sharey=True)
    for eix, esc in zip(eixos, ESCENARIS):
        d = taula[taula.escenari == esc].groupby('nivell').agg(
            analitic=('analitic_min', 'sum'), simulat=('simulat_min', 'sum'),
            ic=('simulat_ic95_min', lambda x: np.sqrt((x ** 2).sum())))
        x = np.arange(1, 6)
        eix.bar(x - .2, d.analitic, width=.4, label='Analític')
        eix.bar(x + .2, d.simulat, width=.4, yerr=d.ic, capsize=3, label='Simulat (IC95%)')
        eix.set_yscale('log'); eix.set_title(esc); eix.set_xlabel('Nivell')
    eixos[0].set_ylabel('Espera total (min, escala log)')
    eixos[0].legend()
    plt.tight_layout()
    plt.savefig(GRAFICS / '09_analitic_vs_simulat.png', dpi=180)
    plt.close()


def comprova_replica_base(dotacions):
    """La rèplica amb la llavor 42 ha de reproduir base_simulada.csv."""
    arribada, nivell, s_tri, s_met = simulacio.genera_arribades(
        LAMBDA_GENERACIO, model.p, model.mu, DIES, 42)
    e_tri, e_met = simulacio.simula_urgencies(arribada, nivell, s_tri, s_met, dotacions['A_base'])
    obtingut = mitjanes_per_nivell(nivell, e_tri, e_met)
    esperat = pd.read_csv(RESULTATS / 'base_simulada.csv')[
        ['espera_triatge_min', 'espera_metge_min']].to_numpy().T
    assert np.allclose(obtingut, esperat), 'La simulació no reprodueix base_simulada.csv'


def main():
    inici = perf_counter()
    dotacions = carrega_dotacions()
    comprova_replica_base(dotacions)
    per_nivell, globals_ = executa_repliques(dotacions)
    taula, taula_globals = construeix_taules(per_nivell, globals_)
    taula.to_csv(RESULTATS / 'simulacio_comparativa.csv', index=False)
    taula_globals.to_csv(RESULTATS / 'simulacio_global.csv', index=False)
    grafic_comparatiu(taula)
    pd.set_option('display.width', 200)
    print(taula_globals.round(3).to_string(index=False))
    print()
    print(taula.round(2).to_string(index=False))
    print(f'\n{N_REPLIQUES} rèpliques x {len(ESCENARIS)} escenaris: {perf_counter() - inici:.1f} s')


if __name__ == '__main__':
    main()
