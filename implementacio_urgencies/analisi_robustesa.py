"""Robustesa del pla optimitzat i validació del model analític.

Cinc experiments, tots amb el pla D calculat per optimitzacio.py:

 1. Pla D FIX sota més/menys demanda, sense reoptimitzar (el cas realista:
    l'hospital manté la dotació i la demanda canvia).
 2. Pla D avaluat amb altres mostres de demanda (llavors 43...), en comparació
    amb A, J i amb el pla reoptimitzat per a cada mostra (oracle). Respon a si D
    està sobreajustat a la mostra de 28 dies de la llavor 42.
 3. Escenari C (FIFO) i escenari B (personal constant) amb números, en lloc de
    "infactible": dotació i cost que necessitarien.
 4. Refinament de paràmetres: capacitat màxima de triatge C_max = 4, 5 i 6 sota
    més demanda, amb el pressupost actual i sense límit de pressupost. Separa
    el límit de capacitat del límit de pressupost.
 5. Validació en règim estacionari: simulació amb lambda i c constants, que ha
    de coincidir amb la fórmula analítica. Si coincideix, les discrepàncies de
    analisi_simulacio.py venen dels canvis de dotació horaris i no d'un error.

Requereix haver executat abans genera_dades.py i analisi_resultats.py.
Executar: python analisi_robustesa.py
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
from cues import espera, dotacio_minima
from analisi_simulacio import carrega_dotacions, mitjana_i_ic

CARPETA = Path(__file__).resolve().parent
RESULTATS = CARPETA / 'resultats'
GRAFICS = RESULTATS / 'grafics'
GRAFICS.mkdir(parents=True, exist_ok=True)

LLAVORS_NOVES = range(43, 73)            # 30 mostres de demanda independents
DIES = 28
VARIACIONS = np.arange(-20, 20.01, 2.5)  # % de demanda
HORES_ESTACIONARI = [3, 11, 18]          # hores de referència (nit, pic, tarda)
PACIENTS_ESTACIONARI = 40_000
REPLIQUES_ESTACIONARI = 10
LAMBDA_TEORICA = model.h.lambda_teorica.to_numpy()
ETAPES = ['triatge', 'metge']


# --- Utilitats ---------------------------------------------------------------
def avalua_pla(n, demanda, pressupost, prioritats=True):
    """Avalua un pla fix. Retorna un diccionari amb la factibilitat i els
    indicadors; si el sistema és inestable en alguna hora, els temps són NaN."""
    metriques, _, W = model.avalua(n, demanda, pressupost, prioritats)
    estable = bool(np.all(np.isfinite(W)))
    ratis = W / model.limits                       # (2, 24, 5)
    etapa, hora, nivell = np.unravel_index(np.argmax(ratis), ratis.shape)
    return {
        'factible': metriques['factible'],
        'estable': estable,
        'limits_incomplerts': int(np.sum(W > model.limits)),
        'espera_mitjana_min': metriques['espera_mitjana_min'] if estable else np.nan,
        'Z_ponderat_min': metriques['Z_ponderat_min'] if estable else np.nan,
        'pitjor_cas': f'{ETAPES[etapa]} {hora:02d}:00 nivell {nivell + 1}' if not metriques['factible'] else '',
    }


# --- Experiment 1: pla D fix sota estrès de demanda -----------------------------
def experiment_demanda_fixa(dotacions):
    pla = dotacions['D_optimitzat']
    reopt = pd.read_csv(RESULTATS / 'sensibilitat_demanda.csv').set_index('variacio_pct')
    files = []
    for v in VARIACIONS:
        f = 1 + v / 100
        fila = {'variacio_pct': v, **avalua_pla(pla, model.lam * f, model.B)}
        fila['reoptimitzat_factible'] = bool(reopt.loc[v, 'factible']) if v in reopt.index else np.nan
        fila['reoptimitzat_espera_min'] = reopt.loc[v, 'espera_mitjana_min'] if v in reopt.index else np.nan
        files.append(fila)
    taula = pd.DataFrame(files)
    taula.to_csv(RESULTATS / 'robustesa_demanda_fixa.csv', index=False)

    plt.figure()
    plt.plot(taula.variacio_pct, taula.espera_mitjana_min, 'o-', label='Pla D fix')
    plt.plot(taula.variacio_pct, taula.reoptimitzat_espera_min, 's--', label='Reoptimitzat (només factibles)')
    plt.legend(); plt.xlabel('Variació de demanda (%)'); plt.ylabel('Minuts')
    plt.title('Espera mitjana: pla D fix vs reoptimitzat')
    plt.tight_layout(); plt.savefig(GRAFICS / '10_demanda_pla_fix.png', dpi=180); plt.close()
    return taula


# --- Experiment 2: D amb altres mostres de demanda ------------------------------
def mostra_demanda(llavor):
    """Taxa observada (pacients/h) d'una mostra independent de DIES dies."""
    rng = np.random.default_rng(llavor)
    return rng.poisson(LAMBDA_TEORICA, size=(DIES, 24)).mean(axis=0)


def experiment_llavors(dotacions):
    cost_base = float(np.sum(dotacions['A_base'] * model.cost[:, None]))
    pressupostos = {'A_base': model.B, 'J_mateix_cost_base': cost_base, 'D_optimitzat': model.B}
    files = []
    for llavor in LLAVORS_NOVES:
        lam_s = mostra_demanda(llavor)
        fila = {'llavor': llavor}
        for esc, pla in dotacions.items():
            r = avalua_pla(pla, lam_s, pressupostos[esc])
            fila.update({f'{esc}_factible': r['factible'],
                         f'{esc}_espera_min': r['espera_mitjana_min'],
                         f'{esc}_Z': r['Z_ponderat_min']})
        # Oracle: pla reoptimitzat amb la pròpia mostra (cota del que es podria guanyar).
        n_opt, estat = model.resol(lam_s, model.B)
        if n_opt is not None:
            m_opt = model.avalua(n_opt, lam_s, model.B)[0]
            fila.update({'oracle_factible': True, 'oracle_espera_min': m_opt['espera_mitjana_min'],
                         'oracle_Z': m_opt['Z_ponderat_min']})
        else:
            fila.update({'oracle_factible': False, 'oracle_espera_min': np.nan, 'oracle_Z': np.nan})
        files.append(fila)
    taula = pd.DataFrame(files)
    taula.to_csv(RESULTATS / 'robustesa_llavors.csv', index=False)

    resum = []
    for pla in list(dotacions) + ['oracle']:
        factibles = taula[f'{pla}_factible'].astype(bool)
        for ind, col in [('espera_min', f'{pla}_espera_min'), ('Z', f'{pla}_Z')]:
            v = taula[col].dropna().to_numpy()
            semi = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            resum.append({'pla': pla, 'indicador': ind, 'mostres': len(taula),
                          'pct_factibles': 100 * factibles.mean(),
                          'mitjana': v.mean() if len(v) else np.nan, 'ic95': semi})
    resum = pd.DataFrame(resum)
    resum.to_csv(RESULTATS / 'robustesa_llavors_resum.csv', index=False)

    plt.figure()
    plt.scatter(taula.llavor, taula.D_optimitzat_Z, label='Pla D (optimitzat amb llavor 42)')
    plt.scatter(taula.llavor, taula.oracle_Z, marker='x', label='Reoptimitzat per a cada mostra')
    plt.axhline(model.avalua(dotacions['D_optimitzat'], model.lam, model.B)[0]['Z_ponderat_min'],
                linestyle='--', color='gray', label='D sobre la mostra pròpia (llavor 42)')
    plt.legend(); plt.xlabel('Llavor de la mostra de demanda'); plt.ylabel('Z ponderat (min)')
    plt.title('Pla D sobre mostres noves de demanda')
    plt.tight_layout(); plt.savefig(GRAFICS / '11_d_altres_llavors.png', dpi=180); plt.close()
    return taula, resum


# --- Experiment 3: escenaris B (constant) i C (FIFO) amb números ----------------
def experiment_b_c(dotacions):
    pla_d = dotacions['D_optimitzat']
    cost_hora = model.cost[:, None]
    files = []

    # B: dotació constant = màxim de la necessitat horària de cada etapa.
    necessitat = dotacio_minima(model.lam, model.p, model.mu, model.cap, model.delta, model.limits)
    n_const = np.repeat(necessitat.max(axis=1, keepdims=True), 24, axis=1)
    r = avalua_pla(n_const, model.lam, np.inf)
    files.append({'escenari': 'B_constant (dotació mínima constant)',
                  'infermeria_max': int(n_const[0, 0]), 'metges_max': int(n_const[1, 0]),
                  'cost_eur': float(np.sum(n_const * cost_hora)), 'pressupost_eur': model.B,
                  'dins_pressupost': bool(np.sum(n_const * cost_hora) <= model.B),
                  'espera_mitjana_min': r['espera_mitjana_min'], 'Z_ponderat_min': r['Z_ponderat_min'],
                  'limits_incomplerts': r['limits_incomplerts'], 'nota': 'compleix límits amb més cost'})

    # C: la dotació de D sense prioritats.
    r = avalua_pla(pla_d, model.lam, model.B, prioritats=False)
    _, mit, _ = model.avalua(pla_d, model.lam, model.B, prioritats=False)
    files.append({'escenari': 'C_FIFO amb la dotació de D',
                  'infermeria_max': int(pla_d[0].max()), 'metges_max': int(pla_d[1].max()),
                  'cost_eur': float(np.sum(pla_d * cost_hora)), 'pressupost_eur': model.B,
                  'dins_pressupost': True, 'espera_mitjana_min': r['espera_mitjana_min'],
                  'Z_ponderat_min': r['Z_ponderat_min'], 'limits_incomplerts': r['limits_incomplerts'],
                  'nota': f'espera nivell I: {mit[:, 0].sum():.2f} min (límit 5 min per etapa); {r["pitjor_cas"]}'})

    # C: dotació mínima que necessitaria FIFO per complir els límits (sense topall de capacitat).
    cap_gran = np.array([60, 60])
    n_fifo = dotacio_minima(model.lam, model.p, model.mu, cap_gran, model.delta, model.limits,
                            prioritats=False)
    r = avalua_pla(n_fifo, model.lam, np.inf, prioritats=False)
    files.append({'escenari': 'C_FIFO (dotació mínima necessària, sense topall C_max)',
                  'infermeria_max': int(n_fifo[0].max()), 'metges_max': int(n_fifo[1].max()),
                  'cost_eur': float(np.sum(n_fifo * cost_hora)), 'pressupost_eur': model.B,
                  'dins_pressupost': bool(np.sum(n_fifo * cost_hora) <= model.B),
                  'espera_mitjana_min': r['espera_mitjana_min'], 'Z_ponderat_min': r['Z_ponderat_min'],
                  'limits_incomplerts': r['limits_incomplerts'],
                  'nota': f'C_max real = {model.cap[0]} (triatge) i {model.cap[1]} (metge)'})
    taula = pd.DataFrame(files)
    taula.to_csv(RESULTATS / 'robustesa_b_c.csv', index=False)
    return taula


# --- Experiment 4: refinament de la capacitat màxima de triatge -----------------
def pressupost_minim(demanda, capacitat):
    """Cost diari de la dotació mínima que compleix límits i continuïtat (NaN si no n'hi ha)."""
    try:
        n = dotacio_minima(demanda, model.p, model.mu, capacitat, model.delta, model.limits)
    except ValueError:
        return np.nan
    return float(np.sum(n * model.cost[:, None]))


def experiment_capacitat():
    files = []
    for c_tri in (4, 5, 6):
        capacitat = np.array([c_tri, model.cap[1]])
        for v in (0, 10, 20, 30):
            dem = model.lam * (1 + v / 100)
            for etiqueta, press in (('pressupost actual', model.B), ('sense límit', 1e9)):
                n, estat = model.resol(dem, press, capacitat=capacitat)
                fila = {'C_max_triatge': c_tri, 'variacio_demanda_pct': v, 'pressupost': etiqueta,
                        'factible': n is not None, 'pressupost_minim_factible': pressupost_minim(dem, capacitat)}
                if n is not None:
                    met = model.avalua(n, dem, press, capacitat=capacitat)[0]
                    fila.update(cost_eur=met['cost_eur'], espera_mitjana_min=met['espera_mitjana_min'],
                                Z_ponderat_min=met['Z_ponderat_min'], infermeria_max=int(n[0].max()))
                else:
                    fila['motiu'] = estat[:80]
                files.append(fila)
    taula = pd.DataFrame(files)
    taula.to_csv(RESULTATS / 'robustesa_capacitat_triatge.csv', index=False)
    return taula


# --- Experiment 5: validació en règim estacionari -------------------------------
def simula_estacionari(lam, c, mu, llavor):
    """Una sola etapa amb lambda i c constants. Retorna l'espera mitjana (min) per nivell."""
    rng = np.random.default_rng(llavor)
    n = PACIENTS_ESTACIONARI
    arribades = np.cumsum(rng.exponential(60 / lam, n))
    nivells = rng.choice(np.arange(1, 6), p=model.p, size=n)
    serveis = rng.exponential(60 / mu, n)
    inicis, _ = simulacio.simula_etapa(arribades, serveis, np.full(24, c), nivells)
    espera_min = (inicis - arribades)[n // 20:]          # descarta el 5% inicial
    nivells = nivells[n // 20:]
    return np.array([espera_min[nivells == k].mean() for k in range(1, 6)])


def experiment_estacionari(dotacions):
    pla = dotacions['D_optimitzat']
    files = []
    for i, etapa in enumerate(ETAPES):
        for t in HORES_ESTACIONARI:
            lam, c, mu = model.lam[t], int(pla[i, t]), model.mu[i]
            analitic = 60 * espera(lam, c, mu, model.p)
            mostres = np.array([simula_estacionari(lam, c, mu, 1000 * i + 10 * t + r)
                                for r in range(REPLIQUES_ESTACIONARI)])
            mitjana, semi = mitjana_i_ic(mostres)
            for k in range(5):
                files.append({'etapa': etapa, 'hora': t, 'lambda': round(lam, 2), 'c': c,
                              'rho': round(lam / (c * mu), 3), 'nivell': k + 1,
                              'analitic_min': analitic[k], 'simulat_min': mitjana[k],
                              'simulat_ic95_min': semi[k],
                              'ratio_sim_analitic': mitjana[k] / analitic[k],
                              'analitic_dins_ic': bool(abs(mitjana[k] - analitic[k]) <= semi[k])})
    taula = pd.DataFrame(files)
    taula.to_csv(RESULTATS / 'validacio_estacionaria.csv', index=False)

    plt.figure(figsize=(8, 4.5))
    configs = taula.groupby(['etapa', 'hora', 'c'], sort=False)
    for j, ((etapa, hora, c), d) in enumerate(configs):
        ic_rel = d.simulat_ic95_min / d.analitic_min
        plt.errorbar(d.nivell + (j - 2.5) * 0.12, d.ratio_sim_analitic, yerr=ic_rel, fmt='o',
                     capsize=2, label=f'{etapa} {hora:02d}:00 (c={c})')
    plt.axhline(1, color='gray', linestyle='--')
    plt.legend(fontsize=8); plt.xlabel('Nivell'); plt.ylabel('Simulat / analític')
    plt.title('Règim estacionari: la simulació ha de coincidir amb la fórmula')
    plt.tight_layout(); plt.savefig(GRAFICS / '12_validacio_estacionaria.png', dpi=180); plt.close()
    return taula


def main():
    inici = perf_counter()
    dotacions = carrega_dotacions()
    pd.set_option('display.width', 220)
    pd.set_option('display.max_columns', 30)

    print('=== 1. Pla D fix sota canvis de demanda ===')
    t1 = experiment_demanda_fixa(dotacions)
    print(t1.round(2).to_string(index=False))

    print('\n=== 2. Pla D amb altres mostres de demanda (resum) ===')
    _, t2 = experiment_llavors(dotacions)
    print(t2.round(3).to_string(index=False))

    print('\n=== 3. Escenaris B i C amb números ===')
    t3 = experiment_b_c(dotacions)
    print(t3.round(2).to_string(index=False))

    print('\n=== 4. Refinament: C_max de triatge ===')
    print(experiment_capacitat().round(2).to_string(index=False))

    print('\n=== 5. Validació en règim estacionari ===')
    t4 = experiment_estacionari(dotacions)
    print(t4.round(3).to_string(index=False))
    print(f"\nDins de l'IC95%: {t4.analitic_dins_ic.sum()} de {len(t4)} comparacions")
    print(f'Temps total: {perf_counter() - inici:.1f} s')


if __name__ == '__main__':
    main()