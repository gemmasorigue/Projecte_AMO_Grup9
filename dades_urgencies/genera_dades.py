"""Generació de les dades sintètiques del projecte (llavor 42).

Escriu a aquesta carpeta: episodis_sintetics.csv, demanda_horaria.csv,
nivells.csv, etapes.csv i parametres.csv. Les fórmules de cues i la simulació
es reutilitzen de implementacio_urgencies (cues.py i simulacio.py).

Executar: python genera_dades.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / 'implementacio_urgencies'))
import simulacio                               # noqa: E402
from cues import espera, dotacio_minima        # noqa: E402
#Avis: surt problema en importar cues i simulació, no dona error, però surt un missatge d'error, es pot ignorar. 
#l path està especificat a la línia de dalt

# --- Paràmetres del model (supòsits de treball, no dades reals) -------------
LLAVOR = 42
DIES = 28
PERFIL = np.array([17, 13, 10, 8, 7, 8, 12, 20, 30, 38, 43, 44,
                   40, 35, 32, 31, 34, 37, 39, 36, 31, 27, 23, 19], float)
PERFIL /= PERFIL.sum()                                    # pi_t
P_NIVELL = np.array([.003, .033, .315, .516, .105]) / .972   # p_k renormalitzada
LAMBDA_DIA = 216252 / 365                                 # pacients/dia
MU = [12, 3]                                              # pacients/h per professional (triatge, metge)
CAP = [4, 20]                                             # professionals màxims simultanis
COST = [30, 55]                                           # EUR per professional-hora
DELTA = [1, 3]                                            # variació màxima entre hores
PESOS = np.array([10, 5, 3, 2, 1])
LIMITS = np.array([5, 15, 60, 120, 240]) / 60             # espera mitjana màxima (h)
MARGE_PRESSUPOST = 1000                                   # EUR/dia sobre el cost base
ORIGEN = pd.Timestamp('2026-10-05')

# Escenari de referència: model estacionari per hora, no protocol clínic.
LAM = LAMBDA_DIA * PERFIL


def construeix_episodis(arribada, nivell, ts, te, ms, me):
    """Taula d'episodis amb dates ISO i temps d'espera/servei en minuts."""
    out = pd.DataFrame({'id_episodi': [f'SYN{i + 1:06d}' for i in range(len(arribada))],
                        'nivell_triatge': nivell, 'data_sintetica': True})
    columnes = [('arribada', arribada), ('inici_triatge', ts), ('fi_triatge', te),
                ('inici_metge', ms), ('fi_primera_visita', me)]
    for nom, minuts in columnes:
        out[nom] = (ORIGEN + pd.to_timedelta(minuts, unit='m')).round('s')
    temps = [('espera_triatge_min', ts - arribada), ('servei_triatge_min', te - ts),
             ('espera_metge_min', ms - te), ('servei_metge_min', me - ms)]
    for nom, valors in temps:
        out[nom] = valors.round(4)
    out['franja_hora'] = out.arribada.dt.hour
    return out


def construeix_demanda_horaria(episodis, base):
    """Resum per hora: taxes teòrica i observada i dotació base."""
    comptes = (pd.crosstab(episodis.franja_hora, episodis.nivell_triatge)
               .reindex(index=range(24), columns=range(1, 6), fill_value=0))
    hora = pd.DataFrame({'t': range(1, 25), 'hora': range(24), 'pi_teorica': PERFIL,
                         'lambda_teorica': LAM,
                         'lambda_observada': comptes.sum(axis=1).to_numpy() / DIES,
                         'infermeria_base': base[0], 'metges_base': base[1]})
    for j in range(5):
        hora[f'lambda_nivell_{j + 1}_observada'] = comptes[j + 1].to_numpy() / DIES
    return hora, comptes


def comprova_factibilitat_milp(lam_obs, pressupost):
    """Verifica que el MILP té alguna solució factible amb la demanda observada."""
    opcions = []
    for s in range(2):
        for t, l in enumerate(lam_obs):
            for c in range(1, CAP[s] + 1):
                v = espera(l, c, MU[s], P_NIVELL)
                if np.all(v <= LIMITS):
                    opcions.append((s, t, c, float(l * np.dot(P_NIVELL * PESOS, v))))
    A, baix, alt = [], [], []
    for s in range(2):
        for t in range(24):
            A.append([int(a == s and b == t) for a, b, c, z in opcions])
            baix.append(1); alt.append(1)
            A.append([c * (int(a == s and b == t) - int(a == s and b == (t - 1) % 24))
                      for a, b, c, z in opcions])
            baix.append(-DELTA[s]); alt.append(DELTA[s])
    A.append([COST[s] * c for s, t, c, z in opcions])
    baix.append(0); alt.append(pressupost)
    res = milp([z for *_, z in opcions], integrality=np.ones(len(opcions)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, baix, alt))
    assert res.success, res.message
    return res.fun / lam_obs.sum()


def main():
    base = dotacio_minima(LAM, P_NIVELL, MU, CAP, DELTA, LIMITS)
    pressupost = int(np.sum(base * np.array(COST)[:, None]) + MARGE_PRESSUPOST)

    arribada, nivell, serv_tri, serv_met = simulacio.genera_arribades(
        LAM, P_NIVELL, MU, DIES, LLAVOR)
    ts, te = simulacio.simula_etapa(arribada, serv_tri, base[0], nivell)
    ms, me = simulacio.simula_etapa(te, serv_met, base[1], nivell)
    assert (ts >= arribada).all() and (ms >= te).all()

    episodis = construeix_episodis(arribada, nivell, ts, te, ms, me)
    hora, comptes = construeix_demanda_horaria(episodis, base)

    episodis.to_csv(P / 'episodis_sintetics.csv', index=False)
    hora.to_csv(P / 'demanda_horaria.csv', index=False)
    pd.DataFrame({'k': range(1, 6), 'p_k': P_NIVELL, 'pes_w': PESOS,
                  'Wmax_h': LIMITS}).to_csv(P / 'nivells.csv', index=False)
    pd.DataFrame({'s': [1, 2], 'etapa': ['triatge', 'metge'], 'mu_pac_h': MU,
                  'C_max': CAP, 'cost_eur_h': COST,
                  'delta': DELTA}).to_csv(P / 'etapes.csv', index=False)
    pd.DataFrame({'parametre': ['Lambda_teorica', 'B_eur_dia', 'dies', 'llavor'],
                  'valor': [LAMBDA_DIA, pressupost, DIES, LLAVOR]}
                 ).to_csv(P / 'parametres.csv', index=False)

    z_mitja = comprova_factibilitat_milp(hora.lambda_observada.to_numpy(), pressupost)
    print(len(episodis), len(episodis) / DIES, comptes.sum().to_dict(), pressupost, base,
          'MILP feasible', z_mitja)
    print(episodis.groupby('nivell_triatge')[['espera_triatge_min', 'espera_metge_min']].mean())


if __name__ == '__main__':
    main()
