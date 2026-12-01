"""Projecte acadèmic: optimització d'urgències amb dades sintètiques.
Executar: python optimitzacio.py
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from cues import espera

P = Path(__file__).resolve().parent
DADES = P.parent / 'dades_urgencies'      # CSV generats per genera_dades.py
D = P / 'resultats'
D.mkdir(exist_ok=True)
h = pd.read_csv(DADES/'demanda_horaria.csv').sort_values('t')
k = pd.read_csv(DADES/'nivells.csv').sort_values('k')
s = pd.read_csv(DADES/'etapes.csv').sort_values('s')
params = pd.read_csv(DADES/'parametres.csv').set_index('parametre').valor
lam = h.lambda_observada.to_numpy()
p = k.p_k.to_numpy(); w = k.pes_w.to_numpy(); limits = k.Wmax_h.to_numpy()
mu = s.mu_pac_h.to_numpy(); cap = s.C_max.to_numpy(); cost = s.cost_eur_h.to_numpy(); delta = s.delta.to_numpy()
B = float(params['B_eur_dia'])
base = h[['infermeria_base','metges_base']].to_numpy().T

# 1. Teoria de cues: espera() viu a cues.py (única implementació, unitats en hores).

# 2. MILP: una variable binària per configuració factible (s,t,c).
@lru_cache(maxsize=None)
def _espera_cau(l, c, ritme, prioritats):
    """espera() amb memòria: els escenaris i les sensibilitats repeteixen moltes
    combinacions (hora, c, ritme). Depèn de la p global, que no es modifica."""
    return espera(l, c, ritme, p, prioritats)


def configuracions_factibles(demanda, ritmes, prioritats, capacitat=cap):
    """Llista (etapa, hora, c, z) de les configuracions que compleixen els límits.
    z és el coeficient de la funció objectiu (hores ponderades per pacient)."""
    opcions = []
    for i in range(2):
        for t in range(24):
            for c in range(1, capacitat[i]+1):
                W = _espera_cau(float(demanda[t]), c, float(ritmes[i]), prioritats)
                if np.all(W <= limits):
                    opcions.append((i, t, c, demanda[t]*np.dot(p*w, W)/demanda.sum()))
    return opcions


def resol(demanda, pressupost, prioritats=True, constant=False, ritmes=mu, capacitat=cap):
    opcions = configuracions_factibles(demanda, ritmes, prioritats, capacitat)
    # Una configuració com a mínim per (etapa, hora); si no, el problema és infactible.
    cobertes = {(i, t) for i, t, c, z in opcions}
    buits = [f'{s.etapa.iloc[i]} {t:02d}:00' for i in range(2) for t in range(24) if (i, t) not in cobertes]
    if buits:
        return None, 'Sense configuració factible: '+', '.join(buits)
    # Matriu de restriccions dispersa (cada variable apareix en molt poques files).
    files = []; cols = []; vals = []; lo = []; hi = []
    per_fila = {}
    for j, (i, t, c, z) in enumerate(opcions):
        per_fila.setdefault((i, t), []).append(j)
    d_max = lambda i: 0 if constant else delta[i]
    nfila = 0
    for i in range(2):
        for t in range(24):
            # Exactament una configuració per etapa i hora.
            for j in per_fila[(i, t)]:
                files.append(nfila); cols.append(j); vals.append(1)
            lo.append(1); hi.append(1); nfila += 1
            # Continuïtat cíclica; delta=0 força personal constant.
            for j in per_fila[(i, t)]:
                files.append(nfila); cols.append(j); vals.append(opcions[j][2])
            for j in per_fila[(i, (t-1) % 24)]:
                files.append(nfila); cols.append(j); vals.append(-opcions[j][2])
            lo.append(-d_max(i)); hi.append(d_max(i)); nfila += 1
    for j, (i, t, c, z) in enumerate(opcions):
        files.append(nfila); cols.append(j); vals.append(cost[i]*c)
    lo.append(0); hi.append(pressupost); nfila += 1
    A = coo_matrix((vals, (files, cols)), shape=(nfila, len(opcions))).tocsc()
    r = milp([z for i,t,c,z in opcions], integrality=np.ones(len(opcions)),
             bounds=Bounds(0,1), constraints=LinearConstraint(A,lo,hi), options={'mip_rel_gap':0.0})
    if not r.success:
        return None, str(r.message)
    n = np.zeros((2,24), dtype=int)
    for x,(i,t,c,z) in zip(r.x,opcions):
        if x>0.5: n[i,t]=c
    assert np.all(n>0) and np.all(n<=np.asarray(capacitat)[:,None])
    assert np.all(np.abs(n-np.roll(n,1,axis=1))<= (0 if constant else delta[:,None]))
    assert np.sum(n*cost[:,None])<=pressupost+1e-6
    return n, 'Òptim'

# 3. Avaluació comparable de cada escenari.
def avalua(n, demanda, pressupost, prioritats=True, ritmes=mu, capacitat=cap):
    W=np.array([[espera(demanda[t],n[i,t],ritmes[i],p,prioritats) for t in range(24)] for i in range(2)])
    c=float(np.sum(n*cost[:,None]))
    factible=bool(np.all(W<=limits) and c<=pressupost+1e-6 and np.all(n<=np.asarray(capacitat)[:,None]) and np.all(np.abs(n-np.roll(n,1,axis=1))<=delta[:,None]))
    mitjanes=np.average(W,axis=1,weights=demanda)*60
    totals=mitjanes.sum(axis=0)
    return dict(cost_eur=c, factible=factible, espera_mitjana_min=np.dot(p,totals), Z_ponderat_min=np.dot(p*w,totals)), mitjanes, W

# 4. Escenaris i exportació.
def main():
    # Comprovació de la llei de conservació per a totes les opcions estables.
    for i in range(2):
        for l in lam:
            for c in range(1,cap[i]+1):
                if l<c*mu[i]:
                    assert np.isclose(np.dot(p,espera(l,c,mu[i],p)),espera(l,c,mu[i],p,False)[0])
    escenaris=[('A_base',lam,B,True,False,mu),('B_constant',lam,B,True,True,mu),
              ('C_FIFO',lam,B,False,False,mu),('D_optimitzat',lam,B,True,False,mu),
              ('E_demanda_10',lam*1.1,B,True,False,mu),('F_demanda_20',lam*1.2,B,True,False,mu),
              ('G_pressupost_menys_10',lam,B*.9,True,False,mu),('H_pressupost_mes_10',lam,B*1.1,True,False,mu),
              ('I_servei_mes_rapid',lam,B,True,False,mu/.9),
              ('J_mateix_cost_base',lam,float(np.sum(base*cost[:,None])),True,False,mu)]
    resum=[]; personal=[]; nivells=[]; detall=[]
    for nom,dem,press,prio,const,ritmes in escenaris:
        n,estat=(base,'Referència') if nom=='A_base' else resol(dem,press,prio,const,ritmes)
        fila=dict(escenari=nom,estat=estat,pressupost_eur=press,demanda_dia=dem.sum())
        if n is not None:
            metrics,mit,W=avalua(n,dem,press,prio,ritmes); fila.update(metrics)
            for t in range(24):
                personal.append(dict(escenari=nom,hora=t,lambda_t=dem[t],infermeria=n[0,t],metges=n[1,t]))
                for i in range(2):
                    for j in range(5):
                        detall.append(dict(escenari=nom,hora=t,etapa=s.etapa.iloc[i],nivell=j+1,espera_min=W[i,t,j]*60))
            for j in range(5):
                nivells.append(dict(escenari=nom,nivell=j+1,triatge_min=mit[0,j],metge_min=mit[1,j],total_min=mit[:,j].sum()))
        resum.append(fila)
    for nom,files in [('resum',resum),('personal_horari',personal),('esperes_nivell',nivells),('esperes_detall',detall)]:
        pd.DataFrame(files).to_csv(D/(nom+'.csv'),index=False)
    print(pd.DataFrame(resum).to_string(index=False))
    # Comparació empírica de l'escenari base: no confondre amb l'avaluació analítica.
    ep=pd.read_csv(DADES/'episodis_sintetics.csv')
    ep.groupby('nivell_triatge')[['espera_triatge_min','espera_metge_min']].mean().to_csv(D/'base_simulada.csv')

if __name__=='__main__':
    main()