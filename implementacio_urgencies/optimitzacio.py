"""Projecte acadèmic: optimització d'urgències amb dades sintètiques.
Executar: python optimitzacio.py
"""
from pathlib import Path
from math import factorial
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint

P = Path(__file__).resolve().parent
D = P / 'resultats'
D.mkdir(exist_ok=True)
h = pd.read_csv(P/'demanda_horaria.csv').sort_values('t')
k = pd.read_csv(P/'nivells.csv').sort_values('k')
s = pd.read_csv(P/'etapes.csv').sort_values('s')
params = pd.read_csv(P/'parametres.csv').set_index('parametre').valor
lam = h.lambda_observada.to_numpy()
p = k.p_k.to_numpy(); w = k.pes_w.to_numpy(); limits = k.Wmax_h.to_numpy()
mu = s.mu_pac_h.to_numpy(); cap = s.C_max.to_numpy(); cost = s.cost_eur_h.to_numpy(); delta = s.delta.to_numpy()
B = float(params['B_eur_dia'])
base = h[['infermeria_base','metges_base']].to_numpy().T

# 1. Teoria de cues: hores, no minuts.
def espera(l, c, m, prioritats=True):
    if l >= c*m:
        return np.full(5, np.inf)
    a = l/m; rho = a/c
    q = a**c/factorial(c)/(1-rho)
    ec = q/(sum(a**n/factorial(n) for n in range(c))+q)
    if not prioritats:
        return np.full(5, ec/(c*m-l))
    sigma = np.r_[0, np.cumsum(p)*rho]
    return ec/(c*m)/((1-sigma[:-1])*(1-sigma[1:]))

# 2. MILP: una variable binària per configuració factible (s,t,c).
def resol(demanda, pressupost, prioritats=True, constant=False, ritmes=mu):
    opcions = []
    for i in range(2):
        for t in range(24):
            for c in range(1, cap[i]+1):
                W = espera(demanda[t], c, ritmes[i], prioritats)
                if np.all(W <= limits):
                    z = demanda[t]*np.dot(p*w,W)/demanda.sum()
                    opcions.append((i,t,c,z))
    if any(not any(a==i and b==t for a,b,c,z in opcions) for i in range(2) for t in range(24)):
        buits = [f'{s.etapa.iloc[i]} {t:02d}:00' for i in range(2) for t in range(24) if not any(a==i and b==t for a,b,c,z in opcions)]
        return None, 'Sense configuració factible: '+', '.join(buits)
    A=[]; lo=[]; hi=[]
    for i in range(2):
        for t in range(24):
            # Exactament una configuració per etapa i hora.
            A.append([int(a==i and b==t) for a,b,c,z in opcions]); lo.append(1); hi.append(1)
            # Continuïtat cíclica; delta=0 força personal constant.
            A.append([c*(int(a==i and b==t)-int(a==i and b==(t-1)%24)) for a,b,c,z in opcions])
            d = 0 if constant else delta[i]; lo.append(-d); hi.append(d)
    A.append([cost[i]*c for i,t,c,z in opcions]); lo.append(0); hi.append(pressupost)
    r = milp([z for i,t,c,z in opcions], integrality=np.ones(len(opcions)),
             bounds=Bounds(0,1), constraints=LinearConstraint(A,lo,hi), options={'mip_rel_gap':0.0})
    if not r.success:
        return None, str(r.message)
    n = np.zeros((2,24), dtype=int)
    for x,(i,t,c,z) in zip(r.x,opcions):
        if x>0.5: n[i,t]=c
    assert np.all(n>0) and np.all(n<=cap[:,None])
    assert np.all(np.abs(n-np.roll(n,1,axis=1))<= (0 if constant else delta[:,None]))
    assert np.sum(n*cost[:,None])<=pressupost+1e-6
    return n, 'Òptim'

# 3. Avaluació comparable de cada escenari.
def avalua(n, demanda, pressupost, prioritats=True, ritmes=mu):
    W=np.array([[espera(demanda[t],n[i,t],ritmes[i],prioritats) for t in range(24)] for i in range(2)])
    c=float(np.sum(n*cost[:,None]))
    factible=bool(np.all(W<=limits) and c<=pressupost+1e-6 and np.all(n<=cap[:,None]) and np.all(np.abs(n-np.roll(n,1,axis=1))<=delta[:,None]))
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
                    assert np.isclose(np.dot(p,espera(l,c,mu[i])),espera(l,c,mu[i],False)[0])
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
    ep=pd.read_csv(P/'episodis_sintetics.csv')
    ep.groupby('nivell_triatge')[['espera_triatge_min','espera_metge_min']].mean().to_csv(D/'base_simulada.csv')

if __name__=='__main__':
    main()
