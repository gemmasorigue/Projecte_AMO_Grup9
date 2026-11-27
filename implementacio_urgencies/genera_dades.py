import numpy as np
import pandas as pd
from pathlib import Path
from math import factorial
from scipy.optimize import milp, Bounds, LinearConstraint
from heapq import heappush, heappop
P=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
perfil=np.array([17,13,10,8,7,8,12,20,30,38,43,44,40,35,32,31,34,37,39,36,31,27,23,19],float); perfil/=perfil.sum()
p=np.array([.003,.033,.315,.516,.105])/.972
Lambda=216252/365
mu=[12,3]; cap=[4,20]; cost=[30,55]; delta=[1,3]; w=np.array([10,5,3,2,1]); limits=np.array([5,15,60,120,240])/60
# Escenari de referència: model estacionari per hora, no protocol clínic.
lam=Lambda*perfil
# Cua amb prioritat no preemptiva, fórmula de l'esborrany.
def espera(l,c,m):
    a=l/m; rho=a/c
    if rho>=1:return np.full(5,np.inf)
    q=a**c/factorial(c)/(1-rho); ec=q/(sum(a**n/factorial(n) for n in range(c))+q)
    sig=np.r_[0,np.cumsum(p)*rho]
    return ec/(c*m)/((1-sig[:-1])*(1-sig[1:]))
# Personal base: capacitat estable i llindars mitjans factibles, amb marge en el pic.
base=[]
for s in range(2):
    ns=np.array([next(c for c in range(1,cap[s]+1) if np.all(espera(l,c,mu[s])<=limits)) for l in lam])
    # Suavitza de manera cíclica sense reduir la dotació mínima.
    for _ in range(24):
        for t in range(24):ns[t]=max(ns[t],ns[(t-1)%24]-delta[s],ns[(t+1)%24]-delta[s])
    base.append(ns)
base=np.array(base)
B=int(np.sum(base*np.array(cost)[:,None])+1000)
# Comprovació independent de factibilitat del MILP amb demanda observada.
rows=[]
for d in range(28):
    for h,l in enumerate(lam):
        for _ in range(rng.poisson(l)):
            rows.append((d*1440+h*60+rng.uniform(0,60),int(rng.choice(np.arange(1,6),p=p)),rng.exponential(60/mu[0]),rng.exponential(60/mu[1])))
rows.sort(); df=pd.DataFrame(rows,columns=['arribada_min','nivell','servei_triatge_min','servei_metge_min'])
# Simulació d'esdeveniments discrets: la dotació canvia a cada hora; no es cancel·len serveis en curs.
def simulate(arrivals, durations, staff, priority):
    order=np.argsort(arrivals); i=0; queue=[]; busy=[]; starts=np.zeros(len(arrivals)); ends=starts.copy(); t=0.; boundary=60.
    while i<len(order) or queue or busy:
        na=arrivals[order[i]] if i<len(order) else np.inf
        nf=busy[0][0] if busy else np.inf
        t=min(na,nf,boundary)
        while busy and busy[0][0]<=t: heappop(busy)
        while i<len(order) and arrivals[order[i]]<=t:
            j=order[i];heappush(queue,(priority[j],arrivals[j],int(j)));i+=1
        if t==boundary:boundary+=60
        c=staff[int(t//60)%24]
        while queue and len(busy)<c:
            _,_,j=heappop(queue);starts[j]=t;ends[j]=t+durations[j];heappush(busy,(ends[j],j))
    return starts,ends
arr=df.arribada_min.to_numpy(); k=df.nivell.to_numpy(); ts,te=simulate(arr,df.servei_triatge_min.to_numpy(),base[0],k); ms,me=simulate(te,df.servei_metge_min.to_numpy(),base[1],k)
origin=pd.Timestamp('2026-10-05')
out=pd.DataFrame({'id_episodi':[f'SYN{i+1:06d}' for i in range(len(df))],'nivell_triatge':k,'data_sintetica':True})
for name,values in [('arribada',arr),('inici_triatge',ts),('fi_triatge',te),('inici_metge',ms),('fi_primera_visita',me)]:out[name]=(origin+pd.to_timedelta(values,unit='m')).round('s')
for name,values in [('espera_triatge_min',ts-arr),('servei_triatge_min',te-ts),('espera_metge_min',ms-te),('servei_metge_min',me-ms)]:out[name]=values.round(4)
out['franja_hora']=out.arribada.dt.hour
out.to_csv(P/'episodis_sintetics.csv',index=False)
counts=pd.crosstab(out.franja_hora,out.nivell_triatge).reindex(index=range(24),columns=range(1,6),fill_value=0)
hour=pd.DataFrame({'t':range(1,25),'hora':range(24),'pi_teorica':perfil,'lambda_teorica':lam,'lambda_observada':counts.sum(axis=1).to_numpy()/28,'infermeria_base':base[0],'metges_base':base[1]})
for j in range(5):hour[f'lambda_nivell_{j+1}_observada']=counts[j+1].to_numpy()/28
hour.to_csv(P/'demanda_horaria.csv',index=False)
pd.DataFrame({'k':range(1,6),'p_k':p,'pes_w':w,'Wmax_h':limits}).to_csv(P/'nivells.csv',index=False)
pd.DataFrame({'s':[1,2],'etapa':['triatge','metge'],'mu_pac_h':mu,'C_max':cap,'cost_eur_h':cost,'delta':delta}).to_csv(P/'etapes.csv',index=False)
pd.DataFrame({'parametre':['Lambda_teorica','B_eur_dia','dies','llavor'],'valor':[Lambda,B,28,42]}).to_csv(P/'parametres.csv',index=False)
# Verifica que els conjunts factibles no són buits i el pressupost permet una solució.
obs=hour.lambda_observada.to_numpy(); opts=[]
for s in range(2):
    for t,l in enumerate(obs):
        for c in range(1,cap[s]+1):
            v=espera(l,c,mu[s]);
            if np.all(v<=limits):opts.append((s,t,c,float(l*np.dot(p*w,v))))
A=[]; low=[]; high=[]
for s in range(2):
    for t in range(24):
        A.append([int(a==s and b==t) for a,b,c,z in opts]);low.append(1);high.append(1)
        A.append([c*(int(a==s and b==t)-int(a==s and b==(t-1)%24)) for a,b,c,z in opts]);low.append(-delta[s]);high.append(delta[s])
A.append([cost[s]*c for s,t,c,z in opts]);low.append(0);high.append(B)
res=milp([z for s,t,c,z in opts],integrality=np.ones(len(opts)),bounds=Bounds(0,1),constraints=LinearConstraint(A,low,high))
assert res.success,res.message
assert (ts>=arr).all() and (ms>=te).all()
print(len(out),len(out)/28,counts.sum().to_dict(),B,base, 'MILP feasible',res.fun/obs.sum())
print(out.groupby('nivell_triatge')[['espera_triatge_min','espera_metge_min']].mean())
