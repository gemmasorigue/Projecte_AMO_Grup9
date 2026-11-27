"""Gràfics i validació del model sintètic. Executar: python analisi_resultats.py."""
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optimitzacio as m

P = Path(__file__).resolve().parent
R = P / 'resultats'
G = R / 'grafics'
G.mkdir(parents=True, exist_ok=True)

def desa(nom, xlabel, ylabel, titol):
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(titol)
    plt.tight_layout(); plt.savefig(G / (nom + '.png'), dpi=180); plt.close()

def main():
    inici = perf_counter()
    m.main()
    temps_model = perf_counter() - inici
    h = m.h
    personal = pd.read_csv(R/'personal_horari.csv')
    nivells = pd.read_csv(R/'esperes_nivell.csv')
    ep = pd.read_csv(P/'episodis_sintetics.csv')
    plt.figure(); plt.plot(h.hora,h.lambda_teorica,label='Teòrica'); plt.plot(h.hora,h.lambda_observada,label='Simulada'); plt.legend(); plt.xticks(range(0,24,2)); desa('01_demanda','Hora','Pacients/h','Demanda horària')
    plt.figure(); plt.bar(range(1,6),ep.nivell_triatge.value_counts().reindex(range(1,6),fill_value=0)); desa('02_nivells','Nivell','Episodis','Distribució del triatge')
    for col,nom in [('infermeria','03_infermeria'),('metges','04_metges')]:
        plt.figure()
        for esc in ['A_base','D_optimitzat','J_mateix_cost_base']:
            d=personal[personal.escenari==esc]; plt.step(d.hora,d[col],where='post',label=esc)
        plt.legend(); plt.xticks(range(0,24,2)); desa(nom,'Hora','Professionals',col.capitalize()+' per hora')
    plt.figure()
    for j,esc in enumerate(['A_base','D_optimitzat']):
        d=nivells[nivells.escenari==esc]; plt.bar(d.nivell+(j-.5)*.35,d.total_min,width=.35,label=esc)
    plt.legend(); desa('05_esperes','Nivell','Minuts','Espera total per nivell')
    # El mínim factible és la menor dotació local compatible amb continuïtat cíclica.
    n=np.zeros((2,24),dtype=int)
    for i in range(2):
        for t,l in enumerate(m.lam):
            n[i,t]=next(c for c in range(1,m.cap[i]+1) if np.all(m.espera(l,c,m.mu[i])<=m.limits))
    while True:
        anterior=n.copy()
        n=np.maximum(n,np.maximum(np.roll(n,1,axis=1),np.roll(n,-1,axis=1))-m.delta[:,None])
        if np.array_equal(n,anterior): break
    assert np.all(n<=m.cap[:,None])
    minim=float(np.sum(n*m.cost[:,None])); assert m.avalua(n,m.lam,minim)[0]['factible']
    def avalua_esc(dem,press):
        n,estat=m.resol(dem,press)
        return {'estat':estat,'factible':n is not None,**(m.avalua(n,dem,press)[0] if n is not None else {})}
    files=[]
    for b in sorted(set([minim,m.B,*np.arange(13000,18001,500)])):
        files.append({'pressupost':b,**avalua_esc(m.lam,b)})
    bdf=pd.DataFrame(files); bdf.to_csv(R/'sensibilitat_pressupost.csv',index=False)
    plt.figure(); plt.plot(bdf.pressupost,bdf.espera_mitjana_min,'o-'); plt.axvline(minim,linestyle='--',label='Mínim factible'); plt.legend(); desa('06_pressupost','Pressupost (€)','Minuts','Espera segons pressupost')
    files=[]
    for f in np.arange(.8,1.201,.025):
        files.append({'variacio_pct':round((f-1)*100,2),**avalua_esc(m.lam*f,m.B)})
    ddf=pd.DataFrame(files); ddf.to_csv(R/'sensibilitat_demanda.csv',index=False)
    plt.figure(); plt.plot(ddf.variacio_pct,ddf.espera_mitjana_min,'o-'); desa('07_demanda','Variació de demanda (%)','Minuts','Espera segons demanda (només factibles)')
    plt.figure(); plt.scatter(ddf.variacio_pct,ddf.factible.astype(int)); plt.yticks([0,1],['No factible','Factible']); desa('08_factibilitat','Variació de demanda (%)','Estat','Factibilitat amb pressupost fix')
    errors=[]; casos=0; monotonia=True
    for i in range(2):
        for l in m.lam:
            for c in range(1,m.cap[i]+1):
                if l>=c*m.mu[i]: continue
                W=m.espera(l,c,m.mu[i]); casos+=1
                errors.append(abs(np.dot(m.p,W)-m.espera(l,c,m.mu[i],False)[0]))
                if c<m.cap[i]: monotonia &= bool(np.all(m.espera(l,c+1,m.mu[i])<=W+1e-12))
    # Una sola classe: la fórmula de prioritats ha de coincidir amb FIFO.
    p_original=m.p.copy()
    try:
        m.p=np.array([1.,0,0,0,0]); classe=np.isclose(m.espera(10,2,12)[0],m.espera(10,2,12,False)[0])
    finally: m.p=p_original
    text=f'Pressupost mínim factible: {minim:.2f} EUR/dia\nCasos estables comprovats: {casos}\nError màxim conservació (hores): {max(errors):.3g}\nMonotonia: {monotonia}\nUna classe (exemple): {classe}\nTemps model original: {temps_model:.3f} s\nTemps total: {perf_counter()-inici:.3f} s\nDades sintètiques; no validació clínica.\n'
    (R/'validacio.txt').write_text(text,encoding='utf-8'); print(text)

if __name__=='__main__': main()
