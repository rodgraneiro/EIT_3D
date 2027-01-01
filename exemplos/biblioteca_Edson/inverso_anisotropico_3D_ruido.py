# -*- coding: utf-8 -*-
"""Etapa 12.18 - Robustez da regularizacao anisotropica 3D a ruido.
Colocar ao lado das etapas 12.14, 12.16 e 12.17-r2. Requer numpy/scipy/matplotlib.
Usa dados diferenciais da 12.13, J da 12.9 e subespaco da 12.11.
Nao remonta J, nao executa FEM, nao refaz a SVD de J.
Ruido aditivo independente nas 192 medidas; a componente ortogonal ao
subespaco estrutural e mantida no residuo, mas nao gera perturbacao de sigma.
Politicas: beta congelado (calibrado SEM ruido a residuo igual) e discrepancia
no subespaco estrutural, com desvio padrao conhecido. Sem otimizar pela verdade.
Ex.: python inverso_anisotropico_3D_ruido.py --self-test
     python inverso_anisotropico_3D_ruido.py --rapido --sem-graficos
     python inverso_anisotropico_3D_ruido.py --sem-graficos
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
try:
    import inverso_anisotropico_3D_otimizacao as opt
except ModuleNotFoundError as exc:
    raise SystemExit("Coloque este arquivo junto aos scripts 12.14, 12.16 e 12.17-r2: "+str(exc)) from exc

esp, ant = opt.esp, opt.ant
F, TOL = esp.F, esp.TOL
check, rel, rms = esp.check, esp.rel, esp.rms
BASE = Path(__file__).resolve().parent / "resultados_3D"
CASO = "Caso_C_z1"
P17 = BASE / "otimizacao_3D" / "Caso_C_z1_h+0.05_arel0.001_run02"
H, BETA, SEED, NREP, TAU = .05, .001, 1218, 30, 1.05
REL = (.1,.5,1.,2.,5.)  # porcento da RMS do sinal diferencial FEM
ABS = (.001,.01,.05,.1)  # microvolt, desvio padrao por medida
POL = ("congelado", "discrepancia")
ERR, CON, DIST, GAIN, SMOOTH = opt.ERR,opt.CON,opt.DIST,opt.GAIN,opt.SMOOTH
METRICS = (ERR,CON,DIST,GAIN,SMOOTH,"residuo_ruidoso_pct","erro_dados_limpos_pct",
           "RMS_residuo_uV","erro_variacao_rec_pct","RMS_F_vol_variacao_S_m",
           "amplificacao_S_m_por_uV","limite_inferior_autovalor_S_m",
           "SPD","solucao_nula","beta","alpha_V_por_S_m","ruido_real_pct","SNR_real_dB",
           "fracao_ruido_ortogonal_pct","RMS_ruido_uV")


def ler_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fonte_1217(p, meta, h, beta, L, v, tests):
    d=ant.read_npz(p/"metadados_otimizacao.npz")
    check(tests,"12.17: testes aprovados e mesma referencia",
          ant.validar_csv(p/"testes.csv")
          and all(np.array_equal(d[k],meta[k]) for k in ("coordenadas","tetra","volumes",
                    "centroides","componentes","pidx","ridx","padroes","z_contact"))
          and np.array_equal(d["sigma_ref"],meta["sigma"])
          and np.isclose(float(d["h_S_m"]),h,rtol=1e-12,atol=0)
          and np.isclose(float(d["beta_referencia"]),beta,rtol=1e-12,atol=0))
    old=sp.load_npz(p/"L_espacial_normalizada.npz")
    check(tests,"12.17: grafo e sensibilidade reproduzidos",
          old.shape==L.shape and sp.linalg.norm(old-L)<=TOL*sp.linalg.norm(L)
          and rel(v,d["sensibilidade_relativa"])<TOL)
    k=tuple(float(x) for x in d["p_piso_lambda_selecionados"])
    check(tests,"12.17: configuracao selecionada esperada",
          k==(1.5,.1,10.) and rel(opt.pesos(v,meta["volumes"],*k[:2]),d["pesos_selecionados"])<TOL)
    return d,ler_csv(p/"metricas_comparacao.csv")


def configuracoes(v,vol,L):
    mass=vol/vol.mean()
    yield "Original",None,sp.diags(np.ones(len(vol)),format="csc"),np.ones(6),0.
    for name,k in (("Combinada_1216",(1.,.05,1.)),
                   ("Selecionada_1217",(1.5,.1,10.)),
                   ("Alternativa_lambda1",(1.5,.1,1.))):
        p,eps,lam=k
        w=opt.pesos(v,vol,p,eps)
        yield name,k,(sp.diags(mass*w)+lam*L).tocsc(),F,lam


def discrepancia(eig,U,Yr,sigma_norm,tau):
    """Resolve ||Hc-y_projetado|| = tau*sqrt(r)*sigma/sref.
    Se alvo >= ||y_projetado||, retorna beta=inf e solucao limite nula.
    A parte perpendicular e independente de beta, nao deve ser ajustada.
    """
    b=U.T@Yr
    alvo=tau*np.sqrt(len(eig))*np.asarray(sigma_norm)
    norm=np.linalg.norm(b,axis=0)
    if np.any(alvo<=0): raise ValueError("Discrepancia requer ruido positivo")
    zero=alvo>=norm
    betas=np.full(len(norm),np.inf)
    idx=np.flatnonzero(~zero)
    if len(idx):
        bb=b[:,idx]; a=alvo[idx]
        lo=np.full(len(idx),-16.); hi=np.full(len(idx),12.)
        for _ in range(80):
            mid=(lo+hi)*.5
            shift=eig[0]*10.**(2*mid)
            r=np.linalg.norm(bb*shift/(eig[:,None]+shift),axis=0)
            lower=r<a
            lo=np.where(lower,mid,lo); hi=np.where(lower,hi,mid)
        betas[idx]=10.**((lo+hi)*.5)
    return betas,zero,alvo


def coeficientes(eig,U,Yr,beta):
    C=np.zeros_like(Yr); ok=np.isfinite(beta)
    if ok.any(): C[:,ok]=esp.coef(eig,U,Yr[:,ok],beta[ok])
    return C


def spd_cert(sig,ev0,V):
    """Certificado de Weyl: lambda_min(Sigma+V)>=lambda_min(Sigma)-||V||F.
    Onde nao certifica SPD, calcula autovalores EXATOS numericamente.
    Limite global conservador, NAO o autovalor minimo exato.
    """
    lb=ev0-ant.mag(V)
    inc=lb<=0
    if inc.any():
        lb[inc]=np.linalg.eigvalsh(ant.tensores(sig[inc]+V[inc]))[:,0]
    return bool(np.all(lb>0)),float(lb.min()),int(np.count_nonzero(lb<=0)),int(inc.sum())


def cenarios(Y,regs,nrep,seed,rel_levels,abs_levels):
    """Mesma amostra gaussiana padrao por inclusao/rep em todos os metodos,
    niveis e tipos de dados. Sem reescalar cada amostra (mantem Gaussianidade).
    As escalas relativas usam o FEM limpo; linear recebe o mesmo ruido em V.
    """
    rng=np.random.default_rng(seed); m=Y.shape[0]
    E=rng.standard_normal((len(regs),nrep,m))
    items=[]
    for j,reg in enumerate(regs):
        base=rms(Y[:,2*j+1])
        items.append((j,"sem_ruido",0.,0.,np.zeros((m,1))))
        for level in rel_levels:
            sd=level/100*base
            items.append((j,"relativo_pct",level,sd,E[j].T*sd))
        for level in abs_levels:
            sd=level*1e-6
            items.append((j,"absoluto_uV",level,sd,E[j].T*sd))
    return items,E


def base_limpa(nome,k,K,f,B,Q,sref,X,Y,meta,regs,eig,U,Z,beta,target,tests,
               fonte=None,md=None,oldrows=None):
    Yn=Y/sref; Yr=Q.T@Yn
    perp=np.linalg.norm(Yn-Q@Yr,axis=0); norm=np.linalg.norm(Yn,axis=0)
    if target is None: target=esp.residuo(eig,U,Yr,perp,norm,beta)
    beq=esp.equiparar(eig,U,Yr,perp,norm,target)
    sols={}
    for crit,betas in (("beta_fixo",np.full(Y.shape[1],beta)),("residuo_igual",beq)):
        C,V,Pred,g,_,_,_=opt.solucao_verificada(B,Z,K,f,Yr,eig,U,betas,nome,crit,tests)
        pred=Q@Pred*sref
        check(tests,nome+" "+crit+": residuo direto",
              np.allclose(np.linalg.norm(pred-Y,axis=0)/np.linalg.norm(Y,axis=0),
                          esp.residuo(eig,U,Yr,perp,norm,betas),rtol=1e-6,atol=1e-11))
        sols[crit]=(V,pred,betas)
    check(tests,nome+": alvo limpo reproduzido",
          np.allclose(np.linalg.norm(sols["residuo_igual"][1]-Y,axis=0)/np.linalg.norm(Y,axis=0),
                      target,rtol=1e-6,atol=1e-11))
    if fonte is not None:
        key=opt.nome_chave(k)
        idx=list(md["configuracoes"]).index(key)
        ss=sref*np.sqrt(eig)
        check(tests,nome+": espectro 12.17 reproduzido",
              rel(ss,md["valores_singulares"][idx])<TOL and
              np.max(abs(ss/md["valores_singulares"][idx]-1))<2e-5)
        check(tests,nome+": residuos alvo 12.17 reproduzidos",
              np.allclose(target,md["residuos_alvo_rel"],rtol=1e-6,atol=1e-11))
        if nome!="Alternativa_lambda1":
            opt.comparar_ref(fonte/"campos_selecionados",meta,regs,X,Y,sols,ss,nome,H,beta,tests)
        else:
            for j,reg in enumerate(regs):
                for kk,typ in enumerate(("linear","FEM")):
                    i=2*j+kk
                    rr=[a for a in oldrows if a["metodo"]==key and a["criterio"]=="residuo_igual"
                        and a["inclusao"]==reg["nome"] and a["dados"]==typ]
                    x=X[:,j].reshape(-1,6);rec=sols["residuo_igual"][0][:,i].reshape(-1,6)
                    e=100*ant.norma_vol(rec-x,meta["volumes"])/ant.norma_vol(x,meta["volumes"])
                    check(tests,nome+" "+reg["nome"]+" "+typ+": erro e beta 12.17",
                          len(rr)==1 and np.isclose(e,float(rr[0][ERR]),rtol=2e-5)
                          and np.isclose(beq[i],float(rr[0]["beta"]),rtol=2e-5))
    return sols["residuo_igual"],target


def metrica(V,x,clean,V0,pred,yobs,noise,meta,reg,L,ev0,proj_noise,sd):
    vol=meta["volumes"]; ctr=meta["centroides"]; ids=reg["ids"]; volsum=vol.sum()
    E=vol*ant.mag(V)**2; Ex=vol*ant.mag(x)**2
    Erec=E.sum(); Etrue=Ex.sum()
    # Centro e concentracao indefinidos para perturbacao nula.
    if Erec>0:
        concentration=100*E[ids].sum()/Erec
        distance=1000*np.linalg.norm(E@ctr/Erec-reg["centro"])
    else: concentration=distance=np.nan
    dV=V-V0
    var=ant.norma_vol(dV,vol)
    cert,lb,nfail,nexact=spd_cert(meta["sigma"],ev0,V)
    rn=rms(noise); vn=rms(clean)
    return {ERR:100*ant.norma_vol(V-x,vol)/np.sqrt(Etrue),
            CON:concentration,DIST:distance,
            GAIN:np.sum(vol[:,None]*F*V*x)/Etrue,
            SMOOTH:np.sqrt(max(0.,np.sum(F*V*(L@V)))),
            "residuo_ruidoso_pct":100*rel(pred,yobs),
            "erro_dados_limpos_pct":100*rel(pred,clean),
            "RMS_residuo_uV":1e6*rms(pred-yobs),
            "erro_variacao_rec_pct":100*var/np.sqrt(Etrue),
            "RMS_F_vol_variacao_S_m":var/np.sqrt(volsum),
            "amplificacao_S_m_por_uV":var/np.sqrt(volsum)/(1e6*rn) if rn>0 else np.nan,
            "ruido_real_pct":100*rn/vn,
            "SNR_real_dB":20*np.log10(vn/rn) if rn>0 else np.inf,
            "RMS_ruido_uV":rn*1e6,"sd_ruido_nominal_uV":sd*1e6,
            "fracao_ruido_ortogonal_pct":100*max(0.,1.-np.dot(proj_noise,proj_noise)/np.dot(noise,noise)) if rn>0 else np.nan,
            "limite_inferior_autovalor_S_m":lb,"SPD":cert,
            "n_elementos_nao_SPD":nfail,"n_elementos_autovalor_exato":nexact}


def rodar(meta,B,Q,sref,X,Y,regs,L,v,items,out,tests,beta,tau,batch,linear=False,
          fonte=None,md=None,oldrows=None):
    data_types=("linear","FEM") if linear else ("FEM",)
    ev0=np.linalg.eigvalsh(ant.tensores(meta["sigma"]))[:,0]
    target=None; rows=[]; exemplos={}; bases=[]; nsamples=0
    for nome,k,K,f,lam in configuracoes(v,meta["volumes"],L):
        print("\n"+"-"*72+"\nMETODO: "+nome,flush=True); t=perf_counter()
        Z,eig,U=esp.preparar(B,K,f,lam,tests,nome)
        check(tests,nome+": posto preservado",len(eig)==Q.shape[1] and eig[-1]>0)
        (V0,Y0,b0),target=base_limpa(nome,k,K,f,B,Q,sref,X,Y,meta,regs,eig,U,Z,beta,target,
                                    tests,fonte,md,oldrows)
        Hdual=(U*eig)@U.T
        maxdual=0.; maxpred=0.; maxdisc=0.; count=0; nonspd=0; zeros=0
        # Um teste direto por politica para ruido nao nulo, alem dos 12 casos limpos.
        amostra_testada=set()
        for j,model,level,sd,N in items:
            reg=regs[j]; x=X[:,j].reshape(-1,6)
            for typ in data_types:
                i=2*j+int(typ=="FEM")
                clean=Y[:,i]; Yobs=clean[:,None]+N; Yn=Yobs/sref; Yr=Q.T@Yn
                for policy in POL:
                    if sd==0 or policy=="congelado":
                        betas=np.full(N.shape[1],b0[i]); zero=np.zeros(len(betas),bool); alvo=None
                    else: betas,zero,alvo=discrepancia(eig,U,Yr,np.full(N.shape[1],sd/sref),tau)
                    C=coeficientes(eig,U,Yr,betas)
                    Bs=Hdual@C; pred=Q@Bs*sref
                    finite=~zero
                    if finite.any():
                        a=eig[0]*betas[finite]**2
                        dual=np.linalg.norm(Bs[:,finite]+C[:,finite]*a-Yr[:,finite],axis=0)/np.linalg.norm(Yr[:,finite],axis=0)
                        maxdual=max(maxdual,float(dual.max()))
                    if alvo is not None and finite.any():
                        dr=np.linalg.norm(Bs[:,finite]-Yr[:,finite],axis=0)
                        maxdisc=max(maxdisc,float(np.max(abs(dr/alvo[finite]-1))))
                    # Verifica caso representativo independente sem gram reduzido.
                    if sd>0 and policy not in amostra_testada and finite.any():
                        jj=np.flatnonzero(finite)[:1]
                        c1,v1,p1,g,_,_,_=opt.solucao_verificada(B,Z,K,f,Yr[:,jj],eig,U,
                                     betas[jj],nome,"ruido_"+policy,tests)
                        maxpred=max(maxpred,rel(p1,Bs[:,jj]))
                        check(tests,nome+" "+policy+": via direta e reduzida",
                              rel(v1,Z@C[:,jj])<2e-5 and rel(p1,Bs[:,jj])<1e-6)
                        amostra_testada.add(policy)
                    for start in range(0,N.shape[1],batch):
                        end=min(start+batch,N.shape[1])
                        fields=(Z@C[:,start:end]).reshape(len(ev0),6,end-start)
                        for z in range(start,end):
                            V=fields[:,:,z-start]
                            row=metrica(V,x,clean,V0[:,i].reshape(-1,6),pred[:,z],Yobs[:,z],N[:,z],
                                        meta,reg,L,ev0,Q.T@N[:,z],sd)
                            row=dict(metodo=nome,criterio=policy,inclusao=reg["nome"],dados=typ,
                                     modelo_ruido=model,nivel=level,realizacao=z,
                                     beta=float(betas[z]),alpha_V_por_S_m=float(sref*np.sqrt(eig[0])*betas[z]),
                                     solucao_nula=bool(zero[z]),**row)
                            rows.append(row); count+=1; nonspd+=not row["SPD"]; zeros+=bool(zero[z])
                            if z==0 and typ=="FEM" and ((model=="relativo_pct" and level==1.) or
                                                        (model=="absoluto_uV" and level==.05)):
                                exemplos[nome,policy,j,model]=V.copy()
                    if sd==0:
                        check(tests,nome+" "+reg["nome"]+" "+typ+" "+policy+": base sem ruido",
                              rel(Z@C[:,0],V0[:,i])<2e-5 and rel(pred[:,0],Y0[:,i])<1e-6,False)
                print(f"  {reg['nome']} {typ} {model}={level:g} | n={N.shape[1]}",flush=True)
        check(tests,nome+": equacao dual em todos casos finitos",maxdual<TOL)
        check(tests,nome+": discrepancia atingida em casos nao nulos",maxdisc<1e-6)
        check(tests,nome+": metricas finitas (exceto indefinidas explicitamente)",
              all(np.isfinite(r[c]) for r in rows[-count:] for c in
                  (ERR,GAIN,SMOOTH,"residuo_ruidoso_pct","erro_dados_limpos_pct","limite_inferior_autovalor_S_m")))
        for i in range(Y.shape[1]):
            bases.append(dict(metodo=nome,inclusao=regs[i//2]["nome"],dados=("linear","FEM")[i%2],
                         beta_congelado=b0[i],alpha_V_por_S_m=b0[i]*sref*np.sqrt(eig[0]),
                         residuo_ref_pct=100*target[i]))
        print(f"  Casos={count} | nao SPD={nonspd} | nulos={zeros} | max dual={maxdual:.3e}"
              f" | max erro discrepancia={maxdisc:.3e} | tempo={perf_counter()-t:.1f}s",flush=True)
        nsamples+=count
        opt.escrita_atomica(out/"metricas_parcial.csv",rows)
        del Z,eig,U,V0,Y0,C,fields
    check(tests,"contagem de casos por metodo/criterio e pareamento",
          nsamples==4*len(POL)*len(data_types)*sum(N.shape[1] for _,_,_,_,N in items)
          and len({tuple(r[a] for a in ("metodo","criterio","inclusao","dados","modelo_ruido","nivel","realizacao"))
                   for r in rows})==len(rows))
    return rows,exemplos,bases


GROUP=("metodo","criterio","inclusao","dados","modelo_ruido","nivel")
def agrupar(rows,metrics=METRICS):
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in GROUP),[]).append(row)
    result=[]
    for k,rr in groups.items():
        for metric in metrics:
            z=np.array([r[metric] for r in rr],float)
            z=z[np.isfinite(z)]
            result.append(dict(zip(GROUP,k),metrica=metric,n_total=len(rr),n_definidos=len(z),
                media=np.mean(z) if len(z) else np.nan,
                desvio_padrao=np.std(z,ddof=1) if len(z)>1 else (0. if len(z)==1 else np.nan),
                mediana=np.median(z) if len(z) else np.nan,
                p05=np.percentile(z,5) if len(z) else np.nan,
                p95=np.percentile(z,95) if len(z) else np.nan))
    return result


def pareado(rows):
    # Comparacao pareada com Original: mesma realizacao, politica e caso.
    key=lambda r:tuple(r[a] for a in GROUP[1:])+ (r["realizacao"],)
    ref={key(r):r for r in rows if r["metodo"]=="Original"}
    out=[]
    for r in rows:
        if r["metodo"]=="Original":continue
        o=ref[key(r)]
        out.append(dict(**{a:r[a] for a in GROUP},realizacao=r["realizacao"],
             delta_erro_F_vol_pp=r[ERR]-o[ERR],delta_concentracao_pp=r[CON]-o[CON],
             delta_distancia_mm=r[DIST]-o[DIST],delta_erro_dados_limpos_pp=r["erro_dados_limpos_pct"]-o["erro_dados_limpos_pct"]))
    return out


def figuras(out,summ,exemplos,meta,regs,X,show):
    names=("Original","Combinada_1216","Selecionada_1217","Alternativa_lambda1")
    colors=("#356ab0","#a7643a","#168878","#854f98")
    count=0
    def save(fig,name,keep=False):
        nonlocal count
        fig.savefig(out/name,dpi=150);count+=1
        if not(show and keep):plt.close(fig)
    for model,xlab in (("relativo_pct","DP nominal (% RMS sinal FEM)"),("absoluto_uV","DP nominal (uV)")):
        for pol in POL:
            fig,ax=plt.subplots(len(regs),4,figsize=(15,3.5*len(regs)),layout="constrained",squeeze=False)
            for j,reg in enumerate(regs):
                for k,(met,ttl) in enumerate(((ERR,"Erro F-volume (%)"),(CON,"Concentracao (%)"),
                                             (DIST,"Distancia centro (mm)"),("erro_dados_limpos_pct","Erro dados limpos (%)"))):
                    a=ax[j,k]
                    for name,color in zip(names,colors):
                        ss=sorted([r for r in summ if r["metodo"]==name and r["criterio"]==pol
                            and r["inclusao"]==reg["nome"] and r["dados"]=="FEM"
                            and r["modelo_ruido"] in ("sem_ruido",model) and r["metrica"]==met],key=lambda r:r["nivel"])
                        xx=np.array([r["nivel"] for r in ss]); yy=np.array([r["media"] for r in ss])
                        a.plot(xx,yy,"o-",color=color,label=name,ms=4)
                        a.fill_between(xx,[r["p05"] for r in ss],[r["p95"] for r in ss],color=color,alpha=.10)
                    a.set(title=reg["nome"]+" | "+ttl,xlabel=xlab)
                    a.grid(alpha=.25)
            ax[0,0].legend(fontsize=7); fig.suptitle(f"Dados FEM | {pol} | media e percentis P05-P95")
            save(fig,f"01_{model}_{pol}.png",True)
        fig,ax=plt.subplots(len(regs),3,figsize=(12,3.1*len(regs)),layout="constrained",squeeze=False)
        for j,reg in enumerate(regs):
            for k,(met,ttl) in enumerate((("beta","alpha/s1 (mediana finita)"),("SPD","Fracao SPD"),
                                            ("solucao_nula","Fracao solucao nula"))):
                a=ax[j,k]
                for name,c in zip(names,colors):
                    for pol,ls in zip(POL,("-","--")):
                        ss=sorted([r for r in summ if r["metodo"]==name and r["criterio"]==pol and r["inclusao"]==reg["nome"]
                            and r["dados"]=="FEM" and r["modelo_ruido"] in ("sem_ruido",model) and r["metrica"]==met],key=lambda r:r["nivel"])
                        a.plot([r["nivel"] for r in ss],[r["mediana" if met=="beta" else "media"] for r in ss],
                               ls=ls,marker=".",color=c,label=name+" "+pol)
                if met=="beta":a.set_yscale("log")
                else:a.set_ylim(-.04,1.04)
                a.set(title=reg["nome"]+" | "+ttl,xlabel=xlab);a.grid(alpha=.25)
        ax[0,0].legend(fontsize=6);save(fig,f"02_{model}_beta_SPD.png",True)
        fig,ax=plt.subplots(len(regs),3,figsize=(12,3.1*len(regs)),layout="constrained",squeeze=False)
        for j,reg in enumerate(regs):
            for k,(met,ttl) in enumerate((("RMS_F_vol_variacao_S_m","Variacao RMS F-vol (S/m)"),
                                            ("amplificacao_S_m_por_uV","Amplificacao (S/m)/uV"),
                                            (GAIN,"Ganho de contraste"))):
                a=ax[j,k]
                for name,c in zip(names,colors):
                    for pol,ls in zip(POL,("-","--")):
                        ss=sorted([r for r in summ if r["metodo"]==name and r["criterio"]==pol
                            and r["inclusao"]==reg["nome"] and r["dados"]=="FEM"
                            and r["modelo_ruido"] in ("sem_ruido",model) and r["metrica"]==met],key=lambda r:r["nivel"])
                        a.plot([r["nivel"] for r in ss],[r["media"] for r in ss],ls=ls,marker=".",color=c,label=name+" "+pol)
                a.set(title=reg["nome"]+" | "+ttl,xlabel=xlab);a.grid(alpha=.25)
        ax[0,0].legend(fontsize=6);save(fig,f"04_{model}_amplificacao.png",True)
    # Realizacao zero, escolhida a priori; sem selecionar a melhor imagem.
    for model in ("relativo_pct","absoluto_uV"):
        for j,reg in enumerate(regs):
            if not all((name,"discrepancia",j,model) in exemplos for name in names):continue
            fields=[X[:,j].reshape(-1,6)]+[exemplos[name,"discrepancia",j,model] for name in names]
            vmax=max(ant.mag(q).max() for q in fields)
            norm=plt.matplotlib.colors.SymLogNorm(linthresh=max(vmax*1e-4,1e-15),vmin=0,vmax=vmax)
            fig,axes=plt.subplots(3,len(fields),figsize=(16,9),layout="constrained")
            xyz,tet=meta["coordenadas"],meta["tetra"]
            for ii,(axis,plane) in enumerate(((2,"XY"),(1,"XZ"),(0,"YZ"))):
                pos=reg["centro"][axis];poly,ids,area=ant.corte_p0(xyz,tet,axis,pos)
                if not len(ids) or len(set(ids))!=len(ids) or np.any(area<=0):raise ValueError("Corte P0 invalido")
                a,b=[q for q in range(3) if q!=axis]
                for cc,(field,label) in enumerate(zip(fields,("Verdade",)+names)):
                    pc=ant.plot_p0(axes[ii,cc],poly,ant.mag(field[ids]),norm,"viridis",
                       (xyz[:,a].min(),xyz[:,a].max()),(xyz[:,b].min(),xyz[:,b].max()),
                       "xyz"[a]+" (mm)","xyz"[b]+" (mm)")
                    axes[ii,cc].set_title(plane+" | "+label,fontsize=8)
            fig.colorbar(pc,ax=axes,shrink=.7,label="Magnitude Frobenius (S/m)")
            fig.suptitle(reg["nome"]+" | FEM, discrepancia | realizacao 0 | "+("1% RMS" if model=="relativo_pct" else "0.05 uV"))
            save(fig,f"03_{model}_{reg['nome']}.png")
    return count


def finalizar(out,rows,exemplos,bases,meta,regs,X,Y,Q,items,E,seed,nrep,tau,tests,show,t,fonte):
    summ=agrupar(rows); paired=pareado(rows)
    ant.csv_save(out/"metricas_realizacoes.csv",rows)
    ant.csv_save(out/"estatisticas.csv",summ)
    ant.csv_save(out/"comparacoes_pareadas.csv",paired)
    ant.csv_save(out/"estatisticas_pareadas.csv",agrupar(paired,("delta_erro_F_vol_pp",
        "delta_concentracao_pp","delta_distancia_mm","delta_erro_dados_limpos_pp")))
    ant.csv_save(out/"beta_congelado.csv",bases)
    np.savez_compressed(out/"ruido_e_metadados.npz",gaussiano_padrao=E,seed=seed,nrep=nrep,tau=tau,
        dados_limpos_V=Y,nomes=np.array([r["nome"] for r in regs]),Q=Q,
        pidx=meta["pidx"],ridx=meta["ridx"],componentes=meta["componentes"],
        modelo=np.array([q[1] for q in items]),nivel=np.array([q[2] for q in items]),
        sd_V=np.array([q[3] for q in items]),indice_inclusao=np.array([q[0] for q in items]),
        fonte_1217=str(fonte),configuracoes=np.array(["Original","Combinada_1216","Selecionada_1217","Alternativa_lambda1"]),
        p_piso_lambda=np.array([[np.nan,np.nan,0],[1,.05,1],[1.5,.1,10],[1.5,.1,1]]))
    if exemplos:
        np.savez_compressed(out/"campos_exemplo_rep0.npz",delta_sigma_real=X.T.reshape(len(regs),-1,6),
            **{"__".join(map(str,k)):v for k,v in exemplos.items()})
    nfig=figuras(out,summ,exemplos,meta,regs,X,show)
    check(tests,"estatisticas, pareamento e figuras salvos",len(summ)>0 and len(paired)==3*len(rows)//4 and nfig>=6)
    ant.csv_save(out/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    print("\nRESUMO: dados FEM | discrepancia | ruido relativo nominal 1%")
    for s in summ:
        if s["criterio"]=="discrepancia" and s["dados"]=="FEM" and s["modelo_ruido"]=="relativo_pct" and s["nivel"]==1. and s["metrica"] in (ERR,CON,"SPD"):
            print(f"{s['metodo']:22s} {s['inclusao']:15s} {s['metrica']:37s} {s['media']:.6g} +/- {s['desvio_padrao']:.4g}")
    ant.csv_save(out/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),testes_total=len(tests),
        reconstrucoes=len(rows),realizacoes_por_nivel=nrep,seed=seed,tau=tau,figuras=nfig,tempo_s=perf_counter()-t)])
    (out/"metricas_parcial.csv").unlink(missing_ok=True)
    print("\n"+"="*72+f"\nTESTES: {sum(tests.values())}/{len(tests)} | reconstrucoes={len(rows)} | figuras={nfig}")
    print("Nao SPD e solucoes nulas sao resultados fisicos/estatisticos, nao falhas de teste.")
    print("Sem FEM, montagem ou SVD de J; novas fatoracoes apenas dos regularizadores.")
    print(f"Tempo antes da exibicao (s): {perf_counter()-t:.3f}\nResultados em: {out}\n"+"="*72)
    if show:plt.show()
    plt.close("all")


def testes_unitarios():
    tests={}; rng=np.random.default_rng(SEED)
    B=rng.normal(size=(5,12));W=np.diag(np.linspace(.5,2.,12)); Z=np.linalg.solve(W,B.T)
    H=B@Z;e,U=np.linalg.eigh(H);e=e[::-1];U=U[:,::-1]
    Y=rng.normal(size=(5,3)); sd=np.array([.02,.1,100.])
    b,z,a=discrepancia(e,U,Y,sd,TAU); C=coeficientes(e,U,Y,b)
    r=np.linalg.norm(H@C-Y,axis=0)
    check(tests,"discrepancia projetada e limite nulo",np.allclose(r[~z],a[~z],rtol=TOL)
          and z[-1] and np.all(C[:,z]==0))
    x=Z@C[:,0];shift=e[0]*b[0]**2
    check(tests,"solucao primal versus dual",rel(x,np.linalg.solve(B.T@B+shift*W,B.T@Y[:,0]))<TOL)
    Q,_=np.linalg.qr(rng.normal(size=(8,5))); n=rng.normal(size=(8,3)); qn=Q.T@n
    check(tests,"decomposicao ortogonal do ruido",np.allclose(np.sum(n*n,axis=0),
              np.sum(qn*qn,axis=0)+np.sum((n-Q@qn)**2,axis=0),rtol=TOL))
    sig=np.tile([3.,.5,.4,2.,.3,1.],(3,1)); ev=np.linalg.eigvalsh(ant.tensores(sig))[:,0]
    V=np.zeros_like(sig);V[1,5]=-2.
    valid,lb,nfail,nex=spd_cert(sig,ev,V)
    check(tests,"certificado SPD e autovalor exato quando necessario",not valid and nfail==1 and nex==1 and lb<0)
    check(tests,"certificado SPD positivo",spd_cert(sig,ev,np.zeros_like(sig))[0])
    ys=rng.normal(size=(8,6));regs=[dict(nome="P"+str(i)) for i in range(3)]
    i1,E1=cenarios(ys,regs,10,SEED,(1.,2.),(.01,))
    i2,E2=cenarios(ys,regs,10,SEED,(1.,2.),(.01,))
    check(tests,"ruido reproduzivel, escalonado e pareado",
          np.array_equal(E1,E2) and np.array_equal(i1[1][4],i2[1][4])
          and np.allclose(i1[2][4],2*i1[1][4]) and np.allclose(i1[3][4],E1[0].T*1e-8))
    E=rng.standard_normal((100000,8))
    check(tests,"ruido branco: media, variancia e covariancia",np.max(abs(E.mean(axis=0)))<.015
          and np.max(abs(np.cov(E,rowvar=False)-np.eye(8)))<.025)
    return tests


def self_test():
    import tempfile
    t=perf_counter();tests=testes_unitarios();rng=np.random.default_rng(SEED)
    xyz=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],float)
    tet=np.array([[0,1,2,3],[0,1,2,4]]);ctr=xyz[tet].mean(axis=1);vol=np.array([1/6,1/6])
    meta=dict(coordenadas=xyz,tetra=tet,centroides=ctr,volumes=vol,
        sigma=np.tile([3.,.5,.4,2.,.3,1.],(2,1)),componentes=np.array(esp.COMP),pidx=np.arange(8),ridx=np.arange(8))
    L,_=esp.grafo(xyz,tet,ctr,tests); Q,_=np.linalg.qr(rng.normal(size=(8,5)))
    B=rng.normal(size=(5,12));sref=1e-4
    X=np.zeros((12,3))
    for j in range(3):X[(j%2)*6:(j%2+1)*6,j]=.01*rng.normal(size=6)
    Y=np.repeat(Q@B@X*sref,2,axis=1);Y[:,1::2]+=Q@rng.normal(size=(5,3))*1e-8
    regs=[dict(nome="P"+str(j+1),ids=np.array([j%2]),centro=ctr[j%2],raio=.1) for j in range(3)]
    _,v,_=esp.sensibilidade(B,vol,1.,.05)
    items,E=cenarios(Y,regs,3,SEED,(1.,),(.05,100.))
    with tempfile.TemporaryDirectory() as d:
        out=Path(d);rows,ex,bases=rodar(meta,B,Q,sref,X,Y,regs,L,v,items,out,tests,BETA,TAU,2,True)
        nulos=[r for r in rows if r["solucao_nula"]]
        check(tests,"fluxo com solucao nula: SPD e metricas indefinidas corretamente",
              bool(nulos) and all(r["SPD"] and abs(r[ERR]-100)<TOL and np.isnan(r[CON])
                                  and np.isnan(r[DIST]) and r[GAIN]==0 for r in nulos))
        finalizar(out,rows,ex,bases,meta,regs,X,Y,Q,items,E,SEED,3,TAU,tests,False,t,None)
        check(tests,"arquivos do fluxo completo",all((out/f).is_file() for f in
            ("metricas_realizacoes.csv","estatisticas.csv","comparacoes_pareadas.csv","ruido_e_metadados.npz","campos_exemplo_rep0.npz")))
    print(f"SELF-TEST 12.18: {sum(tests.values())}/{len(tests)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pasta-j",type=Path,default=BASE/"jacobiana_3D"/CASO)
    p.add_argument("--pasta-espectral",type=Path,default=BASE/"espectral_J_3D"/CASO)
    p.add_argument("--pasta-linear",type=Path,default=BASE/"linearizacao_3D"/CASO)
    p.add_argument("--pasta-1217",type=Path,default=P17)
    p.add_argument("--saida",type=Path,default=BASE/"robustez_ruido_3D")
    p.add_argument("--realizacoes",type=int,default=NREP);p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--tau",type=float,default=TAU);p.add_argument("--lote",type=int,default=12)
    p.add_argument("--incluir-linear",action="store_true");p.add_argument("--rapido",action="store_true")
    p.add_argument("--sem-graficos",action="store_true");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();t=perf_counter()
    print("="*72+"\nETAPA 12.18 - ROBUSTEZ AO RUIDO DA REGULARIZACAO ANISOTROPICA 3D\n"+"="*72)
    if a.self_test:self_test();return
    if a.realizacoes<2 or a.lote<1 or not np.isfinite(a.tau) or a.tau<1:
        p.error("realizacoes >= 2, lote >= 1, tau finito >= 1")
    nrep=min(a.realizacoes,3) if a.rapido else a.realizacoes
    rlev,alev=((1.,5.),(.01,.05)) if a.rapido else (REL,ABS)
    tests=testes_unitarios()
    if not (a.pasta_1217/"metadados_otimizacao.npz").is_file():
        raise FileNotFoundError(f"Etapa 12.17 nao encontrada em {a.pasta_1217}. Use --pasta-1217 com a pasta da execucao aprovada.")
    meta,J,U,s,Q,regs,X,Y=ant.carregar(a.pasta_j,a.pasta_espectral,a.pasta_linear,H,tests)
    L,_=esp.grafo(meta["coordenadas"],meta["tetra"],meta["centroides"],tests)
    B=esp.preparar_J(J,Q,s[0],meta,X,Y,tests)
    _,v,_=esp.sensibilidade(B,meta["volumes"],1.,.05)
    md,oldrows=fonte_1217(a.pasta_1217,meta,H,BETA,L,v,tests)
    del J
    items,E=cenarios(Y,regs,nrep,a.seed,rlev,alev)
    tag=f"{CASO}_h{H:+g}_seed{a.seed}_n{nrep}"+("_linear" if a.incluir_linear else "")+("_rapido" if a.rapido else "")
    out=ant.pasta_nova(a.saida/tag)
    print(f"Fonte 12.17: {a.pasta_1217}\nSaida: {out}\nseed={a.seed}, N={nrep}, tau={a.tau:g}"
          f" | relativo={rlev}% | absoluto={alev} uV",flush=True)
    rows,ex,bases=rodar(meta,B,Q,s[0],X,Y,regs,L,v,items,out,tests,BETA,a.tau,a.lote,
                        a.incluir_linear,a.pasta_1217,md,oldrows)
    finalizar(out,rows,ex,bases,meta,regs,X,Y,Q,items,E,a.seed,nrep,a.tau,tests,not a.sem_graficos,t,a.pasta_1217)


if __name__=="__main__":main()
