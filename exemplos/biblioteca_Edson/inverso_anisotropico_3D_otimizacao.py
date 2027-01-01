# -*- coding: utf-8 -*-
"""Etapa 12.17 - Busca parametrica progressiva da regularizacao anisotropica 3D.

Colocar na mesma pasta das etapas 12.14 e 12.16:
  inverso_anisotropico_3D_tikhonov.py
  inverso_anisotropico_3D_espacial.py
Requer NumPy, SciPy, Matplotlib. Nao remonta J nem executa FEM.
Busca condicional (nao global): p -> piso -> lambda_esp, p/piso com lambda=0.
Selecao supervisionada: minimo erro F-volume quadratico medio nos tres FEM,
com todos os seis tensores/casos de dados a residuo igual SPD.
O indice de Pareto e apenas descritivo, nao altera o criterio de selecao.
Exemplos:
  python inverso_anisotropico_3D_otimizacao.py --self-test
  python inverso_anisotropico_3D_otimizacao.py --rapido --sem-graficos
  python inverso_anisotropico_3D_otimizacao.py --sem-graficos
"""
import argparse
from pathlib import Path
from time import perf_counter
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

try:
    import inverso_anisotropico_3D_espacial as esp
except ModuleNotFoundError as exc:
    if exc.name != "inverso_anisotropico_3D_espacial":
        raise
    raise SystemExit("Coloque este programa ao lado do codigo da Etapa 12.16.") from exc

ant=esp.ant
BASE=Path(__file__).resolve().parent/"resultados_3D"
CASO="Caso_C_z1"
H=.05
BETA=.001
P0=1.
EPS0=.05
LAM0=1.
P_LIST=(0.,.25,.5,1.,1.5,2.)
EPS_LIST=(.01,.025,.05,.1)
LAM_LIST=(0.,.01,.1,1.,10.)
GRID=np.logspace(-6,-1,21)
TOL=esp.TOL
VERSAO="12.17-r2 (solucao dual robusta)"
F=esp.F
check,rel,mag=esp.check,esp.rel,esp.mag
read_npz,csv_save=esp.read_npz,esp.csv_save

ERR="erro_F_vol_pct"
CON="energia_rec_na_inclusao_F_vol_pct"
DIST="distancia_centro_energia_mm"
GAIN="ganho_contraste_F_vol"
SMOOTH="seminorma_espacial_normalizada_S_m"
RES="erro_medidas_pct"


def chave(p,eps,lam):
    # Em p=0 todos os pisos geram os mesmos pesos. Nao refatorar.
    return (float(p), EPS0 if p==0 else float(eps), float(lam))


def pesos(v,vol,p,eps):
    w=np.maximum(v,eps)**p
    return w/np.average(w,weights=vol)


def nome_chave(k):
    if k is None:return "Original"
    p,eps,lam=k
    return f"p{p:g}_piso{eps:g}_lambda{lam:g}"


def agregar(rows):
    """Todas as inclusoes tem o mesmo peso. Criterio primario sem unidade."""
    rr=[r for r in rows if r["criterio"]=="residuo_igual" and r["dados"]=="FEM"]
    todas=[r for r in rows if r["criterio"]=="residuo_igual"]
    if len(rr)!=3 or len(todas)!=6:
        raise ValueError("Esperadas 3 inclusoes FEM e 6 casos a residuo igual.")
    E=np.array([r[ERR] for r in rr])/100.
    return dict(
        objetivo_mse_relativo=float(np.mean(E**2)),
        erro_F_vol_RMS_pct=float(100*np.sqrt(np.mean(E**2))),
        erro_F_vol_media_pct=float(np.mean([r[ERR] for r in rr])),
        erro_F_vol_max_pct=float(np.max([r[ERR] for r in rr])),
        concentracao_media_pct=float(np.mean([r[CON] for r in rr])),
        distancia_media_mm=float(np.mean([r[DIST] for r in rr])),
        ganho_medio=float(np.mean([r[GAIN] for r in rr])),
        seminorma_media_S_m=float(np.mean([r[SMOOTH] for r in rr])),
        SPD_6_casos=all(r["SPD"] for r in todas),
        SPD_beta_fixo_6_casos=all(r["SPD"] for r in rows if r["criterio"]=="beta_fixo"),
        min_autovalor_S_m=float(min(r["autovalor_min_S_m"] for r in todas)))


def melhor(keys, summaries):
    admissiveis=[k for k in keys if summaries[k]["SPD_6_casos"]]
    if not admissiveis:
        raise ValueError("Nenhuma configuracao SPD a residuo igual nesta fase.")
    # Desempate deterministico pela ordem de avaliacao.
    return min(admissiveis,key=lambda k:summaries[k]["objetivo_mse_relativo"])


def pareto(keys, summaries):
    """Menor erro, maior concentracao e menor distancia; inclui Original."""
    valid=[k for k in keys if summaries[k]["SPD_6_casos"]]
    M=np.array([[summaries[k]["objetivo_mse_relativo"],
                 -summaries[k]["concentracao_media_pct"],
                 summaries[k]["distancia_media_mm"]] for k in valid])
    result=set()
    for i,k in enumerate(valid):
        # Dominancia estrita em pelo menos uma coordenada.
        dominates=np.all(M<=M[i],axis=1)&np.any(M<M[i],axis=1)
        if not np.any(dominates):result.add(k)
    return result



def solucao_verificada(B,Z,K,f,Yr,eig,U,betas,nome,crit,tests,C_inicial=None):
    """Verifica estacionariedade diretamente na formulacao primal.
    Se a via espectral falhar, resolve o sistema dual deslocado por Cholesky
    e refina usando o residuo real da multiplicacao B@(Z@C), sem relaxar TOL.
    B=Q.T J/sref, Z=W^-1 B.T, H=B Z, a=(alpha/sref)^2.
    """
    betas=np.broadcast_to(betas,(Yr.shape[1],))
    a=eig[0]*betas**2
    C=esp.coef(eig,U,Yr,betas) if C_inicial is None else C_inicial.copy()
    denom=np.linalg.norm(B.T@Yr,axis=0)
    if not np.all(np.isfinite(denom)&(denom>0)):
        raise ValueError(nome+" "+crit+": denominador das equacoes normais invalido")
    def avaliar(C,em_blocos=False):
        if not em_blocos:
            sol=Z@C
            Bs=B@sol
            grad=np.linalg.norm(B.T@(Bs-Yr)+esp.Wx(K,f,sol)*a,axis=0)/denom
        else:
            # Via independente em blocos para reduzir efeito da acumulacao
            # de arredondamentos na multiplicacao densa longa.
            sol=np.empty((Z.shape[0],C.shape[1]))
            Bs=np.zeros_like(Yr)
            for start in range(0,Z.shape[0],esp.BLOCO):
                sl=slice(start,min(start+esp.BLOCO,Z.shape[0]))
                sol[sl]=Z[sl]@C
                Bs+=B[:,sl]@sol[sl]
            regular=esp.Wx(K,f,sol)*a
            soma=np.zeros(Yr.shape[1]); norma=np.zeros(Yr.shape[1])
            for start in range(0,Z.shape[0],esp.BLOCO):
                sl=slice(start,min(start+esp.BLOCO,Z.shape[0]))
                g=B[:,sl].T@(Bs-Yr)+regular[sl]
                soma+=np.sum(g*g,axis=0)
                rhs=B[:,sl].T@Yr
                norma+=np.sum(rhs*rhs,axis=0)
            grad=np.sqrt(soma/norma)
        return sol,Bs,grad
    def aprovado(g):
        return np.isfinite(g).all() and np.max(g)<TOL
    sol,Bs,grad=avaliar(C)
    initial=float(np.max(grad))
    used=False; nref=0
    if not aprovado(grad):
        used=True
        print(f"  {nome} {crit}: gradiente espectral max={initial:.9e}; "
              "recalculando por Cholesky dual",flush=True)
        H=np.zeros((B.shape[0],B.shape[0]))
        for start in range(0,Z.shape[0],esp.BLOCO):
            sl=slice(start,min(start+esp.BLOCO,Z.shape[0]))
            H+=B[:,sl]@Z[sl]
        check(tests,nome+" "+crit+": Gram recomposto simetrico",rel(H,H.T)<TOL)
        H=(H+H.T)*.5
        diag=np.diag_indices_from(H)
        factors={}
        for ai in np.unique(a):
            A=H.copy(); A[diag]+=ai
            factors[ai]=cho_factor(A,lower=True,check_finite=True)
        def solve(rhs):
            Cnew=np.empty_like(rhs)
            for ai,fac in factors.items():
                ids=np.flatnonzero(a==ai)
                Cnew[:,ids]=cho_solve(fac,rhs[:,ids],check_finite=True)
            return Cnew
        C=solve(Yr)
        sol,Bs,grad=avaliar(C,em_blocos=True)
        print(f"  {nome} {crit}: gradiente Cholesky max={np.max(grad):.9e}",flush=True)
        # Refinamento iterativo consistente com B@sol (nao apenas com H@C).
        for it in range(4):
            if aprovado(grad):break
            R=Yr-Bs-C*a
            C+=solve(R)
            sol,Bs,grad=avaliar(C,em_blocos=True)
            nref=it+1
            print(f"  {nome} {crit}: refinamento {nref}, gradiente max={np.max(grad):.9e}",flush=True)
    print(f"  {nome} {crit}: equacoes normais, max gradiente={np.max(grad):.9e} "
          f"(tol={TOL:.1e}; Cholesky={used}; refinamentos={nref})",flush=True)
    check(tests,nome+" "+crit+": equacoes normais",aprovado(grad))
    return C,sol,Bs,grad,used,nref,initial


def resolver_metodo_robusto(nome,K,f,lam,B,Q,sref,X,Y,meta,regs,L,grid,ar,target,tests):
    """Mesmo modelo e metricas da 12.16; a solucao final possui via alternativa
    para estacionariedade mal resolvida numericamente. Mantem testes de
    residuo, erro reduzido e as comparacoes com J original e 12.16.
    """
    Z,eig,U=esp.preparar(B,K,f,lam,tests,nome)
    Yn=Y/sref; Yr=Q.T@Yn; perp=np.linalg.norm(Yn-Q@Yr,axis=0)
    normy=np.linalg.norm(Yn,axis=0)
    if target is None:target=esp.residuo(eig,U,Yr,perp,normy,ar)
    beq=esp.equiparar(eig,U,Yr,perp,normy,target)
    check(tests,nome+": residuos equivalentes",
          np.allclose(esp.residuo(eig,U,Yr,perp,normy,beq),target,rtol=TOL,atol=1e-12))
    M,T,N=esp.quadratica(Z,X,meta["volumes"])
    scans=[];old=None;oldpen=None
    for beta in grid:
        C=esp.coef(eig,U,Yr,beta);er=esp.erro_reduzido(C,M,T,N)
        rs=esp.residuo(eig,U,Yr,perp,normy,beta)
        if old is not None and np.any(rs<old-1e-12):
            raise ValueError("Residuo nao monotono")
        pen=np.sum(eig[:,None]*(U.T@C)**2,axis=0)
        if oldpen is not None and np.any(pen>oldpen+1e-12*np.maximum(oldpen,1.)):
            raise ValueError("Norma penalizada nao monotona")
        old=rs;oldpen=pen
        for j in range(Y.shape[1]):
            scans.append(dict(metodo=nome,inclusao=regs[j//2]["nome"],
                dados=("linear","FEM")[j%2],beta=beta,erro_medidas_pct=100*rs[j],
                erro_F_vol_pct=er[j],norma_penalizada_S_m=np.sqrt(pen[j])))
    check(tests,nome+": trade-off residuo cresce e norma penalizada diminui",True)
    sols={};rows=[]
    for crit,betas in (("beta_fixo",np.full(Y.shape[1],ar)),("residuo_igual",beq)):
        C,sol,Bs,grad,recalc,nref,initial=solucao_verificada(
            B,Z,K,f,Yr,eig,U,betas,nome,crit,tests)
        pred=Q@Bs*sref
        rdir=np.linalg.norm(pred-Y,axis=0)/np.linalg.norm(Y,axis=0)
        rmod=esp.residuo(eig,U,Yr,perp,normy,betas)
        check(tests,nome+" "+crit+": residuo predito versus direto",
              np.allclose(rdir,rmod,rtol=1e-6,atol=1e-11))
        if crit=="residuo_igual":
            check(tests,nome+" "+crit+": residuo direto versus alvo",
                  np.allclose(rdir,target,rtol=1e-6,atol=1e-11))
        rr=esp.metricas(nome,crit,betas,sref*np.sqrt(eig[0]),sol,pred,X,Y,meta,regs,K,f,grad)
        check(tests,nome+" "+crit+": erro F-vol reduzido versus direto",
              np.allclose([r["erro_F_vol_pct"] for r in rr],esp.erro_reduzido(C,M,T,N),
                          rtol=TOL,atol=1e-8))
        for j,row in enumerate(rr):
            x=sol[:,j].reshape(-1,6)
            row["seminorma_espacial_normalizada_S_m"]=np.sqrt(max(0.,np.sum(F*x*(L@x))))
            row["recalculo_cholesky"]=bool(recalc)
            row["refinamentos_duais"]=int(nref)
            row["gradiente_espectral_max"]=initial if np.isfinite(initial) else str(initial)
            print(f"  {crit:13s} {row['inclusao']:15s} {row['dados']:6s} beta={betas[j]:.5g} | "
                  f"res={row['erro_medidas_pct']:.5g}% | F-vol={row['erro_F_vol_pct']:.5g}% | "
                  f"energia int.={row['energia_rec_na_inclusao_F_vol_pct']:.5g}% | SPD={row['SPD']}",
                  flush=True)
        check(tests,nome+" "+crit+": metricas finitas",
              all(all(np.isfinite(v) for v in r.values() if isinstance(v,(float,np.floating))) for r in rr))
        sols[crit]=(sol,pred,betas);rows+=rr
    return sols,rows,scans,target,sref*np.sqrt(eig)


def comparar_ref(pasta,meta,regs,X,Y,sols,s,nome,h,beta,tests):
    """Comparacao numerica com os NPZ reais da Etapa 12.16, se presentes."""
    if pasta is None:return False
    d=pasta/nome
    err=0.
    for j,reg in enumerate(regs):
        old=read_npz(d/f"{reg['nome']}_reconstrucao.npz")
        check(tests,nome+" "+reg["nome"]+": verdade/metadata da 12.16",
             tuple(old["componentes"])==esp.COMP and
             np.array_equal(old["elementos_python"],reg["ids"]) and
             np.allclose(old["centro_m"],reg["centro"],rtol=0,atol=1e-14) and
             np.isclose(float(old["raio_m"]),reg["raio"],rtol=TOL,atol=0) and
             rel(old["delta_sigma_real"].ravel(),X[:,j])<TOL)
        for crit,(sol,pred,betas) in sols.items():
            for k,typ in enumerate(("linear","FEM")):
                i=2*j+k
                check(tests,f"{nome} {reg['nome']} {crit} {typ}: dados/beta da 12.16",
                      rel(Y[:,i],old[f"delta_d_{typ}"])<TOL and
                      rel(pred[:,i],old[f"delta_d_rec_{crit}_{typ}"])<1e-6 and
                      np.isclose(betas[i],float(old[f"beta_{crit}_{typ}"]),rtol=2e-5,atol=0))
                err=max(err,rel(sol[:,i],old[f"delta_sigma_{crit}_{typ}"].ravel()))
    prev=read_npz(d/"espectro_dual.npz")["s"]
    check(tests,nome+": espectro da 12.16",rel(s,prev)<TOL and
          np.max(np.abs(s/prev-1))<2e-5)
    check(tests,nome+": campos da 12.16",err<2e-5)
    print(f"  Reproducao 12.16 {nome}: max erro relativo={err:.3e}")
    return True


def validar_pasta_1216(p,meta,h,beta,tests):
    if not p.is_dir():
        print("AVISO: arquivos da Etapa 12.16 ausentes; referencias serao recalculadas:",p)
        return None
    M=read_npz(p/"metadados_comparacao.npz")
    check(tests,"12.16: mesma malha, protocolo e parametros",
          ant.validar_csv(p/"testes.csv") and
          all(np.array_equal(M[k],meta[k]) for k in ("coordenadas","tetra","volumes",
              "centroides","componentes","pidx","ridx","padroes","z_contact")) and
          np.array_equal(M["sigma_ref"],meta["sigma"]) and
          all(np.isclose(float(M[k]),v,rtol=1e-12,atol=0) for k,v in
              (("h_S_m",h),("beta_fixo",beta),("p",P0),("piso",EPS0),("lambda_esp",LAM0))))
    return p


def escrita_atomica(path,rows):
    """Mantem resultados parciais legiveis se a busca for interrompida."""
    temp=path.with_suffix(".tmp")
    csv_save(temp,rows)
    temp.replace(path)


def conferir_predicao(J,sols,nome,tests):
    for crit,(sol,pred,_) in sols.items():
        p=np.zeros_like(pred)
        for a in range(0,J.shape[1],esp.BLOCO):
            sl=slice(a,min(a+esp.BLOCO,J.shape[1]))
            p+=J[:,sl]@sol[sl]
        check(tests,nome+" "+crit+": predicao por J original",rel(p,pred)<TOL)


def busca(B,Q,sref,meta,regs,X,Y,J,L,v,grid,beta,h,out,tests,
          pvals=P_LIST,epsvals=EPS_LIST,lamvals=LAM_LIST,p16=None,salvar_todos=False):
    """Uma resolucao de WZ por configuracao unica; sem malha/FEM adicionais.
    Mantem campos apenas das referencias e do melhor admissivel em memoria.
    """
    vol=meta["volumes"];mass=vol/vol.mean()
    refkey=chave(P0,EPS0,LAM0)
    senskey=chave(P0,EPS0,0.)
    summaries={}; rows=[]; scans=[]; spectra={}; visits=[]
    saved={}; best_key=None; best_sol=None; target=None; compared=[]
    t0=perf_counter()
    def evaluate(k,stage,var,value):
        nonlocal target,best_key,best_sol
        nome=nome_chave(k)
        reused=k in summaries
        if not reused:
            t=perf_counter()
            print("\n"+"-"*72+f"\n{stage} | {nome}",flush=True)
            if k is None:
                K=sp.diags(np.ones(len(vol)),format="csc");f=np.ones(6);lam=0.
                w=np.ones(len(vol)); p0=eps0=np.nan
            else:
                p0,eps0,lam=k
                w=pesos(v,vol,p0,eps0)
                K=(sp.diags(mass*w)+lam*L).tocsc();f=F
                check(tests,nome+": pesos positivos normalizados",np.isfinite(w).all() and
                      np.all(w>0) and np.isclose(np.average(w,weights=vol),1))
            sols,rr,sc,target,ss=resolver_metodo_robusto(nome,K,f,lam,B,Q,sref,X,Y,meta,regs,
                                                     L,grid,beta,target,tests)
            conferir_predicao(J,sols,nome,tests)
            if k is None or k==refkey or k==senskey:
                oldname="Original" if k is None else ("Combinada" if k==refkey else "Sensibilidade")
                if p16 is not None:
                    if k is None:
                        md=read_npz(p16/"metadados_comparacao.npz")
                        check(tests,"alvo reproduz 12.16",np.allclose(target,md["residuo_alvo_rel"],rtol=1e-6,atol=1e-12))
                    compared.append(comparar_ref(p16,meta,regs,X,Y,sols,ss,oldname,h,beta,tests))
            for r in rr:
                r.update(p=p0,piso=eps0,lambda_esp=lam,primeira_fase=stage)
            for r in sc:
                r.update(p=p0,piso=eps0,lambda_esp=lam,primeira_fase=stage)
            su=dict(configuracao=nome,p=p0,piso=eps0,lambda_esp=lam,
                primeira_fase=stage,**agregar(rr),
                s1_V_por_S_m=ss[0],smin_s1=ss[-1]/ss[0],
                kappa_observavel=ss[0]/ss[-1],posto=len(ss),
                peso_min=w.min(),peso_max=w.max(),
                fracao_elementos_no_piso_pct=(100*np.mean(v<eps0) if k is not None and p0>0 else 0.),
                fracao_volume_no_piso_pct=(100*np.sum(vol[v<eps0])/vol.sum() if k is not None and p0>0 else 0.),
                tempo_s=perf_counter()-t)
            check(tests,nome+": metricas agregadas finitas",
                  all(np.isfinite(su[n]) for n in ("objetivo_mse_relativo","concentracao_media_pct",
                      "distancia_media_mm","ganho_medio","seminorma_media_S_m","kappa_observavel")))
            summaries[k]=su;rows.extend(rr);scans.extend(sc);spectra[k]=ss
            if k is None or k==refkey:saved[k]=sols
            if k is not None and su["SPD_6_casos"] and (
                best_key is None or su["objetivo_mse_relativo"]<summaries[best_key]["objetivo_mse_relativo"]):
                best_key=k;best_sol=sols
            if salvar_todos:
                esp.salvar(out/"todos_campos",nome,sols,regs,X,Y,meta,ss)
            print(f"  RMS erro F-vol={su['erro_F_vol_RMS_pct']:.6f}% | "
                f"concentracao media={su['concentracao_media_pct']:.6f}% | "
                f"distancia media={su['distancia_media_mm']:.5g} mm | "
                f"SPD nos seis casos={su['SPD_6_casos']} | tempo={su['tempo_s']:.1f}s",flush=True)
        else:
            print(f"  Reuso {stage}: {nome}",flush=True)
        visits.append(dict(fase=stage,parametro=var,valor=value,configuracao=nome,
                           calculo_reutilizado=bool(reused),selecionada_na_fase=False))
        escrita_atomica(out/"resumo_configuracoes_parcial.csv",list(summaries.values()))
        escrita_atomica(out/"metricas_comparacao_parcial.csv",rows)
        escrita_atomica(out/"varredura_alpha_parcial.csv",scans)
        escrita_atomica(out/"trajetoria_busca_parcial.csv",visits)
        escrita_atomica(out/"testes_parcial.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
        return k

    if salvar_todos:(out/"todos_campos").mkdir()
    evaluate(None,"referencia","-",np.nan)
    evaluate(refkey,"referencia","-",np.nan)
    k_p=[evaluate(chave(p,EPS0,0.),"p","p",p) for p in pvals]
    kp=melhor(k_p,summaries)
    for r in visits:
        if r["fase"]=="p" and r["configuracao"]==nome_chave(kp):r["selecionada_na_fase"]=True
    print("\nSelecionado p (lambda=0):",kp[0],flush=True)
    k_eps=[evaluate(chave(kp[0],e,0.),"piso","piso",e) for e in epsvals]
    ke=melhor(k_eps,summaries)
    for r in visits:
        if r["fase"]=="piso" and r["configuracao"]==nome_chave(ke) and np.isclose(r["valor"],ke[1]):
            r["selecionada_na_fase"]=True
    print("Selecionado piso (lambda=0):",ke[1],flush=True)
    k_lam=[evaluate(chave(ke[0],ke[1],l),"lambda","lambda_esp",l) for l in lamvals]
    kl=melhor(k_lam,summaries)
    for r in visits:
        if r["fase"]=="lambda" and r["configuracao"]==nome_chave(kl):r["selecionada_na_fase"]=True
    print("Selecionado lambda no caminho:",kl[2],flush=True)
    candidates=[k for k in summaries if k is not None]
    kbest=melhor(candidates,summaries)
    check(tests,"selecao final coincide com melhor candidato armazenado",kbest==best_key)
    check(tests,"todas as configuracoes preservam posto",all(len(ss)==Q.shape[1] for ss in spectra.values()))
    check(tests,"nenhuma configuracao duplicada na lista de resultados",
          len({nome_chave(k) for k in summaries})==len(summaries) and
          len(rows)==12*len(summaries) and len(scans)==6*len(grid)*len(summaries))
    front=pareto(list(summaries),summaries)
    ranking=sorted(summaries,key=lambda k:(not summaries[k]["SPD_6_casos"],summaries[k]["objetivo_mse_relativo"]))
    for i,k in enumerate(ranking):
        summaries[k].update(posicao_ranking=i+1,pareto=k in front,
              selecionada=(k==kbest),referencia_original=(k is None),referencia_1216=(k==refkey))
    # Salva por funcao de referencia/otimizada: nomes univocos mesmo se coincidirem.
    base_dir=out/"campos_selecionados";base_dir.mkdir()
    for label,k,sols in (("Original",None,saved[None]),("Combinada_1216",refkey,saved[refkey]),
                         ("Selecionada_1217",kbest,best_sol)):
        esp.salvar(base_dir,label,sols,regs,X,Y,meta,spectra[k])
    saved[kbest]=best_sol
    check(tests,"configuracao final SPD nos seis casos de residuo igual",summaries[kbest]["SPD_6_casos"])
    print(f"\nBusca terminou: {len(summaries)} configuracoes unicas, {len(visits)} visitas, "
          f"{perf_counter()-t0:.1f}s | selecionada={nome_chave(kbest)}",flush=True)
    return dict(summaries=summaries,rows=rows,scans=scans,spectra=spectra,visits=visits,
                reference=refkey,best=kbest,path=(kp,ke,kl),ranking=ranking,front=front,
                saved=saved,target=target,compared=compared)


def figuras(out,R,meta,regs,X,v,show):
    su=R["summaries"]; rr=R["rows"]; ref=R["reference"]; best=R["best"]
    keys=(None,ref,best); colors=("#3366aa","#a65e38","#14866d")
    labels=("Original","Combinada 12.16","Selecionada 12.17")
    count=0
    def save(fig,name,keep=False):
        nonlocal count
        fig.savefig(out/name,dpi=140,bbox_inches="tight");count+=1
        if not (show and keep):plt.close(fig)
    # Painel por fase, mesmas metricas e mesmo residuo.
    fig,axes=plt.subplots(3,3,figsize=(14,10),layout="constrained")
    for j,(phase,xlabel) in enumerate((("p","p"),("piso","piso"),("lambda","lambda esp"))):
        vv=[a for a in R["visits"] if a["fase"]==phase]
        xx=np.array([a["valor"] for a in vv])
        nn=[a["configuracao"] for a in vv]
        for ax,key,title in zip(axes[j],(ERR,CON,DIST),
                                ("Erro F-volume (%)","Concentracao (%)","Distancia centro (mm)")):
            for reg in regs:
                vals=[next(r[key] for r in rr if r["metodo"]==n and r["inclusao"]==reg["nome"]
                          and r["criterio"]=="residuo_igual" and r["dados"]=="FEM") for n in nn]
                ax.plot(xx,vals,"o-",label=reg["nome"])
            chosen=[a["valor"] for a in vv if a["selecionada_na_fase"]]
            if chosen:ax.axvline(chosen[0],ls=":",color="black")
            ax.set(xlabel=xlabel,title=title);ax.grid(alpha=.25,which="both")
            if phase=="piso":ax.set_xscale("log")
            if phase=="lambda":ax.set_xscale("symlog",linthresh=.01)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Busca progressiva | dados FEM | residuos equivalentes")
    save(fig,"01_busca_progressiva.png",True)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for ax,col,title in zip(axes.flat,(RES,ERR,CON,DIST,GAIN,SMOOTH),
                    ("Residuo (%)","Erro F-volume (%)","Concentracao (%)","Distancia (mm)",
                    "Ganho de contraste","Seminorma espacial normalizada")):
        for m,(k,c,label) in enumerate(zip(keys,colors,labels)):
            a=[next(r[col] for r in rr if r["metodo"]==nome_chave(k) and r["inclusao"]==reg["nome"]
                    and r["dados"]=="FEM" and r["criterio"]=="residuo_igual") for reg in regs]
            ax.bar(np.arange(3)+(m-1)*.25,a,.25,color=c,label=label)
        ax.set_xticks(range(3),("P1","P2","P3"));ax.set_title(title);ax.grid(axis="y",alpha=.25)
    axes[0,0].legend(fontsize=8);fig.suptitle("Comparacao final | dados FEM | residuo igual")
    save(fig,"02_comparacao_final.png",True)
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    cand=list(su)
    admiss=[k for k in cand if su[k]["SPD_6_casos"]]
    if admiss:
        pc=ax.scatter([su[k]["erro_F_vol_RMS_pct"] for k in admiss],
                      [su[k]["concentracao_media_pct"] for k in admiss],
                      c=[su[k]["distancia_media_mm"] for k in admiss],cmap="viridis",s=65)
        fig.colorbar(pc,ax=ax,label="Distancia media (mm)")
    inad=[k for k in cand if k not in admiss]
    if inad:ax.scatter([su[k]["erro_F_vol_RMS_pct"] for k in inad],
                  [su[k]["concentracao_media_pct"] for k in inad],marker="x",c="gray",label="Nao SPD")
    for k in R["front"]:
        ax.scatter(su[k]["erro_F_vol_RMS_pct"],su[k]["concentracao_media_pct"],s=130,
                   facecolors="none",edgecolors="black")
    for k,c,label in zip(keys,colors,labels):
        ax.scatter(su[k]["erro_F_vol_RMS_pct"],su[k]["concentracao_media_pct"],marker="*",s=180,c=c,label=label)
    ax.set(xlabel="Erro F-volume RMS (%)",ylabel="Concentracao media (%)",
           title="Pareto em 3 metricas (contornos pretos) | residuo igual")
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    save(fig,"03_pareto.png",True)
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout="constrained")
    for j,reg in enumerate(regs):
        for k,c,label in zip(keys,colors,labels):
            a=[r for r in R["scans"] if r["metodo"]==nome_chave(k) and r["inclusao"]==reg["nome"] and r["dados"]=="FEM"]
            for ax,col in zip(axes[j],(RES,ERR)):
                ax.semilogx([r["beta"] for r in a],[r[col] for r in a],color=c,label=label)
                ax.set_xlabel("alpha/s1");ax.grid(True,which="both",alpha=.2)
        axes[j,0].set_yscale("log");axes[j,0].set_title(reg["nome"]+" | residuo (%)")
        axes[j,1].set_title(reg["nome"]+" | erro F-volume (%)")
    axes[0,0].legend(fontsize=8);save(fig,"04_varredura_alpha.png",True)
    xyz,tet=meta["coordenadas"],meta["tetra"]
    allfields=[X.T.reshape(-1,6)]+[R["saved"][k]["residuo_igual"][0][:,1::2].T.reshape(-1,6) for k in keys]
    vmax=max(float(mag(t).max()) for t in allfields)
    norm=SymLogNorm(linthresh=max(vmax*1e-4,1e-15),vmin=0,vmax=vmax)
    for j,reg in enumerate(regs):
        fields=[X[:,j].reshape(-1,6)]+[R["saved"][k]["residuo_igual"][0][:,2*j+1].reshape(-1,6) for k in keys]
        fig,axes=plt.subplots(3,4,figsize=(15,10),layout="constrained")
        for i,(eixo,plane) in enumerate(((2,"XY"),(1,"XZ"),(0,"YZ"))):
            pos=reg["centro"][eixo];poly,ids,area=ant.corte_p0(xyz,tet,eixo,pos)
            if not len(ids) or len(np.unique(ids))!=len(ids) or not np.all(np.isfinite(area)&(area>0)):
                raise ValueError("Corte P0 invalido")
            a,b=[q for q in range(3) if q!=eixo]
            xr=(xyz[:,a].min(),xyz[:,a].max());yr=(xyz[:,b].min(),xyz[:,b].max())
            for m,(field,label) in enumerate(zip(fields,("Verdade",)+labels)):
                pc=ant.plot_p0(axes[i,m],poly,mag(field[ids]),norm,"viridis",xr,yr,
                              "xyz"[a]+" (mm)","xyz"[b]+" (mm)")
                axes[i,m].set_title(f"{plane} {pos*1e3:g}mm | {label}",fontsize=9)
        fig.colorbar(pc,ax=axes,shrink=.7,label="Magnitude Frobenius (S/m)")
        fig.suptitle(reg["nome"]+" | dados FEM | residuo igual | escala comum")
        save(fig,f"05_{reg['nome']}_residuo_igual.png",False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    vol=meta["volumes"]; bins=np.geomspace(max(v[v>0].min(),1e-12),1,45)
    if np.unique(bins).size<2:bins=np.geomspace(.1,1.001,45)
    axes[0].hist(v,bins=bins,weights=vol/vol.sum()*100,color="#3366aa")
    axes[0].set_xscale("log");axes[0].set(xlabel="Densidade de sensibilidade relativa",ylabel="Volume (%)")
    for k,c,label in zip(keys[1:],colors[1:],labels[1:]):
        pp,ee,_=k; w=pesos(v,vol,pp,ee)
        axes[0].axvline(ee,color=c,ls="--",label=label)
        axes[1].plot(np.sort(w),np.linspace(0,100,len(w)),color=c,label=label)
    axes[1].set(xlabel="Peso de sensibilidade",ylabel="Elementos acumulados (%)",xscale="log")
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    save(fig,"06_distribuicao_pesos.png")
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    for k,c,label in zip(keys,colors,labels):
        s=R["spectra"][k];ax.semilogy(np.arange(1,len(s)+1),s/s[0],color=c,label=label)
    ax.set(xlabel="Modo singular",ylabel="s_i/s_1",title="Espectros relativos | operadores ponderados")
    ax.grid(True,which="both",alpha=.25);ax.legend()
    save(fig,"07_espectro.png")
    return count


def concluir(out,R,meta,regs,X,v,h,beta,grid,tests,show,t,source=None):
    su=R["summaries"];best=R["best"];ref=R["reference"]
    csv_save(out/"ranking_configuracoes.csv",[su[k] for k in R["ranking"]])
    csv_save(out/"metricas_comparacao.csv",R["rows"])
    csv_save(out/"varredura_alpha.csv",R["scans"])
    csv_save(out/"trajetoria_busca.csv",R["visits"])
    por=[]
    admissiveis={nome_chave(k) for k in su if su[k]["SPD_6_casos"]}
    for reg in regs:
        rows=[r for r in R["rows"] if r["inclusao"]==reg["nome"] and r["dados"]=="FEM"
              and r["criterio"]=="residuo_igual" and r["metodo"] in admissiveis]
        for metric,mode in ((ERR,"min"),(CON,"max"),(DIST,"min"),(GAIN,"max")):
            r=(min if mode=="min" else max)(rows,key=lambda x:x[metric])
            por.append(dict(inclusao=reg["nome"],metrica=metric,configuracao=r["metodo"],valor=r[metric]))
    csv_save(out/"melhores_por_inclusao.csv",por)
    np.savez_compressed(out/"metadados_otimizacao.npz",
        **{k:meta[k] for k in ("coordenadas","tetra","volumes","centroides","componentes","pidx","ridx","padroes","z_contact")},
        sigma_ref=meta["sigma"],h_S_m=h,beta_referencia=beta,grid_beta=grid,
        configuracoes=np.array([nome_chave(k) for k in su]),
        valores_singulares=np.stack([R["spectra"][k] for k in su]),
        residuos_alvo_rel=R["target"],p_piso_lambda_selecionados=np.array(best),
        p_piso_lambda_caminho=np.asarray(R["path"]),
        sensibilidade_relativa=v,pesos_selecionados=pesos(v,meta["volumes"],best[0],best[1]),
        comparou_1216=bool(R["compared"]) and all(R["compared"]),
        origem_1216="" if source is None else str(source),versao_programa=VERSAO)
    print("\nGERANDO FIGURAS...",flush=True)
    nfig=figuras(out,R,meta,regs,X,v,show)
    check(tests,"geracao das figuras e ranking",nfig==9 and (out/"ranking_configuracoes.csv").is_file())
    csv_save(out/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    csv_save(out/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),testes_total=len(tests),
        configuracoes=len(su),visitas=len(R["visits"]),combinacoes_alpha=len(R["scans"]),metricas=len(R["rows"]),
        figuras=nfig,configuracao_selecionada=nome_chave(best),
        objetivo_original=su[None]["objetivo_mse_relativo"],objetivo_1216=su[ref]["objetivo_mse_relativo"],
        objetivo_1217=su[best]["objetivo_mse_relativo"],
        comparou_1216=bool(R["compared"]) and all(R["compared"]),tempo_s=perf_counter()-t)])
    for f in out.glob("*_parcial.csv"):f.unlink()
    print("\n"+"="*72)
    print(f"TESTES: {sum(tests.values())}/{len(tests)}")
    print(f"Configuracoes unicas: {len(su)} | visitas: {len(R['visits'])} | "
          f"combinacoes alpha: {len(R['scans'])} | metricas: {len(R['rows'])}")
    print(f"Selecionada: {nome_chave(best)} | figuras: {nfig}")
    for k in (None,ref,best):
        print(f"  {nome_chave(k)}: RMS F-vol={su[k]['erro_F_vol_RMS_pct']:.6f}% | "
              f"concentracao={su[k]['concentracao_media_pct']:.6f}% | distancia={su[k]['distancia_media_mm']:.6f} mm")
    print("Reproducao 12.16:",bool(R["compared"]) and all(R["compared"]))
    print("Otimizacao supervisionada condicional; nao constitui otimo global ou validacao independente.")
    print(f"Tempo antes da exibicao (s): {perf_counter()-t:.3f}\nResultados em: {out}\n"+"="*72)
    if show:plt.show()
    plt.close("all")
    return nfig


def testes_unitarios():
    tests={}
    print("\nTESTES UNITARIOS 12.17")
    vol=np.array([1.,2.,4.]); v=np.array([.002,.2,1.])
    check(tests,"p=0 independente do piso",np.array_equal(pesos(v,vol,0,.01),np.ones(3))
          and chave(0,.01,0)==chave(0,.1,0))
    w=pesos(v,vol,1,.05)
    check(tests,"peso normalizado, ordenado e piso",np.isclose(np.average(w,weights=vol),1)
          and np.all(np.diff(w)>0) and np.isclose(w[-1]/w[0],20))
    k1,k2,k3=(1.,.05,0.),(2.,.05,0.),(1.,.05,1.)
    S={k1:dict(SPD_6_casos=True,objetivo_mse_relativo=.8,concentracao_media_pct=2.,distancia_media_mm=2.),
       k2:dict(SPD_6_casos=False,objetivo_mse_relativo=.7,concentracao_media_pct=3.,distancia_media_mm=1.),
       k3:dict(SPD_6_casos=True,objetivo_mse_relativo=.9,concentracao_media_pct=1.,distancia_media_mm=3.)}
    check(tests,"selecao exclui configuracao nao SPD",melhor([k1,k2,k3],S)==k1)
    check(tests,"pareto exclui dominada e nao SPD",pareto(list(S),S)=={k1})
    S[k3]["concentracao_media_pct"]=4.
    check(tests,"pareto preserva compromisso",pareto(list(S),S)=={k1,k3})
    rows=[]
    for i,e in enumerate([20.,40.,60.]):
        for typ in ("linear","FEM"):
            rows.append(dict(criterio="residuo_igual",dados=typ,erro_F_vol_pct=e,
                           energia_rec_na_inclusao_F_vol_pct=i+1.,distancia_centro_energia_mm=2.,
                           ganho_contraste_F_vol=.1,seminorma_espacial_normalizada_S_m=.01,
                           autovalor_min_S_m=1.,SPD=True))
    A=agregar(rows)
    check(tests,"objetivo da selecao RMS relativo de tres inclusoes",
          np.isclose(A["objetivo_mse_relativo"],(.2**2+.4**2+.6**2)/3)
          and np.isclose(A["erro_F_vol_RMS_pct"],100*np.sqrt(A["objetivo_mse_relativo"]))
          and A["SPD_6_casos"])
    # Operador de posto pleno com espectro mal condicionado, fatores 6*e+q
    # e dois valores distintos de beta; uma perturbacao artificial em C
    # garante que o caminho de recuperacao por Cholesky seja exercitado.
    rng=np.random.default_rng(121702)
    r,n=24,600
    U0,_=np.linalg.qr(rng.normal(size=(r,r)))
    V0,_=np.linalg.qr(rng.normal(size=(n,r)))
    B=(U0*np.geomspace(1.,1e-6,r))@V0.T
    K=sp.diags(np.geomspace(.01,10.,n//6),format="csc")
    Z=B.T/(np.repeat(K.diagonal(),6)*np.tile(F,n//6))[:,None]
    H=B@Z; eig,U=np.linalg.eigh((H+H.T)*.5)
    eig=eig[::-1];U=U[:,::-1]
    Yr=B@rng.normal(size=(n,2));bb=np.array([1e-3,1.6e-3])
    C,sol,Bs,grad,used,nref,initial=solucao_verificada(
        B,Z,K,F,Yr,eig,U,bb,"unitario_condicionado","espectral",tests)
    bad=C.copy()
    bad[0,:]+=1e-2*np.linalg.norm(C,axis=0)
    C2,sol2,Bs2,grad2,used2,nref2,initial2=solucao_verificada(
        B,Z,K,F,Yr,eig,U,bb,"unitario_condicionado","falha_forcada",tests,C_inicial=bad)
    check(tests,"Cholesky recupera solucao apos falha espectral forcada",
          used2 and initial2>=TOL and np.max(grad2)<TOL and rel(sol2,sol)<2e-7)
    check(tests,"solucao recuperada preserva residuo e espectro",
          rel(Bs2,Bs)<TOL)
    return tests


def self_test():
    """Fluxo pequeno real com a mesma rotina dual, grafo, arquivos e figuras."""
    import tempfile
    rng=np.random.default_rng(1217);tests=testes_unitarios();t=perf_counter()
    xyz=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],float)
    tet=np.array([[0,1,2,3],[0,1,2,4]]);ctr=xyz[tet].mean(axis=1)
    vol=np.array([1/6,1/6])
    meta=dict(coordenadas=xyz,tetra=tet,centroides=ctr,volumes=vol,
        sigma=np.tile([3.,.5,.4,2.,.3,1.],(2,1)),componentes=np.array(esp.COMP),
        pidx=np.arange(8),ridx=np.arange(8),padroes=np.array([[1,5]]),z_contact=np.ones(16))
    L,_=esp.grafo(xyz,tet,ctr,tests)
    Q,_=np.linalg.qr(rng.normal(size=(8,5))); B=rng.normal(size=(5,12))
    X=np.zeros((12,3))
    for i in range(3):X[(i%2)*6:(i%2+1)*6,i]=.01*rng.normal(size=6)
    J=Q@B*1e-4; Y=np.repeat(J@X,2,axis=1);Y[:,1::2]+=Q@rng.normal(size=(5,3))*1e-8
    regs=[dict(nome=f"P{i+1}",ids=np.array([i%2]),centro=ctr[i%2],raio=.1) for i in range(3)]
    _,v,_=esp.sensibilidade(B,vol,1.,.05)
    grid=np.array([1e-4,1e-3,1e-2])
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        R=busca(B,Q,1e-4,meta,regs,X,Y,J,L,v,grid,.001,.05,out,tests,
                pvals=(0.,1.),epsvals=(.025,.05),lamvals=(0.,.1,1.))
        check(tests,"reuso de configuracoes durante busca",len(R["summaries"])<len(R["visits"]))
        check(tests,"referencias e selecionada disponiveis",all(k in R["saved"] for k in (None,R["reference"],R["best"])))
        concluir(out,R,meta,regs,X,v,.05,.001,grid,tests,False,t)
        check(tests,"arquivos das tres solucoes",len(list((out/"campos_selecionados").glob("*/*_reconstrucao.npz")))==9)
        # Compara os NPZ escritos com a mesma funcao usada na reproducao da 12.16.
        check(tests,"comparacao dos arquivos de referencia",
              comparar_ref(out/"campos_selecionados",meta,regs,X,Y,
                          R["saved"][None],R["spectra"][None],"Original",.05,.001,tests))
    print(f"SELF-TEST 12.17: {sum(tests.values())}/{len(tests)}")


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--pasta-j",type=Path,default=BASE/"jacobiana_3D"/CASO)
    pa.add_argument("--pasta-espectral",type=Path,default=BASE/"espectral_J_3D"/CASO)
    pa.add_argument("--pasta-linear",type=Path,default=BASE/"linearizacao_3D"/CASO)
    pa.add_argument("--pasta-1216",type=Path,default=None)
    pa.add_argument("--saida",type=Path,default=BASE/"otimizacao_3D")
    pa.add_argument("--h",type=float,default=H)
    pa.add_argument("--alpha-rel",type=float,default=BETA)
    pa.add_argument("--rapido",action="store_true",help="Malha parametrica reduzida; mesmos controles numericos")
    pa.add_argument("--salvar-todos",action="store_true",help="Salva tambem os campos de todos os candidatos")
    pa.add_argument("--sem-graficos",action="store_true")
    pa.add_argument("--self-test",action="store_true")
    args=pa.parse_args();t=perf_counter()
    print("="*72+"\nETAPA 12.17 - OTIMIZACAO DA REGULARIZACAO ANISOTROPICA 3D\n"+VERSAO+"\n"+"="*72)
    if args.self_test:self_test();return
    tests=testes_unitarios()
    if not np.isfinite(args.h) or args.h==0 or not (1e-6<=args.alpha_rel<=.1):
        raise ValueError("h deve ser finito nao nulo e beta deve estar em [1e-6,1e-1].")
    meta,J,U,s,Q,regs,X,Y=ant.carregar(args.pasta_j,args.pasta_espectral,args.pasta_linear,args.h,tests)
    L,edges=esp.grafo(meta["coordenadas"],meta["tetra"],meta["centroides"],tests)
    B=esp.preparar_J(J,Q,s[0],meta,X,Y,tests)
    g,v,w=esp.sensibilidade(B,meta["volumes"],P0,EPS0)
    p16=args.pasta_1216 or BASE/"inverso_espacial_3D"/(
        f"{args.pasta_j.name}_h{args.h:+g}_arel{args.alpha_rel:g}_p1_piso0.05_lambda1")
    p16=validar_pasta_1216(p16,meta,args.h,args.alpha_rel,tests)
    pvals,epsvals,lamvals=((0.,.5,1.,2.),(.025,.05,.1),(0.,.1,1.)) if args.rapido else (P_LIST,EPS_LIST,LAM_LIST)
    grid=np.unique(np.r_[GRID,args.alpha_rel])
    tag=f"{args.pasta_j.name}_h{args.h:+g}_arel{args.alpha_rel:g}"+("_rapido" if args.rapido else "")
    out=ant.pasta_nova(args.saida/tag)
    print(f"Saida: {out}\nBusca: p={pvals}, piso={epsvals}, lambda={lamvals}",flush=True)
    sp.save_npz(out/"L_espacial_normalizada.npz",L)
    np.savez_compressed(out/"grafo_e_sensibilidades.npz",**edges,sensibilidade_densidade=g*s[0],
        unidades_densidade="V/(S/m)/m^3",sensibilidade_relativa=v)
    R=busca(B,Q,s[0],meta,regs,X,Y,J,L,v,grid,args.alpha_rel,args.h,out,tests,
            pvals,epsvals,lamvals,p16,args.salvar_todos)
    concluir(out,R,meta,regs,X,v,args.h,args.alpha_rel,grid,tests,not args.sem_graficos,t,p16)


if __name__=="__main__":main()
