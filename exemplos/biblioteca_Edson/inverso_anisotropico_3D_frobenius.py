# -*- coding: utf-8 -*-
"""Etapa 12.15 - Tikhonov anisotropico 3D: Original, Frobenius e Frobenius-volume.

Coloque ao lado de inverso_anisotropico_3D_tikhonov.py (Etapa 12.14).
Reutiliza os arquivos das Etapas 12.9, 12.11, 12.13 e, quando disponiveis,
12.14. Sem nova SVD de J, sem J.T@J, sem FEM. Apenas numpy/matplotlib.
Avalia beta=alpha/s1 fixo, varredura e residuo igual ao metodo original.
"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

try:
    import inverso_anisotropico_3D_tikhonov as anterior
except ModuleNotFoundError as exc:
    if exc.name != "inverso_anisotropico_3D_tikhonov":
        raise
    raise SystemExit("Coloque este programa na mesma pasta do codigo da Etapa 12.14: "
                     "inverso_anisotropico_3D_tikhonov.py") from exc

PASTA = Path(__file__).resolve().parent
BASE = PASTA / "resultados_3D"
PASTA_J = BASE / "jacobiana_3D" / "Caso_C_z1"
PASTA_ESPECTRAL = BASE / "espectral_J_3D" / "Caso_C_z1"
PASTA_LINEAR = BASE / "linearizacao_3D" / "Caso_C_z1"
PASTA_RESULTADOS = BASE / "inverso_frobenius_3D"
H = .05
ALPHA_REL = 1e-3
ALPHAS_REL = np.logspace(-6, -1, 21)
BLOCO = 512
MOSTRAR_GRAFICOS = True
DPI = 150
TOL = 1e-8
METODOS = ("Original", "Frobenius", "Frobenius_volume")
ROTULOS = ("Euclidiana", "Frobenius", "Frobenius-volume")
METRICAS = ("Eucl", "F", "F_vol")
CORES = ("#2563eb", "#16a34a", "#e76f23")
COMP = anterior.COMP
PESOS_F = anterior.PESOS_F
check, rel, rms = anterior.check, anterior.rel, anterior.rms
read_npz, csv_save = anterior.read_npz, anterior.csv_save
mag, tensores = anterior.mag, anterior.tensores


def pesos(vol):
    """Linhas: tres metricas comuns; colunas: 6*e+q.
    Frobenius-volume normalizada por volume medio para manter unidades S/m."""
    nt = len(vol)
    return np.stack((np.ones(nt*6), np.tile(PESOS_F, nt),
                     (vol[:,None]/vol.mean()*PESOS_F).ravel()))


def blocos(J):
    for a in range(0, J.shape[1], 6*BLOCO):
        sl = slice(a, min(a+6*BLOCO, J.shape[1]))
        yield sl, np.asarray(J[:,sl])


def desc(k, regs):
    return regs[k//2]["nome"], ("linear", "FEM")[k%2]


def carregar_espectro(p, metodo, d, Q, tests):
    E = read_npz(p / f"espectro_{metodo}.npz")
    S, U, R = E["s"], E["U_esquerda"], E["R"]
    rank, m = Q.shape[1], Q.shape[0]
    check(tests, metodo+": escala das colunas coincide com D=W^(-1/2)",
          E["escala_colunas"].shape == d.shape and
          np.allclose(E["escala_colunas"], d, rtol=1e-12, atol=0)
          and np.isfinite(d).all() and np.all(d>0)
          and str(E["unidade"]) == "V/(S/m)")
    check(tests, metodo+": posto estrutural e espectro",
          S.shape == (m,) and U.shape == (m,m) and R.shape == (m,m)
          and np.isfinite(S).all() and np.isfinite(U).all() and np.isfinite(R).all()
          and S[0]>0 and np.all(S>=0) and np.all(np.diff(S)<=0)
          and int(E["posto"]) == int(E["posto_estrutural"]) == rank
          and np.count_nonzero(S > float(E["rtol"])*S[0]) == rank)
    check(tests, metodo+": U ortonormal, R.T R e subespaco",
          rel(U.T@U,np.eye(m))<TOL and rel(R.T@R,(U*S**2)@U.T)<TOL
          and rel(Q@(Q.T@U[:,:rank]), U[:,:rank])<TOL)
    return S[:rank], U[:,:rank], S


def preparar(J, X, Y, W, q, U, s, Q, tests, nome, normas=None, Sfull=None):
    """A=JD, z=D^-1 x, B=D V. Armazena somente matrizes pequenas
    H_q=B.T W_q B e T_q=B.T W_q x_real. Permite avaliar a varredura
    sem guardar V completa nem reconstruir n parametros para cada alpha."""
    d = 1/np.sqrt(W[q])
    rank, m, n, nc = len(s), J.shape[0], J.shape[1], Y.shape[1]
    assert X.shape == (n,nc//2)
    ortho = np.zeros((rank,rank)); Hq = np.zeros((3,rank,rank))
    Tq = np.zeros((3,rank,X.shape[1])); proj = np.zeros((rank,X.shape[1]))
    JX = np.zeros((m,X.shape[1])); soma = 0.; fuga = 0.; eco = 0.
    linha2 = np.zeros(m); errocol = 0.
    for ib,(sl,A) in enumerate(blocos(J)):
        if not np.isfinite(A).all():
            raise ValueError("J contem valores nao finitos.")
        As = A*d[sl]
        V = (As.T@U)/s
        B = d[sl,None]*V
        ortho += V.T@V
        proj += V.T@(X[sl]/d[sl,None])
        JX += A@X[sl]
        for j in range(3):
            WB = W[j,sl,None]*B
            Hq[j] += B.T@WB
            Tq[j] += WB.T@X[sl]
        soma += np.sum(As*As)
        fuga += np.linalg.norm(As-Q@(Q.T@As))**2
        eco += np.linalg.norm(As-U@(U.T@As))**2
        linha2 += np.sum(A*A,axis=1)
        if normas is not None:
            errocol += np.linalg.norm(np.linalg.norm(A,axis=0)-normas[0][sl])**2
        if ib%20==0:
            print(f"  {nome}: bloco {sl.stop}/{n} parametros",flush=True)
    check(tests,nome+": V.T V = I",rel(ortho,np.eye(rank))<TOL)
    print(f"  Erro ortonormalidade V: {rel(ortho,np.eye(rank)):.3e}")
    check(tests,nome+": identidade da metrica propria B.T W B = I",
          rel(Hq[q],np.eye(rank))<TOL)
    check(tests,nome+": J escalada no subespaco estrutural e espectral",
          np.sqrt(fuga/soma)<TOL and np.sqrt(eco/soma)<TOL)
    if Sfull is not None:
        check(tests,nome+": norma de Frobenius da matriz escalada",
              np.isclose(np.sqrt(soma),np.linalg.norm(Sfull),rtol=TOL,atol=0))
    if normas is not None:
        check(tests,nome+": normas de linhas e colunas de J original",
              np.sqrt(errocol)/np.linalg.norm(normas[0])<TOL and
              rel(np.sqrt(linha2),normas[1])<TOL)
    check(tests,nome+": JX verdadeiro consistente com dados e expansao modal",
          rel(JX,Y[:,::2])<TOL and rel(U@(s[:,None]*proj),JX)<TOL)
    # Norma verdadeira ao quadrado em cada metrica. Repetir para linear/FEM.
    nx = np.einsum("qn,nk,nk->qk",W,X,X)
    check(tests,nome+": energia observavel na metrica propria",
          np.all(np.sum(proj**2,axis=0)<=nx[q]*(1+TOL)))
    check(tests,nome+": termos cruzados na metrica propria",
          rel(Tq[q],proj)<TOL)
    b = U.T@Y
    ynorm = np.linalg.norm(Y,axis=0)
    fora = np.linalg.norm(Y-U@b,axis=0)
    check(tests,nome+": dados no subespaco observavel",
          np.max(fora/ynorm)<1e-5)
    return dict(d=d,s=s,U=U,H=Hq,T=np.repeat(Tq,2,axis=2),
                n2=np.repeat(nx,2,axis=1),p=proj,b=b,ynorm=ynorm,
                fora=fora,q=q,W=W,nome=nome)


def coef(P,beta):
    """beta escalar ou um valor por caso."""
    a=P["s"][0]*np.asarray(beta)
    s=P["s"][:,None]
    return (s/(s*s+a*a))*P["b"]


def residuos(P,beta):
    # Norma no espaco dos dados: componente observavel + ortogonal.
    s=P["s"][:,None]; a=P["s"][0]*np.asarray(beta)
    rejeicao=a*a/(s*s+a*a)
    return np.sqrt(np.sum((rejeicao*P["b"])**2,axis=0)+P["fora"]**2)/P["ynorm"]


def erros_reduzidos(P,C):
    # ||B c-x||_W^2 = c.T H c - 2 c.T T + ||x||_W^2
    v2=np.einsum("rk,qrs,sk->qk",C,P["H"],C,optimize=True)
    cross=np.einsum("rk,qrk->qk",C,P["T"])
    e2=v2-2*cross+P["n2"]
    if np.any(e2 < -1e-9*P["n2"]):
        raise ValueError("Erro quadratico negativo alem do arredondamento.")
    return 100*np.sqrt(np.maximum(e2,0)/P["n2"])


def varredura(P,grid,regs,tests):
    rows=[]; residual=[]; normas=[]; erros=[]
    for beta in grid:
        C=coef(P,beta)
        r=residuos(P,beta)
        er=erros_reduzidos(P,C)
        f=P["s"]**2/(P["s"]**2+(beta*P["s"][0])**2)
        no=np.linalg.norm(C,axis=0)
        residual.append(r);normas.append(no);erros.append(er)
        for k in range(C.shape[1]):
            nome,dados=desc(k,regs)
            rows.append(dict(metodo=P["nome"],inclusao=nome,dados=dados,
                     beta=beta,alpha_V_por_S_m=beta*P["s"][0],
                     residuo_rel_pct=100*r[k],residuo_RMS_uV=1e6*r[k]*P["ynorm"][k]/np.sqrt(len(P["U"])),
                     norma_penalizada_S_m=no[k],graus_liberdade_efetivos=f.sum(),
                     **{f"erro_{m}_pct":er[j,k] for j,m in enumerate(METRICAS)}))
    check(tests,P["nome"]+": trade-off de Tikhonov",
          np.all(np.diff(residual,axis=0)>=-1e-10) and
          np.all(np.diff(normas,axis=0)<=1e-10*np.maximum(1,np.asarray(normas[:-1]))))
    return rows,dict(res=np.asarray(residual),err=np.asarray(erros),norm=np.asarray(normas))


def beta_mesmo_residuo(P,alvo):
    """Iguala o residuo RELATIVO por caso a referencia Original.
    Bissecao monotona; nao usa o tensor verdadeiro na escolha de beta."""
    alvo=np.asarray(alvo)
    if np.any(alvo<=P["fora"]/P["ynorm"]) or np.any(alvo>=1):
        raise ValueError("Residuo alvo fora do intervalo acessivel.")
    lo=np.zeros_like(alvo); hi=np.ones_like(alvo)
    for _ in range(30):
        faltam=residuos(P,hi)<alvo
        if not np.any(faltam):
            break
        hi[faltam]*=2
    if np.any(residuos(P,hi)<alvo):
        raise ValueError("Nao foi possivel delimitar beta para o residuo alvo.")
    for _ in range(80):
        mid=(lo+hi)/2
        move=residuos(P,mid)<alvo
        lo=np.where(move,mid,lo);hi=np.where(move,hi,mid)
    return (lo+hi)/2


def reconstruir(J,P,X,Y,betas,tests):
    """Reconstrucao fisica x=D V c para beta fixo e residuo igual.
    Inclui projecao de x verdadeiro na metrica propria; valida Jx,
    normas/erros comuns e gradiente de Tikhonov ponderado."""
    C=np.column_stack([coef(P,b) for b in betas])
    YY=np.tile(Y,(1,len(betas)))
    n=J.shape[1]; k=Y.shape[1]; d=P["d"]
    Xrec=np.empty((n,C.shape[1])); Xproj=np.empty_like(X)
    Yrec=np.zeros_like(YY);Yproj=np.zeros((J.shape[0],X.shape[1]))
    for sl,A in blocos(J):
        V=((A*d[sl]).T@P["U"])/P["s"]
        B=d[sl,None]*V
        Xrec[sl]=B@C
        Xproj[sl]=B@P["p"]
        Yrec+=A@Xrec[sl]
        Yproj+=A@Xproj[sl]
    check(tests,P["nome"]+": Jx direto versus predicao espectral",
          rel(Yrec,P["U"]@(P["s"][:,None]*C))<TOL)
    check(tests,P["nome"]+": projecao na metrica propria preserva Jx",
          rel(Yproj,Y[:,::2])<TOL)
    # Validacao da decomposicao ortogonal apenas na metrica propria.
    w=P["W"][P["q"]]
    nx=np.sum(w[:,None]*X**2,axis=0)
    nproj=np.sum(w[:,None]*Xproj**2,axis=0)
    nne=np.sum(w[:,None]*(X-Xproj)**2,axis=0)
    check(tests,P["nome"]+": Pitagoras na metrica da penalizacao",
          np.allclose(nproj+nne,nx,rtol=TOL,atol=1e-15) and
          np.allclose(nproj,np.sum(P["p"]**2,axis=0),rtol=TOL,atol=1e-15))
    for i,b in enumerate(betas):
        a=Xrec[:,i*k:(i+1)*k]
        err=100*np.sqrt(np.einsum("qn,nk,nk->qk",P["W"],a-np.repeat(X,2,axis=1),
                                 a-np.repeat(X,2,axis=1))/P["n2"])
        check(tests,P["nome"]+f": erros diretos versus reduzidos ({i})",
              np.allclose(err,erros_reduzidos(P,coef(P,b)),rtol=1e-7,atol=1e-5))
        check(tests,P["nome"]+f": residuo direto versus reduzido ({i})",
              np.allclose(np.linalg.norm(Yrec[:,i*k:(i+1)*k]-Y,axis=0)/P["ynorm"],
                          residuos(P,b),rtol=1e-6,atol=1e-9))
    # Equacoes normais na variavel z: D J.T (Jx-y) + alpha^2 z=0.
    aa=np.concatenate([np.broadcast_to(beta,(k,))*P["s"][0] for beta in betas])
    g2=np.zeros(len(aa)); rhs2=np.zeros(len(aa))
    for sl,A in blocos(J):
        As=A*d[sl]
        grad=As.T@(Yrec-YY)+aa**2*(Xrec[sl]/d[sl,None])
        g2+=np.sum(grad**2,axis=0);rhs2+=np.sum((As.T@YY)**2,axis=0)
    ergrad=np.sqrt(g2/rhs2)
    print(f"  Max. residuo equacoes normais ponderadas: {ergrad.max():.3e}")
    check(tests,P["nome"]+": estacionariedade ponderada",np.max(ergrad)<TOL)
    return Xrec,Xproj,Yrec,ergrad


def metricas(P,meta,regs,X,Y,Xrec,Xproj,Yrec,betas,grad,tests):
    vol,sig,ctr=meta["volumes"],meta["sigma"],meta["centroides"]
    k=Y.shape[1]; rows=[]
    for i,(criterio,beta) in enumerate(zip(("beta_fixo","residuo_igual"),betas)):
        bb=np.broadcast_to(beta,(k,))
        for j in range(k):
            idx=i*k+j
            reg=regs[j//2];nome,dados=desc(j,regs)
            truth=X[:,j//2].reshape(-1,6)
            sol=Xrec[:,idx].reshape(-1,6)
            proj=Xproj[:,j//2].reshape(-1,6)
            dif=(sol-truth).ravel();x=truth.ravel();a=sol.ravel()
            n2=np.sum(P["W"]*x*x,axis=1)
            erro=100*np.sqrt(np.sum(P["W"]*dif*dif,axis=1)/n2)
            peso=P["W"][P["q"]]
            eta=100*np.dot(peso,proj.ravel()**2)/n2[P["q"]]
            limite=100*np.sqrt(np.dot(peso,(proj-truth).ravel()**2)/n2[P["q"]])
            ev=np.linalg.eigvalsh(tensores(sig+sol))
            energia=vol*mag(sol)**2
            check(tests,f"{P['nome']} {criterio} {nome} {dados}: metricas finitas",
                  np.isfinite(ev).all() and np.isfinite(erro).all() and energia.sum()>0)
            centro=np.average(ctr,weights=energia,axis=0)
            inside=reg["ids"]
            w=P["W"][2]
            ganho=np.dot(w*a,x)/np.dot(w*x,x)
            eproj=100*np.sqrt(np.sum(P["W"]*(proj-truth).ravel()**2,axis=1)/n2)
            erros_comp=[]
            for q in range(6):
                den=np.dot(vol,truth[:,q]**2)
                erros_comp.append(100*np.sqrt(np.dot(vol,(sol[:,q]-truth[:,q])**2)/den) if den>0 else np.nan)
            row=dict(metodo=P["nome"],criterio=criterio,inclusao=nome,dados=dados,
                     beta=bb[j],alpha_V_por_S_m=bb[j]*P["s"][0],
                     erro_medidas_pct=100*rel(Yrec[:,idx],Y[:,j]),
                     RMS_residuo_uV=1e6*rms(Yrec[:,idx]-Y[:,j]),
                     norma_penalizada_S_m=np.sqrt(np.dot(peso,a*a)),
                     **{f"erro_{m}_pct":erro[q] for q,m in enumerate(METRICAS)},
                     **{f"erro_projecao_{m}_pct":eproj[q] for q,m in enumerate(METRICAS)},
                     energia_observavel_metrica_propria_pct=eta,
                     limite_nucleo_metrica_propria_pct=limite,
                     energia_rec_na_inclusao_F_vol_pct=100*energia[inside].sum()/energia.sum(),
                     ganho_contraste_F_vol=ganho,
                     distancia_centro_energia_mm=1e3*np.linalg.norm(centro-reg["centro"]),
                     max_magnitude_rec_S_m=mag(sol).max(),autovalor_min_S_m=ev.min(),
                     n_elementos_nao_SPD=int(np.count_nonzero(ev[:,0]<=0)),SPD=bool(ev.min()>0),
                     residuo_equacoes_normais_rel=grad[idx],
                     **{f"erro_{c}_vol_pct":e for c,e in zip(COMP,erros_comp)})
            rows.append(row)
            print(f"  {criterio:14s} {nome:15s} {dados:6s} | beta={bb[j]:.4g} | "
                  f"erro dados={row['erro_medidas_pct']:.5g}% | erro F-vol={erro[2]:.5g}% "
                  f"| energia na inclusao={row['energia_rec_na_inclusao_F_vol_pct']:.5g}% "
                  f"| SPD={row['SPD']}",flush=True)
            if not row["SPD"]:
                print("  ATENCAO: tensor nao SPD; nenhum clipping aplicado.")
    return rows


def validar_anterior(p,meta,regs,X,Y,Xrec,Xproj,Yrec,h,beta,tests):
    if not p.is_dir():
        print("AVISO: pasta da Etapa 12.14 indisponivel; comparacao com seus arquivos omitida:",p)
        return False
    M=read_npz(p/"metadados_inverso.npz")
    check(tests,"Etapa 12.14: testes aprovados e mesmos parametros",
          anterior.validar_csv(p/"testes.csv") and float(M["h_S_m"])==h
          and np.isclose(float(M["alpha_rel"]),beta,rtol=1e-12,atol=0)
          and all(np.array_equal(M[k],meta[k]) for k in
             ("coordenadas","tetra","volumes","pidx","ridx","padroes","z_contact","componentes"))
          and np.array_equal(M["sigma_ref"],meta["sigma"]))
    for j,r in enumerate(regs):
        D=read_npz(p/f"{r['nome']}_reconstrucao.npz")
        check(tests,r["nome"]+": metodo Original reproduz Etapa 12.14",
              rel(X[:,j],D["delta_sigma_real"].ravel())<TOL
              and rel(Xproj[:,j],D["delta_sigma_projetada"].ravel())<TOL
              and all(rel(Xrec[:,2*j+k],D["delta_sigma_rec_"+s].ravel())<TOL
                      and rel(Y[:,2*j+k],D["delta_d_"+s])<TOL
                      and rel(Yrec[:,2*j+k],D["delta_d_rec_"+s])<TOL
                      for k,s in enumerate(("linear","FEM"))))
    return True


def salvar_campos(pasta,meta,regs,P,X,Y,Xrec,Xproj,Yrec,betas,h):
    k=Y.shape[1]
    destino=pasta/P["nome"];destino.mkdir(exist_ok=False)
    for j,reg in enumerate(regs):
        result=dict(componentes=np.array(COMP),h_S_m=h,
                    elementos_python=reg["ids"],centro_m=reg["centro"],raio_m=reg["raio"],
                    delta_sigma_real=X[:,j].reshape(-1,6),
                    delta_sigma_projetada_metrica_propria=Xproj[:,j].reshape(-1,6))
        for i,criterio in enumerate(("beta_fixo","residuo_igual")):
            bb=np.broadcast_to(betas[i],(k,))
            for kk,dados in enumerate(("linear","FEM")):
                idx=i*k+2*j+kk
                rec=Xrec[:,idx].reshape(-1,6)
                result[f"beta_{criterio}_{dados}"]=bb[2*j+kk]
                result[f"alpha_{criterio}_{dados}"]=bb[2*j+kk]*P["s"][0]
                result[f"delta_sigma_{criterio}_{dados}"]=rec
                result[f"sigma_{criterio}_{dados}"]=meta["sigma"]+rec
                result[f"delta_d_rec_{criterio}_{dados}"]=Yrec[:,idx]
                result[f"delta_d_{dados}"]=Y[:,2*j+kk]
        np.savez_compressed(destino/f"{reg['nome']}_reconstrucao.npz",**result)


def figuras(meta,regs,X,grid,scans,rows,rec,ar,h,pasta,tests,show):
    count=0
    def save(fig,name,keep=False):
        nonlocal count
        fig.savefig(pasta/name,dpi=DPI,bbox_inches="tight")
        count+=1
        if not (show and keep):plt.close(fig)
    # Cada linha e uma inclusao; mesmas metricas para todos os metodos.
    fig,axes=plt.subplots(3,3,figsize=(14,10),layout="constrained")
    for j in range(3):
        for m in range(3):
            scan=scans[m]
            for k,ls in enumerate(("--","-")):
                col=2*j+k
                for a,vals in zip(axes[j],(100*scan["res"][:,col],scan["err"][:,0,col],
                                           scan["err"][:,2,col])):
                    a.semilogx(grid,vals,ls,color=CORES[m],label=ROTULOS[m]+" "+("linear","FEM")[k])
            for a in axes[j]:a.grid(True,which="both",alpha=.25)
        for i,(ax,title) in enumerate(zip(axes[j],("Erro dados","Erro euclidiano","Erro F-volume"))):
            ax.axvline(ar,color="black",ls=":")
            ax.set(title=f"{regs[j]['nome']} | {title}",ylabel="Erro (%)",xlabel="alpha/s1")
            if i==0:ax.set_yscale("log")
    axes[0,0].legend(fontsize=7)
    save(fig,"01_varredura_metricas_comuns.png",True)
    # Comparacao no mesmo residuo e no mesmo beta. Erro de parametros,
    # localizacao e energia dentro da inclusao (sempre dados FEM).
    fig,axes=plt.subplots(2,4,figsize=(17,7),layout="constrained")
    keys=("erro_medidas_pct","erro_F_vol_pct","energia_rec_na_inclusao_F_vol_pct","distancia_centro_energia_mm")
    titles=("Residuo relativo (%)","Erro F-volume (%)","Energia na inclusao (%)","Distancia do centro de energia (mm)")
    for i,crit in enumerate(("beta_fixo","residuo_igual")):
        for m,met in enumerate(METODOS):
            rr=[next(r for r in rows if r["metodo"]==met and r["criterio"]==crit
                     and r["inclusao"]==reg["nome"] and r["dados"]=="FEM") for reg in regs]
            for a,key,title in zip(axes[i],keys,titles):
                a.bar(np.arange(3)+(m-1)*.25,[r[key] for r in rr],.25,
                      color=CORES[m],label=ROTULOS[m])
                a.set_xticks(range(3),("P1","P2","P3"))
                a.set_title(crit.replace("_"," ")+" | "+title,fontsize=10)
                a.grid(axis="y",alpha=.25)
    axes[0,0].legend(fontsize=8)
    save(fig,"02_comparacao_FEM.png",True)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for j,ax in enumerate(axes):
        for m,met in enumerate(METODOS):
            r=next(r for r in rows if r["metodo"]==met and r["criterio"]=="beta_fixo"
                   and r["inclusao"]==regs[j]["nome"] and r["dados"]=="FEM")
            ax.bar(m,r["energia_observavel_metrica_propria_pct"],color=CORES[m])
        ax.set_xticks(range(3),("Eucl","Frob","Frob-vol"))
        ax.set(title=regs[j]["nome"],ylabel="Energia observavel (%)")
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Projecoes: cada metodo em sua metrica propria (nao sao a mesma norma)")
    save(fig,"03_observabilidade_metricas_proprias.png")
    xyz,tet=meta["coordenadas"],meta["tetra"]
    # Escalas verdadeiramente comuns a todos os metodos, criterios e inclusoes.
    mmax=max(float(mag(X[:,j].reshape(-1,6)).max()) for j in range(3))
    smax=float(np.abs(X).max())
    for R in rec:
        mmax=max(mmax,float(mag(R.T.reshape(-1,len(tet),6)).max()))
        smax=max(smax,float(np.abs(R).max()))
    nm=SymLogNorm(linthresh=max(mmax*1e-4,1e-15),vmin=0,vmax=mmax,base=10)
    ns=SymLogNorm(linthresh=max(smax*1e-4,1e-15),vmin=-smax,vmax=smax,base=10)
    cutrows=[]
    for j,reg in enumerate(regs):
        truth=X[:,j].reshape(-1,6)
        cuts=[]
        for eixo,plano in ((2,"XY"),(1,"XZ"),(0,"YZ")):
            pos=float(reg["centro"][eixo])
            poly,ids,area=anterior.corte_p0(xyz,tet,eixo,pos)
            check(tests,f"{reg['nome']} {plano}: corte P0 valido",
                  len(ids)>0 and len(np.unique(ids))==len(ids)
                  and np.isfinite(area).all() and np.all(area>0)
                  and all(len(p) in (3,4) and np.isfinite(p).all() for p in poly))
            axis=[i for i in range(3) if i!=eixo]
            xr=(xyz[:,axis[0]].min(),xyz[:,axis[0]].max())
            yr=(xyz[:,axis[1]].min(),xyz[:,axis[1]].max())
            cuts.append((plano,pos,poly,ids,xr,yr,"xyz"[axis[0]]+" (mm)","xyz"[axis[1]]+" (mm)"))
            cutrows.append(dict(inclusao=reg["nome"],plano=plano,posicao_m=pos,
                                n_poligonos=len(ids),area_m2=area.sum()))
        for i,crit in enumerate(("beta_fixo","residuo_igual")):
            # FEM de cada metodo, verdade na primeira coluna
            fields=[truth]+[R[:,i*6+2*j+1].reshape(-1,6) for R in rec]
            fig,axes=plt.subplots(3,4,figsize=(14,10),layout="constrained")
            for l,(plano,pos,poly,ids,xr,yr,xl,yl) in enumerate(cuts):
                for m,(f,label) in enumerate(zip(fields,("Verdade",)+ROTULOS)):
                    ax=axes[l,m]
                    pc=anterior.plot_p0(ax,poly,mag(f[ids]),nm,"viridis",xr,yr,xl,yl)
                    ax.set_title(f"{plano} {1e3*pos:g} mm | {label}",fontsize=10)
            fig.colorbar(pc,ax=axes,shrink=.75,label="Magnitude de Frobenius (S/m)")
            fig.suptitle(f"{reg['nome']} | FEM | {crit} | h={h:g} S/m | escala symlog comum")
            save(fig,f"04_{reg['nome']}_{crit}_magnitude.png",True)
        # Componentes assinadas no plano XY, a beta fixo; outras informacoes
        # mantidas nos arquivos NPZ.
        fields=[truth]+[R[:,2*j+1].reshape(-1,6) for R in rec]
        plano,pos,poly,ids,xr,yr,xl,yl=cuts[0]
        fig,axes=plt.subplots(4,6,figsize=(16,10),layout="constrained")
        for m,(field,label) in enumerate(zip(fields,("Verdade",)+ROTULOS)):
            for q,comp in enumerate(COMP):
                ax=axes[m,q]
                pc=anterior.plot_p0(ax,poly,field[ids,q],ns,"coolwarm",xr,yr,xl,yl)
                ax.set_title(f"{label} | {comp}",fontsize=8)
        fig.colorbar(pc,ax=axes,shrink=.75,label="Perturbacao de condutividade (S/m)")
        fig.suptitle(f"{reg['nome']} | XY z={1e3*pos:g} mm | dados FEM | beta={ar:g}")
        save(fig,f"05_{reg['nome']}_componentes_XY.png")
    csv_save(pasta/"cortes.csv",cutrows)
    return count


def testes_unitarios():
    print("\nTESTES UNITARIOS")
    tests={}
    # Verificacao fisica da norma tensorial e da ponderacao de volume.
    vol=np.array([1.,4.,2.])
    W=pesos(vol);rng=np.random.default_rng(1215)
    X=rng.normal(size=(18,3))
    x=X[:,0].reshape(-1,6)
    check(tests,"Frobenius simetrico versus vetor ponderado",
          np.isclose(np.dot(W[1],x.ravel()**2),np.sum(tensores(x)**2)))
    check(tests,"Frobenius-volume versus soma de volumes",
          np.isclose(np.dot(W[2],x.ravel()**2),np.dot(vol/vol.mean(),mag(x)**2)))
    check(tests,"volumes uniformes: Frobenius-volume = Frobenius",
          np.array_equal(pesos(np.ones(3))[1],pesos(np.ones(3))[2]))
    # Problema de posto 5 com 18 parametros, 8 medidas. Solucao conhecida
    # por SVD direta pequena, dual e primal ponderadas.
    Q,_=np.linalg.qr(rng.normal(size=(8,5)))
    J=Q@rng.normal(size=(5,18))
    Y=np.repeat(J@X,2,axis=1)
    regs=[{"nome":n} for n in anterior.NOMES]
    alvo=None
    for q,nome in enumerate(METODOS):
        d=1/np.sqrt(W[q])
        U,s,_=np.linalg.svd(J*d,full_matrices=False);U=U[:,:5];s=s[:5]
        P=preparar(J,X,Y,W,q,U,s,Q,tests,"unitario "+nome)
        beta=.02;alpha=beta*s[0]
        if alvo is None:alvo=residuos(P,beta)
        beta_eq=beta_mesmo_residuo(P,alvo)
        check(tests,nome+": bissecao do residuo",np.allclose(residuos(P,beta_eq),alvo,rtol=1e-10,atol=1e-13))
        R,XP,YR,G=reconstruir(J,P,X,Y,(beta,beta_eq),tests)
        dual=(d*d)[:,None]*(J.T@np.linalg.solve((J*d)@(J*d).T+alpha**2*np.eye(8),Y))
        primal=np.linalg.solve(J.T@J+alpha**2*np.diag(W[q]),J.T@Y)
        check(tests,nome+": solucao ponderada versus primal e dual",
              rel(R[:,:6],dual)<1e-10 and rel(R[:,:6],primal)<1e-10)
        varredura(P,np.logspace(-5,-1,10),regs,tests)
    print(f"Testes unitarios e algebricos: {sum(tests.values())}/{len(tests)}")
    return tests


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasta-j",type=Path,default=PASTA_J)
    parser.add_argument("--pasta-espectral",type=Path,default=PASTA_ESPECTRAL)
    parser.add_argument("--pasta-linear",type=Path,default=PASTA_LINEAR)
    parser.add_argument("--pasta-1214",type=Path,default=None,
                        help="Pasta da reconstrucao anterior; por padrao deriva de h e beta.")
    parser.add_argument("--saida",type=Path,default=PASTA_RESULTADOS)
    parser.add_argument("--h",type=float,default=H)
    parser.add_argument("--alpha-rel",type=float,default=ALPHA_REL)
    parser.add_argument("--sem-graficos",action="store_true",help="Salva figuras sem abrir janelas.")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    t=perf_counter()
    print("="*72+"\nETAPA 12.15 - REGULARIZACAO FROBENIUS E FROBENIUS-VOLUME\n"+"="*72)
    tests=testes_unitarios()
    if args.self_test:return
    h,ar=args.h,args.alpha_rel
    if not np.isfinite(h) or h==0 or not np.isfinite(ar) or not (1e-6<=ar<=1e-1):
        raise ValueError("h deve ser nao nulo e beta deve pertencer a [1e-6,1e-1].")
    print("\nVALIDACAO DOS ARQUIVOS DAS ETAPAS ANTERIORES")
    meta,J,U,s,Q,regs,X,Y=anterior.carregar(args.pasta_j,args.pasta_espectral,args.pasta_linear,h,tests)
    W=pesos(meta["volumes"])
    check(tests,"pesos de regularizacao positivos e finitos",np.isfinite(W).all() and np.all(W>0))
    grid=np.unique(np.r_[ALPHAS_REL,ar])
    pasta=anterior.pasta_nova(args.saida/f"{args.pasta_j.name}_h{h:+g}_arel{ar:g}")
    allrows=[];allscan=[];scans=[];rec=[];alvo=None;spectra=[];comparou=False
    p14=args.pasta_1214 if args.pasta_1214 is not None else BASE/"inverso_linear_3D"/f"{args.pasta_j.name}_h{h:+g}_arel{ar:g}"
    for q,nome in enumerate(METODOS):
        print("\n"+"-"*72+f"\nMETODO: {nome}")
        d=1/np.sqrt(W[q])
        s,U,Sfull=carregar_espectro(args.pasta_espectral,nome,d,Q,tests)
        print(f"s1={s[0]:.9e} | s98/s1={s[-1]/s[0]:.9e} | alpha={ar*s[0]:.9e}")
        P=preparar(J,X,Y,W,q,U,s,Q,tests,nome,
                   (meta["normas_elementos"].ravel(),meta["normas_linhas"]) if q==0 else None,Sfull)
        if q==0:
            alvo=residuos(P,ar)
            b_eq=np.full(Y.shape[1],ar)
        else:
            b_eq=beta_mesmo_residuo(P,alvo)
        check(tests,nome+": residuo igual ao Original (todos os casos)",
              np.allclose(residuos(P,b_eq),alvo,rtol=1e-8,atol=1e-12))
        for j,b in enumerate(b_eq):
            print(f"  {desc(j,regs)}: beta equivalente={b:.7g}")
        if np.any((b_eq<grid[0])|(b_eq>grid[-1])):
            print("  AVISO: beta de residuo igual fora da varredura; calculado por bissecao.")
        sr,scan=varredura(P,grid,regs,tests);allscan.extend(sr);scans.append(scan)
        R,XP,YR,G=reconstruir(J,P,X,Y,(ar,b_eq),tests)
        if q==0:
            comparou=validar_anterior(p14,meta,regs,X,Y,R,XP,YR,h,ar,tests)
        rows=metricas(P,meta,regs,X,Y,R,XP,YR,(ar,b_eq),G,tests);allrows.extend(rows)
        salvar_campos(pasta,meta,regs,P,X,Y,R,XP,YR,(ar,b_eq),h)
        rec.append(R)
        spectra.append(s)
    csv_save(pasta/"metricas_comparacao.csv",allrows)
    csv_save(pasta/"varredura_alpha.csv",allscan)
    np.savez_compressed(pasta/"metadados_comparacao.npz",
        coordenadas=meta["coordenadas"],tetra=meta["tetra"],volumes=meta["volumes"],
        sigma_ref=meta["sigma"],componentes=np.array(COMP),pidx=meta["pidx"],ridx=meta["ridx"],
        padroes=meta["padroes"],z_contact=meta["z_contact"],h_S_m=h,
        beta_fixo=ar,metodos=np.array(METODOS),valores_singulares=np.stack(spectra),
        pesos=W,betas_varredura=grid,residuo_alvo_rel=alvo,
        comparou_1214=bool(comparou),origem_J=str(args.pasta_j.resolve()),
        origem_espectral=str(args.pasta_espectral.resolve()),origem_linearizacao=str(args.pasta_linear.resolve()))
    print("\nGERANDO FIGURAS...",flush=True)
    show=MOSTRAR_GRAFICOS and not args.sem_graficos
    nfig=figuras(meta,regs,X,grid,scans,allrows,rec,ar,h,pasta,tests,show)
    csv_save(pasta/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    csv_save(pasta/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),
        testes_total=len(tests),metodos=3,casos_por_metodo=6,alfas=len(grid),
        combinacoes_varredura=len(allscan),reconstrucoes_salvas=len(allrows),
        comparou_1214=bool(comparou),figuras=nfig,tempo_s=perf_counter()-t)])
    print("\n"+"="*72)
    print(f"TESTES: {sum(tests.values())}/{len(tests)}")
    print(f"Combinacoes da varredura: {len(allscan)} | reconstrucoes salvas: {len(allrows)} | figuras: {nfig}")
    print("Comparacao direta com os arquivos da Etapa 12.14:",comparou)
    print("Nenhuma nova SVD de J, montagem de J, fatoracao ou solucao FEM.")
    print("Tempo antes da exibicao (s):",perf_counter()-t)
    print("Resultados em:",pasta)
    print("="*72)
    if show:plt.show()
    plt.close("all")


if __name__=="__main__":
    main()
