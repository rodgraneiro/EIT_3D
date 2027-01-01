# -*- coding: utf-8 -*-
"""Etapa 12.16: Tikhonov anisotropico 3D, sensibilidade e regularizacao espacial.
Colocar ao lado de inverso_anisotropico_3D_tikhonov.py (Etapa 12.14).
Requer numpy, scipy, matplotlib. Sem FEM ou nova SVD da Jacobiana.
A regularizacao espacial usa apenas faces internas; nao impoe Dirichlet.
Todas as comparacoes usam a mesma metrica de erro F-volume e residuos iguais
ao Original em beta=0.001 (alem de beta fixo e varredura).
Ex.: python inverso_anisotropico_3D_espacial.py --sem-graficos
     python inverso_anisotropico_3D_espacial.py --self-test
"""
import argparse
import os
# Limitar threads por padrao evita saturacao de memoria; respeita configuracao externa.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, LogNorm

try:
    import inverso_anisotropico_3D_tikhonov as ant
except ModuleNotFoundError as exc:
    if exc.name != "inverso_anisotropico_3D_tikhonov":
        raise
    raise SystemExit("Coloque este script ao lado de inverso_anisotropico_3D_tikhonov.py.") from exc

BASE = Path(__file__).resolve().parent / "resultados_3D"
CASO = "Caso_C_z1"
H = .05
BETA = .001
P = 1.0
EPS = .05
LAMBDA = 1.
GRID = np.logspace(-6, -1, 21)
BLOCO = 3072
TOL = 1e-8
COMP = ant.COMP
F = ant.PESOS_F
check, rel, rms, mag = ant.check, ant.rel, ant.rms, ant.mag
csv_save, read_npz = ant.csv_save, ant.read_npz


def grafo(xyz, tet, ctr, tests, prefix=""):
    """Cada face interna aparece uma vez. L = D.T diag(A/d) D."""
    nt = len(tet)
    faces = np.sort(tet[:, [[0,1,2], [0,1,3], [0,2,3], [1,2,3]]].reshape(-1,3), axis=1)
    owners = np.repeat(np.arange(nt), 4)
    order = np.lexsort((faces[:,2],faces[:,1],faces[:,0]))
    faces, owners = faces[order], owners[order]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(faces,axis=0),axis=1))+1]
    count = np.diff(np.r_[starts,len(faces)])
    check(tests,prefix+"faces manifold (1 ou 2 proprietarios)",np.all((count==1)|(count==2)))
    ix = starts[count==2]
    a,b = owners[ix],owners[ix+1]
    t = xyz[faces[ix]]
    area = np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    dist = np.linalg.norm(ctr[a]-ctr[b],axis=1)
    check(tests,prefix+"geometria das faces internas",len(ix)>0 and np.all(a!=b)
          and np.all(np.isfinite(area)) and np.all(np.isfinite(dist))
          and np.all(area>0) and np.all(dist>0))
    w = area/dist
    D = sp.coo_matrix((np.tile([1.,-1.],len(w)),
        (np.repeat(np.arange(len(w)),2), np.column_stack((a,b)).ravel())),
        shape=(len(w),nt)).tocsr()
    Lraw = (D.T @ sp.diags(w) @ D).tocsr()
    scale = float(Lraw.diagonal().mean())
    L = Lraw/scale
    nc, labels = connected_components(L, directed=False)
    rng = np.random.default_rng(1216)
    x = rng.normal(size=nt)
    check(tests,prefix+"L simetrica, PSD e constante no nucleo",
          sp.linalg.norm(L-L.T)<TOL*sp.linalg.norm(L)
          and np.linalg.norm(L@np.ones(nt))<TOL*np.sqrt(nt)
          and np.isclose(x@(L@x),np.dot(w/scale,(x[a]-x[b])**2),rtol=TOL))
    check(tests,prefix+"contagem e conectividade das faces",4*nt==2*len(a)+np.count_nonzero(count==1)
          and nc==1)
    print(f"  Faces internas={len(a)} | externas={np.count_nonzero(count==1)} | componentes={nc}")
    return L,dict(e=a,f=b,area_m2=area,dist_m=dist,peso_A_d_m=w,
                  escala_L_m=scale,n_faces_externas=int(np.count_nonzero(count==1)))


def preparar_J(J,Q,sref,meta,X,Y,tests):
    """Jb=Q.T J/sref. Le J original por blocos; verifica integridade."""
    n=J.shape[1]; r=Q.shape[1]
    B=np.empty((r,n))
    norm_col=np.empty(n); norm_row=np.zeros(J.shape[0])
    leak=0.; total=0.; JX=np.zeros((J.shape[0],X.shape[1]))
    for a in range(0,n,BLOCO):
        sl=slice(a,min(a+BLOCO,n)); A=np.asarray(J[:,sl])
        if not np.isfinite(A).all(): raise ValueError("J nao finita")
        C=Q.T@A
        B[:,sl]=C/sref
        norm_col[sl]=np.linalg.norm(A,axis=0)
        norm_row+=np.sum(A*A,axis=1)
        leak+=np.sum((A-Q@C)**2); total+=np.sum(A*A)
        JX+=A@X[sl]
        if a%(20*BLOCO)==0: print(f"  J: {sl.stop}/{n} colunas",flush=True)
    check(tests,"normas de todas as linhas e colunas de J",
          rel(norm_col,meta["normas_elementos"].ravel())<TOL
          and rel(np.sqrt(norm_row),meta["normas_linhas"])<TOL)
    check(tests,"J no subespaco estrutural",np.sqrt(leak/total)<TOL)
    check(tests,"Jx verdadeiro reproduz dados lineares",rel(JX,Y[:,::2])<TOL)
    check(tests,"dados lineares e FEM no subespaco estrutural",
          np.max(np.linalg.norm(Y-Q@(Q.T@Y),axis=0)/np.linalg.norm(Y,axis=0))<TOL)
    return B


def sensibilidade(B,vol,p,eps):
    """Densidade RMS agregada na base tensorial ortonormal (Kelvin).
    g = sqrt(sum_q ||J_q||^2/F_q)/V_e. Usa B escalada: fator global
    cancela em g/gmax. Peso penaliza MAIS regioes de maior sensibilidade.
    Media ponderada por volume = 1; piso relativo evita peso nulo.
    """
    nt=len(vol)
    g=np.sqrt(np.sum(np.sum(B*B,axis=0).reshape(nt,6)/F,axis=1))/vol
    if not np.isfinite(g).all() or g.max()<=0: raise ValueError("Sensibilidade invalida")
    v=g/g.max()
    w=np.maximum(v,eps)**p
    w=w/np.average(w,weights=vol)
    return g,v,w


def metodos(vol, L, w, lam):
    mass=vol/vol.mean()
    # W = K (por elementos) tensor F (6 componentes), na ordem elemento-componente.
    # K=diag(massa*compensacao)+lambda*L, com L normalizada.
    return [
        ("Original",sp.diags(np.ones(len(vol)),format="csc"),np.ones(6),0.),
        ("Frobenius",sp.diags(np.ones(len(vol)),format="csc"),F,0.),
        ("Frobenius_volume",sp.diags(mass,format="csc"),F,0.),
        ("Sensibilidade",sp.diags(mass*w,format="csc"),F,0.),
        ("Espacial",(sp.diags(mass)+lam*L).tocsc(),F,lam),
        ("Combinada",(sp.diags(mass*w)+lam*L).tocsc(),F,lam)]


def preparar(B,K,f,lam,tests,nome):
    """Z=W^-1 B.T, H=B Z. W nunca montada em ordem 6*nt.
    Uma fatoracao escalar de K para seis componentes e r RHS cada.
    B=Q.T J/sref. H de ordem r; espectro pela decomposicao simetrica.
    """
    r,n=B.shape; nt=n//6
    Z=np.empty((n,r))
    solver=splu(K) if lam>0 else None
    diag=K.diagonal()
    check(tests,nome+": diagonal positiva e simetria K",
          np.all(diag>0) and np.isfinite(K.data).all() and
          sp.linalg.norm(K-K.T)<=TOL*sp.linalg.norm(K))
    if solver is not None: print(f"  LU K: nnz L+U={solver.L.nnz+solver.U.nnz}",flush=True)
    err=0.
    for q in range(6):
        rhs=np.ascontiguousarray(B[:,q::6].T/f[q])
        if solver is not None:
            z=np.empty_like(rhs)
            for start in range(0,r,12):
                sl=slice(start,min(start+12,r))
                z[:,sl]=solver.solve(rhs[:,sl])
        else:
            z=rhs/diag[:,None]
        Z[q::6,:]=z
        err=max(err,rel(K@z,rhs))
        print(f"  {COMP[q]}: erro solucao K={rel(K@z,rhs):.3e}",flush=True)
    check(tests,nome+": WZ=B.T",err<TOL)
    A=B@Z
    check(tests,nome+": simetria Gram dual",rel(A,A.T)<TOL)
    H=(A+A.T)/2
    eig,U=np.linalg.eigh(H)
    eig=eig[::-1]; U=U[:,::-1]
    check(tests,nome+": Gram positivo no subespaco estrutural", np.all(eig>0)
          and np.isfinite(eig).all() and rel((U*eig)@U.T,H)<TOL)
    print(f"  s1 normalizado={np.sqrt(eig[0]):.8g} | s_min/s1={np.sqrt(eig[-1]/eig[0]):.8g}")
    return Z,eig,U


def coef(eig,U,Y,beta):
    """Coeficiente dual em base Q, Y ja dividido por sref."""
    beta=np.broadcast_to(beta,(Y.shape[1],))
    return U@((U.T@Y)/(eig[:,None]+eig[0]*beta[None,:]**2))


def residuo(eig,U,Y,perp,normy,beta):
    beta=np.broadcast_to(beta,(Y.shape[1],))
    a=eig[0]*beta**2
    R=(U.T@Y)*a[None,:]/(eig[:,None]+a[None,:])
    return np.sqrt(np.sum(R*R,axis=0)+perp**2)/normy


def equiparar(eig,U,Y,perp,normy,target):
    lo=np.full(Y.shape[1],1e-12); hi=np.full(Y.shape[1],1e4)
    if np.any(residuo(eig,U,Y,perp,normy,lo)>target) or np.any(residuo(eig,U,Y,perp,normy,hi)<target):
        raise ValueError("Residuo alvo fora da faixa atingivel")
    for _ in range(85):
        mid=np.sqrt(lo*hi)
        small=residuo(eig,U,Y,perp,normy,mid)<target
        lo=np.where(small,mid,lo); hi=np.where(small,hi,mid)
    return np.sqrt(lo*hi)


def quadratica(Z,X,vol):
    """Metricas comuns para varredura sem campos completos para cada beta."""
    w=(vol[:,None]/vol.mean()*F).ravel()
    N=np.sum(w[:,None]*X**2,axis=0)
    M=np.zeros((Z.shape[1],Z.shape[1])); T=np.zeros((Z.shape[1],X.shape[1]))
    for a in range(0,len(w),BLOCO):
        sl=slice(a,min(a+BLOCO,len(w))); z=Z[sl]
        M+=z.T@(w[sl,None]*z)
        T+=z.T@(w[sl,None]*X[sl])
    return M,T,N


def erro_reduzido(C,M,T,N):
    T=np.repeat(T,2,axis=1); N=np.repeat(N,2)
    e=(np.sum(C*(M@C),axis=0)-2*np.sum(C*T,axis=0)+N)/N
    if np.min(e)<-1e-9: raise ValueError("Erro quadratico negativo")
    return 100*np.sqrt(np.maximum(e,0))


def Wx(K,f,X):
    out=np.empty_like(X)
    for q in range(6):out[q::6]=f[q]*(K@X[q::6])
    return out


def metricas(nome,crit,beta,s1,sol,pred,truth,Y,meta,regs,K,f,grad):
    vol,ctr,sig=meta["volumes"],meta["centroides"],meta["sigma"]
    rows=[]
    for j in range(Y.shape[1]):
        x=truth[:,j//2].reshape(-1,6); v=sol[:,j].reshape(-1,6)
        reg=regs[j//2]; E=vol*mag(v)**2; Ex=vol*mag(x)**2
        ev=np.linalg.eigvalsh(ant.tensores(sig+v))
        nv=np.dot(v.ravel(),Wx(K,f,sol[:,j:j+1]).ravel())
        center=np.average(ctr,axis=0,weights=E) if E.sum()>0 else np.full(3,np.nan)
        rows.append(dict(metodo=nome,criterio=crit,inclusao=reg["nome"],
            dados=("linear","FEM")[j%2],beta=float(beta[j]),alpha_V_por_S_m=float(beta[j]*s1),
            erro_medidas_pct=100*rel(pred[:,j],Y[:,j]),
            RMS_residuo_uV=1e6*rms(pred[:,j]-Y[:,j]),
            erro_Eucl_pct=100*rel(v,x),
            erro_F_vol_pct=100*np.sqrt(np.dot(vol,mag(v-x)**2)/Ex.sum()),
            energia_rec_na_inclusao_F_vol_pct=100*E[reg["ids"]].sum()/E.sum(),
            ganho_contraste_F_vol=np.sum(vol[:,None]*F*v*x)/Ex.sum(),
            distancia_centro_energia_mm=1e3*np.linalg.norm(center-reg["centro"]),
            seminorma_espacial_normalizada_S_m=0., # preenchida com L comum posteriormente
            norma_penalizada_S_m=np.sqrt(max(nv,0)),
            max_magnitude_rec_S_m=mag(v).max(),
            autovalor_min_S_m=ev.min(),n_elementos_nao_SPD=int(np.count_nonzero(ev[:,0]<=0)),
            SPD=bool(ev.min()>0),residuo_equacoes_normais_rel=grad[j]))
    return rows


def resolver_metodo(nome,K,f,lam,B,Q,sref,X,Y,meta,regs,L,grid,ar,target,tests):
    Z,eig,U=preparar(B,K,f,lam,tests,nome)
    Yn=Y/sref; Yr=Q.T@Yn; perp=np.linalg.norm(Yn-Q@Yr,axis=0)
    normy=np.linalg.norm(Yn,axis=0)
    if target is None: target=residuo(eig,U,Yr,perp,normy,ar)
    beq=equiparar(eig,U,Yr,perp,normy,target)
    check(tests,nome+": residuos equivalentes",np.allclose(residuo(eig,U,Yr,perp,normy,beq),target,rtol=TOL,atol=1e-12))
    M,T,N=quadratica(Z,X,meta["volumes"])
    scans=[]; old=None; oldpen=None
    for beta in grid:
        C=coef(eig,U,Yr,beta); er=erro_reduzido(C,M,T,N)
        rs=residuo(eig,U,Yr,perp,normy,beta)
        if old is not None and np.any(rs<old-1e-12): raise ValueError("Residuo nao monotono")
        pen=np.sum(eig[:,None]*(U.T@C)**2,axis=0)
        if oldpen is not None and np.any(pen>oldpen+1e-12*np.maximum(oldpen,1.)):
            raise ValueError("Norma penalizada nao monotona")
        old=rs; oldpen=pen
        for j in range(Y.shape[1]):
            scans.append(dict(metodo=nome,inclusao=regs[j//2]["nome"],
                dados=("linear","FEM")[j%2],beta=beta,erro_medidas_pct=100*rs[j],erro_F_vol_pct=er[j],norma_penalizada_S_m=np.sqrt(pen[j])))
    check(tests,nome+": trade-off residuo cresce e norma penalizada diminui",True)
    sols={}; rows=[]
    for crit,betas in (("beta_fixo",np.full(Y.shape[1],ar)),("residuo_igual",beq)):
        C=coef(eig,U,Yr,betas); sol=Z@C
        pred=Q@(B@sol)*sref
        G=B.T@(B@sol-Yr)+Wx(K,f,sol)*(eig[0]*betas**2)
        grad=np.linalg.norm(G,axis=0)/np.linalg.norm(B.T@Yr,axis=0)
        check(tests,nome+" "+crit+": equacoes normais",np.max(grad)<TOL)
        check(tests,nome+" "+crit+": residuo predito versus direto",
              np.allclose(np.linalg.norm(pred-Y,axis=0)/np.linalg.norm(Y,axis=0),
                          residuo(eig,U,Yr,perp,normy,betas),rtol=1e-6,atol=1e-11))
        rr=metricas(nome,crit,betas,sref*np.sqrt(eig[0]),sol,pred,X,Y,meta,regs,K,f,grad)
        check(tests,nome+" "+crit+": erro F-vol reduzido versus direto",
              np.allclose([r["erro_F_vol_pct"] for r in rr],erro_reduzido(C,M,T,N),rtol=TOL,atol=1e-8))
        for j,row in enumerate(rr):
            t=sol[:,j].reshape(-1,6)
            row["seminorma_espacial_normalizada_S_m"]=np.sqrt(max(0.,np.sum(F*t*(L@t))))
            print(f"  {crit:13s} {row['inclusao']:15s} {row['dados']:6s} beta={betas[j]:.5g} | "
                  f"res={row['erro_medidas_pct']:.5g}% | F-vol={row['erro_F_vol_pct']:.5g}% | "
                  f"energia int.={row['energia_rec_na_inclusao_F_vol_pct']:.5g}% | SPD={row['SPD']}",flush=True)
        check(tests,nome+" "+crit+": metricas finitas",
              all(all(np.isfinite(v) for v in r.values() if isinstance(v,(float,np.floating))) for r in rr))
        sols[crit]=(sol,pred,betas); rows+=rr
    return sols,rows,scans,target,sref*np.sqrt(eig)


def comparar_1215(p,meta,regs,X,Y,nome,sols,ar,h,tests):
    if not p.is_dir(): return False
    M=read_npz(p/"metadados_comparacao.npz")
    check(tests,nome+": mesma referencia da Etapa 12.15",
          ant.validar_csv(p/"testes.csv") and np.isclose(float(M["h_S_m"]),h)
          and np.isclose(float(M["beta_fixo"]),ar)
          and all(np.array_equal(M[k],meta[k]) for k in ("coordenadas","tetra","volumes","componentes","pidx","ridx","padroes","z_contact"))
          and np.array_equal(M["sigma_ref"],meta["sigma"]))
    err=0.
    for i,reg in enumerate(regs):
        d=read_npz(p/nome/f"{reg['nome']}_reconstrucao.npz")
        for crit,(sol,pred,betas) in sols.items():
            for k,typ in enumerate(("linear","FEM")):
                j=2*i+k
                check(tests,f"{nome} {crit} {reg['nome']} {typ}: dados 12.15",
                      rel(Y[:,j],d["delta_d_"+typ])<TOL)
                err=max(err,rel(sol[:,j],d[f"delta_sigma_{crit}_{typ}"].ravel()))
    print(f"  Erro maximo vs Etapa 12.15: {err:.3e}")
    check(tests,nome+": reproduz campos da Etapa 12.15",err<2e-5)
    return True


def salvar(p,nome,sols,regs,X,Y,meta,s):
    d=p/nome; d.mkdir()
    np.savez_compressed(d/"espectro_dual.npz",s=s)
    for i,reg in enumerate(regs):
        out=dict(componentes=np.array(COMP),elementos_python=reg["ids"],
                 centro_m=reg["centro"],raio_m=reg["raio"],
                 delta_sigma_real=X[:,i].reshape(-1,6))
        for crit,(sol,pred,betas) in sols.items():
            for k,typ in enumerate(("linear","FEM")):
                j=2*i+k
                v=sol[:,j].reshape(-1,6)
                out[f"delta_sigma_{crit}_{typ}"]=v
                out[f"sigma_{crit}_{typ}"]=meta["sigma"]+v
                out[f"delta_d_rec_{crit}_{typ}"]=pred[:,j]
                out[f"delta_d_{typ}"]=Y[:,j]
                out[f"beta_{crit}_{typ}"]=betas[j]
        np.savez_compressed(d/f"{reg['nome']}_reconstrucao.npz",**out)


def figuras(p,meta,X,regs,names,fields,rows,scans,relative,w,show,tests):
    count=0
    labels=["Eucl","Frob","Frob-vol","Sens","Espacial","Combinada"]
    def save(fig,name,keep=False):
        nonlocal count
        fig.savefig(p/name,dpi=135,bbox_inches="tight");count+=1
        if not(show and keep):plt.close(fig)
    keys=("erro_medidas_pct","erro_F_vol_pct","energia_rec_na_inclusao_F_vol_pct",
          "distancia_centro_energia_mm","ganho_contraste_F_vol","seminorma_espacial_normalizada_S_m")
    titles=("Residuo (%)","Erro F-volume (%)","Concentracao (%)","Distancia centro (mm)",
            "Ganho de contraste","Seminorma espacial normalizada")
    for crit in ("beta_fixo","residuo_igual"):
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
        for m,nome in enumerate(names):
            rr=[next(r for r in rows if r["metodo"]==nome and r["criterio"]==crit
                    and r["inclusao"]==reg["nome"] and r["dados"]=="FEM") for reg in regs]
            for ax,key,title in zip(axes.flat,keys,titles):
                ax.bar(np.arange(3)+(m-2.5)*.13,[r[key] for r in rr],.13,label=labels[m])
                ax.set_xticks(range(3),("P1","P2","P3"));ax.set_title(title);ax.grid(axis="y",alpha=.2)
        axes[0,0].legend(fontsize=8);fig.suptitle("Dados FEM | "+crit)
        save(fig,f"01_comparacao_{crit}.png",True)
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout="constrained")
    for j,reg in enumerate(regs):
        for m,nome in enumerate(names):
            rr=[r for r in scans if r["metodo"]==nome and r["inclusao"]==reg["nome"] and r["dados"]=="FEM"]
            for ax,key in zip(axes[j],keys[:2]):
                ax.semilogx([r["beta"] for r in rr],[r[key] for r in rr],label=labels[m])
                ax.grid(True,which="both",alpha=.2);ax.set_xlabel("alpha/s1")
        axes[j,0].set_yscale("log")
        axes[j,0].set_title(reg["nome"]+" | residuo (%)")
        axes[j,1].set_title(reg["nome"]+" | erro F-volume (%)")
    axes[0,0].legend(fontsize=8);save(fig,"02_varredura_FEM.png",True)
    xyz,tet=meta["coordenadas"],meta["tetra"]
    maxmag=max([float(mag(X.T.reshape(-1,6)).max())]+[float(mag(v.reshape(-1,6)).max()) for v in fields.values()])
    norm=SymLogNorm(linthresh=maxmag*1e-4,vmin=0,vmax=maxmag)
    cutrows=[]
    for j,reg in enumerate(regs):
        cuts=[]
        for eixo,plane in ((2,"XY"),(1,"XZ"),(0,"YZ")):
            pos=reg["centro"][eixo]; poly,ids,area=ant.corte_p0(xyz,tet,eixo,pos)
            check(tests,reg["nome"]+" "+plane+": corte P0",len(ids)>0 and len(np.unique(ids))==len(ids)
                  and np.isfinite(area).all() and np.all(area>0))
            ab=[i for i in range(3) if i!=eixo]
            xr=(xyz[:,ab[0]].min(),xyz[:,ab[0]].max());yr=(xyz[:,ab[1]].min(),xyz[:,ab[1]].max())
            cuts.append((plane,pos,poly,ids,xr,yr,"xyz"[ab[0]]+" (mm)","xyz"[ab[1]]+" (mm)"))
            cutrows.append(dict(inclusao=reg["nome"],plano=plane,posicao_m=pos,area_m2=area.sum(),n_poligonos=len(ids)))
        for crit in ("beta_fixo","residuo_igual"):
            if crit!="residuo_igual": continue # campos de ambos criterios nos NPZ
            ff=[X[:,j].reshape(-1,6)]+[fields[(n,crit)][j] for n in names]
            fig,axes=plt.subplots(3,7,figsize=(22,10),layout="constrained")
            for l,(plane,pos,poly,ids,xr,yr,xl,yl) in enumerate(cuts):
                for m,(v,lab) in enumerate(zip(ff,["Verdade"]+labels)):
                    ax=axes[l,m]
                    pc=ant.plot_p0(ax,poly,mag(v[ids]),norm,"viridis",xr,yr,xl,yl)
                    ax.set_title(f"{plane} {pos*1e3:g}mm | {lab}",fontsize=9)
            fig.colorbar(pc,ax=axes,shrink=.7,label="Magnitude Frobenius (S/m)")
            fig.suptitle(reg["nome"]+" | FEM | residuo igual | escala comum")
            save(fig,f"03_{reg['nome']}_residuo_igual.png",False)
        if j==0:
            fig,axes=plt.subplots(3,2,figsize=(9,11),layout="constrained")
            for l,(plane,pos,poly,ids,xr,yr,xl,yl) in enumerate(cuts):
                for m,(v,label) in enumerate(((relative,"g/gmax"),(w,"Peso de penalizacao"))):
                    lower=max(float(np.min(v[v>0])),1e-12); upper=float(max(v.max(),lower*1.01))
                    pc=ant.plot_p0(axes[l,m],poly,np.maximum(v[ids],lower),LogNorm(lower,upper),"viridis",xr,yr,xl,yl)
                    axes[l,m].set_title(plane+" | "+label);fig.colorbar(pc,ax=axes[l,m],shrink=.75)
            save(fig,"04_sensibilidade_e_pesos.png",False)
    csv_save(p/"cortes.csv",cutrows)
    return count


def self_test():
    tests={}; print("\nTESTES UNITARIOS")
    xyz=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],float)
    tet=np.array([[0,1,2,3],[0,1,2,4]])
    ctr=xyz[tet].mean(axis=1);vol=np.array([1/6,1/6])
    L,edges=grafo(xyz,tet,ctr,tests,"unitario ")
    check(tests,"face area 1/2 e distancia 1/2",np.allclose(edges["area_m2"],.5) and np.allclose(edges["dist_m"],.5))
    check(tests,"L normalizada analitica",np.allclose(L.toarray(),[[1,-1],[-1,1]]))
    rng=np.random.default_rng(1216); Q,_=np.linalg.qr(rng.normal(size=(8,5)))
    B=rng.normal(size=(5,12)); truth=rng.normal(size=(12,3)); Yr=np.repeat(B@truth,2,axis=1)
    g,v,w=sensibilidade(B,vol,1,.05)
    check(tests,"peso sensibilidade normalizado e escala invariante",np.isclose(np.average(w,weights=vol),1)
          and np.allclose(w,sensibilidade(3*B,vol,1,.05)[2]))
    check(tests,"p=0 equivale a massa sem compensacao",np.allclose(sensibilidade(B,vol,0,.05)[2],1))
    # Base tensorial ortonormal: invariancia por rotacao das coordenadas.
    O,_=np.linalg.qr(rng.normal(size=(3,3))); basis=ant.tensores(np.eye(6)/np.sqrt(F)[:,None])
    Rot=np.einsum("ij,qjk,lk->qil",O,basis,O)
    T=np.einsum("qij,pij->qp",basis,Rot)
    Br=(B.reshape(5,2,6)/np.sqrt(F))@T*np.sqrt(F)
    check(tests,"sensibilidade Kelvin invariante por rotacao",np.allclose(sensibilidade(Br.reshape(5,12),vol,1,.05)[0],g))
    Y=Q@Yr; perp=np.zeros(6); normy=np.linalg.norm(Y,axis=0); target=None
    for nome,K,f,lam in metodos(vol,L,w,1):
        Z,eig,U=preparar(B,K,f,lam,tests,"unitario "+nome)
        W=np.kron(K.toarray(),np.diag(f)); beta=.02; a=eig[0]*beta**2
        C=coef(eig,U,Yr,beta); sol=Z@C
        primal=np.linalg.solve(B.T@B+a*W,B.T@Yr)
        check(tests,nome+": primal versus dual",rel(sol,primal)<1e-9)
        check(tests,nome+": SPD W",np.linalg.eigvalsh(W).min()>0)
        rr=residuo(eig,U,Yr,perp,normy,beta)
        check(tests,nome+": residuo direto",np.allclose(rr,np.linalg.norm(B@sol-Yr,axis=0)/normy,rtol=TOL))
        if target is None:target=rr
        eq=equiparar(eig,U,Yr,perp,normy,target)
        check(tests,nome+": residuo equivalente",np.allclose(residuo(eig,U,Yr,perp,normy,eq),target,rtol=TOL))
        M,T,N=quadratica(Z,truth,vol)
        den=np.repeat(np.sum(np.tile(F,2)[:,None]*truth**2,axis=0),2)
        direct=100*np.sqrt(np.sum(np.tile(F,2)[:,None]*(sol-np.repeat(truth,2,axis=1))**2,axis=0)/den)
        check(tests,nome+": erro reduzido",np.allclose(erro_reduzido(C,M,T,N),direct,rtol=TOL))
    print(f"Testes unitarios: {sum(tests.values())}/{len(tests)}")
    return tests


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasta-j",type=Path,default=BASE/"jacobiana_3D"/CASO)
    parser.add_argument("--pasta-espectral",type=Path,default=BASE/"espectral_J_3D"/CASO)
    parser.add_argument("--pasta-linear",type=Path,default=BASE/"linearizacao_3D"/CASO)
    parser.add_argument("--pasta-1215",type=Path,default=None)
    parser.add_argument("--saida",type=Path,default=BASE/"inverso_espacial_3D")
    parser.add_argument("--h",type=float,default=H)
    parser.add_argument("--alpha-rel",type=float,default=BETA)
    parser.add_argument("--p",type=float,default=P,help="Expoente da compensacao")
    parser.add_argument("--piso",type=float,default=EPS)
    parser.add_argument("--lambda-esp",type=float,default=LAMBDA)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--sem-graficos",action="store_true")
    args=parser.parse_args();t=perf_counter()
    print("="*72+"\nETAPA 12.16 - REGULARIZACAO ESPACIAL E SENSIBILIDADE\n"+"="*72)
    tests=self_test()
    if args.self_test:return
    if not all(np.isfinite(v) for v in (args.h,args.alpha_rel,args.p,args.piso,args.lambda_esp)) or not (
        args.h!=0 and 1e-6<=args.alpha_rel<=.1 and 0<=args.p<=2 and 0<args.piso<=1 and args.lambda_esp>=0):
        raise ValueError("Parametros fora da faixa: h != 0, beta [1e-6,.1], p [0,2], piso (0,1], lambda>=0.")
    print("\nVALIDACAO DOS ARQUIVOS")
    meta,J,U,s,Q,regs,X,Y=ant.carregar(args.pasta_j,args.pasta_espectral,args.pasta_linear,args.h,tests)
    print("\nGRAFO TETRAEDRICO")
    L,edges=grafo(meta["coordenadas"],meta["tetra"],meta["centroides"],tests)
    print("\nCOMPRESSAO DA JACOBIANA NO ESPACO DE MEDIDAS")
    B=preparar_J(J,Q,s[0],meta,X,Y,tests)
    vol=meta["volumes"];g,v,w=sensibilidade(B,vol,args.p,args.piso)
    check(tests,"pesos sensibilidade finitos positivos normalizados",np.isfinite(w).all() and np.all(w>0)
          and np.isclose(np.average(w,weights=vol),1))
    print(f"Peso min/max: {w.min():.6g}/{w.max():.6g} | piso atingido: {100*np.mean(v<args.piso):.3f}% dos elementos")
    grid=np.unique(np.r_[GRID,args.alpha_rel])
    tag=f"{args.pasta_j.name}_h{args.h:+g}_arel{args.alpha_rel:g}_p{args.p:g}_piso{args.piso:g}_lambda{args.lambda_esp:g}"
    out=ant.pasta_nova(args.saida/tag)
    sp.save_npz(out/"L_espacial_normalizada.npz",L)
    np.savez_compressed(out/"grafo_e_pesos.npz",**edges,sensibilidade_densidade=g*s[0],unidades_densidade="V/(S/m)/m^3",
        sensibilidade_relativa=v,peso_sensibilidade=w,volume_relativo=vol/vol.mean())
    p15=args.pasta_1215 or BASE/"inverso_frobenius_3D"/f"{args.pasta_j.name}_h{args.h:+g}_arel{args.alpha_rel:g}"
    if not p15.is_dir():print("AVISO: arquivos da Etapa 12.15 indisponiveis; comparacao direta omitida.")
    target=None; allrows=[];allscan=[];fields={};names=[];comparou=[];spectra=[]
    for nome,K,f,lam in metodos(vol,L,w,args.lambda_esp):
        print("\n"+"-"*72+"\nMETODO: "+nome,flush=True)
        sols,rr,sc,target,ss=resolver_metodo(nome,K,f,lam,B,Q,s[0],X,Y,meta,regs,L,grid,args.alpha_rel,target,tests)
        if nome=="Original":
            check(tests,"espectro Original reproduz Etapa 12.11",rel(ss,s)<TOL
                  and np.max(np.abs(ss/s-1))<2e-5)
        if nome in ("Original","Frobenius","Frobenius_volume"):
            comparou.append(comparar_1215(p15,meta,regs,X,Y,nome,sols,args.alpha_rel,args.h,tests))
        # Validacao adicional com J original, nao somente com B.
        for crit,(sol,pred,betas) in sols.items():
            predJ=np.zeros_like(pred)
            for a in range(0,J.shape[1],BLOCO):
                sl=slice(a,min(a+BLOCO,J.shape[1]));predJ+=J[:,sl]@sol[sl]
            check(tests,nome+" "+crit+": predicao J original",rel(predJ,pred)<TOL)
            fields[(nome,crit)]=sol[:,1::2].T.reshape(len(regs),len(vol),6).copy()
        salvar(out,nome,sols,regs,X,Y,meta,ss)
        names.append(nome);spectra.append(ss);allrows+=rr;allscan+=sc
        del sols
    csv_save(out/"metricas_comparacao.csv",allrows);csv_save(out/"varredura_alpha.csv",allscan)
    np.savez_compressed(out/"metadados_comparacao.npz",
        coordenadas=meta["coordenadas"],tetra=meta["tetra"],volumes=vol,centroides=meta["centroides"],
        sigma_ref=meta["sigma"],componentes=np.array(COMP),pidx=meta["pidx"],ridx=meta["ridx"],
        padroes=meta["padroes"],z_contact=meta["z_contact"],h_S_m=args.h,beta_fixo=args.alpha_rel,
        p=args.p,piso=args.piso,lambda_esp=args.lambda_esp,metodos=np.array(names),
        valores_singulares=np.stack(spectra),betas_varredura=grid,residuo_alvo_rel=target,
        comparou_1215=bool(all(comparou)),origem_J=str(args.pasta_j.resolve()),
        origem_espectral=str(args.pasta_espectral.resolve()),origem_linearizacao=str(args.pasta_linear.resolve()))
    print("\nGERANDO FIGURAS")
    nfig=figuras(out,meta,X,regs,names,fields,allrows,allscan,v,w,not args.sem_graficos,tests)
    csv_save(out/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    csv_save(out/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),testes_total=len(tests),
        metodos=len(names),combinacoes_varredura=len(allscan),reconstrucoes_salvas=len(allrows),
        figuras=nfig,comparou_1215=bool(all(comparou)),tempo_s=perf_counter()-t)])
    print("="*72+f"\nTESTES: {sum(tests.values())}/{len(tests)}")
    print(f"Combinacoes: {len(allscan)} | reconstrucoes: {len(allrows)} | figuras: {nfig}")
    print("Reproducao Etapa 12.15:",all(comparou))
    print("Sem nova SVD de J ou solucao FEM. Fatoracoes apenas do grafo espacial.")
    print(f"Tempo antes da exibicao (s): {perf_counter()-t:.3f}\nResultados em: {out}\n"+"="*72)
    if not args.sem_graficos:plt.show()
    plt.close("all")


if __name__=="__main__":main()
