# -*- coding: utf-8 -*-
"""Etapa 12.19 - Validacao independente em novos casos sinteticos 3D.
Mantem a malha, J e regularizadores de referencia; nao reotimiza p/piso/lambda.
Calcula dados FEM genuinos por montagem vetorizada P1 + Hua na malha original.
Requer numpy, scipy, matplotlib e meshio (ja usado pelo projeto).
Colocar junto aos scripts 12.14, 12.16, 12.17-r2 e 12.18.
Executar --self-test (sem meshio), --rapido ou sem argumentos.
--sem-graficos salva as figuras, mas nao abre janelas.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
try:
    import inverso_anisotropico_3D_ruido as ru
except ModuleNotFoundError as exc:
    raise SystemExit("Coloque o script ao lado das etapas 12.14, 12.16, 12.17-r2 e 12.18: "+str(exc)) from exc

opt,esp,ant=ru.opt,ru.esp,ru.ant
F,TOL=esp.F,esp.TOL
check,rel,rms=esp.check,esp.rel,esp.rms
BASE,CASO,P17=ru.BASE,ru.CASO,ru.P17
MALHA=Path(__file__).resolve().parent/"cilindro_3D_16eletrodos.msh"
BETA,TAU,SEED,NREP=.001,1.05,1219,10
NAMES=("Original","Combinada_1216","Selecionada_1217","Alternativa_lambda1")
ERR,CON,DIST,GAIN=ru.ERR,ru.CON,ru.DIST,ru.GAIN


def vetor(S):
    return np.asarray(S)[..., (0,0,0,1,1,2), (0,1,2,1,2,2)]


def direcoes():
    D={q:np.eye(6)[i]/np.sqrt(F[i]) for i,q in enumerate(esp.COMP)}
    for name,v in (("R1",[1,1,1]),("R2",[1,-1,1])):
        n=np.asarray(v,float);n/=np.linalg.norm(n)
        D[name]=vetor(np.outer(n,n))
    D["Iso"]=vetor(np.eye(3)/np.sqrt(3))
    return D


def regiao(meta,nome,c_mm,r_mm):
    c=np.array(c_mm,float)*1e-3; r=r_mm*1e-3
    ids=np.flatnonzero(np.linalg.norm(meta["centroides"]-c,axis=1)<=r)
    if len(ids)==0:raise ValueError(f"{nome}: inclusao vazia")
    return dict(nome=nome,centro=c,raio=r,ids=ids)


def cria_casos(meta,oldregs,rapido,tests):
    D=direcoes();vol=meta["volumes"];xyz=meta["coordenadas"]
    # Cilindro de raio 50 mm, altura 100 mm, centrado em x=y=0.
    check(tests,"geometria nominal do cilindro",
          np.allclose(xyz.min(axis=0),[-.05,-.05,0],atol=1e-4,rtol=0)
          and np.allclose(xyz.max(axis=0),[.05,.05,.1],atol=1e-4,rtol=0))
    loc=[("V1_interna",(-15,20,50),8),("V2_periferica",(-34,0,50),9),
         ("V3_inferior",(-24,-12,22),8),("V4_superior",(-15,-22,77),12),
         ("V1_maior",(-15,20,50),12)]
    regs={n:regiao(meta,n,c,r) for n,c,r in loc}
    antigos=np.unique(np.concatenate([r["ids"] for r in oldregs]))
    for n,r in regs.items():
        c=r["centro"];rad=r["raio"]
        check(tests,n+": esfera interna e suporte independente dos 3 casos de treino",
              np.linalg.norm(c[:2])+rad<.05 and c[2]-rad>0 and c[2]+rad<.1
              and not np.intersect1d(r["ids"],antigos).size
              and all(np.linalg.norm(c-o["centro"])>rad+o["raio"] for o in oldregs))
        print(f"  {n}: {len(r['ids'])} tetraedros | V={vol[r['ids']].sum()*1e9:.3f} mm3")
    check(tests,"comparacao de volume com centro fixo",
          np.all(np.isin(regs["V1_interna"]["ids"],regs["V1_maior"]["ids"]))
          and vol[regs["V1_maior"]["ids"]].sum()>vol[regs["V1_interna"]["ids"]].sum())
    cases=[]
    def add(n,d,h,family,noise=False):
        r=regs[n]; ident=f"{n}_{d}_h{h:+g}"
        cases.append(dict(id=ident,reg=r,direcao=d,dir=D[d],h=h,familia=family,ruido=noise))
    if rapido:
        # Verificacao real abreviada: duas regioes, dois sinais, duas direcoes.
        for n in ("V1_interna","V3_inferior"):
            for d in ("Sxz","R1"):
                for h in (-.05,.05):add(n,d,h,"principal",True)
    else:
        for n,_,_ in loc[:4]:
            for d in D:
                for h in (-.05,.05):add(n,d,h,"principal",d in ("Sxz","R1"))
            for h in (-.2,.2):add(n,"R1",h,"contraste")
        for h in (-.05,.05):add("V1_maior","R1",h,"volume")
    check(tests,"casos definidos antes dos dados, sem duplicidade",
          len(set(c["id"] for c in cases))==len(cases) and len(cases)==(8 if rapido else 82)
          and sum(c["ruido"] for c in cases)==(8 if rapido else 16))
    return cases


def campo(meta,c):
    X=np.zeros_like(meta["sigma"]);X[c["reg"]["ids"]]=c["h"]*c["dir"]
    return X


def assemble(top,k,N):
    row=np.repeat(top,4,axis=1).ravel()
    col=np.tile(top,(1,4)).ravel()
    A=sp.coo_matrix((k.ravel(),(row,col)),shape=(N,N)).tocsc()
    A.sum_duplicates();A.eliminate_zeros()
    return A


def geometria(xyz,tet):
    T=xyz[tet];A=T[:,1:]-T[:,:1]
    V=np.abs(np.linalg.det(A))/6
    inv=np.linalg.inv(A)
    G=np.concatenate((-inv.sum(axis=2,keepdims=True),inv),axis=2)
    return G,V


def rigidez(G,V,sig):
    return (G.transpose(0,2,1)@ant.tensores(sig)@G)*V[:,None,None]


def hua(xyz,tri,tag,ele,z,N):
    area=np.linalg.norm(np.cross(xyz[tri[:,1]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,0]]),axis=1)/2
    H=np.array([[2,1,1,-4],[1,2,1,-4],[1,1,2,-4],[-4,-4,-4,12]],float)
    top=np.column_stack((tri,ele[tag]))
    assert np.all(area>0) and np.all(z>0)
    return assemble(top,H[None,:,:]*area[:,None,None]/(12*z[tag,None,None]),N)


def ler_superficie(path,meta,tests):
    if not path.is_file():
        raise FileNotFoundError(f"Malha original nao encontrada: {path}. Use --malha CAMINHO")
    try:import meshio
    except ImportError as e:raise ImportError("Instale meshio no ambiente Python usado pelo projeto.") from e
    m=meshio.read(str(path)); cell=m.cells_dict; phys=m.cell_data_dict["gmsh:physical"]
    check(tests,"MSH: ordem de nos e tetraedros identica a J",
          np.array_equal(cell["tetra"],meta["tetra"]) and
          np.allclose(m.points[:,:3],meta["coordenadas"],atol=1e-14,rtol=0))
    mask=(phys["triangle"]>=5001)&(phys["triangle"]<=5016)
    tri=cell["triangle"][mask];tag=phys["triangle"][mask]-5001
    g=cell["vertex"][phys["vertex"]==10000].ravel()
    check(tests,"MSH: 16 grupos de eletrodos e GND",
          np.array_equal(np.unique(tag),np.arange(16)) and len(g)==1
          and int(g[0])==int(np.asarray(meta["gnd"]).item())
          and len(np.unique(np.sort(tri,axis=1),axis=0))==len(tri))
    # Faces dos eletrodos devem pertencer ao contorno, nao ao interior.
    T=meta["tetra"]
    faces=np.sort(T[:,[[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3),axis=1)
    u,n=np.unique(faces,axis=0,return_counts=True)
    boundary=set(map(tuple,u[n==1]))
    check(tests,"MSH: triangulos dos eletrodos no contorno",
          all(tuple(t) in boundary for t in np.sort(tri,axis=1)))
    return tri,tag


class Direto:
    """K0 e contato fixos. Atualiza apenas os tetraedros da inclusao.
    A diferenca FEM exata resolve (K0+dK)dV=-dK V0; evita subtracao
    de duas tensoes grandes. dV_lin resolve K0 dVlin=-dK V0.
    """
    def __init__(self,meta,tri,tag,tests):
        self.m=meta
        xyz,tet=meta["coordenadas"],meta["tetra"]
        self.G,self.V=geometria(xyz,tet);self.N=meta["correntes"].shape[0]
        self.free=np.delete(np.arange(self.N),int(np.asarray(meta["gnd"]).item()))
        check(tests,"gradientes P1 reproduzem campo afim e particao da unidade",
              np.allclose(self.G@xyz[tet],np.eye(3),atol=1e-10,rtol=0)
              and np.max(abs(self.G.sum(axis=2)))<1e-8
              and np.allclose(self.V,meta["volumes"],rtol=TOL,atol=0))
        A=assemble(tet,rigidez(self.G,self.V,meta["sigma"]),self.N)
        H=hua(xyz,tri,tag,meta["eletrodos"],meta["z_contact"],self.N)
        K=A+H
        check(tests,"K volume+Hua simetrica e constante no nucleo antes do GND",
              sp.linalg.norm(K-K.T)<TOL*sp.linalg.norm(K)
              and np.linalg.norm(K@np.ones(self.N))<TOL*sp.linalg.norm(K))
        self.K=K[self.free,:][:,self.free].tocsc()
        self.I=meta["correntes"][self.free,:]
        self.lu=splu(self.K);self.V0=self.lu.solve(self.I)
        check(tests,"FEM referencia: residuo e reciprocidade",
              rel(self.K@self.V0,self.I)<TOL and rel(self.I.T@self.V0,self.V0.T@self.I)<TOL)
        self.d0=self.medidas(self.V0)

    def full(self,V):
        out=np.zeros((self.N,V.shape[1]));out[self.free,:]=V
        return out

    def medidas(self,V):
        U=self.full(V)[self.m["eletrodos"]]
        p,r=self.m["pidx"],self.m["ridx"]
        return U[r,p]-U[(r+1)%len(U),p]

    def delta(self,ids,vals,confere=False):
        m=self.m
        dk=assemble(m["tetra"][ids],rigidez(self.G[ids],self.V[ids],vals),self.N)
        dk=dk[self.free,:][:,self.free].tocsc()
        rhs=-dk@self.V0
        K=(self.K+dk).tocsc()
        lu=splu(K)
        dV=lu.solve(rhs); dl=self.lu.solve(rhs)
        err=rel(K@dV,rhs)
        if confere:
            completo=lu.solve(self.I)
            # Validacao do resolvente em relacao ao campo total; dV muito pequeno.
            identidade=rel(self.V0+dV,completo)
            if identidade>TOL:raise ValueError("Resolvente nao reproduz solucao completa")
        return self.medidas(dV),self.medidas(dl),err


def gerar_dados(meta,cases,direto,B,Q,sref,tests,out,treino=None):
    ev0=np.linalg.eigvalsh(ant.tensores(meta["sigma"]))[:,0]
    if treino is not None:
        oldregs,oldX,oldY=treino
        for j,r in enumerate(oldregs):
            xx=oldX[:,j].reshape(-1,6)
            df,dl,e=direto.delta(r["ids"],xx[r["ids"]],True)
            # Referencias anteriores foram obtidas por subtracao; tolerancia
            # relativa um pouco maior para diferencas de dezenas de nV.
            check(tests,r["nome"]+": FEM 12.13 reproduzido por montagem independente",
                  rel(df,oldY[:,2*j+1])<2e-5 and rel(dl,oldY[:,2*j])<TOL and e<TOL)
    y=[];data_rows=[]
    for i,c in enumerate(cases):
        ids=c["reg"]["ids"];vals=np.tile(c["h"]*c["dir"],(len(ids),1))
        sig=meta["sigma"][ids]+vals
        mineig=min(float(ev0.min()),float(np.linalg.eigvalsh(ant.tensores(sig)).min()))
        check(tests,c["id"]+": tensor verdadeiro SPD",mineig>0,False)
        cols=(6*ids[:,None]+np.arange(6)).ravel()
        lin=sref*(Q@(B[:,cols]@vals.ravel()))
        fem,tang,e=direto.delta(ids,vals,i==0)
        er=rel(lin,fem); tangerr=rel(tang,lin)
        leak=rel(Q@(Q.T@fem),fem)
        check(tests,c["id"]+": FEM, metodo tangente e subespaco",
              e<TOL and tangerr<TOL and leak<TOL and np.linalg.norm(fem)>0,False)
        y.append(np.column_stack((lin,fem)))
        row=dict(caso=c["id"],regiao=c["reg"]["nome"],direcao=c["direcao"],familia=c["familia"],
                 h=c["h"],volume_mm3=meta["volumes"][ids].sum()*1e9,n_tet=len(ids),
                 rms_FEM_uV=rms(fem)*1e6,rms_linear_uV=rms(lin)*1e6,
                 erro_linearizacao_pct=100*er,erro_tangente_rel=tangerr,erro_FEM_rel=e,
                 erro_subespaco_rel=leak,min_eig_verdade=mineig,ruido=c["ruido"])
        data_rows.append(row)
        print(f"  {i+1:02d}/{len(cases)} {c['id']:32s} RMS FEM={row['rms_FEM_uV']:.6g} uV | "
              f"lin={row['erro_linearizacao_pct']:.4g}% | SPD min={mineig:.5g}",flush=True)
        opt.escrita_atomica(out/"dados_FEM_parcial.csv",data_rows)
    ant.csv_save(out/"dados_FEM.csv",data_rows)
    return np.stack(y,axis=2),data_rows


def metricas(meta,c,V,pred,y,clean,base,noise,L,ev0,Q,sd):
    x=campo(meta,c);r=c["reg"];ids=r["ids"];v=meta["volumes"]
    m=ru.metrica(V,x,clean,base,pred,y,noise,meta,r,L,ev0,Q.T@noise,sd)
    # Orientacao no espaco dos tensores simetricos com produto F (nao angulo de eixo).
    mean=np.average(V[ids],axis=0,weights=v[ids]);truth=c["h"]*c["dir"]
    denom=ant.mag(mean)*ant.mag(truth)
    m["cos_direcao_ROI"]=float(np.clip(np.dot(F*mean,truth)/denom,-1,1)) if denom>0 else np.nan
    m["angulo_tensorial_ROI_graus"]=np.degrees(np.arccos(m["cos_direcao_ROI"])) if denom>0 else np.nan
    projected=np.sum(V*(F*c["dir"]),axis=1)
    total=np.sum(v*ant.mag(V)**2)
    # Fracao da energia da reconstrucao em direcoes tensorais ortogonais a D.
    m["energia_direcao_ortogonal_pct"]=100*np.clip(1-np.dot(v,projected**2)/total,0,1) if total>0 else np.nan
    for q,val in zip(esp.COMP,mean):m["media_ROI_"+q+"_S_m"]=float(val)
    return m


def cenarios(cases,Y,nrep,seed):
    rng=np.random.default_rng(seed);E={}
    for j,c in enumerate(cases):
        if c["ruido"]:E[j]=rng.standard_normal((Y.shape[0],nrep))
    return E


def resolver(meta,B,Q,sref,cases,Y,L,v,E,out,tests,treino=None,fonte=None,md=None,oldrows=None):
    rows=[]; examples={}; oldtarget=None; clean_target=None
    ev0=np.linalg.eigvalsh(ant.tensores(meta["sigma"]))[:,0]
    m=Y.shape[0]; nn=len(cases)
    # Ordem caso -> linear/FEM; alvo da regularizacao Original, determinado
    # pelos dados, nao pela verdade. beta_fixo e igual para todos os metodos.
    Yclean=Y.transpose(0,2,1).reshape(m,2*nn)
    Yrall=Q.T@(Yclean/sref); norms=np.linalg.norm(Yclean/sref,axis=0)
    perp=np.linalg.norm(Yclean/sref-Q@Yrall,axis=0)
    for name,k,K,f,lam in ru.configuracoes(v,meta["volumes"],L):
        t=perf_counter();print("\nMETODO:",name,flush=True)
        Z,eig,U=esp.preparar(B,K,f,lam,tests,name)
        if treino is not None:
            regs,X0,Y0=treino
            _,oldtarget=ru.base_limpa(name,k,K,f,B,Q,sref,X0,Y0,meta,regs,eig,U,Z,
                                    BETA,oldtarget,tests,fonte,md,oldrows)
        if clean_target is None:clean_target=esp.residuo(eig,U,Yrall,perp,norms,BETA)
        beq=esp.equiparar(eig,U,Yrall,perp,norms,clean_target)
        check(tests,name+": residuos limpos equivalentes",
              np.allclose(esp.residuo(eig,U,Yrall,perp,norms,beq),clean_target,rtol=1e-6,atol=1e-11))
        H=(U*eig)@U.T
        maxdual=0.;maxdisc=0.;start=len(rows);sampled=set()
        for j,c in enumerate(cases):
            clean=Y[:,1,j]
            fixed_fem=None
            groups=[(typ,"sem_ruido",0.,0.,Y[:,i,j,None],np.zeros((m,1)),
                        (("beta_fixo",BETA),("residuo_igual",beq[2*j+i])))
                    for i,typ in enumerate(("linear","FEM"))]
            if j in E:
                for mode,level,sd in (("relativo_pct",1.,.01*rms(clean)),("absoluto_uV",.01,1e-8)):
                    N=E[j]*sd
                    groups.append(("FEM",mode,level,sd,clean[:,None]+N,N,
                                   (("beta_fixo",BETA),("discrepancia",None))))
            for typ,mode,level,sd,obs,N,pols in groups:
                Yr=Q.T@(obs/sref)
                for policy,beta in pols:
                    if beta is None:
                        betas,zero,target=ru.discrepancia(eig,U,Yr,np.full(obs.shape[1],sd/sref),TAU)
                    else:
                        betas=np.full(obs.shape[1],beta);zero=np.zeros(len(betas),bool);target=None
                    C=ru.coeficientes(eig,U,Yr,betas);Bs=H@C;pred=Q@Bs*sref
                    fi=~zero
                    if fi.any():
                        a=eig[0]*betas[fi]**2
                        dg=np.linalg.norm(Bs[:,fi]+C[:,fi]*a-Yr[:,fi],axis=0)/np.linalg.norm(Yr[:,fi],axis=0)
                        maxdual=max(maxdual,float(dg.max()))
                        if target is not None:
                            maxdisc=max(maxdisc,float(np.max(abs(np.linalg.norm(Bs[:,fi]-Yr[:,fi],axis=0)/target[fi]-1))))
                        key=(mode=="sem_ruido",policy)
                        if key not in sampled:
                            p=np.flatnonzero(fi)[:1]
                            c1,v1,p1,grad,_,_,_=opt.solucao_verificada(B,Z,K,f,Yr[:,p],eig,U,betas[p],
                                        name,"amostra_"+mode+"_"+policy,tests)
                            check(tests,name+": via primal "+mode+" "+policy,
                                  rel(v1,Z@C[:,p])<2e-5 and rel(p1,Bs[:,p])<1e-6)
                            sampled.add(key)
                    fields=(Z@C).reshape(len(ev0),6,-1)
                    for r in range(len(betas)):
                        V=fields[:,:,r];y0=Y[:,int(typ=="FEM"),j]
                        if typ=="FEM" and mode=="sem_ruido" and policy=="beta_fixo":fixed_fem=V.copy()
                        base=V if sd==0 else fixed_fem
                        metrics=metricas(meta,c,V,pred[:,r],obs[:,r],y0,base,N[:,r],L,ev0,Q,sd)
                        row=dict(metodo=name,criterio=policy,caso=c["id"],familia=c["familia"],
                                 regiao=c["reg"]["nome"],direcao=c["direcao"],h=c["h"],
                                 dados=typ,modelo_ruido=mode,nivel=level,realizacao=r,
                                 beta=float(betas[r]),alpha_V_por_S_m=float(betas[r]*sref*np.sqrt(eig[0])),
                                 solucao_nula=bool(zero[r]),**metrics)
                        rows.append(row)
                        # Exemplos predefinidos: quatro regioes, Sxz+ (ou primeiro
                        # caso disponivel do autoteste), sem ruido e discrepancia 1%.
                        if c["direcao"]=="Sxz" and np.isclose(c["h"],.05) and r==0 and typ=="FEM" and (
                            (mode=="sem_ruido" and policy=="residuo_igual") or
                            (mode=="relativo_pct" and policy=="discrepancia")):
                            examples[(j,mode,name)]=V.copy()
            if (j+1)%8==0 or j==nn-1:print(f"  casos {j+1}/{nn}",flush=True)
        check(tests,name+": equacoes duais de todas solucoes finitas",maxdual<TOL)
        check(tests,name+": discrepancia em todas solucoes nao nulas",maxdisc<1e-6)
        RR=rows[start:]
        check(tests,name+": metricas principais finitas",
              all(np.isfinite(r[q]) for r in RR for q in (ERR,GAIN,"residuo_ruidoso_pct","erro_dados_limpos_pct")))
        print(f"  {len(RR)} reconstrucoes | nao SPD={sum(not r['SPD'] for r in RR)} | "
              f"nulas={sum(r['solucao_nula'] for r in RR)} | dual={maxdual:.3e} | tempo={perf_counter()-t:.1f}s")
        opt.escrita_atomica(out/"metricas_parcial.csv",rows)
        del Z,eig,U,C,fields
    check(tests,"contagem e identificacao univoca das reconstrucoes",
          len(rows)==4*(4*nn+4*sum(a.shape[1] for a in E.values()))
          and len(set(tuple(r[k] for k in ("metodo","criterio","caso","dados","modelo_ruido","nivel","realizacao")) for r in rows))==len(rows))
    return rows,examples


METRICS=(ERR,CON,DIST,GAIN,"angulo_tensorial_ROI_graus","energia_direcao_ortogonal_pct",
         "erro_dados_limpos_pct","residuo_ruidoso_pct","SPD","solucao_nula",
         "RMS_F_vol_variacao_S_m","amplificacao_S_m_por_uV","beta")
def agrupar(rows,keys,metrics=METRICS):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for k,rs in groups.items():
        for a in metrics:
            x=np.array([r[a] for r in rs],float);x=x[np.isfinite(x)]
            out.append(dict(zip(keys,k),metrica=a,n_total=len(rs),n_definidos=len(x),
                 media=float(x.mean()) if len(x) else np.nan,
                 dp=float(np.std(x,ddof=1)) if len(x)>1 else (0. if len(x) else np.nan),
                 mediana=float(np.median(x)) if len(x) else np.nan,
                 p05=float(np.percentile(x,5)) if len(x) else np.nan,
                 p95=float(np.percentile(x,95)) if len(x) else np.nan))
    return out


def pareado(rows):
    keys=("criterio","caso","dados","modelo_ruido","nivel","realizacao")
    ref={tuple(r[k] for k in keys):r for r in rows if r["metodo"]=="Original"}
    p=[]
    for r in rows:
        if r["metodo"]=="Original":continue
        o=ref[tuple(r[k] for k in keys)]
        p.append(dict(**{k:r[k] for k in ("metodo","criterio","caso","familia","regiao","direcao","h",
                      "dados","modelo_ruido","nivel","realizacao")},
                      delta_erro_F_vol_pp=r[ERR]-o[ERR],delta_concentracao_pp=r[CON]-o[CON],
                      delta_distancia_mm=r[DIST]-o[DIST],delta_angulo_graus=r["angulo_tensorial_ROI_graus"]-o["angulo_tensorial_ROI_graus"]))
    return p


def acoplamento(rows):
    """Matriz de transferencia tensorial na ROI, em coordenadas Kelvin.
    A coluna q e uma perturbacao pura D_q; a linha i e media recuperada
    sqrt(F_i)*S_i/h. Ideal = identidade. Media pareada de sinais e locais.
    """
    rr=[r for r in rows if r["familia"]=="principal" and r["dados"]=="FEM"
        and r["criterio"]=="residuo_igual" and r["modelo_ruido"]=="sem_ruido"]
    if not all(q in {r["direcao"] for r in rr} for q in esp.COMP):return []
    out=[]
    for name in NAMES:
        for i,qi in enumerate(esp.COMP):
            for qj in esp.COMP:
                v=[100*np.sqrt(F[i])*r["media_ROI_"+qi+"_S_m"]/r["h"] for r in rr
                   if r["metodo"]==name and r["direcao"]==qj]
                out.append(dict(metodo=name,componente_rec=qi,componente_real=qj,
                    coeficiente_Kelvin_pct=np.mean(v),dp_pct=np.std(v,ddof=1) if len(v)>1 else 0.,n=len(v)))
    return out


def figuras(out,rows,dr,cases,examples,meta,show):
    count=0;colors=("#356AB0","#A7643A","#168878","#854F98")
    def save(fig,fn,keep=False):
        nonlocal count
        fig.savefig(out/fn,dpi=150);count+=1
        if not(show and keep):plt.close(fig)
    principal=[r for r in rows if r["familia"]=="principal" and r["dados"]=="FEM"]
    dirs=list(dict.fromkeys(r["direcao"] for r in principal))
    locs=list(dict.fromkeys(r["regiao"] for r in principal))
    metrics=((ERR,"Erro F-volume (%)"),(CON,"Concentracao (%)"),(DIST,"Distancia (mm)"),(GAIN,"Ganho de contraste"),
             ("angulo_tensorial_ROI_graus","Angulo tensorial na ROI (graus)"),("energia_direcao_ortogonal_pct","Energia ortogonal (%)"))
    for key,labels in (("direcao",dirs),("regiao",locs)):
        fig,ax=plt.subplots(2,3,figsize=(15,8),layout="constrained")
        clean=[r for r in principal if r["criterio"]=="residuo_igual" and r["modelo_ruido"]=="sem_ruido"]
        for a,(met,title) in zip(ax.flat,metrics):
            for k,(name,col) in enumerate(zip(NAMES,colors)):
                yy=[np.mean([r[met] for r in clean if r["metodo"]==name and r[key]==label]) for label in labels]
                a.bar(np.arange(len(labels))+(k-1.5)*.20,yy,width=.20,color=col,label=name)
            a.set_xticks(range(len(labels)),labels,rotation=25,ha="right");a.set_title(title);a.grid(axis="y",alpha=.2)
        ax[0,0].legend(fontsize=7);fig.suptitle("Casos principais independentes | dados FEM | residuos iguais")
        save(fig,f"01_{key}.png",True)
    fig,ax=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    # Somente subconjunto predefinido, de modo que a base limpa tenha os mesmos casos.
    ids={c["id"] for c in cases if c["ruido"]}
    for a,(met,title) in zip(ax.flat,metrics):
        for name,col in zip(NAMES,colors):
            for pol,ls in (("beta_fixo","-"),("discrepancia","--")):
                vals=[]
                for mode in ("sem_ruido","relativo_pct","absoluto_uV"):
                    pol0="beta_fixo" if mode=="sem_ruido" else pol
                    rr=[r[met] for r in principal if r["caso"] in ids and r["metodo"]==name
                        and r["modelo_ruido"]==mode and r["criterio"]==pol0]
                    vals.append(np.nanmean(rr) if np.any(np.isfinite(rr)) else np.nan)
                a.plot(range(3),vals,ls+"o",color=col,label=name+" "+pol,ms=4)
            a.set_xticks(range(3),["limpo","1%","0.01 uV"]);a.set_title(title);a.grid(alpha=.25)
    ax[0,0].legend(fontsize=6);fig.suptitle("Subconjunto independente fixado a priori | medias FEM")
    save(fig,"02_robustez.png",True)
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for n in dict.fromkeys(d["regiao"] for d in dr):
        rr=[r for r in dr if r["regiao"]==n]
        ax[0].scatter([r["rms_FEM_uV"] for r in rr],[r["erro_linearizacao_pct"] for r in rr],s=20,label=n)
        ax[1].scatter([r["h"] for r in rr],[r["erro_linearizacao_pct"] for r in rr],s=20,label=n)
    ax[0].set_xscale("log");ax[0].set_xlabel("RMS FEM (uV)");ax[1].set_xlabel("h (S/m)")
    for a in ax:a.set_ylabel("Erro linearizacao (%)");a.grid(alpha=.25);a.legend(fontsize=7)
    save(fig,"03_linearizacao.png",True)
    cross=acoplamento(rows)
    if cross:
        ant.csv_save(out/"acoplamento_componentes_Kelvin.csv",cross)
        A=np.array([r["coeficiente_Kelvin_pct"] for r in cross]).reshape(4,6,6)
        lim=max(float(np.abs(A).max()),1e-12)
        fig,ax=plt.subplots(2,2,figsize=(10,8),layout="constrained")
        for a,mat,n in zip(ax.flat,A,NAMES):
            im=a.imshow(mat,cmap="RdBu_r",vmin=-lim,vmax=lim)
            for i in range(6):
                for j in range(6):
                    a.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=8,
                           color="white" if abs(mat[i,j])>.6*lim else "black")
            a.set_xticks(range(6),esp.COMP,rotation=30,ha="right")
            a.set_yticks(range(6),esp.COMP);a.set_xlabel("Componente imposta");a.set_ylabel("Componente recuperada")
            a.set_title(n)
        fig.colorbar(im,ax=ax,label="Media na ROI, coordenadas Kelvin (%); ideal = 100% na diagonal")
        fig.suptitle("Acoplamento tensorial assinado | FEM | residuo igual | escala comum")
        save(fig,"04_acoplamento_Kelvin.png",True)
    # Comparacoes controladas: mesmo local/direcao/sinal ao variar |h| ou raio.
    for family in ("contraste","volume"):
        rr=[r for r in rows if r["dados"]=="FEM" and r["modelo_ruido"]=="sem_ruido" and
            r["criterio"]=="residuo_igual" and r["direcao"]=="R1" and
            ((family=="contraste" and r["familia"] in ("principal","contraste")) or
             (family=="volume" and r["regiao"] in ("V1_interna","V1_maior") and r["familia"] in ("principal","volume")))]
        if not any(r["familia"]==family for r in rr):continue
        fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        vals=sorted({r["h"] for r in rr}) if family=="contraste" else ["V1_interna","V1_maior"]
        kk="h" if family=="contraste" else "regiao"
        for a,(met,title) in zip(ax,metrics[:3]):
            for k,(name,col) in enumerate(zip(NAMES,colors)):
                yy=[np.nanmean([r[met] for r in rr if r[kk]==x and r["metodo"]==name]) for x in vals]
                a.bar(np.arange(len(vals))+(k-1.5)*.20,yy,width=.20,color=col,label=name)
            a.set_xticks(range(len(vals)),[str(x) for x in vals],rotation=15);a.set_title(title);a.grid(axis="y",alpha=.2)
        ax[0].legend(fontsize=7);fig.suptitle("Comparacao controlada de "+family+" | FEM | residuo igual")
        save(fig,f"04_{family}.png",True)
    xyz,tet=meta["coordenadas"],meta["tetra"]
    for j,mode in sorted(set((j,m) for j,m,n in examples)):
        c=cases[j];reg=c["reg"];fields=[campo(meta,c)]+[examples[(j,mode,n)] for n in NAMES]
        vmax=max(ant.mag(a).max() for a in fields);norm=SymLogNorm(linthresh=max(vmax*1e-4,1e-14),vmin=0,vmax=vmax)
        fig,ax=plt.subplots(3,5,figsize=(16,9),layout="constrained")
        for i,(axis,pl) in enumerate(((2,"XY"),(1,"XZ"),(0,"YZ"))):
            poly,ids,area=ant.corte_p0(xyz,tet,axis,reg["centro"][axis])
            if len(ids)==0 or np.any(area<=0):raise ValueError("Corte P0 invalido")
            a,b=[q for q in range(3) if q!=axis]
            for k,(field,title) in enumerate(zip(fields,("Verdade",)+NAMES)):
                p=ant.plot_p0(ax[i,k],poly,ant.mag(field[ids]),norm,"viridis",
                    (xyz[:,a].min(),xyz[:,a].max()),(xyz[:,b].min(),xyz[:,b].max()),
                    "xyz"[a]+" (mm)","xyz"[b]+" (mm)")
                ax[i,k].set_title(pl+" | "+title,fontsize=8)
        fig.colorbar(p,ax=ax,shrink=.7,label="Magnitude Frobenius (S/m)")
        fig.suptitle(c["id"]+" | FEM | "+mode+" | realizacao 0, escala comum")
        save(fig,f"05_{c['id']}_{mode}.png")
    return count


def finalizar(out,meta,cases,Y,E,dr,rows,examples,seed,nrep,tests,t,show):
    ant.csv_save(out/"metricas_realizacoes.csv",rows)
    keys=("metodo","criterio","dados","modelo_ruido","nivel","caso")
    ant.csv_save(out/"estatisticas_por_caso.csv",agrupar(rows,keys))
    # Agregacoes principais nao misturam o estudo de contraste e volume.
    principal=[r for r in rows if r["familia"]=="principal"]
    # Apenas subconjunto pareado quando se compara ruido com controle limpo.
    ids={c["id"] for c in cases if c["ruido"]}
    for name,p in (("principal",principal),("subconjunto_ruido",[r for r in principal if r["caso"] in ids])):
        for var in ("regiao","direcao"):
            ant.csv_save(out/f"estatisticas_{name}_{var}.csv",agrupar(p,keys[:-1]+(var,)))
    pp=pareado(rows);ant.csv_save(out/"comparacoes_pareadas.csv",pp)
    np.savez_compressed(out/"casos_e_dados.npz",coordenadas=meta["coordenadas"],tetra=meta["tetra"],
        volumes=meta["volumes"],sigma_ref=meta["sigma"],componentes=meta["componentes"],
        pidx=meta["pidx"],ridx=meta["ridx"],casos=np.array([c["id"] for c in cases]),
        direcoes=np.stack([c["dir"] for c in cases]),h=np.array([c["h"] for c in cases]),
        centros=np.stack([c["reg"]["centro"] for c in cases]),raios=np.array([c["reg"]["raio"] for c in cases]),
        dados_V=Y,ordem_dados=np.array(["linear","FEM"]),seed=seed,nrep=nrep,beta=BETA,tau=TAU,
        **{f"ids_{j}":c["reg"]["ids"] for j,c in enumerate(cases)},**{f"ruido_padrao_{j}":e for j,e in E.items()})
    if examples:np.savez_compressed(out/"campos_exemplo_rep0.npz",
            **{"__".join(map(str,k)):a for k,a in examples.items()})
    nfig=figuras(out,rows,dr,cases,examples,meta,show)
    check(tests,"arquivos, comparacoes pareadas e figuras",len(pp)*4==len(rows)*3 and nfig>=4)
    ant.csv_save(out/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    ant.csv_save(out/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),testes_total=len(tests),
        casos=len(cases),casos_ruido=len(E),reconstrucoes=len(rows),figuras=nfig,
        n_nao_SPD=sum(not r["SPD"] for r in rows),n_nulas=sum(r["solucao_nula"] for r in rows),tempo_s=perf_counter()-t)])
    for fn in ("dados_FEM_parcial.csv","metricas_parcial.csv"):(out/fn).unlink(missing_ok=True)
    print("\nRESUMO PRINCIPAL | FEM limpo | residuo igual")
    for name in NAMES:
        r=[a for a in principal if a["metodo"]==name and a["dados"]=="FEM" and a["criterio"]=="residuo_igual" and a["modelo_ruido"]=="sem_ruido"]
        print(f"{name:22s} RMS F-vol={np.sqrt(np.mean([a[ERR]**2 for a in r])):.6f}% | "
              f"concentracao={np.nanmean([a[CON] for a in r]):.6f}% | distancia={np.nanmean([a[DIST] for a in r]):.4f} mm")
    print("="*72+f"\nTESTES: {sum(tests.values())}/{len(tests)} | casos={len(cases)} | reconstrucoes={len(rows)} | figuras={nfig}")
    print(f"Nao SPD={sum(not r['SPD'] for r in rows)} | nulas={sum(r['solucao_nula'] for r in rows)}")
    print("Validacao por casos sinteticos novos, mesma malha (nao elimina inverse crime).")
    print("Novas solucoes diretas FEM e fatoracoes dos regularizadores; nenhuma nova J/SVD de J.")
    print(f"Tempo antes da exibicao (s): {perf_counter()-t:.3f}\nResultados em: {out}\n"+"="*72)
    if show:plt.show()
    plt.close("all")


def self_test():
    import tempfile
    t=perf_counter();tests=ru.testes_unitarios();D=direcoes()
    check(tests,"9 direcoes unitarias Frobenius e base Kelvin ortonormal",
        all(np.isclose(ant.mag(d),1) for d in D.values()) and
        np.allclose((np.stack(list(D.values())[:6])*F)@np.stack(list(D.values())[:6]).T,np.eye(6)))
    check(tests,"R1/R2: mesmos autovalores, orientacoes distintas",
          np.allclose(np.linalg.eigvalsh(ant.tensores(D["R1"])),[0,0,1])
          and np.allclose(np.linalg.eigvalsh(ant.tensores(D["R2"])),[0,0,1])
          and not np.allclose(D["R1"],D["R2"]))
    axes=np.meshgrid(np.arange(-.048,.049,.004),np.arange(-.048,.049,.004),
                     np.arange(.002,.099,.004),indexing="ij")
    grid=np.column_stack([a.ravel() for a in axes]);grid=grid[np.linalg.norm(grid[:,:2],axis=1)<.05]
    fake=dict(coordenadas=np.array([[-.05,-.05,0],[.05,.05,.1]]),
              centroides=grid,volumes=np.full(len(grid),.004**3))
    old=[regiao(fake,n,c,10) for n,c in (("P1",(0,0,50)),("P2",(35,0,50)),("P3",(35,0,80)))]
    suite=cria_casos(fake,old,False,tests)
    check(tests,"desenho factorial: 72 principais, 8 contraste, 2 volume, 16 ruido",
          [sum(a["familia"]==k for a in suite) for k in ("principal","contraste","volume")]==[72,8,2]
          and sum(a["ruido"] for a in suite)==16)
    # Teste identidade da matriz de recuperacao Kelvin.
    identrows=[]
    for name in NAMES:
        for q in esp.COMP:
            h=.05; m=h*D[q]
            identrows.append(dict(metodo=name,familia="principal",dados="FEM",criterio="residuo_igual",
                                  modelo_ruido="sem_ruido",direcao=q,h=h,
                                  **{"media_ROI_"+k+"_S_m":m[i] for i,k in enumerate(esp.COMP)}))
    check(tests,"acoplamento Kelvin ideal: identidade a 100%",
          np.allclose(np.array([r["coeficiente_Kelvin_pct"] for r in acoplamento(identrows)]).reshape(4,6,6),100*np.eye(6)))
    xyz=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],float)*.05
    tet=np.array([[0,1,2,3],[0,1,2,4]]);ctr=xyz[tet].mean(axis=1)
    _,vol=geometria(xyz,tet)
    ele=np.arange(5,8);I=np.zeros((8,3))
    I[ele,np.arange(3)]=.001;I[np.roll(ele,-1),np.arange(3)]=-.001
    meta=dict(coordenadas=xyz,tetra=tet,volumes=vol,centroides=ctr,
        sigma=np.tile(ant.SIGMA_C,(2,1)),eletrodos=ele,z_contact=np.ones(3),gnd=0,correntes=I,
        pidx=np.repeat(np.arange(3),3),ridx=np.tile(np.arange(3),3),componentes=np.array(esp.COMP))
    tri=np.array([[0,1,3],[0,2,4],[1,2,3]]);tags=np.arange(3)
    direct=Direto(meta,tri,tags,tests)
    # Jacobiana sintetica a partir de tangentes de FEM, apenas para autoteste.
    J=[]
    for j in range(12):
        x=np.zeros((2,6));x.ravel()[j]=.01
        _,y,_=direct.delta(np.array([j//6]),x[j//6:j//6+1])
        J.append(y/.01)
    J=np.column_stack(J)
    q,s,_=np.linalg.svd(J,full_matrices=False);Q=q[:,s>s[0]*1e-9];sref=s[0];B=Q.T@J/sref
    L,_=esp.grafo(xyz,tet,ctr,tests);_,v,_=esp.sensibilidade(B,vol,1.,.05)
    cases=[]
    for j,d in enumerate(("Sxz","R1")):
        for h in (-.05,.05):
            r=dict(nome="V"+str(j),ids=np.array([j]),centro=ctr[j],raio=.01)
            cases.append(dict(id=f"V{j}_{d}_{h:+g}",reg=r,direcao=d,dir=D[d],h=h,familia="principal",ruido=True))
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp);Y,dr=gerar_dados(meta,cases,direct,B,Q,sref,tests,out)
        # Contraste de todos os casos: diferenca FEM nao coincide exatamente com tangente.
        check(tests,"resolvente FEM nao linear versus tangente",any(r["erro_linearizacao_pct"]>1e-4 for r in dr))
        E=cenarios(cases,Y,2,SEED)
        rows,ex=resolver(meta,B,Q,sref,cases,Y,L,v,E,out,tests)
        finalizar(out,meta,cases,Y,E,dr,rows,ex,SEED,2,tests,t,False)
        check(tests,"artefatos do fluxo completo",all((out/a).is_file() for a in
              ("dados_FEM.csv","metricas_realizacoes.csv","campos_exemplo_rep0.npz","casos_e_dados.npz","comparacoes_pareadas.csv")))
    print(f"SELF-TEST 12.19: {sum(tests.values())}/{len(tests)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--malha",type=Path,default=MALHA)
    p.add_argument("--pasta-j",type=Path,default=BASE/"jacobiana_3D"/CASO)
    p.add_argument("--pasta-espectral",type=Path,default=BASE/"espectral_J_3D"/CASO)
    p.add_argument("--pasta-linear",type=Path,default=BASE/"linearizacao_3D"/CASO)
    p.add_argument("--pasta-1217",type=Path,default=P17)
    p.add_argument("--saida",type=Path,default=BASE/"validacao_independente_3D")
    p.add_argument("--seed",type=int,default=SEED);p.add_argument("--realizacoes",type=int,default=NREP)
    p.add_argument("--rapido",action="store_true");p.add_argument("--sem-graficos",action="store_true")
    p.add_argument("--self-test",action="store_true");a=p.parse_args();t=perf_counter()
    print("="*72+"\nETAPA 12.19 - VALIDACAO INDEPENDENTE ANISOTROPICA 3D\n"+"="*72)
    if a.self_test:self_test();return
    if a.realizacoes<2:p.error("realizacoes >= 2")
    if not a.malha.is_file():raise FileNotFoundError(f"Malha nao encontrada: {a.malha}. Use --malha CAMINHO.")
    nrep=min(a.realizacoes,3) if a.rapido else a.realizacoes
    tests=ru.testes_unitarios()
    meta,J,U,s,Q,oldregs,X0,Y0=ant.carregar(a.pasta_j,a.pasta_espectral,a.pasta_linear,.05,tests)
    L,_=esp.grafo(meta["coordenadas"],meta["tetra"],meta["centroides"],tests)
    B=esp.preparar_J(J,Q,s[0],meta,X0,Y0,tests);del J
    _,v,_=esp.sensibilidade(B,meta["volumes"],1.,.05)
    md,oldrows=ru.fonte_1217(a.pasta_1217,meta,.05,BETA,L,v,tests)
    cases=cria_casos(meta,oldregs,a.rapido,tests)
    check(tests,"todas direcoes normalizadas em Frobenius",all(np.isclose(ant.mag(c["dir"]),1) for c in cases))
    tri,tag=ler_superficie(a.malha,meta,tests);direct=Direto(meta,tri,tag,tests)
    check(tests,"d0 e potenciais FEM de referencia reproduzidos",
          rel(direct.d0,meta["d0"])<TOL and
          rel(direct.full(direct.V0),np.load(a.pasta_j/"V_direto.npy",allow_pickle=False))<TOL)
    out=ant.pasta_nova(a.saida/(f"{CASO}_seed{a.seed}_n{nrep}"+("_rapido" if a.rapido else "")))
    print("Saida:",out,flush=True)
    Y,dr=gerar_dados(meta,cases,direct,B,Q,s[0],tests,out,(oldregs,X0,Y0))
    del direct
    E=cenarios(cases,Y,nrep,a.seed)
    rows,ex=resolver(meta,B,Q,s[0],cases,Y,L,v,E,out,tests,(oldregs,X0,Y0),a.pasta_1217,md,oldrows)
    finalizar(out,meta,cases,Y,E,dr,rows,ex,a.seed,nrep,tests,t,not a.sem_graficos)


if __name__=="__main__":main()
