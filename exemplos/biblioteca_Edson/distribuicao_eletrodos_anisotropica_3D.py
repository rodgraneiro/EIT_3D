# -*- coding: utf-8 -*-
"""Etapa 12.20: geometria de eletrodos e observabilidade 3D.
Colocar ao lado dos scripts 12.14, 12.16, 12.17-r2, 12.18, 12.19.
Requer numpy, scipy, matplotlib, meshio (para malha real).
Mesma malha tetraedrica: A usa faces originais; B/C integram Hua em
subpoligonos das faces laterais, sem alterar a base P1 ou os volumes.
--rapido: 4 casos R1; --somente-espectro: sem novas inclusoes FEM/inverso;
--self-test: cilindro sintetico, sem meshio; --sem-graficos: salva sem exibir.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
from pathlib import Path
from time import perf_counter
import tempfile
from math import gcd
from functools import reduce
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import SymLogNorm
try:
    import inverso_anisotropico_3D_validacao_independente as v19
except ModuleNotFoundError as exc:
    raise SystemExit("Coloque junto aos scripts das etapas 12.14, 12.16-12.19: "+str(exc)) from exc

ru,esp,ant=v19.ru,v19.esp,v19.ant
F,TOL=esp.F,esp.TOL
check,rel,rms=esp.check,esp.rel,esp.rms
BASE,CASO=v19.BASE,v19.CASO
P19=BASE/"validacao_independente_3D"/"Caso_C_z1_seed1219_n10"
AMP=.001
BETA=.001
H=.05
SIG_NOISE=.01e-6
TAU=1.05
SEED=1220
NREP=5
LAYOUTS=("A_1anel","B_2aneis_alinhados","C_2aneis_defasados")
PROTS=("P0_skip3","P1_cruzado")
METHODS=("Original","Frob_esp_comum","Selecionada_1217")
COLORS=("#3368a7","#dd8a38","#188573","#7b559d","#bc654e","#567a43")
II,JJ=np.triu_indices(15)
DIAG=np.flatnonzero(II==JJ)
TRI_MASS=np.ones((3,3))+np.eye(3)
BLOCK=3072


def fronteira(meta,tests):
    xyz,tet=meta["coordenadas"],meta["tetra"]
    ff=np.sort(tet[:,[[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3),axis=1)
    u,n=np.unique(ff,axis=0,return_counts=True)
    check(tests,"contorno manifold",np.all(np.isin(n,[1,2])))
    faces=u[n==1]
    r=np.linalg.norm(xyz[faces][:,:,:2],axis=-1)
    side=faces[np.all(np.abs(r-.05)<1e-7,axis=1)]
    check(tests,"faces laterais do cilindro identificadas",len(side)>0)
    return side


def area_tri(T):
    return np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2


def clip(poly,d):
    """Recorte de poligono em coords baricentricas por d(lambda)>=0."""
    if len(poly)==0:return poly
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        da,db=float(a@d),float(b@d)
        if da>=0:out.append(a)
        if (da<0 and db>0) or (da>0 and db<0):
            out.append(a+(b-a)*(da/(da-db)))
    return np.asarray(out,float).reshape(-1,3)


def integra(poly,T,A):
    """Integra [N1,N2,N3,-1]^T [N1,N2,N3,-1] sobre subtriangulos.
    N_i sao os do triangulo original (sem novos graus de liberdade).
    """
    K=np.zeros((4,4)); area=0.; moment=np.zeros(3)
    for j in range(1,len(poly)-1):
        L=poly[[0,j,j+1]]
        ai=A*abs(np.linalg.det(L))
        if ai<=1e-22:continue
        Q=np.column_stack((L,-np.ones(3)))
        K+=ai/12*(Q.T@TRI_MASS@Q)
        area+=ai;moment+=ai*(L@T).mean(axis=0)
    return area,K,moment


def footprint(T,A,theta,z,half,halfz=.01,details=False):
    """Intersecao exata da cunha fisica com faces planas (angulos em rad).
    Usa dois semiespacos verticais. Sem interpolacao angular ou
    classificacao inteira de faces pelo centroide.
    """
    lo,hi=theta-half,theta+half
    D=np.stack((np.cos(lo)*T[:,:,1]-np.sin(lo)*T[:,:,0],
                np.sin(hi)*T[:,:,0]-np.cos(hi)*T[:,:,1],
                T[:,:,2]-(z-halfz),(z+halfz)-T[:,:,2]),axis=1)
    ii=np.flatnonzero(np.all(D.max(axis=2)>=0,axis=1))
    patches=[];total=0.
    for j in ii:
        poly=np.eye(3)
        for d in D[j]:
            poly=clip(poly,d)
            if len(poly)<3:break
        if len(poly)<3:continue
        a=sum(A[j]*abs(np.linalg.det(poly[[0,k,k+1]])) for k in range(1,len(poly)-1))
        if a<=1e-22:continue
        total+=a
        if details:
            area,K,mom=integra(poly,T[j],A[j])
            patches.append((int(j),poly,area,K,mom))
    return total,patches


def layout(name):
    k=np.arange(16)
    if name==LAYOUTS[0]:return k*np.pi/8,np.full(16,.05)
    theta=(k//2)*np.pi/4
    if name==LAYOUTS[2]:theta=theta+(k%2)*np.pi/8
    return theta,np.where(k%2==0,.025,.075)


def contatos(meta,side,name,target,tests,original=None):
    xyz=meta["coordenadas"];ele=meta["eletrodos"];zc=meta["z_contact"]
    N=len(xyz)+16;theta,z=layout(name)
    tops=[];ks=[];polys=[];rows=[];arface=np.zeros(len(side))
    if original is not None:
        tris,tags=original
        index={tuple(f):i for i,f in enumerate(side)}
    else:
        T=xyz[side];A=area_tri(T)
    for k in range(16):
        if original is not None:
            ii=np.flatnonzero(tags==k)
            p=[(index[tuple(np.sort(tris[j]))],np.eye(3)) for j in ii]
            f=side[[i for i,_ in p]];Tf=xyz[f];Af=area_tri(Tf)
            parts=[]
            for (i,poly),t,a in zip(p,Tf,Af):
                aa,kk,m=integra(poly,t,a);parts.append((i,poly,aa,kk,m))
            half=np.nan
        else:
            lo,hi=np.deg2rad(.5),np.deg2rad(14.)
            alo,_=footprint(T,A,theta[k],z[k],lo)
            ahi,_=footprint(T,A,theta[k],z[k],hi)
            if not alo<target[k]<ahi:raise ValueError("Area alvo fora da faixa de abertura")
            for _ in range(34):
                mid=.5*(lo+hi)
                ar,_=footprint(T,A,theta[k],z[k],mid)
                if ar<target[k]:lo=mid
                else:hi=mid
            half=.5*(lo+hi)
            _,parts=footprint(T,A,theta[k],z[k],half,details=True)
        total=sum(p[2] for p in parts);mom=sum(p[4] for p in parts)
        for i,poly,a,K,mo in parts:
            tops.append(np.r_[side[i],ele[k]]);ks.append(K/zc[k]);arface[i]+=a
            polys.append((k,poly@xyz[side[i]]))
        cen=mom/total
        rows.append(dict(geometria=name,eletrodo=k+1,theta_nominal_graus=np.rad2deg(theta[k]),
                         z_nominal_mm=z[k]*1e3,area_mm2=total*1e6,alvo_mm2=target[k]*1e6,
                         erro_area_rel=abs(total-target[k])/target[k],x_centro_mm=cen[0]*1e3,
                         y_centro_mm=cen[1]*1e3,z_centro_mm=cen[2]*1e3,
                         largura_angular_graus=2*np.rad2deg(half),n_faces=len(parts)))
    K=v19.assemble(np.array(tops),np.array(ks),N)
    check(tests,name+": areas individuais iguais ao original",max(r["erro_area_rel"] for r in rows)<1e-8)
    check(tests,name+": areas nao excedem contorno (cunhas disjuntas por construcao)",
          np.all(arface<=area_tri(xyz[side])*(1+1e-8)+1e-14))
    check(tests,name+": Hua simetrica, constante no nucleo e area virtual",
          sp.linalg.norm(K-K.T)<TOL*sp.linalg.norm(K) and
          np.linalg.norm(K@np.ones(N))<TOL*sp.linalg.norm(K) and
          np.allclose(K.diagonal()[ele],target/zc,rtol=1e-8,atol=0))
    if original is not None:
        ref=v19.hua(xyz,original[0],original[1],ele,zc,N)
        check(tests,name+": Hua original reproduzida pela integracao de subpoligonos",
              sp.linalg.norm(K-ref)<TOL*sp.linalg.norm(ref))
    return K,rows,polys


def protocolo(name):
    ia,ib=(4,1) if name==PROTS[0] else (1,3)
    pairs=[]
    for i in range(16):
        j=(i+ia)%16
        for k in range(16):
            l=(k+ib)%16
            if len({i,j,k,l})==4:pairs.append((i,j,k,l))
    pairs=np.asarray(pairs,int)
    E=np.eye(16)[:,:15]
    a=E[pairs[:,0]]-E[pairs[:,1]];b=E[pairs[:,2]]-E[pairs[:,3]]
    M=a[:,II]*b[:,JJ]+a[:,JJ]*b[:,II]
    M[:,DIAG]*=.5
    U,s,_=np.linalg.svd(M,full_matrices=False)
    r=int(np.sum(s>s[0]*1e-12));Q=U[:,:r]
    return pairs,M,Q,s


def posto_exato(M):
    """Eliminacao inteira exata; divide cada linha pelo mdc para conter
    crescimento. Operacoes de linha sobre Q preservam o posto."""
    a=np.rint(M).astype(int).tolist();r=0
    for j in range(M.shape[1]):
        k=next((k for k in range(r,len(a)) if a[k][j]),None)
        if k is None:continue
        a[r],a[k]=a[k],a[r]
        pv=a[r][j]
        for k in range(r+1,len(a)):
            q=a[k][j]
            if not q:continue
            v=[pv*x-q*y for x,y in zip(a[k],a[r])]
            d=reduce(gcd,v,0)
            a[k]=[x//d for x in v] if d else v
        r+=1
        if r==len(a):break
    return r


def posto_mod(M,prime=1000003):
    a=np.rint(M).astype(np.int64)%prime;r=0
    for j in range(a.shape[1]):
        k=np.flatnonzero(a[r:,j])
        if not len(k):continue
        k=int(k[0]+r);a[[r,k]]=a[[k,r]]
        a[r]=a[r]*pow(int(a[r,j]),-1,prime)%prime
        a[r+1:]=(a[r+1:]-a[r+1:,j:j+1]*a[r])%prime
        r+=1
        if r==a.shape[0]:break
    return r


class FEM:
    def __init__(self,meta,Kvol,Kc,G,tests,name):
        self.m=meta;self.G=G;self.N=Kvol.shape[0];self.name=name
        ele=meta["eletrodos"];self.free=np.delete(np.arange(self.N),int(np.asarray(meta["gnd"]).item()))
        I=np.zeros((self.N,15));I[ele[:-1],np.arange(15)]=AMP;I[ele[-1],:]=-AMP
        K=Kvol+Kc
        check(tests,name+": sistema antes de GND simetrico e constante no nucleo",
              sp.linalg.norm(K-K.T)<TOL*sp.linalg.norm(K) and
              np.linalg.norm(K@np.ones(self.N))<TOL*sp.linalg.norm(K))
        self.K=K[self.free,:][:,self.free].tocsc()
        self.I=I[self.free];self.lu=splu(self.K);self.V=self.lu.solve(self.I)
        self.t0=self.transfer(self.V)
        check(tests,name+": FEM referencia e reciprocidade",
              rel(self.K@self.V,self.I)<TOL and rel(self.I.T@self.V,self.V.T@self.I)<TOL)

    def full(self,U):
        a=np.zeros((self.N,U.shape[1]));a[self.free]=U;return a

    def transfer(self,U):
        a=self.full(U)[self.m["eletrodos"]];T=a[:-1]-a[-1]
        return ((T+T.T)*.5)[II,JJ]

    def jacobiana(self):
        tet,vol=self.m["tetra"],self.m["volumes"]
        grad=self.G@self.full(self.V)[tet]
        J=np.empty((120,6*len(tet)))
        for a in range(0,len(tet),512):
            s=slice(a,min(len(tet),a+512));P=grad[s][:,:,II];R=grad[s][:,:,JJ]
            w=-vol[s,None]/AMP
            C=np.stack((P[:,0]*R[:,0],P[:,0]*R[:,1]+P[:,1]*R[:,0],
                        P[:,0]*R[:,2]+P[:,2]*R[:,0],P[:,1]*R[:,1],
                        P[:,1]*R[:,2]+P[:,2]*R[:,1],P[:,2]*R[:,2]),axis=2)
            J[:,6*s.start:6*s.stop]=(C*w[:,:,None]).transpose(1,0,2).reshape(120,-1)
        return J

    def delta(self,ids,vals,confere=False):
        dk=v19.assemble(self.m["tetra"][ids],v19.rigidez(self.G[ids],self.m["volumes"][ids],vals),self.N)
        dk=dk[self.free,:][:,self.free].tocsc();rhs=-dk@self.V
        K=(self.K+dk).tocsc();lu=splu(K)
        d=lu.solve(rhs);dl=self.lu.solve(rhs)
        err=rel(K@d,rhs)
        if confere and rel(self.V+d,lu.solve(self.I))>TOL:raise ValueError("resolvente FEM")
        checkerr=rel(self.I.T@d,d.T@self.I)
        return self.transfer(d),self.transfer(dl),max(err,checkerr)


def espectro(B,peso=None):
    """QR em blocos de B.T, seguida por SVD de R: sem elevar kappa ao quadrado."""
    R=np.empty((0,B.shape[0]))
    for a in range(0,B.shape[1],BLOCK):
        b=min(a+BLOCK,B.shape[1]);D=B[:,a:b].T
        if peso is not None:D=D/peso[a:b,None]
        R=np.linalg.qr(np.vstack((R,D)),mode="r")
    _,s,Vh=np.linalg.svd(R,full_matrices=False)
    return s,Vh.T


def reducao(J,M,Q):
    B=np.empty((Q.shape[1],J.shape[1]))
    QM=Q.T@M
    for a in range(0,J.shape[1],BLOCK):
        sl=slice(a,min(a+BLOCK,J.shape[1]));B[:,sl]=QM@J[:,sl]
    return B


def colstats(B,meta):
    vol=meta["volumes"]
    sq=np.sum(B*B,axis=0).reshape(-1,6)
    g=np.sqrt(np.sum(sq/F,axis=1))/vol
    return sq,g


def prepara_penal(B,K,f,solver,tests,tag):
    r,n=B.shape;Z=np.empty((n,r));diag=K.diagonal();err=0.
    for q in range(6):
        rhs=np.ascontiguousarray(B[:,q::6].T/f[q])
        if solver is None:z=rhs/diag[:,None]
        else:
            z=np.empty_like(rhs)
            for a in range(0,r,12):z[:,a:a+12]=solver.solve(rhs[:,a:a+12])
        err=max(err,rel(K@z,rhs));Z[q::6]=z
    A=B@Z;ev,U=np.linalg.eigh((A+A.T)*.5);ev,U=ev[::-1],U[:,::-1]
    check(tests,tag+": penalizacao e Gram dual verificados",
          err<TOL and rel(A,A.T)<TOL and np.all(ev>0) and
          rel((U*ev)@U.T,A)<TOL)
    return Z,ev,U


def solucao(B,Z,ev,U,y,beta):
    """y em coordenadas normalizadas. Beta=inf => limite nulo."""
    if not np.isfinite(beta):return np.zeros(B.shape[1]),np.zeros(B.shape[0]),0.
    a=ev[0]*beta**2
    c=U@((U.T@y)/(ev+a));x=Z@c;p=B@x
    # Certificado dual baseado em Bx, nao apenas no Gram teorico.
    er=rel(p+a*c,y)
    if er>1e-8:
        c=np.linalg.solve((B@Z+(B@Z).T)*.5+a*np.eye(len(ev)),y)
        x=Z@c;p=B@x;er=rel(p+a*c,y)
    if er>1e-8:raise ValueError(f"solucao dual invalida {er:g}")
    return x,p,er


def casos_reais(meta,regs,rapido,tests):
    cs=v19.cria_casos(meta,regs,False,tests)
    cs=[c for c in cs if c["familia"]=="principal" and c["h"]==H]
    if rapido:cs=[c for c in cs if c["direcao"]=="R1"]
    check(tests,"casos principais da 12.19, contrastes e regioes fixos",len(cs)==(4 if rapido else 36))
    return cs


def dados_fem(fem,J,cases,tests,somente=False):
    X=[];lin=[];real=[];errs=[]
    for i,c in enumerate(cases):
        x=v19.campo(fem.m,c);ids=c["reg"]["ids"];vals=x[ids]
        col=(6*ids[:,None]+np.arange(6)).ravel()
        y=J[:,col]@vals.ravel()
        check(tests,fem.name+" "+c["id"]+": verdade SPD",
              np.linalg.eigvalsh(ant.tensores(fem.m["sigma"][ids]+vals)).min()>0,False)
        if not somente:
            d,dl,er=fem.delta(ids,vals,i==0)
            check(tests,fem.name+" "+c["id"]+": FEM tangente e reciproco",
                  er<TOL and rel(y,dl)<TOL and np.linalg.norm(d)>0,False)
            real.append(d);errs.append(er)
            print(f"  FEM {i+1}/{len(cases)} {c['id']} | tangente {rel(y,dl):.3e}",flush=True)
        lin.append(y);X.append(x.ravel())
    return np.column_stack(X),np.column_stack(lin),None if somente else np.column_stack(real)


def validacao_fd(fem,J,tests):
    # Direcao combinada, escolhida sem verdade de reconstrucao.
    j=int(np.argmax(np.sum(J*J,axis=0)))//6
    D=v19.direcoes()["R1"];h=1e-3;cols=6*j+np.arange(6)
    p,_,e=fem.delta(np.array([j]),(h*D)[None,:])
    m,_,e2=fem.delta(np.array([j]),(-h*D)[None,:])
    fd=(p-m)/(2*h);ref=J[:,cols]@D
    err=rel(fd,ref)
    print(f"  FD central R1, elemento {j+1}: {err:.3e}")
    check(tests,fem.name+": Jacobiana transferencias FD central",err<1e-3 and max(e,e2)<TOL)
    return err


def check_old(meta,oldJ,oldY,oldcases,Y,pairs,M,fem,J,tests,pj):
    check(tests,"A/P0: ordem de medidas igual a 12.9",
          np.array_equal(pairs[:,0],meta["pidx"]) and np.array_equal(pairs[:,2],meta["ridx"]))
    # Conferencia dos potenciais originais: correntes Skip-3 compostas
    # na base de 15 injecoes referidas ao eletrodo 16.
    I=meta["correntes"][meta["eletrodos"][:-1]]/AMP
    check(tests,"A/P0: referencia e potenciais da 12.9 reproduzidos",
          rel(M@fem.t0,meta["d0"])<TOL and
          rel(fem.full(fem.V)@I,np.load(pj/"V_direto.npy",allow_pickle=False))<TOL)
    n2,d2=0.,0.
    for a in range(0,J.shape[1],BLOCK):
        sl=slice(a,min(a+BLOCK,J.shape[1]));R=np.asarray(oldJ[:,sl])
        n2+=np.sum((M@J[:,sl]-R)**2);d2+=np.sum(R*R)
    e=np.sqrt(n2/d2);print(f"  A/P0 J anterior: erro relativo {e:.3e}")
    check(tests,"A/P0: todas as entradas da J reproduzidas",e<TOL)
    if Y is not None:
        ix=[list(oldcases).index(c["id"]) for c in Y[0]]
        yl,yf=Y[1:]
        check(tests,"A/P0: dados das novas inclusoes 12.19 reproduzidos",
              np.max(np.linalg.norm(M@yl-oldY[:,0,ix],axis=0)/np.linalg.norm(oldY[:,0,ix],axis=0))<TOL and
              np.max(np.linalg.norm(M@yf-oldY[:,1,ix],axis=0)/np.linalg.norm(oldY[:,1,ix],axis=0))<2e-5)


def metricas_rec(meta,c,x,p,y,clean,noise,L,ev0,Q,sd,beta):
    truth=v19.campo(meta,c)
    m=v19.metricas(meta,c,x,p,y,clean,truth*0,noise,L,ev0,Q,sd)
    # v19.metricas inclui variacao relativa a base fornecida (aqui nao
    # usamos esse campo, porque a base limpa depende da politica).
    return {k:m[k] for k in (ru.ERR,ru.CON,ru.DIST,ru.GAIN,"angulo_tensorial_ROI_graus",
            "energia_direcao_ortogonal_pct","SPD","limite_inferior_autovalor_S_m",
            "residuo_ruidoso_pct","erro_dados_limpos_pct","SNR_real_dB")}


def inverso(name,pname,meta,B,Q,sref,L,Kcommon,solvercommon,X,Y,cases,basealpha,targets,E,
            out,tests,examples,methods=METHODS):
    # B normalizada pela maior singular ORIGINAL desta configuracao.
    # alpha_abs calibrada UMA vez em A/P0 para cada penalizacao.
    # Alvo relativo comum calculado no Original A/P0 de cada caso.
    tag0=name+"_"+pname
    Yn=Y/sref;Yr=Q.T@Yn;normy=np.linalg.norm(Yn,axis=0)
    perp=np.linalg.norm(Yn-Q@Yr,axis=0)
    ev0=np.linalg.eigvalsh(ant.tensores(meta["sigma"]))[:,0]
    nt=len(meta["volumes"]);vol=meta["volumes"]
    rows=[];mass=vol/vol.mean()
    _,_,w=esp.sensibilidade(B,vol,1.5,.1)
    for method in methods:
        tag=tag0+" "+method
        if method=="Original":K=sp.eye(nt,format="csc");f=np.ones(6);solver=None
        elif method=="Frob_esp_comum":K=Kcommon;f=F;solver=solvercommon
        else:K=(sp.diags(mass*w)+10*L).tocsc();f=F;solver=splu(K)
        Z,ev,U=prepara_penal(B,K,f,solver,tests,tag)
        if method=="Selecionada_1217":del solver
        if method not in basealpha:basealpha[method]=BETA*sref*np.sqrt(ev[0])
        beta_fixed=basealpha[method]/(sref*np.sqrt(ev[0]))
        if targets[0] is None:
            assert method=="Original" and name==LAYOUTS[0] and pname==PROTS[0]
            targets[0]=esp.residuo(ev,U,Yr,perp,normy,beta_fixed)
        target=targets[0]
        # Se o modelo tangente possui posto inferior ao estrutural, alvo pode
        # ficar abaixo do residuo irredutivel. Nesse caso nao se iguala:
        # registra criterios ausentes e nao altera artificialmente o alvo.
        ok=(perp/normy<target)&(target<1)
        betaeq=np.full(len(cases),np.nan)
        if np.any(ok):
            betaeq[ok]=esp.equiparar(ev,U,Yr[:,ok],perp[ok],normy[ok],target[ok])
        maxdual=0.;maxnormal=0.;nnull=0;ns=0
        for j,c in enumerate(cases):
            clean=Y[:,j]
            scenarios=[("limpo","alpha_comum",0,clean,np.zeros(len(clean)),0.,beta_fixed)]
            if ok[j]:
                scenarios.append(("limpo","residuo_igual",0,clean,np.zeros(len(clean)),0.,betaeq[j]))
            if c["id"] in E:
                nn=SIG_NOISE*E[c["id"]]
                obs=clean[:,None]+nn
                betas,_,_=ru.discrepancia(ev,U,Q.T@(obs/sref),
                                         np.full(nn.shape[1],SIG_NOISE/sref),TAU)
                scenarios.extend(("ruido_0.01uV","discrepancia",k+1,obs[:,k],nn[:,k],SIG_NOISE,betas[k])
                                 for k in range(nn.shape[1]))
            for typ,policy,rep,y,noise,sd,beta in scenarios:
                yr=Q.T@(y/sref);x,p,e=solucao(B,Z,ev,U,yr,beta);maxdual=max(maxdual,e)
                pp=sref*(Q@p)
                if np.isfinite(beta):
                    # verificacao primal em uma amostra de cada politica e caso 0.
                    if j==0 and rep<=1:
                        grad=B.T@(p-yr)+ev[0]*beta**2*esp.Wx(K,f,x[:,None])[:,0]
                        maxnormal=max(maxnormal,np.linalg.norm(grad)/np.linalg.norm(B.T@yr))
                    if policy=="discrepancia":
                        a=TAU*np.sqrt(Q.shape[1])*sd
                        if abs(np.linalg.norm(Q.T@(pp-y))-a)>max(1e-6*a,1e-15):
                            raise ValueError("discrepancia nao atingida")
                    if policy=="residuo_igual" and not np.isclose(rel(pp,y),target[j],rtol=1e-6,atol=1e-11):
                        raise ValueError("residuo igual nao atingido")
                else:nnull+=1
                rec=x.reshape(-1,6)
                m=metricas_rec(meta,c,rec,pp,y,clean,noise,L,ev0,Q,sd,beta)
                rows.append(dict(geometria=name,protocolo=pname,metodo=method,caso=c["id"],
                     regiao=c["reg"]["nome"],direcao=c["direcao"],cenario=typ,criterio=policy,
                     realizacao=rep,beta=beta,alpha_V_por_S_m=beta*sref*np.sqrt(ev[0]),
                     alvo_residuo_pct=100*target[j],solucao_nula=not np.isfinite(beta),**m))
                ns+=1
                if method=="Selecionada_1217" and policy=="residuo_igual" and c["direcao"]=="R1" and c["reg"]["nome"] in ("V3_inferior","V4_superior"):
                    examples[(name,pname,c["id"])]=rec.copy()
        check(tests,tag+": equacoes duais e amostras primais",maxdual<TOL and maxnormal<TOL)
        check(tests,tag+": metricas principais finitas e SPD registrada",
              all(np.isfinite(r[ru.ERR]) and isinstance(r["SPD"],(bool,np.bool_))
                  for r in rows if r["metodo"]==method))
        print(f"  {tag} | n={ns}, nulas={nnull}, SPD invalidos={sum(not r['SPD'] for r in rows if r['metodo']==method)} | dual={maxdual:.3e}",flush=True)
        del Z
    return rows


def grupos(rows,keys,metrics):
    d={}
    for r in rows:d.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for k,rr in d.items():
        for m in metrics:
            x=np.array([r[m] for r in rr],float);x=x[np.isfinite(x)]
            out.append(dict(zip(keys,k),metrica=m,n_total=len(rr),n_definidos=len(x),
                            media=float(np.mean(x)) if len(x) else np.nan,
                            dp=float(np.std(x,ddof=1)) if len(x)>1 else np.nan,
                            mediana=float(np.median(x)) if len(x) else np.nan,
                            p05=float(np.percentile(x,5)) if len(x) else np.nan,
                            p95=float(np.percentile(x,95)) if len(x) else np.nan))
    return out


def graficos(out,meta,cases,patches,spec,profiles,comp,signal,rows,examples,show):
    figures=[]
    def save(fig,n):
        fig.savefig(out/n,dpi=150);figures.append(n)
        if not show:plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout="constrained")
    for name,ax in zip(LAYOUTS,axes):
        ps=patches[name];theta,z=layout(name);polys=[];colors=[]
        for k,p in ps:
            a=np.arctan2(p[:,1],p[:,0]);a=theta[k]+np.angle(np.exp(1j*(a-theta[k])))
            polys.append(np.column_stack((np.rad2deg(a),p[:,2]*1000)))
            colors.append("#2878b5" if k%2==0 or name==LAYOUTS[0] else "#de8c42")
        ax.add_collection(PolyCollection(polys,facecolors=colors,edgecolors="none"))
        for k in range(16):ax.text(np.rad2deg(theta[k]),z[k]*1e3,str(k+1),ha="center",va="center",fontsize=8,color="white")
        ax.set(xlim=(-12,372),ylim=(0,100),ylabel="z (mm)",title=name,xticks=np.arange(0,361,45));ax.grid(alpha=.2)
    axes[-1].set_xlabel("Angulo no cilindro (graus)");fig.suptitle("Eletrodos: subpoligonos reais integrados nas faces laterais")
    save(fig,"01_distribuicoes_eletrodos.png")

    fig,ax=plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    for i,(key,val) in enumerate(spec.items()):
        s,sw=val
        for a,y in zip(ax,(s,s/s[0],sw)):
            a.semilogy(np.arange(1,len(y)+1),np.maximum(y,np.finfo(float).tiny),color=COLORS[i],label="/".join(key))
    for a,title in zip(ax,("Espectro original absoluto","Espectro original relativo","Espectro Frobenius-volume absoluto")):
        a.set(title=title,xlabel="Modo singular");a.grid(True,which="both",alpha=.2)
    ax[0].set_ylabel("V/(S/m)");ax[1].set_ylabel("s/s1");ax[2].set_ylabel("V/(S/m), massa normalizada")
    ax[0].legend(fontsize=7);save(fig,"02_espectros.png")

    fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for i,key in enumerate(spec):
        a=[r for r in profiles if (r["geometria"],r["protocolo"])==key]
        zz=[r["z_centro_mm"] for r in a];g=[r["RMS_densidade_Kelvin"] for r in a]
        ax[0].semilogy(zz,g,"o-",color=COLORS[i],label="/".join(key))
        ax[1].plot(zz,np.asarray(g)/np.nanmax(g),"o-",color=COLORS[i])
    ax[0].set(title="Densidade absoluta",ylabel="RMS volumetrico Kelvin")
    ax[1].set(title="Densidade relativa ao maximo de cada configuracao",ylabel="RMS / RMS max")
    for a in ax:a.set_xlabel("z (mm)");a.grid(alpha=.25)
    ax[0].legend(fontsize=7);save(fig,"03_sensibilidade_axial.png")
    fig,ax=plt.subplots(1,2,figsize=(13,4.6),layout="constrained")
    xx=np.arange(6)
    for i,key in enumerate(spec):
        cr=[r for r in comp if (r["geometria"],r["protocolo"])==key]
        for a,m,title in zip(ax,("norma_F_original","norma_F_Fvol"),
                             ("Componentes originais","Componentes na metrica F-volume")):
            a.bar(xx+(i-2.5)*.14,[r[m] for r in cr],.14,color=COLORS[i],label="/".join(key))
            a.set_title(title);a.set_xticks(xx,esp.COMP);a.set_ylabel("V/(S/m)");a.grid(axis="y",alpha=.2)
    ax[0].legend(fontsize=7);save(fig,"03_componentes.png")

    fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    loc=list(dict.fromkeys(c["reg"]["nome"] for c in cases));xx=np.arange(len(loc))
    for i,key in enumerate(spec):
        rr=[r for r in signal if (r["geometria"],r["protocolo"])==key]
        obs=[np.mean([r["energia_observavel_Fvol_pct"] for r in rr if r["regiao"]==a]) for a in loc]
        metric="RMS_FEM_uV" if any(np.isfinite(r["RMS_FEM_uV"]) for r in rr) else "RMS_linear_uV"
        sig=[np.mean([r[metric] for r in rr if r["regiao"]==a]) for a in loc]
        ax[0].bar(xx+(i-2.5)*.14,sig,.14,color=COLORS[i],label="/".join(key))
        ax[1].bar(xx+(i-2.5)*.14,obs,.14,color=COLORS[i])
    ax[0].set(yscale="log",title="RMS medio da perturbacao",ylabel="uV")
    ax[1].set(title="Energia observavel em Frobenius-volume",ylabel="%")
    for a in ax:a.set_xticks(xx,loc,rotation=20,ha="right");a.grid(axis="y",alpha=.2)
    ax[0].legend(fontsize=7);save(fig,"04_sinal_energia_observavel.png")

    if rows:
        met=((ru.ERR,"Erro F-volume (%)"),(ru.CON,"Concentracao (%)"),(ru.DIST,"Distancia (mm)"),
             (ru.GAIN,"Ganho de contraste"),("angulo_tensorial_ROI_graus","Angulo tensorial (graus)"),
             ("energia_direcao_ortogonal_pct","Energia ortogonal (%)"))
        for method in METHODS:
            fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
            clean=[r for r in rows if r["metodo"]==method and r["criterio"]=="residuo_igual"]
            for i,key in enumerate(spec):
                rr=[r for r in clean if (r["geometria"],r["protocolo"])==key]
                for a,(m,title) in zip(axes.flat,met):
                    vals=[np.mean([r[m] for r in rr if r["regiao"]==l]) if any(r["regiao"]==l for r in rr) else np.nan for l in loc]
                    a.bar(xx+(i-2.5)*.14,vals,.14,color=COLORS[i],label="/".join(key))
                    a.set_title(title);a.set_xticks(xx,loc,rotation=20,ha="right");a.grid(axis="y",alpha=.2)
            axes[0,0].legend(fontsize=6);fig.suptitle(method+" | FEM | residuos relativos equivalentes")
            save(fig,"05_"+method+".png")
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
        dd=list(dict.fromkeys(c["direcao"] for c in cases));xd=np.arange(len(dd))
        for i,key in enumerate(spec):
            sub=[r for r in rows if (r["geometria"],r["protocolo"])==key and r["metodo"]=="Selecionada_1217" and r["criterio"]=="residuo_igual"]
            for a,(m,title) in zip(axes.flat,met):
                vals=[]
                for d in dd:
                    p=np.array([r[m] for r in sub if r["direcao"]==d]);p=p[np.isfinite(p)]
                    vals.append(np.mean(p) if len(p) else np.nan)
                a.bar(xd+(i-2.5)*.14,vals,.14,color=COLORS[i],label="/".join(key))
                a.set_xticks(xd,dd,rotation=20,ha="right");a.set_title(title);a.grid(axis="y",alpha=.2)
        axes[0,0].legend(fontsize=6);fig.suptitle("Selecionada 12.17 | FEM | residuos iguais | direcoes tensorais")
        save(fig,"05_direcoes_Selecionada.png")
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
        rr=[r for r in rows if r["metodo"]=="Selecionada_1217"]
        for i,key in enumerate(spec):
            sub=[r for r in rr if (r["geometria"],r["protocolo"])==key and r["criterio"]=="discrepancia"]
            for a,(m,title) in zip(axes.flat,met):
                vals=[]
                for l in loc:
                    p=np.array([r[m] for r in sub if r["regiao"]==l]);p=p[np.isfinite(p)]
                    vals.append(np.mean(p) if len(p) else np.nan)
                a.bar(xx+(i-2.5)*.14,vals,.14,color=COLORS[i],label="/".join(key))
                a.set_xticks(xx,loc,rotation=20,ha="right");a.set_title(title);a.grid(axis="y",alpha=.2)
        axes[0,0].legend(fontsize=6);fig.suptitle("Selecionada 12.17 | ruido absoluto 0.01 uV | discrepancia; medias definidas")
        save(fig,"06_ruido.png")
        # Exemplos predefinidos R1, V3/V4; mesma escala fisica e cortes na ROI.
        xyz,tet=meta["coordenadas"],meta["tetra"]
        for c in cases:
            ci=c["id"]
            if not any(k[2]==ci for k in examples):continue
            fields=[v19.campo(meta,c)]+[examples.get((*k,ci)) for k in spec]
            names=["Verdade"]+["/".join(k) for k in spec]
            names=[n for n,f in zip(names,fields) if f is not None];fields=[f for f in fields if f is not None]
            fig,axes=plt.subplots(2,len(fields),figsize=(3*len(fields),6.4),layout="constrained",squeeze=False)
            maxv=max(ant.mag(f).max() for f in fields)
            norm=SymLogNorm(linthresh=maxv*1e-4,vmin=0,vmax=maxv)
            for i,(axis,pos) in enumerate(((2,c["reg"]["centro"][2]),(1,c["reg"]["centro"][1]))):
                polys,owners,areas=ant.corte_p0(xyz,tet,axis,pos)
                dims=[k for k in range(3) if k!=axis];xr=(xyz[:,dims[0]].min(),xyz[:,dims[0]].max());yr=(xyz[:,dims[1]].min(),xyz[:,dims[1]].max())
                for a,n,f in zip(axes[i],names,fields):
                    pc=ant.plot_p0(a,polys,ant.mag(f)[owners],norm,"viridis",xr,yr,
                                   "xyz"[dims[0]]+" (mm)","xyz"[dims[1]]+" (mm)")
                    a.set_title(n,fontsize=8)
                fig.colorbar(pc,ax=axes[i].tolist(),label="Magnitude Frobenius (S/m)")
            fig.suptitle(ci+" | 12.17 | residuo igual | escala comum")
            save(fig,"07_"+ci+".png")
    return figures


def executar(meta,side,orig,target,cases,out,tests,nrep,seed,somente=False,show=False,
             saveJ=True,baseline=None,oldspec=None,oldrows=None):
    t=perf_counter()
    xyz,tet,vol=meta["coordenadas"],meta["tetra"],meta["volumes"]
    G,V=v19.geometria(xyz,tet)
    check(tests,"gradientes P1 e volumes reproduzidos",
          np.allclose(G@xyz[tet],np.eye(3),atol=1e-10,rtol=0)
          and np.max(abs(G.sum(axis=2)))<1e-8 and np.allclose(V,vol,rtol=TOL,atol=0))
    Kvol=v19.assemble(tet,v19.rigidez(G,V,meta["sigma"]),len(xyz)+16)
    L,_=esp.grafo(xyz,tet,meta["centroides"],tests)
    mass=vol/vol.mean();peso=np.sqrt((mass[:,None]*F).ravel())
    Kcommon=(sp.diags(mass)+10*L).tocsc()
    solvercommon=None if somente else splu(Kcommon)
    patches={};specr={};specrows=[];profiles=[];signals=[];rows=[];examples={};erows=[];comp=[];prrows=[]
    basealpha={};targets=[None]
    rng=np.random.default_rng(seed)
    E={c["id"]:rng.standard_normal((192,nrep)) for c in cases if c["direcao"] in ("R1","Szz")}
    protocols={}
    for pn in PROTS:
        pairs,M,Q,ss=protocolo(pn);protocols[pn]=(pairs,M,Q)
        rank=posto_exato(M)
        check(tests,pn+": 192 medidas passivas e posto estrutural exato",
              len(pairs)==192 and len(np.unique(pairs,axis=0))==192
              and all(len(set(p))==4 for p in pairs)
              and rank==posto_mod(M)==Q.shape[1] and
              rel(Q@(Q.T@M),M)<TOL and (pn!=PROTS[0] or rank==98))
        for i,(a,b,c,d) in enumerate(pairs):
            prrows.append(dict(protocolo=pn,linha=i+1,inj_mais=a+1,inj_menos=b+1,med_mais=c+1,med_menos=d+1))
        print(f"  {pn}: posto estrutural {rank}")
    for name in LAYOUTS:
        print("\n"+"="*64+"\nGEOMETRIA "+name,flush=True)
        Kc,rr,ps=contatos(meta,side,name,target,tests,orig if name==LAYOUTS[0] else None)
        erows.extend(rr);patches[name]=ps
        fem=FEM(meta,Kvol,Kc,G,tests,name);J=fem.jacobiana()
        check(tests,name+": J transferencias finita",np.isfinite(J).all() and np.linalg.norm(J)>0)
        fd=validacao_fd(fem,J,tests)
        X,yl,yf=dados_fem(fem,J,cases,tests,somente)
        if name==LAYOUTS[0] and baseline is not None:
            oldJ,oldY,oldcases,pj=baseline;pa,M,_=protocols[PROTS[0]]
            check_old(meta,oldJ,oldY,oldcases,None if yf is None else (cases,yl,yf),pa,M,fem,J,tests,pj)
        gdir=out/name;gdir.mkdir()
        if saveJ:np.save(gdir/"J_transferencias_120.npy",J)
        np.savez_compressed(gdir/"transferencias.npz",indices_i=II,indices_j=JJ,referencia_eletrodo=16,
                            corrente_A=AMP,t0=fem.t0,linear=yl,
                            FEM=np.empty((0,0)) if yf is None else yf,
                            areas_mm2=np.array([r["area_mm2"] for r in rr]),erro_FD_rel=fd)
        del fem
        for pn,(pairs,M,Q0) in protocols.items():
            print("PROTOCOLO "+pn,flush=True)
            B=reducao(J,M,Q0);s,U=espectro(B);r=int(np.count_nonzero(s>s[0]*1e-10))
            check(tests,name+" "+pn+": QR-SVD conserva Frobenius",
                  np.isclose(np.linalg.norm(s),np.linalg.norm(B),rtol=TOL))
            Q=Q0
            if r<Q.shape[1]:
                Q=Q@U[:,:r];B=U[:,:r].T@B
            sref=s[0]
            if oldspec is not None and name==LAYOUTS[0] and pn==PROTS[0]:
                check(tests,"A/P0: espectro original reproduz a 12.11",r==len(oldspec) and
                      rel(s[:r],oldspec)<TOL and np.max(np.abs(s[:r]/oldspec-1))<2e-5)
            sw,Uw=espectro(B,peso)
            # As respostas na norma fisica referem-se ao MESMO produto
            # interno, com volume normalizado por V medio (unidades S/m).
            sq,g=colstats(B,meta);Fr=np.sum(sq,axis=0)
            wnorm=np.sum((peso[:,None]*X)**2,axis=0)
            lin=M@yl;Y=None if yf is None else M@yf
            qlin=Q.T@lin
            obs=100*np.sum((Uw.T@qlin/sw[:,None])**2,axis=0)/wnorm
            check(tests,name+" "+pn+": projecao observavel F-volume e Jx",
                  np.all((obs>=0)&(obs<=100+1e-5)) and rel(B@X,qlin)<TOL)
            if Y is not None:
                check(tests,name+" "+pn+": FEM no subespaco estrutural",
                      rel(Q0@(Q0.T@Y),Y)<TOL)
            specr[(name,pn)]=(s,sw)
            specrows.append(dict(geometria=name,protocolo=pn,n_medidas=len(pairs),posto_estrutural=Q0.shape[1],
                posto_numerico=r,nulidade=J.shape[1]-r,s1_original=s[0],smin_retido_original=s[r-1],
                cond_original=s[0]/s[r-1],s1_Fvol=sw[0],smin_Fvol=sw[-1],cond_Fvol=sw[0]/sw[-1],
                norma_F_original=np.linalg.norm(s),norma_F_Fvol=np.linalg.norm(sw),
                posto_rel_1e2=int(np.sum(sw/sw[0]>1e-2)),posto_rel_1e3=int(np.sum(sw/sw[0]>1e-3)),
                posto_rel_1e4=int(np.sum(sw/sw[0]>1e-4)),posto_estavel_Fvol=np.sum((sw/sw[0])**2),
                n_90_Fvol=int(np.searchsorted(np.cumsum(sw**2)/np.sum(sw**2),.90)+1),
                erro_FD_rel=fd))
            print(f"  posto {r}/{Q0.shape[1]} | s1 F-vol={sw[0]:.8e} | rank 1e-3={specrows[-1]['posto_rel_1e3']}")
            for k,q in enumerate(esp.COMP):
                comp.append(dict(geometria=name,protocolo=pn,componente=q,
                                 norma_F_original=np.sqrt(Fr[k]),
                                 norma_F_Fvol=np.sqrt(np.sum(sq[:,k]/(mass*F[k])))))
            for k in range(10):
                sel=(meta["centroides"][:,2]>=k*.01)&(meta["centroides"][:,2]<(k+1)*.01)
                g1=np.sqrt(np.average(g[sel]**2,weights=vol[sel])) if np.any(sel) else np.nan
                profiles.append(dict(geometria=name,protocolo=pn,z_centro_mm=10*k+5,
                      volume_mm3=vol[sel].sum()*1e9,RMS_densidade_Kelvin=g1))
            for j,c in enumerate(cases):
                yy=None if Y is None else Y[:,j]
                signals.append(dict(geometria=name,protocolo=pn,caso=c["id"],regiao=c["reg"]["nome"],
                     direcao=c["direcao"],h=c["h"],RMS_linear_uV=1e6*rms(lin[:,j]),
                     RMS_FEM_uV=np.nan if yy is None else 1e6*rms(yy),
                     SNR_nominal_dB=np.nan if yy is None else 20*np.log10(rms(yy)/SIG_NOISE),
                     erro_linearizacao_pct=np.nan if yy is None else 100*rel(lin[:,j],yy),
                     energia_observavel_Fvol_pct=float(np.clip(obs[j],0,100))))
            np.savez_compressed(gdir/(pn+".npz"),pares_python=pairs,M=M,Q_estrutural=Q0,
                                Q_observavel=Q,s_original=s,s_Fvol=sw,meta_sref=sref,
                                densidade_Kelvin=g,linear_V=lin,FEM_V=np.empty((0,0)) if Y is None else Y)
            if not somente:
                B/=sref
                recent=inverso(name,pn,meta,B,Q,sref,L,Kcommon,solvercommon,X,Y,cases,
                               basealpha,targets,E,out,tests,examples)
                rows.extend(recent)
                if oldrows is not None and name==LAYOUTS[0] and pn==PROTS[0]:
                    idx={(r["metodo"],r["caso"]):r for r in oldrows
                         if r["dados"]=="FEM" and r["criterio"]=="residuo_igual"
                         and r["modelo_ruido"]=="sem_ruido"}
                    sub=[r for r in recent if r["criterio"]=="residuo_igual" and
                         r["metodo"] in ("Original","Selecionada_1217")]
                    check(tests,"A/P0: metricas e beta 12.19 reproduzidas (residuo igual)",
                          len(sub)==2*len(cases) and all(
                              np.isclose(r[k],float(idx[(r["metodo"],r["caso"])][k]),rtol=3e-5,atol=1e-8)
                              for r in sub for k in (ru.ERR,ru.CON,ru.DIST,ru.GAIN,"beta")))
                ant.csv_save(out/"metricas_reconstrucao_parcial.csv",rows)
            del B
        del J
    ant.csv_save(out/"eletrodos.csv",erows);ant.csv_save(out/"protocolos.csv",prrows)
    ant.csv_save(out/"espectros.csv",specrows);ant.csv_save(out/"componentes.csv",comp)
    ant.csv_save(out/"sensibilidade_axial.csv",profiles);ant.csv_save(out/"dados_e_observabilidade.csv",signals)
    if rows:
        ant.csv_save(out/"metricas_reconstrucao.csv",rows)
        keys=("geometria","protocolo","metodo","criterio","cenario","regiao")
        met=(ru.ERR,ru.CON,ru.DIST,ru.GAIN,"angulo_tensorial_ROI_graus",
             "energia_direcao_ortogonal_pct","SPD","solucao_nula","residuo_ruidoso_pct")
        ant.csv_save(out/"estatisticas_por_regiao.csv",grupos(rows,keys,met))
        ant.csv_save(out/"estatisticas_por_direcao.csv",grupos(rows,keys[:-1]+("direcao",),met))
        # Comparacoes pareadas, geometria alterada com mesmo protocolo,
        # e protocolo alterado com mesma geometria.
        k=("geometria","protocolo","metodo","criterio","caso","cenario","realizacao")
        ix={tuple(r[x] for x in k):r for r in rows};p=[]
        check(tests,"reconstrucoes com identificacao unica",len(ix)==len(rows))
        for r in rows:
            t0=tuple(r[x] for x in k)
            for typ,ki in (("geometria", (LAYOUTS[0],)+t0[1:]),
                           ("protocolo", (t0[0],PROTS[0])+t0[2:])):
                if ki==t0 or ki not in ix:continue
                ref=ix[ki]
                p.append(dict(**{x:r[x] for x in k},comparacao=typ,
                    **{"delta_"+m:r[m]-ref[m] for m in met[:6]}))
        if p:ant.csv_save(out/"comparacoes_pareadas.csv",p)
    np.savez_compressed(out/"metadados.npz",coordenadas=xyz,tetra=tet,volumes=vol,
        sigma_ref=meta["sigma"],componentes=meta["componentes"],z_contact=meta["z_contact"],
        casos=np.array([c["id"] for c in cases]),direcoes=np.stack([c["dir"] for c in cases]),
        h=np.array([c["h"] for c in cases]),centros=np.stack([c["reg"]["centro"] for c in cases]),
        raios=np.array([c["reg"]["raio"] for c in cases]),sigma_ruido_V=SIG_NOISE,seed=seed,
        p_piso_lambda=np.array([1.5,.1,10.]),metodos=np.array(list(basealpha)),
        alpha_comum=np.array(list(basealpha.values())),alvos_residuo=np.array([]) if targets[0] is None else targets[0],
        **{f"ids_{i}":c["reg"]["ids"] for i,c in enumerate(cases)},
        **{f"ruido_{id}":e for id,e in E.items()})
    if examples:np.savez_compressed(out/"campos_exemplo.npz",**{"__".join(k):v for k,v in examples.items()})
    nfig=len(graficos(out,meta,cases,patches,specr,profiles,comp,signals,rows,examples,show))
    check(tests,"6 configuracoes e todos os dados completos",len(specrows)==6 and len(signals)==6*len(cases)
          and len(erows)==48 and nfig>=4)
    ant.csv_save(out/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    elapsed=perf_counter()-t
    print("\n"+"="*72+"\nRESUMO DAS CONFIGURACOES")
    for r in specrows:
        print(f"{r['geometria']:22s} {r['protocolo']:12s} | posto={r['posto_numerico']}/{r['posto_estrutural']} "
              f"| s1Fvol={r['s1_Fvol']:.6e} | rank(1e-3)={r['posto_rel_1e3']}")
    if rows:
        print("\nFEM limpo | residuo igual | Selecionada 12.17")
        for key in specr:
            p=[r for r in rows if (r["geometria"],r["protocolo"])==key and r["metodo"]=="Selecionada_1217" and r["criterio"]=="residuo_igual"]
            if p:print(f"{'/'.join(key):40s} | Fvol RMS={np.sqrt(np.mean([r[ru.ERR]**2 for r in p])):.4f}% "
                      f"| conc={np.nanmean([r[ru.CON] for r in p]):.4f}% | dist={np.nanmean([r[ru.DIST] for r in p]):.4f} mm")
        print(f"Nao SPD={sum(not r['SPD'] for r in rows)} | solucoes nulas={sum(r['solucao_nula'] for r in rows)}")
        print("Alvos relativos nao atingiveis (pares caso/metodo/config):",
              6*len(cases)*len(METHODS)-sum(r["criterio"]=="residuo_igual" for r in rows))
    ant.csv_save(out/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),testes_total=len(tests),
                configuracoes=6,casos=len(cases),reconstrucoes=len(rows),figuras=nfig,tempo_s=elapsed,
                n_nao_SPD=sum(not r["SPD"] for r in rows),n_nulas=sum(r["solucao_nula"] for r in rows))])
    (out/"metricas_reconstrucao_parcial.csv").unlink(missing_ok=True)
    print(f"TESTES: {sum(tests.values())}/{len(tests)} | casos={len(cases)} | reconstrucoes={len(rows)} | figuras={nfig}")
    print(f"Tempo antes da exibicao (s): {elapsed:.3f}\nResultados em: {out}")
    if show:plt.show()
    return rows


def self_test():
    tests={}
    # Integracao quadratica de Hua exata no triangulo e em quarto de area.
    T=np.array([[0.,0,0],[1,0,0],[0,1,0]])
    a,K,_=integra(np.eye(3),T,.5)
    K0=np.array([[2,1,1,-4],[1,2,1,-4],[1,1,2,-4],[-4,-4,-4,12]])*.5/12
    check(tests,"integracao Hua triangulo completo",np.allclose(K,K0) and a==.5)
    poly=clip(np.eye(3),np.array([.5,-.5,-.5]))
    a,K,_=integra(poly,T,.5)
    check(tests,"recorte triangular area 1/8 e nucleo",np.isclose(a,.125) and
          np.linalg.norm(K@np.ones(4))<1e-14 and np.linalg.eigvalsh(K).min()>-1e-14)
    p,M,Q,_=protocolo(PROTS[0]);rng=np.random.default_rng(SEED)
    A=rng.normal(size=(15,15));A=(A+A.T)/2
    E=np.eye(16)[:,:15]
    y=np.einsum("ni,ij,nj->n",E[p[:,0]]-E[p[:,1]],A,E[p[:,2]]-E[p[:,3]])
    check(tests,"mapa transferencias simetricas reproduz medidas",rel(M@A[II,JJ],y)<1e-14)
    B=rng.normal(size=(12,140));w=np.linspace(.5,2,140)
    s,U=espectro(B,w)
    check(tests,"QR-SVD com peso versus SVD direta",rel(s,np.linalg.svd(B/w,compute_uv=False))<1e-13)
    # Cilindro poligonal sintetico extrudado, tetraedros conformes.
    ns=32;zs=np.linspace(0,.1,9);a=np.arange(ns)*2*np.pi/ns
    xy=np.vstack((np.zeros((1,2)),.05*np.column_stack((np.cos(a),np.sin(a)))))
    xyz=np.vstack([np.column_stack((xy,np.full(ns+1,z))) for z in zs])
    tet=[]
    for k in range(len(zs)-1):
        for j in range(ns):
            l,m,n=sorted((0,j+1,1+(j+1)%ns))
            l,m,n=np.array([l,m,n])+k*(ns+1);L,M,N=np.array([l,m,n])+ns+1
            tet.extend(([l,m,n,N],[l,m,M,N],[l,L,M,N]))
    tet=np.asarray(tet,int);_,vol=v19.geometria(xyz,tet)
    meta=dict(coordenadas=xyz,tetra=tet,volumes=vol,centroides=xyz[tet].mean(axis=1),
              sigma=np.tile(ant.SIGMA_C,(len(tet),1)),z_contact=np.ones(16),
              eletrodos=np.arange(len(xyz),len(xyz)+16),gnd=0,componentes=np.array(esp.COMP))
    side=fronteira(meta,tests)
    cs=[];D=v19.direcoes()["R1"]
    for n,z in (("V3_inferior",.025),("V4_superior",.075)):
        c=np.array([-.02,-.01,z]);i=np.argmin(np.linalg.norm(meta["centroides"]-c,axis=1))
        cs.append(dict(id=n+"_R1_h+0.05",reg=dict(nome=n,centro=c,raio=.012,ids=np.array([i])),
                       direcao="R1",dir=D,h=H,familia="principal",ruido=True))
    # Referencia sintetica A: faces inteiras etiquetadas; exercita o
    # caminho real de conferencia com o solver da Etapa 12.19.
    T=xyz[side];ang=np.arctan2(T.mean(axis=1)[:,1],T.mean(axis=1)[:,0])
    zz=T.mean(axis=1)[:,2];tris=[];tags=[]
    for k in range(16):
        use=(np.abs(np.angle(np.exp(1j*(ang-k*np.pi/8))))<np.pi/32) & (abs(zz-.05)<.0125)
        tris.extend(side[use]);tags.extend([k]*np.count_nonzero(use))
    orig=(np.array(tris),np.array(tags));target=np.bincount(orig[1],weights=area_tri(xyz[orig[0]]),minlength=16)
    check(tests,"eletrodos sinteticos A completos para caminho MSH",np.all(target>0))
    pp,_,_,_=protocolo(PROTS[0])
    I=np.zeros((len(xyz)+16,16));e=meta["eletrodos"];k=np.arange(16)
    I[e,k]=AMP;I[e[(k+4)%16],k]=-AMP
    meta.update(correntes=I,pidx=pp[:,0],ridx=pp[:,2])
    old=v19.Direto(meta,*orig,tests)
    meta["d0"]=old.d0
    adj=np.zeros_like(I);adj[e,k]=AMP;adj[e[(k+1)%16],k]=-AMP
    gd=old.G@old.full(old.V0)[tet];ga=old.G@old.full(old.lu.solve(adj[old.free]))[tet]
    P=gd[:,:,pp[:,0]];R=ga[:,:,pp[:,2]]
    C=np.stack((P[:,0]*R[:,0],P[:,0]*R[:,1]+P[:,1]*R[:,0],
                P[:,0]*R[:,2]+P[:,2]*R[:,0],P[:,1]*R[:,1],
                P[:,1]*R[:,2]+P[:,2]*R[:,1],P[:,2]*R[:,2]),axis=2)
    oldJ=(-C*vol[:,None,None]/AMP).transpose(1,0,2).reshape(192,-1)
    ys=[]
    for c in cs:
        ids=c["reg"]["ids"];vals=v19.campo(meta,c)[ids]
        yf,yl,_=old.delta(ids,vals);ys.append(np.column_stack((yl,yf)))
    with tempfile.TemporaryDirectory() as d:
        out=Path(d);np.save(out/"V_direto.npy",old.full(old.V0))
        rows=executar(meta,side,orig,target,cs,out,tests,2,SEED,False,False,False,
                      (oldJ,np.stack(ys,axis=2),[c["id"] for c in cs],out))
        check(tests,"fluxo sintetico completo 3 x 2, artefatos",len(rows)>0 and
              all((out/f).is_file() for f in ("testes.csv","metricas_reconstrucao.csv","02_espectros.png","comparacoes_pareadas.csv")))
    with tempfile.TemporaryDirectory() as d:
        out=Path(d);tt={}
        rows=executar(meta,side,orig,target,cs,out,tt,2,SEED,True,False,True)
        check(tests,"modo somente espectro e salvamento da base J",not rows and
              all((out/n/"J_transferencias_120.npy").is_file() for n in LAYOUTS)
              and (out/"03_componentes.png").is_file() and all(tt.values()))
    print(f"SELF-TEST 12.20: {sum(tests.values())}/{len(tests)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--malha",type=Path,default=v19.MALHA)
    p.add_argument("--pasta-j",type=Path,default=BASE/"jacobiana_3D"/CASO)
    p.add_argument("--pasta-espectral",type=Path,default=BASE/"espectral_J_3D"/CASO)
    p.add_argument("--pasta-linear",type=Path,default=BASE/"linearizacao_3D"/CASO)
    p.add_argument("--pasta-1219",type=Path,default=P19)
    p.add_argument("--saida",type=Path,default=BASE/"distribuicao_eletrodos_3D")
    p.add_argument("--rapido",action="store_true");p.add_argument("--somente-espectro",action="store_true")
    p.add_argument("--sem-graficos",action="store_true");p.add_argument("--sem-salvar-j",action="store_true")
    p.add_argument("--realizacoes",type=int,default=NREP);p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    print("="*72+"\nETAPA 12.20 - DISTRIBUICAO DE ELETRODOS ANISOTROPICA 3D\n"+"="*72)
    if a.self_test:self_test();return
    if a.realizacoes<2:p.error("realizacoes >= 2")
    if not a.malha.is_file():raise FileNotFoundError(f"Malha nao encontrada: {a.malha}. Use --malha CAMINHO.")
    tests={}
    meta,oldJ,_,sold,_,regs,_,_=ant.carregar(a.pasta_j,a.pasta_espectral,a.pasta_linear,H,tests)
    orig=v19.ler_superficie(a.malha,meta,tests);side=fronteira(meta,tests)
    area=area_tri(meta["coordenadas"][orig[0]])
    target=np.bincount(orig[1],weights=area,minlength=16)
    check(tests,"areas originais positivas e proximas entre si",np.all(target>0) and np.std(target)/np.mean(target)<.02)
    print("Areas alvo (mm2):",target*1e6)
    md=ant.read_npz(a.pasta_1219/"casos_e_dados.npz")
    check(tests,"12.19 aprovada, mesma malha, caso e ordem das medidas",
          ant.validar_csv(a.pasta_1219/"testes.csv") and
          all(np.array_equal(md[k],meta[k]) for k in ("coordenadas","tetra","volumes","componentes","pidx","ridx")) and
          np.array_equal(md["sigma_ref"],meta["sigma"]) and len(md["casos"])==82)
    cases=casos_reais(meta,regs,a.rapido,tests)
    for c in cases:
        i=list(md["casos"]).index(c["id"])
        check(tests,c["id"]+": caso identico ao da 12.19",
              np.array_equal(md[f"ids_{i}"],c["reg"]["ids"]) and np.array_equal(md["direcoes"][i],c["dir"])
              and md["h"][i]==c["h"],False)
    nrep=min(a.realizacoes,3) if a.rapido else a.realizacoes
    su="_espectro" if a.somente_espectro else "_rapido" if a.rapido else ""
    out=ant.pasta_nova(a.saida/f"{CASO}_seed{a.seed}_n{nrep}{su}")
    print("Saida:",out,flush=True)
    oldrows=None if a.somente_espectro else ru.ler_csv(a.pasta_1219/"metricas_realizacoes.csv")
    executar(meta,side,orig,target,cases,out,tests,nrep,a.seed,a.somente_espectro,
             not a.sem_graficos,not a.sem_salvar_j,(oldJ,md["dados_V"],md["casos"],a.pasta_j),
             oldspec=sold,oldrows=oldrows)


if __name__=="__main__":main()
