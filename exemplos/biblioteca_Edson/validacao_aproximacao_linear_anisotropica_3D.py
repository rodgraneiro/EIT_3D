# -*- coding: utf-8 -*-
"""Etapa 12.13: validacao da aproximacao linear anisotropica 3D.
Usa a malha e as classes da biblioteca Edson, e os dados da Etapa 12.9.
Resolve FEM para perturbacoes finitas de tres regioes P0. Nao usa PyVista.
O incremento volumetrico e remontado de B.T@Sigma@B, sem usar J.
"""
from pathlib import Path
from time import perf_counter
import csv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, norm as sparse_norm
import matplotlib.pyplot as plt

PASTA = Path(__file__).resolve().parent
NOME_MALHA = PASTA / "cilindro_3D_16eletrodos.msh"
PASTA_J = PASTA / "resultados_3D" / "jacobiana_3D" / "Caso_C_z1"
PASTA_RESULTADOS = PASTA / "resultados_3D" / "linearizacao_3D"
NE = 16
I = 1.0e-3
SKIP = 3
SIGMA_C = np.array([3., .5, .4, 2., .3, 1.])
COMP = ("Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz")
PESOS_F = np.array([1., 2., 2., 1., 2., 1.])
D_BRUTO = np.array([.8, -.6, .4, -.5, .3, .7])
INCLUSOES = (
    ("P1_central", (0., 0., .05), .010),
    ("P2_periferica", (.035, 0., .05), .010),
    ("P3_axial", (.035, 0., .08), .010),
)
AMPLITUDES = (.0125, .025, .05, .1, .2, .4, .8)  # S/m
SINAL = +1  # +1 ou -1; cada execucao utiliza o mesmo sinal
BLOCO = 512
TOL_RES = 1e-10
TOL_IDENTIDADE = 1e-9
TOL_TANGENTE = 1e-8
TOL_DADOS_REL = 1e-6
TOL_DADOS_ABS_V = 1e-11
LIMITES_ERRO_PCT = (1., 5., 10.)  # criterios ilustrativos, nao testes
VERIFICAR_REMONTAGEM_COMPLETA = True
MOSTRAR_GRAFICOS = True
DPI = 180


def salvar_csv(path, linhas):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def check(tests, nome, ok, imprimir=True):
    tests[nome] = bool(ok)
    if imprimir or not ok:
        print(f"{nome}: {bool(ok)}")
    if not ok:
        raise ValueError(f"Validacao reprovada: {nome}")


def relativo(a, b):
    """Erro relativo ||a-b|| / ||b||."""
    d = np.linalg.norm(b)
    return np.linalg.norm(a-b)/d if d > 0 else (0. if np.all(a == b) else np.inf)


def residuo(K, X, R):
    return np.max(np.linalg.norm(K@X-R, axis=0)/np.linalg.norm(R, axis=0))


def tensores(s):
    """Converte (...,6) na matriz simetrica (...,3,3)."""
    s = np.asarray(s, float)
    return s[..., np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]


def selecionar_medidas(B, eletrodos):
    """L: 16 vetores de observacao; linhas: 192 pares passivos.
    Numeracao interna dos indices Python inicia em 0.
    """
    n = B.shape[0]
    e = np.asarray(eletrodos, int)
    if B.shape != (n, NE) or e.shape != (NE,) or len(np.unique(e)) != NE:
        raise ValueError("Dimensoes de injecao/eletrodos inesperadas.")
    Ie = B[e]
    esperado = np.zeros_like(Ie)
    p = np.arange(NE)
    esperado[p, p] = I
    esperado[(p+SKIP+1) % NE, p] = -I
    if not np.array_equal(Ie, esperado) or np.count_nonzero(B) != 2*NE:
        raise ValueError("A matriz de correntes nao corresponde ao Skip-3.")
    passivos = Ie == 0.
    pares = passivos & np.roll(passivos, -1, axis=0)
    if not (np.all(passivos.sum(axis=0) == 14) and np.all(pares.sum(axis=0) == 12)):
        raise ValueError("Selecao de pares passivos incorreta.")
    L = np.zeros((n, NE))
    L[e, p] = 1.
    L[np.roll(e, -1), p] = -1.
    pidx, ridx = np.nonzero(pares.T)  # padrao primeiro, par depois
    return L, pidx, ridx, passivos, pares


def observacoes(L, V, pidx, ridx):
    return (L.T @ V)[ridx, pidx]


def gradientes_malha(mesh):
    """Reutiliza B e Volume de LinearTetrahedronAnisotropic."""
    elementos = mesh.physical_elements_idx
    if list(elementos) != list(range(mesh.NumberOfPhysicalElements)):
        raise ValueError("Indices dos tetraedros nao consecutivos.")
    tet = np.asarray(mesh.msh_topology, int)
    elems = [mesh.Elements[i] for i in elementos]
    B = np.stack([e.B for e in elems])
    vol = np.array([e.Volume for e in elems])
    topo = np.stack([e.Topology for e in elems])
    if (tet.shape != (len(elems), 4) or not np.array_equal(tet, topo)
            or B.shape != (len(elems), 3, 4)
            or not np.isfinite(B).all() or not np.isfinite(vol).all()
            or np.any(vol <= 0)):
        raise ValueError("Geometria dos tetraedros inconsistente.")
    return tet, B, vol, elems


def assemble_local(local, topo, n, gnd):
    """Monta incrementos esparsos com projecao do GND (delta K_gnd=0)."""
    r = np.repeat(topo, 4, axis=1).ravel()
    c = np.tile(topo, (1, 4)).ravel()
    a = local.reshape(-1)
    ok = (r != gnd) & (c != gnd) & (a != 0)
    D = sp.coo_matrix((a[ok], (r[ok], c[ok])), shape=(n, n)).tocsr()
    D.sum_duplicates()
    D.eliminate_zeros()
    return D


def perturbacao_independente(tet, G, vol, sigma, direcao, h, n, gnd):
    """Remonta a CONTRIBUICAO VOLUMETRICA perturbada localmente.
    Usa K_e(sigma)=volume*B.T*Sigma*B, sem usar Kxx,...,Kzz nem J.
    Subtrai as matrizes locais originais e aplica a projecao do GND.
    O contato e a diagonal unitaria de referencia nao mudam.
    """
    idx = np.flatnonzero(np.any(direcao != 0., axis=1))
    if not len(idx):
        raise ValueError("Direcao de perturbacao nula.")
    S0 = tensores(sigma[idx])
    S1 = tensores(sigma[idx] + h*direcao[idx])
    if np.linalg.eigvalsh(S1).min() <= 0:
        raise ValueError("Perturbacao gera um tensor nao positivo definido.")
    b = G[idx]
    base = vol[idx, None, None]*(b.transpose(0, 2, 1)@S0@b)
    pert = vol[idx, None, None]*(b.transpose(0, 2, 1)@S1@b)
    return assemble_local(pert-base, tet[idx], n, gnd)



def norma_tensor(s):
    return np.sqrt(np.sum(np.asarray(s)**2*PESOS_F,axis=-1))


def incremento_unitario(tet,G,vol,direcao,n,gnd):
    idx=np.flatnonzero(np.any(direcao!=0.,axis=1))
    if not len(idx):
        raise ValueError("Inclusao sem tetraedros.")
    b=G[idx]
    local=vol[idx,None,None]*(b.transpose(0,2,1)@tensores(direcao[idx])@b)
    return assemble_local(local,tet[idx],n,gnd)


def diferenca_ok(a,b):
    """Tolerancia absoluta + relativa, em V; evita exigir precisao
    relativa impossivel para sinais muito pequenos."""
    return np.linalg.norm(a-b) <= (TOL_DADOS_REL*np.linalg.norm(b)
                                   +TOL_DADOS_ABS_V*np.sqrt(b.size))


def testar_unidades():
    print("\nTESTES UNITARIOS")
    tests={}
    D=D_BRUTO/norma_tensor(D_BRUTO)
    check(tests,"tensor simetrico com norma de Frobenius unitaria",
          np.array_equal(tensores(D),tensores(D).T) and
          np.isclose(np.linalg.norm(tensores(D),"fro"),1.,rtol=1e-14))
    # Tetraedro unitario conhecido, com no 0 aterrado.
    G=np.array([[[-1.,1.,0.,0.],[-1.,0.,1.,0.],[-1.,0.,0.,1.]]])
    tet=np.array([[0,1,2,3]])
    vol=np.array([1./6.]);sig=SIGMA_C[None,:]
    direcao=D[None,:]
    DK=incremento_unitario(tet,G,vol,direcao,4,0)
    fl=perturbacao_independente(tet,G,vol,sig,direcao,.2,4,0)
    check(tests,"afinidade da montagem volumetrica e GND",
          np.allclose(fl.toarray(),.2*DK.toarray(),rtol=1e-12,atol=1e-15)
          and not np.any(DK.toarray()[0]) and not np.any(DK.toarray()[:,0]))
    try:
        perturbacao_independente(tet,G,vol,sig,-sig,2.,4,0)
        rejeitou=False
    except ValueError:
        rejeitou=True
    check(tests,"rejeicao de tensor nao positivo definido",rejeitou)
    # Problema algebrico conhecido: K(h) = I+h*diag(1,2,3).
    # y(h) = (I+h*D)^-1 R, derivada = -D R.
    K=np.eye(3); DD=np.diag([1.,2.,3.]); R=np.ones((3,2))
    V=np.linalg.solve(K,R); T=-DD@V
    erros=[]; relativos=[]
    for h in (1e-3,5e-4,2.5e-4):
        Kh=K+h*DD
        X=np.linalg.solve(Kh,R)
        inc=np.linalg.solve(Kh,-h*DD@V)
        check(tests,f"identidade de incremento h={h:g}",
              np.allclose(X-V,inc,rtol=1e-11,atol=1e-14))
        er=np.linalg.norm(inc-h*T)
        erros.append(er);relativos.append(er/np.linalg.norm(inc))
    check(tests,"resto de ordem dois em exemplo conhecido",
          np.all(np.abs(np.log2(np.array(erros[:-1])/erros[1:])-2.)<.02))
    check(tests,"erro relativo de ordem um em exemplo conhecido",
          np.all(np.abs(np.log2(np.array(relativos[:-1])/relativos[1:])-1.)<.02))
    print(f"Testes unitarios: {len(tests)}/{len(tests)}")
    return tests


def carregar(tests):
    caminho=PASTA_J/"metadados_J.npz"
    with np.load(caminho,allow_pickle=False) as z:
        meta={k:z[k] for k in z.files}
    # Nome efetivamente usado no arquivo da Etapa 12.9.
    J=np.load(PASTA_J/"J_diferencias_passivas.npy",mmap_mode="r",allow_pickle=False)
    Vsalvo=np.load(PASTA_J/"V_direto.npy",allow_pickle=False)
    sigma=np.asarray(meta["sigma"],float)
    nt=len(meta["tetra"])
    check(tests,"Etapa 12.9 validada por diferencas finitas",
          bool(meta["aprovado"]) and bool(meta["FD_executada"]))
    check(tests,"parametros e ordem da Jacobiana",
          sigma.shape==(nt,6) and J.shape==(192,6*nt) and
          tuple(meta["componentes"])==COMP and
          str(meta["ordem_colunas"])=="6*elemento+componente (base zero)" and
          str(meta["unidades_J"])=="V/(S/m)")
    check(tests,"condutividade de referencia Caso C",
          np.isfinite(sigma).all() and np.allclose(sigma,SIGMA_C,rtol=0.,atol=1e-14)
          and np.min(np.linalg.eigvalsh(tensores(sigma)))>0.)
    z=np.asarray(meta["z_contact"],float)
    check(tests,"impedancias de contato fixas e positivas",
          z.shape==(NE,) and np.isfinite(z).all() and np.all(z>0.))
    check(tests,"dados anteriores finitos e dimensoes consistentes",
          Vsalvo.shape==meta["correntes"].shape and
          Vsalvo.shape==(len(meta["coordenadas"])+NE,NE) and
          np.isfinite(Vsalvo).all() and meta["d0"].shape==(192,) and
          np.isfinite(meta["d0"]).all())
    return meta,J,Vsalvo,sigma,z


def montar_problema(sigma,z,nome):
    # Importacao apenas quando o FEM e executado, para permitir testes
    # unitarios independentes das bibliotecas locais.
    from mesh import HuaElectrodes3DAnisotropic
    from forwardProblem_3D import forward_problem_3D
    mesh=HuaElectrodes3DAnisotropic(NumberOfEletrodes=NE,nome_msh=str(NOME_MALHA))
    mesh.ReadMesh()
    if sigma.shape!=(mesh.NumberOfPhysicalElements,6):
        raise ValueError("Numero de tetraedros da malha difere do metadado.")
    mesh.SetSigmaAnisotropicElementsHua3D(sigma.copy())
    mesh.SetZContactElectrodes3D(z.copy())
    mesh.CalcKGlobalSparse3D()
    tet,G,vol,_=gradientes_malha(mesh)
    xyz=np.asarray(mesh.Coordinates)[:mesh.NumberOfPhysicalNodes].copy()
    gnd=int(mesh.GndNode)
    e=np.asarray(mesh.ElectrodeNodes,int).ravel()
    prob=forward_problem_3D(mesh,V_imposto=[[gnd,0.]],
                           SkipPattern=SKIP,VirtualNode=True,I=I,
                           name=nome,imageSave=False)
    prob.apply_boundary_conditions_sparse()
    V=np.asarray(prob.Solve())
    K=prob.KGlobal.tocsc()
    R=np.asarray(prob.vetor_corrente_cond_contorno)
    B=np.asarray(prob.corrente)
    L,p,r,pas,pares=selecionar_medidas(B,e)
    return dict(xyz=xyz,tet=tet,G=G,vol=vol,gnd=gnd,e=e,K=K,R=R,B=B,
                L=L,p=p,r=r,pas=pas,pares=pares,V=V,
                padroes=np.asarray(prob.CurrentPatterns),Solver=prob.Solver,
                nfat=prob.NumberOfFactorizations)


def verificar_geometria(b,meta,tests,prefixo):
    def chk(nome,ok):
        check(tests,prefixo+": "+nome,ok)
    chk("mesma malha, ordem de nos e tetraedros",
        np.array_equal(b["xyz"],meta["coordenadas"]) and
        np.array_equal(b["tet"],meta["tetra"]))
    chk("volumes e centroides consistentes",
        np.allclose(b["vol"],meta["volumes"],rtol=TOL_IDENTIDADE,atol=0.) and
        np.allclose(b["xyz"][b["tet"]].mean(axis=1),meta["centroides"],
                    rtol=0.,atol=1e-14) and np.all(b["vol"]>0))
    chk("mesmos eletrodos e GND", np.array_equal(b["e"],meta["eletrodos"])
        and b["gnd"]==int(meta["gnd"]) and b["gnd"] not in b["e"])
    chk("mesmas correntes e padroes",
        np.array_equal(b["B"],meta["correntes"]) and
        np.array_equal(b["padroes"],meta["padroes"]) and
        np.array_equal(b["R"],b["B"]))
    chk("mesmas 192 medidas diferenciais passivas",
        np.array_equal(b["L"],meta["L"]) and np.array_equal(b["p"],meta["pidx"])
        and np.array_equal(b["r"],meta["ridx"]) and
        np.array_equal(b["pas"],meta["passivos"]) and
        np.array_equal(b["pares"],meta["pares"]) and len(b["p"])==192)
    chk("simetria e solucao FEM de referencia",
        sparse_norm(b["K"]-b["K"].T)/sparse_norm(b["K"])<TOL_IDENTIDADE
        and np.isfinite(b["V"]).all()
        and residuo(b["K"],b["V"],b["R"])<=TOL_RES
        and np.max(np.abs(b["V"][b["gnd"]]))<1e-12 and b["nfat"]==1)


def medidas(b,V):
    return observacoes(b["L"],V,b["p"],b["r"])


def regioes(b,tests,pasta):
    ctr=b["xyz"][b["tet"]].mean(axis=1)
    volume_total=b["vol"].sum()
    res=[];rows=[];ocupados=np.zeros(len(ctr),bool)
    dir_unit=D_BRUTO/norma_tensor(D_BRUTO)
    for nome,c,r in INCLUSOES:
        c=np.asarray(c,float)
        if c.shape!=(3,) or not np.isfinite(c).all() or r<=0:
            raise ValueError("Centro ou raio invalido.")
        ids=np.flatnonzero(np.linalg.norm(ctr-c,axis=1)<=r)
        check(tests,nome+": inclusao P0 nao vazia e sem sobreposicao",
              len(ids)>0 and not np.any(ocupados[ids]))
        ocupados[ids]=True
        v=b["vol"][ids]
        vn=4*np.pi*r**3/3
        centro=np.average(ctr[ids],axis=0,weights=v)
        direcao=np.zeros((len(ctr),6))
        direcao[ids]=dir_unit
        row=dict(inclusao=nome,n_elementos=len(ids),raio_m=r,
                 centro_x_m=c[0],centro_y_m=c[1],centro_z_m=c[2],
                 centro_real_x_m=centro[0],centro_real_y_m=centro[1],
                 centro_real_z_m=centro[2],
                 volume_m3=v.sum(),volume_nominal_m3=vn,
                 desvio_volume_pct=100*(v.sum()/vn-1),
                 fracao_dominio_pct=100*v.sum()/volume_total)
        rows.append(row)
        res.append(dict(nome=nome,c=c,raio=r,ids=ids,direcao=direcao,volume=v.sum()))
        print(f"{nome}: {len(ids)} tetraedros | volume={1e9*v.sum():.3f} mm3 "
              f"| desvio vs esfera nominal={row['desvio_volume_pct']:+.2f}%")
    salvar_csv(pasta/"inclusoes.csv",rows)
    np.savez_compressed(pasta/"inclusoes.npz",centroides=ctr,
        componentes=np.asarray(COMP),direcao_unitaria=dir_unit,
        nomes=np.asarray([r["nome"] for r in res]),
        centros=np.asarray([r["c"] for r in res]),
        raios=np.asarray([r["raio"] for r in res]),
        volumes=np.asarray([r["volume"] for r in res]),
        **{r["nome"]+"_elementos_python":r["ids"] for r in res})
    return res,ctr


def produtos_J(J,regs,meta,tests):
    nt=J.shape[1]//6
    D=np.column_stack([r["direcao"].ravel() for r in regs])
    Y=np.zeros((J.shape[0],len(regs)))
    norms=np.empty((nt,6))
    linhas2=np.zeros(J.shape[0])
    for a in range(0,nt,BLOCO):
        z=min(a+BLOCO,nt)
        M=np.asarray(J[:,6*a:6*z])
        if not np.isfinite(M).all():
            raise ValueError("J contem valores nao finitos.")
        Y+=M@D[6*a:6*z]
        norms[a:z]=np.linalg.norm(M.reshape(J.shape[0],z-a,6),axis=0)
        linhas2+=np.sum(M*M,axis=1)
    check(tests,"normas da J reproduzem metadados (colunas e linhas)",
          np.allclose(norms,meta["normas_elementos"],rtol=1e-10,atol=1e-20)
          and np.allclose(np.sqrt(linhas2),meta["normas_linhas"],rtol=1e-10,atol=1e-20))
    print("Norma Frobenius J:",np.linalg.norm(norms),"V/(S/m)")
    for i,r in enumerate(regs):
        r["Jd"]=Y[:,i]
        check(tests,r["nome"]+": resposta linear nao nula",
              np.isfinite(Y[:,i]).all() and np.linalg.norm(Y[:,i])>0)
    return Y


def tangentes(b,regs,tests):
    K,V=b["K"],b["V"]
    gnd=b["gnd"]
    for r in regs:
        DK=incremento_unitario(b["tet"],b["G"],b["vol"],
                                r["direcao"],K.shape[0],gnd)
        rhs=-(DK@V)
        dv=np.column_stack([b["Solver"](rhs[:,p]) for p in range(NE)])
        direct=medidas(b,dv)
        err=relativo(direct,r["Jd"])
        check(tests,r["nome"]+": tangente direta concorda com J",
              np.isfinite(dv).all() and relativo(K@dv,rhs)<=TOL_RES
              and err<=TOL_TANGENTE)
        print(f"  Erro relativo Jd versus tangente direta: {err:.3e}")
        r["DK"]=DK
        r["tangente"]=direct
        r["erro_tangente"]=err


def calcular_caso(b,reg,sigma,h,d0,tests):
    t=perf_counter()
    nome=f"{reg['nome']} h={h:+g}"
    ids=reg["ids"]
    eig=np.linalg.eigvalsh(tensores(sigma[ids]+h*reg["direcao"][ids]))
    check(tests,nome+": tensor perturbado SPD",np.isfinite(eig).all() and
          eig.min()>0.,False)
    K=b["K"]; V0=b["V"]; R=b["R"]; gnd=b["gnd"]
    # Remonta as matrizes locais de condutividade perturbada, sem usar J.
    delta=perturbacao_independente(b["tet"],b["G"],b["vol"],sigma,
                                   reg["direcao"],h,K.shape[0],gnd)
    er_aff=sparse_norm(delta-h*reg["DK"])/sparse_norm(h*reg["DK"])
    Kp=(K+delta).tocsc()
    check(tests,nome+": montagem afim e simetria",
          er_aff<=TOL_IDENTIDADE and
          sparse_norm(Kp-Kp.T)/sparse_norm(Kp)<=TOL_IDENTIDADE
          and delta.getrow(gnd).nnz==0 and delta.getcol(gnd).nnz==0,False)
    # Uma nova fatoracao para o problema nao linear. Mesmo contato e GND.
    lu=splu(Kp)
    Vp=lu.solve(R)
    # Identidade exata de resolvente; evita cancelamento numerico ao
    # subtrair potenciais grandes (inclusive eletrodos ativos).
    rhs_inc=-(delta@V0)
    inc=lu.solve(rhs_inc)
    rr=residuo(Kp,Vp,R)
    ri=relativo(Kp@inc,rhs_inc)
    check(tests,nome+": residuos e GND",
          np.isfinite(Vp).all() and np.isfinite(inc).all()
          and rr<=TOL_RES and ri<=TOL_RES
          and np.max(np.abs(Vp[gnd]))<1e-12
          and np.max(np.abs(inc[gnd]))<1e-12,False)
    rec=R.T@Vp
    check(tests,nome+": reciprocidade eletrica",
          relativo(rec,rec.T)<=TOL_IDENTIDADE,False)
    dpert=medidas(b,Vp)
    delta_sub=dpert-d0
    dreal=medidas(b,inc)
    check(tests,nome+": incremento exato versus subtracao direta",
          diferenca_ok(delta_sub,dreal),False)
    dlin=h*reg["Jd"]
    e=dreal-dlin
    nr=np.linalg.norm(dreal)
    nl=np.linalg.norm(dlin)
    err=np.linalg.norm(e)
    check(tests,nome+": mudancas finitas e nao nulas",
          np.isfinite(dreal).all() and np.isfinite(dlin).all() and nr>0 and nl>0,False)
    row=dict(inclusao=reg["nome"],h_S_m=h,amplitude_S_m=abs(h),
             contraste_Frobenius_pct=100*abs(h)/norma_tensor(SIGMA_C),
             n_elementos=len(ids),volume_m3=reg["volume"],
             autovalor_min_S_m=eig.min(),autovalor_max_S_m=eig.max(),
             norma_real_V=nr,norma_linear_V=nl,
             RMS_real_uV=1e6*nr/np.sqrt(len(dreal)),
             RMS_linear_uV=1e6*nl/np.sqrt(len(dreal)),
             RMS_resto_uV=1e6*err/np.sqrt(len(dreal)),
             max_resto_uV=1e6*np.max(np.abs(e)),
             norma_resto_V=err,erro_relativo_pct=100*err/nr,
             erro_relativo_vs_linear_pct=100*err/nl,
             mudanca_vs_d0_pct=100*nr/np.linalg.norm(d0),
             RMS_real_uV_por_cm3=1e6*nr/np.sqrt(len(dreal))/(1e6*reg["volume"]),
             cosseno=float(np.clip(np.dot(dlin,dreal)/(nl*nr),-1.,1.)),
             ganho_proj=np.dot(dlin,dreal)/(nl*nl),
             erro_subtracao_rel=relativo(delta_sub,dreal),
             erro_afinidade=er_aff,residuo_direto=rr,residuo_incremento=ri,
             tempo_s=perf_counter()-t)
    vals=dict(dpert=dpert,delta_real=dreal,delta_subtracao=delta_sub,
              delta_linear=dlin,resto=e)
    del lu,Vp,inc
    return row,vals,Kp


def verificar_remontagem(b,meta,sigma,z,reg,h,Kp,dreal,d0,tests):
    print("\nVALIDACAO ADICIONAL - REMONTAGEM COMPLETA PELA BIBLIOTECA")
    S=sigma+h*reg["direcao"]
    fresh=montar_problema(S,z,"Linearizacao_verificacao_completa")
    verificar_geometria(fresh,meta,tests,"remontagem")
    err=sparse_norm(fresh["K"]-Kp)/sparse_norm(h*reg["DK"])
    d=medidas(fresh,fresh["V"])-d0
    erro_d=relativo(d,dreal)
    check(tests,"remontagem completa reproduz K perturbada",
          err<=TOL_IDENTIDADE)
    check(tests,"remontagem completa reproduz variacao de medidas",
          diferenca_ok(d,dreal))
    print(f"Caso conferido: {reg['nome']} h={h:+g} S/m")
    print(f"Erro K completo vs incremento (referencia ||delta K||): {err:.3e}")
    print(f"Erro relativo da variacao de medidas: {erro_d:.3e}")
    return dict(inclusao=reg["nome"],h_S_m=h,erro_K_rel_delta=err,
                erro_medidas_rel=erro_d)
def resumo_amplitudes(regs,linhas,pasta):
    res=[]
    print("\nRESUMO - CONVERGENCIA E AMPLITUDES TESTADAS")
    for r in regs:
        ls=[x for x in linhas if x["inclusao"]==r["nome"]]
        h=np.array([x["amplitude_S_m"] for x in ls])
        abs_e=np.array([x["norma_resto_V"] for x in ls])
        rel_e=np.array([x["erro_relativo_pct"] for x in ls])
        # Estimativa nos tres primeiros pontos (menores contrastes).
        k=min(3,len(h))
        def ordem(y):
            return (float(np.polyfit(np.log(h[:k]),np.log(y[:k]),1)[0])
                    if k>=2 and np.all(y[:k]>0) else np.nan)
        v=dict(inclusao=r["nome"],n_casos=len(ls),
               ordem_resto_abs=ordem(abs_e),ordem_erro_rel=ordem(rel_e),
               erro_pct_h_min=rel_e[0],erro_pct_h_max=rel_e[-1],
               resposta_RMS_uV_h_min=ls[0]["RMS_real_uV"],
               resposta_RMS_uV_h_max=ls[-1]["RMS_real_uV"])
        for limite in LIMITES_ERRO_PCT:
            aprov=h[rel_e<=limite]
            v[f"maior_h_testado_erro_ate_{limite:g}pct_S_m"]=max(aprov) if len(aprov) else np.nan
        res.append(v)
        print(f"{r['nome']}: ordem abs={v['ordem_resto_abs']:.4f} | "
              f"ordem rel={v['ordem_erro_rel']:.4f} | erro min/max h="
              f"{rel_e[0]:.6g}% / {rel_e[-1]:.6g}%")
        for limite in LIMITES_ERRO_PCT:
            a=v[f"maior_h_testado_erro_ate_{limite:g}pct_S_m"]
            print(f"  Maior |h| TESTADO com erro <= {limite:g}%: "
                  +(f"{a:g} S/m" if np.isfinite(a) else "nenhum"))
    salvar_csv(pasta/"resumo_linearizacao.csv",res)
    return res


def figuras(b,regs,ctr,linhas,vetores,pasta):
    # Projecoes dos centroides selecionados, nao cortes/interpolacoes.
    from matplotlib.patches import Circle
    cores=("#2563eb","#16a34a","#ea580c")
    cols=[cores[i] if i<len(cores) else plt.cm.tab10(i%10)
          for i in range(len(regs))]
    def save(fig,name,show=True):
        fig.savefig(pasta/name,dpi=DPI)
        if not MOSTRAR_GRAFICOS or not show:
            plt.close(fig)
    fig,axs=plt.subplots(len(regs),2,figsize=(9.0,3.6*len(regs)),
                         squeeze=False,layout="constrained")
    fig.set_constrained_layout_pads(h_pad=.09,hspace=.10)
    for i,reg in enumerate(regs):
        for j,(ax0,ax1) in enumerate(((0,1),(0,2))):
            ax=axs[i,j]
            ax.scatter(1e3*b["xyz"][:,ax0],1e3*b["xyz"][:,ax1],
                       s=1,c="#aab4bf",alpha=.17,rasterized=True)
            ids=reg["ids"];p=reg["c"]
            ax.scatter(1e3*ctr[ids,ax0],1e3*ctr[ids,ax1],
                       s=11,c=[cols[i]],alpha=.85,rasterized=True)
            ax.add_patch(Circle((1e3*p[ax0],1e3*p[ax1]),1e3*reg["raio"],
                                fill=False,ls="--",lw=1.3,color=cols[i]))
            ax.set(aspect="equal",xlabel="xyz"[ax0]+" (mm)",
                   ylabel="xyz"[ax1]+" (mm)",
                   title=f"{reg['nome']} - {'xyz'[ax0].upper()}{'xyz'[ax1].upper()}")
            ax.grid(alpha=.2)
    fig.suptitle("Projecoes dos centroides das inclusoes P0\n"
                 "Circulo tracejado: projecao da esfera nominal")
    save(fig,"01_localizacao_inclusoes.png",False)

    fig,axs=plt.subplots(1,len(regs),figsize=(4.4*len(regs),4.5),
                         squeeze=False,layout="constrained")
    for i,(ax,reg) in enumerate(zip(axs.ravel(),regs)):
        rs=[r for r in linhas if r["inclusao"]==reg["nome"]]
        h=[r["amplitude_S_m"] for r in rs]
        ax.loglog(h,[r["RMS_real_uV"] for r in rs],"o-",color=cols[i],label="FEM")
        ax.loglog(h,[r["RMS_linear_uV"] for r in rs],"s--",color="#333333",label="J delta sigma")
        ax.set(title=reg["nome"],xlabel="|h| (S/m)",ylabel="RMS da variacao (uV)")
        ax.grid(True,which="both",alpha=.25);ax.legend(fontsize=9)
    fig.suptitle("Variacao das 192 medidas diferenciais: FEM versus Jacobiana")
    save(fig,"02_resposta_FEM_versus_linear.png")

    fig,ax=plt.subplots(figsize=(8.5,5),layout="constrained")
    for i,reg in enumerate(regs):
        rs=[r for r in linhas if r["inclusao"]==reg["nome"]]
        h=np.array([r["amplitude_S_m"] for r in rs])
        y=np.array([r["RMS_resto_uV"] for r in rs])
        ax.loglog(h,np.where(y>0,y,np.nan),"o-",color=cols[i],label=reg["nome"])
        if i==0 and y[0]>0:
            ax.loglog(h,y[0]*(h/h[0])**2,"k:",label="Referencia O(h^2)")
    ax.set(xlabel="|h| (S/m)",ylabel="RMS do resto (uV)",title="Erro absoluto de linearizacao")
    ax.grid(True,which="both",alpha=.25);ax.legend()
    save(fig,"03_resto_absoluto.png")

    fig,ax=plt.subplots(figsize=(8.5,5),layout="constrained")
    for i,reg in enumerate(regs):
        rs=[r for r in linhas if r["inclusao"]==reg["nome"]]
        h=np.array([r["amplitude_S_m"] for r in rs])
        y=np.array([r["erro_relativo_pct"] for r in rs])
        ax.loglog(h,np.where(y>0,y,np.nan),"o-",color=cols[i],label=reg["nome"])
    for l in LIMITES_ERRO_PCT:
        ax.axhline(l,c="grey",ls=":",alpha=.65)
        ax.text(.98,l,f"{l:g}%",ha="right",va="bottom",
                transform=ax.get_yaxis_transform(),fontsize=9,color="grey")
    ax.set(xlabel="|h| (S/m)",ylabel="Erro relativo a variacao FEM (%)",
           title="Erro relativo de linearizacao")
    ax.grid(True,which="both",alpha=.25);ax.legend()
    save(fig,"04_erro_relativo.png")

    fig,axs=plt.subplots(len(regs),1,figsize=(11,3.1*len(regs)),squeeze=False,
                         layout="constrained")
    for i,(ax,reg) in enumerate(zip(axs.ravel(),regs)):
        valor=vetores[reg["nome"]][-1]
        m=np.arange(1,len(valor["delta_real"])+1)
        ax.plot(m,1e6*valor["delta_real"],".-",ms=3,label="FEM")
        ax.plot(m,1e6*valor["delta_linear"],".--",ms=3,label="Linear")
        for k in range(1,NE):
            ax.axvline(12*k+.5,color="grey",alpha=.12)
        ax.set(xlabel="Indice da medida (12 por padrao)",ylabel="Variacao (uV)",
               title=f"{reg['nome']} | h = {SINAL*AMPLITUDES[-1]:g} S/m")
        ax.grid(alpha=.2); ax.legend()
    fig.suptitle("Resposta diferencial real e prevista - maior amplitude")
    save(fig,"05_perfis_maior_amplitude.png",False)

    fig,ax=plt.subplots(figsize=(8.5,5),layout="constrained")
    for i,reg in enumerate(regs):
        rs=[r for r in linhas if r["inclusao"]==reg["nome"]]
        h=[r["amplitude_S_m"] for r in rs]
        ax.loglog(h,[r["RMS_real_uV_por_cm3"] for r in rs],"o-",
                  color=cols[i],label=reg["nome"])
    ax.set(xlabel="|h| (S/m)",ylabel="RMS da variacao / volume da inclusao (uV/cm3)",
           title="Resposta eletrica normalizada pelo volume discretizado")
    ax.grid(True,which="both",alpha=.25);ax.legend()
    save(fig,"06_resposta_por_volume.png")
    return 6


def main():
    inicio=perf_counter()
    print("="*72)
    print("ETAPA 12.13 - VALIDACAO DA APROXIMACAO LINEAR ANISOTROPICA 3D")
    print("="*72)
    if (not NOME_MALHA.is_file() or BLOCO<=0 or DPI<=0 or SINAL not in (-1,1)
            or len(AMPLITUDES)<2 or not np.isfinite(AMPLITUDES).all()
            or np.any(np.asarray(AMPLITUDES)<=0) or np.any(np.diff(AMPLITUDES)<=0)
            or not INCLUSOES or len(set(r[0] for r in INCLUSOES))!=len(INCLUSOES)):
        raise ValueError(f"Configuracao invalida ou malha ausente: {NOME_MALHA}")
    tests=testar_unidades()
    print("\nVALIDACAO DOS ARQUIVOS DA ETAPA 12.9")
    meta,J,Vsalvo,sigma,z=carregar(tests)
    print("\nREPRODUCAO DO PROBLEMA DIRETO DE REFERENCIA")
    b=montar_problema(sigma,z,"Linearizacao_Caso_C_base")
    verificar_geometria(b,meta,tests,"base")
    d0=medidas(b,b["V"])
    d0_indep=(b["V"][b["e"]]-np.roll(b["V"][b["e"]],-1,axis=0)).T[b["pares"].T]
    check(tests,"d0 reproduz as diferencas diretas dos eletrodos",
          relativo(d0,d0_indep)<=TOL_IDENTIDADE)
    check(tests,"d0 reproduz as medidas salvas da Etapa 12.9",
          relativo(d0,meta["d0"])<=TOL_IDENTIDADE)
    check(tests,"V de referencia reproduz os potenciais salvos",
          relativo(b["V"],Vsalvo)<=TOL_IDENTIDADE)
    check(tests,"V salvo atende ao sistema de referencia",
          residuo(b["K"],Vsalvo,b["R"])<=TOL_RES)
    print(f"Malha: {len(b['xyz'])} nos, {len(b['tet'])} tetraedros")
    print(f"d0: RMS={1e3*np.linalg.norm(d0)/np.sqrt(len(d0)):.9f} mV")
    print("Contato (ohm m2):",z)
    print("GND (Python):",b["gnd"])
    print("Direcao tensorial unitaria:",D_BRUTO/norma_tensor(D_BRUTO))
    print("||Sigma_C||F:",norma_tensor(SIGMA_C),"S/m")

    base=PASTA_RESULTADOS/PASTA_J.name
    if SINAL<0:
        base=base.with_name(base.name+"_sinal_negativo")
    pasta=base;run=1
    while pasta.exists():
        run+=1;pasta=base.with_name(f"{base.name}_run{run:02d}")
    pasta.mkdir(parents=True,exist_ok=False)
    print("\nINCLUSOES")
    regs,ctr=regioes(b,tests,pasta)
    min_eig=min(float(np.min(np.linalg.eigvalsh(tensores(
        sigma[r["ids"]]+SINAL*h*r["direcao"][r["ids"]]))))
        for r in regs for h in AMPLITUDES)
    check(tests,"todas as amplitudes configuradas preservam SPD",min_eig>0.)
    print(f"Menor autovalor previsto: {min_eig:.9e} S/m")
    print("\nPRODUTOS JACOBIANA E VALIDACAO DA TANGENTE")
    produtos_J(J,regs,meta,tests)
    tangentes(b,regs,tests)
    del J,Vsalvo
    nfat=b["nfat"]
    linhas=[];vetores={};remontagem=None
    print("\nVARREDURA DE AMPLITUDES FINITAS")
    print(f"{'Inclusao':<17}{'h (S/m)':>10}{'RMS FEM (uV)':>16}"
          f"{'RMS lin (uV)':>16}{'Erro (%)':>13}{'min eig':>12}{'Tempo (s)':>12}")
    for reg in regs:
        vs=[]
        for aa in AMPLITUDES:
            h=SINAL*aa
            row,v,Kp=calcular_caso(b,reg,sigma,h,d0,tests)
            nfat+=1
            linhas.append(row);vs.append(v)
            print(f"{reg['nome']:<17}{h:10.4g}{row['RMS_real_uV']:16.8g}"
                  f"{row['RMS_linear_uV']:16.8g}{row['erro_relativo_pct']:13.6g}"
                  f"{row['autovalor_min_S_m']:12.6g}{row['tempo_s']:12.3f}",flush=True)
            # Conferencia independente no caso periferico de maior amplitude.
            alvo=regs[min(1,len(regs)-1)]["nome"]
            if VERIFICAR_REMONTAGEM_COMPLETA and reg["nome"]==alvo and aa==AMPLITUDES[-1]:
                remontagem=verificar_remontagem(b,meta,sigma,z,reg,h,Kp,v["delta_real"],d0,tests)
                nfat+=1
                salvar_csv(pasta/"remontagem_completa.csv",[remontagem])
            del Kp
            salvar_csv(pasta/"metricas_linearizacao.csv",linhas)
        vetores[reg["nome"]]=vs
        np.savez_compressed(pasta/f"{reg['nome']}_dados.npz",
            h_S_m=SINAL*np.asarray(AMPLITUDES),d0=d0,componentes=np.asarray(COMP),
            sigma_ref=SIGMA_C,direcao_unitaria=D_BRUTO/norma_tensor(D_BRUTO),
            elementos_python=reg["ids"],volume_m3=reg["volume"],centro_m=reg["c"],
            raio_m=reg["raio"],pidx=b["p"],ridx=b["r"],padroes=b["padroes"],
            z_contact=z,gnd=b["gnd"],J_direcao=reg["Jd"],
            erro_tangente=reg["erro_tangente"],
            **{k:np.stack([v[k] for v in vs]) for k in vs[0]})
    ntest=len(regs)*len(AMPLITUDES)
    check(tests,"todos os casos de amplitude executados",len(linhas)==ntest)
    check(tests,"contagem esperada de fatoracoes",
          nfat==1+ntest+int(VERIFICAR_REMONTAGEM_COMPLETA))
    resumo_amplitudes(regs,linhas,pasta)
    nfig=figuras(b,regs,ctr,linhas,vetores,pasta)
    salvar_csv(pasta/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    salvar_csv(pasta/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),
        testes_total=len(tests),casos=ntest,fatoracoes=nfat,figuras=nfig,
        menor_autovalor_S_m=min_eig,tempo_s=perf_counter()-inicio)])
    print("\n"+"="*72)
    print(f"TESTES: {sum(tests.values())}/{len(tests)}")
    print("Casos de amplitude finita:",ntest)
    print("Fatoracoes (incluindo base e eventual verificacao completa):",nfat)
    print("Figuras:",nfig)
    print("Jacobiana reutilizada, sem nova montagem de J.")
    print("Tempo antes da exibicao (s):",perf_counter()-inicio)
    print("Resultados em:",pasta)
    print("="*72)
    if MOSTRAR_GRAFICOS:
        plt.show()
    plt.close("all")


if __name__=="__main__":
    main()
