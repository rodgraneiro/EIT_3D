# -*- coding: utf-8 -*-
"""Etapa 12.14 - inverso anisotropico 3D linearizado, Tikhonov ordem zero.

Executar em biblioteca_Edson, ao lado dos scripts 12.9, 12.11 e 12.13.
Usa os resultados salvos, sem remontar J, sem nova SVD de J e sem FEM.
Dependencias: numpy, matplotlib. Nenhuma dependencia de PyVista.
python inverso_anisotropico_3D_tikhonov.py --self-test
"""
from pathlib import Path
from time import perf_counter
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import SymLogNorm

PASTA = Path(__file__).resolve().parent
BASE = PASTA / "resultados_3D"
PASTA_J = BASE / "jacobiana_3D" / "Caso_C_z1"
PASTA_ESPECTRAL = BASE / "espectral_J_3D" / "Caso_C_z1"
PASTA_LINEAR = BASE / "linearizacao_3D" / "Caso_C_z1"
PASTA_RESULTADOS = BASE / "inverso_linear_3D"
COMP = ("Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz")
PESOS_F = np.array([1., 2., 2., 1., 2., 1.])
SIGMA_C = np.array([3., .5, .4, 2., .3, 1.])
NOMES = ("P1_central", "P2_periferica", "P3_axial")
H = .05  # S/m, mesma amplitude positiva testada para P1, P2 e P3
ALPHA_REL = 1e-3  # alpha/s1 demonstrativo, nao otimo universal
ALPHAS_REL = np.logspace(-6, -1, 21)
BLOCO = 512  # tetraedros por bloco
MOSTRAR_GRAFICOS = True
DPI = 150
TOL = 1e-8


def check(tests, nome, ok, imprimir=True):
    tests[nome] = bool(ok)
    if imprimir or not ok:
        print(f"{nome}: {bool(ok)}", flush=True)
    if not ok:
        raise ValueError(f"Validacao reprovada: {nome}")


def rel(a, b):
    return np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny)


def rms(a):
    return np.linalg.norm(a)/np.sqrt(a.size)


def tensores(a):
    return np.asarray(a)[..., np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]


def mag(a):
    return np.sqrt(np.sum(np.asarray(a)**2*PESOS_F, axis=-1))


def norma_vol(a, vol):
    return np.sqrt(np.dot(vol, mag(a)**2))


def read_npz(path):
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo necessario nao encontrado: {path}")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def csv_save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def validar_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return bool(rows) and all(r["aprovado"].strip().lower() in ("true", "1") for r in rows)


def pasta_nova(base):
    p = base
    i = 1
    while p.exists():
        i += 1
        p = base.with_name(f"{base.name}_run{i:02d}")
    p.mkdir(parents=True, exist_ok=False)
    return p


def coef_tikhonov(s, b, alpha):
    """s: (r,), b=U.T@y: (r,k). Retorna coeficientes em V."""
    return (s/(s*s+alpha*alpha))[:, None]*b


def carregar(pj, pe, pl, h, tests):
    for nome, p in (("Jacobiana", pj), ("Espectral", pe), ("Linearizacao", pl)):
        print(f"Fonte {nome}: {p}")
    meta = read_npz(pj/"metadados_J.npz")
    jp = pj/"J_diferencias_passivas.npy"  # nome efetivo da Etapa 12.9
    J = np.load(jp, mmap_mode="r", allow_pickle=False)
    xyz, tet = meta["coordenadas"], meta["tetra"]
    vol, ctr, sig = meta["volumes"], meta["centroides"], meta["sigma"]
    nt = len(vol)
    check(tests, "Jacobiana previamente validada por FD",
          bool(meta["aprovado"]) and bool(meta["FD_executada"]) and
          validar_csv(pj/"testes.csv"))
    check(tests, "Etapas 12.11 e 12.13 com testes aprovados",
          validar_csv(pe/"testes.csv") and validar_csv(pl/"testes.csv"))
    check(tests, "dimensoes, unidades e ordem da Jacobiana",
          J.shape == (192, 6*nt) and J.dtype == np.float64 and
          tuple(meta["componentes"]) == COMP and
          str(meta["ordem_colunas"]) == "6*elemento+componente (base zero)" and
          str(meta["unidades_J"]) == "V/(S/m)")
    check(tests, "malha e topologia validas", xyz.ndim == 2 and xyz.shape[1] == 3
          and tet.shape == (nt, 4) and np.issubdtype(tet.dtype, np.integer)
          and np.all((tet >= 0) & (tet < len(xyz))) and np.isfinite(xyz).all()
          and np.all(np.diff(np.sort(tet, axis=1), axis=1) > 0))
    T = xyz[tet]
    check(tests, "volumes e centroides coerentes",
          vol.shape == (nt,) and np.isfinite(vol).all() and np.all(vol > 0)
          and np.allclose(abs(np.linalg.det(T[:, 1:]-T[:, :1]))/6, vol,
                          rtol=1e-8, atol=0)
          and np.allclose(T.mean(axis=1), ctr, rtol=0, atol=1e-14))
    del T
    check(tests, "Caso C, contato e referencia SPD",
          sig.shape == (nt, 6) and np.allclose(sig, SIGMA_C, rtol=0, atol=1e-14)
          and np.linalg.eigvalsh(tensores(sig)).min() > 0
          and meta["z_contact"].shape == (16,) and np.all(meta["z_contact"] == 1))
    p, r = meta["pidx"], meta["ridx"]
    k = np.arange(16)
    I = np.zeros((16, 16))
    I[k, k], I[(k+4)%16, k] = 1e-3, -1e-3
    mask = (I == 0) & np.roll(I == 0, -1, axis=0)
    pp, rr = np.nonzero(mask.T)
    check(tests, "protocolo Skip-3, 1 mA, 192 medidas na ordem original",
          np.array_equal(meta["padroes"], np.column_stack((k+1, (k+4)%16+1)))
          and np.array_equal(meta["correntes"][meta["eletrodos"]], I)
          and np.array_equal(pp, p) and np.array_equal(rr, r)
          and np.array_equal(meta["pares"], mask)
          and meta["d0"].shape == (192,) and np.isfinite(meta["d0"]).all())
    E = read_npz(pe/"espectro_Original.npz")
    S, Ufull, R = E["s"], E["U_esquerda"], E["R"]
    rk = int(E["posto"])
    check(tests, "espectro original sem reparametrizacao",
          S.shape == (192,) and Ufull.shape == (192, 192)
          and R.shape == (192, 192) and np.isfinite(R).all()
          and E["escala_colunas"].shape == (6*nt,) and
          np.all(E["escala_colunas"] == 1) and str(E["unidade"]) == "V/(S/m)")
    check(tests, "posto 98 e valores singulares ordenados",
          np.isfinite(S).all() and S[0] > 0 and np.all(S >= 0)
          and np.all(np.diff(S) <= 0) and rk == int(E["posto_estrutural"]) == 98
          and np.count_nonzero(S > float(E["rtol"])*S[0]) == rk)
    check(tests, "ortonormalidade de U e identidade espectral de R",
          rel(Ufull.T@Ufull, np.eye(192)) < TOL and
          rel(R.T@R, (Ufull*S**2)@Ufull.T) < TOL)
    U, s = Ufull[:, :rk], S[:rk]
    estruct = read_npz(pe/"mapa_estrutural.npz")
    Q = estruct["U_permitido"]
    check(tests, "subespaco estrutural e ordem de medidas",
          int(estruct["posto_exato"]) == rk and Q.shape == U.shape
          and rel(Q.T@Q, np.eye(rk)) < TOL and rel(Q@(Q.T@U), U) < TOL
          and np.array_equal(estruct["pidx"], p) and np.array_equal(estruct["ridx"], r))
    check(tests, "norma de J registrada coincide com espectro",
          np.isclose(np.linalg.norm(S), np.linalg.norm(meta["normas_elementos"]),
                     rtol=TOL, atol=0))
    regs, ys, xs = [], [], []
    inc = read_npz(pl/"inclusoes.npz")
    check(tests, "centroides e componentes das inclusoes",
          np.array_equal(inc["componentes"], meta["componentes"])
          and np.allclose(inc["centroides"], ctr, rtol=0, atol=1e-14)
          and tuple(inc["nomes"]) == NOMES)
    occupied = np.zeros(nt, dtype=bool)
    for j, nome in enumerate(NOMES):
        d = read_npz(pl/f"{nome}_dados.npz")
        ind = np.flatnonzero(np.isclose(d["h_S_m"], h, rtol=1e-12, atol=1e-14))
        if len(ind) != 1:
            raise ValueError(f"{nome}: h={h:g} nao encontrado univocamente. "
                             f"Disponiveis: {d['h_S_m']}")
        i = ind.item()
        ids, direcao = d["elementos_python"], d["direcao_unitaria"]
        c, raio = d["centro_m"], float(d["raio_m"])
        check(tests, nome+": mesma referencia e ordem de medidas",
              np.array_equal(d["componentes"], meta["componentes"])
              and np.allclose(d["sigma_ref"], sig, rtol=0, atol=1e-14)
              and rel(d["d0"], meta["d0"]) < TOL and
              all(np.array_equal(d[key], meta[key]) for key in
                  ("pidx", "ridx", "padroes", "z_contact", "gnd")))
        check(tests, nome+": inclusao P0 e direcao validas",
              np.issubdtype(ids.dtype, np.integer) and len(ids)>0
              and np.array_equal(ids, np.flatnonzero(np.linalg.norm(ctr-c, axis=1)<=raio))
              and np.array_equal(ids, inc[nome+"_elementos_python"])
              and not np.any(occupied[ids]) and np.allclose(c, inc["centros"][j])
              and np.isclose(raio, inc["raios"][j])
              and np.isclose(vol[ids].sum(), float(d["volume_m3"]), rtol=TOL, atol=0)
              and direcao.shape == (6,) and np.isclose(mag(direcao), 1, rtol=TOL)
              and np.allclose(direcao, inc["direcao_unitaria"]))
        occupied[ids] = True
        x = np.zeros_like(sig)
        x[ids] = h*direcao
        ylin, yfem = d["delta_linear"][i], d["delta_real"][i]
        check(tests, nome+": dados FEM e linearizados coerentes",
              ylin.shape == yfem.shape == (192,) and np.isfinite(ylin).all()
              and np.isfinite(yfem).all() and np.linalg.norm(ylin)>0
              and np.linalg.norm(yfem)>0 and rel(ylin, h*d["J_direcao"]) < TOL
              and rel(yfem-ylin, d["resto"][i]) < 1e-6
              and float(d["erro_tangente"]) < TOL
              and np.linalg.eigvalsh(tensores(sig+x)).min() > 0)
        print(f"  h={h:+g} S/m; RMS FEM={1e6*rms(yfem):.9g} uV; "
              f"erro linearizacao={100*rel(ylin,yfem):.6g}%")
        regs.append(dict(nome=nome, ids=ids, centro=c, raio=raio))
        xs.append(x.ravel())
        ys.extend((ylin, yfem))
    return meta, J, U, s, Q, regs, np.column_stack(xs), np.column_stack(ys)


def blocos(J):
    for a in range(0, J.shape[1], 6*BLOCO):
        b = min(J.shape[1], a+6*BLOCO)
        yield slice(a, b), np.asarray(J[:, a:b])


def analisar_J(J, U, s, Q, X, meta, tests):
    """Recupera V por blocos, valida a base e calcula JX e V.T X.
    Nenhuma matriz de ordem n x n ou V completa e armazenada."""
    r = len(s)
    ortho = np.zeros((r, r))
    proj = np.zeros((r, X.shape[1]))
    JX = np.zeros((J.shape[0], X.shape[1]))
    lin2 = np.zeros(J.shape[0])
    fuga2 = 0.
    errcol = 0.
    normas = meta["normas_elementos"].ravel()
    for ib, (sl, A) in enumerate(blocos(J)):
        if not np.isfinite(A).all():
            raise ValueError("J nao finita.")
        V = (A.T@U)/s
        ortho += V.T@V
        proj += V.T@X[sl]
        JX += A@X[sl]
        lin2 += np.sum(A*A, axis=1)
        fuga2 += np.linalg.norm(A-Q@(Q.T@A))**2
        errcol += np.linalg.norm(np.linalg.norm(A, axis=0)-normas[sl])**2
        if ib % 20 == 0:
            print(f"  Bloco de validacao: {sl.stop}/{J.shape[1]} colunas", flush=True)
    check(tests, "normas de todas as linhas e colunas reproduzidas",
          np.sqrt(errcol)/np.linalg.norm(normas) < TOL
          and rel(np.sqrt(lin2), meta["normas_linhas"]) < TOL)
    check(tests, "J no subespaco estrutural de medidas",
          np.sqrt(fuga2)/np.linalg.norm(normas) < TOL)
    err = rel(ortho, np.eye(r))
    print(f"Erro de ortonormalidade dos {r} modos direitos: {err:.3e}")
    check(tests, "V.T V = I (todos os modos retidos)", err < TOL)
    check(tests, "JX reproduz a expansao modal",
          rel(JX, U@(s[:, None]*proj)) < TOL)
    return proj, JX


def varrer(U, s, X, Y, proj, regs, alpha_rel, tests):
    b = U.T@Y
    fora = Y-U@b
    target = np.repeat(X, 2, axis=1)
    proj2 = np.repeat(proj, 2, axis=1)
    norms2 = np.sum(target*target, axis=0)
    null2 = norms2-np.sum(proj2*proj2, axis=0)
    check(tests, "energia observavel nao excede energia verdadeira",
          np.all(null2 >= -1e-9*norms2))
    null2 = np.maximum(null2, 0)
    check(tests, "dados no subespaco observavel (sem ruido)",
          np.max(np.linalg.norm(fora, axis=0)/np.linalg.norm(Y, axis=0)) < 1e-5)
    grid = np.unique(np.r_[ALPHAS_REL, alpha_rel])
    rows = []
    erros = np.empty((len(grid), Y.shape[1]))
    res = np.empty_like(erros)
    ns = np.empty_like(erros)
    for i, ar in enumerate(grid):
        alpha = ar*s[0]
        C = coef_tikhonov(s, b, alpha)
        # Pitagoras: erro em row(J) mais componente no nucleo.
        a_error = np.sqrt(np.sum((C-proj2)**2, axis=0)+null2)
        residuos = U@(s[:, None]*C)-Y
        res[i] = 100*np.linalg.norm(residuos, axis=0)/np.linalg.norm(Y, axis=0)
        erros[i] = 100*a_error/np.sqrt(norms2)
        ns[i] = np.linalg.norm(C, axis=0)
        filtros = s*s/(s*s+alpha*alpha)
        df = filtros.sum()
        for k in range(Y.shape[1]):
            rows.append(dict(inclusao=regs[k//2]["nome"], dados=("linear" if k%2==0 else "FEM"),
                             alpha_rel=ar, alpha_V_por_S_m=alpha,
                             residuo_rel_pct=res[i,k], residuo_RMS_uV=1e6*rms(residuos[:,k]),
                             erro_param_Eucl_pct=erros[i,k], norma_solucao=ns[i,k],
                             graus_liberdade_efetivos=df,
                             fracao_energia_observavel_pct=100*(1-null2[k]/norms2[k]),
                             limite_erro_nucleo_pct=100*np.sqrt(null2[k]/norms2[k])))
    check(tests, "trade-off Tikhonov: residuo cresce e norma diminui",
          np.all(np.diff(res, axis=0) >= -1e-8)
          and np.all(np.diff(ns, axis=0) <= 1e-10*np.maximum(1, ns[:-1])))
    return dict(grid=grid, rows=rows, erro=erros, res=res, norma=ns, b=b,
                C=coef_tikhonov(s,b,alpha_rel*s[0]), null2=null2, norms2=norms2)


def reconstruir(J, U, s, X, Y, proj, scan, alpha_rel, tests):
    C = scan["C"]
    Xrec = np.zeros((J.shape[1], Y.shape[1]))
    Xproj = np.zeros_like(X)
    Yrec = np.zeros_like(Y)
    Yproj = np.zeros((J.shape[0], X.shape[1]))
    alpha = alpha_rel*s[0]
    for sl, A in blocos(J):
        v = (A.T@U)/s
        Xrec[sl] = v@C
        Xproj[sl] = v@proj
        Yrec += A@Xrec[sl]
        Yproj += A@Xproj[sl]
    check(tests, "reconstrucoes finitas", np.isfinite(Xrec).all() and np.isfinite(Xproj).all())
    check(tests, "J vezes reconstrucao concorda com predicao espectral",
          rel(Yrec, U@(s[:, None]*C)) < TOL)
    check(tests, "projecao observavel preserva Jx verdadeiro",
          rel(Yproj, U@(s[:, None]*proj)) < TOL)
    errs = 100*np.linalg.norm(Xrec-np.repeat(X,2,axis=1),axis=0)/np.sqrt(scan["norms2"])
    ix = np.argmin(abs(scan["grid"]-alpha_rel))
    check(tests, "erro de parametros direto versus identidade de Pitagoras",
          np.allclose(errs, scan["erro"][ix], rtol=TOL, atol=1e-8))
    # Verificacao das equacoes normais SEM montar J.T J.
    grad2 = np.zeros(Y.shape[1])
    rhs2 = np.zeros(Y.shape[1])
    for sl, A in blocos(J):
        rhs = A.T@Y
        g = A.T@(Yrec-Y)+alpha*alpha*Xrec[sl]
        rhs2 += np.sum(rhs*rhs,axis=0)
        grad2 += np.sum(g*g,axis=0)
    grad_err = np.sqrt(grad2/rhs2)
    print("Max. residuo relativo das equacoes normais:", grad_err.max())
    check(tests, "estacionariedade de Tikhonov para todos os casos",
          np.max(grad_err)<TOL)
    return Xrec, Xproj, Yrec, grad_err


def metricas(meta, regs, X, Y, Xrec, Xproj, Yrec, scan, grad, pasta, h, ar, tests):
    vol, sig, ctr = meta["volumes"], meta["sigma"], meta["centroides"]
    rows = []
    for j, reg in enumerate(regs):
        x = X[:,j].reshape(-1,6)
        xp = Xproj[:,j].reshape(-1,6)
        ids = reg["ids"]
        rec_l = Xrec[:,2*j].reshape(-1,6)
        rec_f = Xrec[:,2*j+1].reshape(-1,6)
        for k, a in enumerate((rec_l, rec_f)):
            col = 2*j+k
            dados = ("linear", "FEM")[k]
            ev = np.linalg.eigvalsh(tensores(sig+a))
            energy = vol*mag(a)**2
            centro = np.average(ctr, axis=0, weights=energy)
            ganho = np.dot(a.ravel(),x.ravel())/np.dot(x.ravel(),x.ravel())
            erro_vol = norma_vol(a-x,vol)/norma_vol(x,vol)
            erro_comp = [np.sqrt(np.dot(vol,(a[:,q]-x[:,q])**2)/
                                 np.dot(vol,x[:,q]**2)) for q in range(6)]
            ibest = int(np.argmin(scan["erro"][:,col]))
            row = dict(inclusao=reg["nome"], dados=dados, h_S_m=h, alpha_rel=ar,
                       RMS_dados_uV=1e6*rms(Y[:,col]),
                       RMS_residuo_uV=1e6*rms(Yrec[:,col]-Y[:,col]),
                       erro_medidas_pct=100*rel(Yrec[:,col],Y[:,col]),
                       erro_param_Eucl_pct=100*rel(a,x),
                       erro_param_F_vol_pct=100*erro_vol,
                       energia_verdadeira_observavel_Eucl_pct=100*np.linalg.norm(xp)**2/np.linalg.norm(x)**2,
                       erro_minimo_Eucl_nucleo_pct=100*rel(xp,x),
                       energia_rec_na_inclusao_F_vol_pct=100*energy[ids].sum()/energy.sum(),
                       ganho_projecao_verdade=ganho,
                       distancia_centro_energia_mm=1e3*np.linalg.norm(centro-reg["centro"]),
                       max_magnitude_rec_S_m=mag(a).max(),
                       autovalor_min_S_m=ev.min(), n_elementos_nao_SPD=int(np.count_nonzero(ev[:,0]<=0)),
                       SPD=bool(ev.min()>0), residuo_equacoes_normais_rel=grad[col],
                       alpha_rel_oraculo_Eucl=scan["grid"][ibest],
                       erro_oraculo_Eucl_pct=scan["erro"][ibest,col],
                       **{f"erro_{q}_vol_pct":100*v for q,v in zip(COMP,erro_comp)})
            rows.append(row)
            check(tests, reg["nome"]+" "+dados+": metricas e autovalores finitos",
                  np.isfinite(ev).all() and np.isfinite(erro_vol)
                  and energy.sum()>0 and np.isfinite(centro).all())
            print(f"{reg['nome']:15s} {dados:6s} | erro dados={row['erro_medidas_pct']:.5g}% "
                  f"| erro param. Eucl={row['erro_param_Eucl_pct']:.5g}% "
                  f"| erro F-vol={row['erro_param_F_vol_pct']:.5g}% "
                  f"| energia observavel={row['energia_verdadeira_observavel_Eucl_pct']:.5g}% "
                  f"| min eig={ev.min():.6g} | SPD={row['SPD']}")
            if not row["SPD"]:
                print("  ATENCAO: solucao linear nao fisicamente admissivel. Nao fazer clipping.")
        np.savez_compressed(pasta/f"{reg['nome']}_reconstrucao.npz",
            componentes=np.array(COMP), h_S_m=h, alpha_rel=ar, elementos_python=ids,
            centro_m=reg["centro"], raio_m=reg["raio"],
            delta_sigma_real=x, delta_sigma_projetada=xp,
            delta_sigma_rec_linear=rec_l, delta_sigma_rec_FEM=rec_f,
            sigma_rec_linear=sig+rec_l, sigma_rec_FEM=sig+rec_f,
            delta_d_linear=Y[:,2*j], delta_d_FEM=Y[:,2*j+1],
            delta_d_rec_linear=Yrec[:,2*j], delta_d_rec_FEM=Yrec[:,2*j+1])
    csv_save(pasta/"metricas_reconstrucao.csv", rows)
    return rows


def corte_p0(xyz, tet, eixo, pos, eps=1e-12):
    """Interseccao real plano-tetraedro, um poligono/elemento, sem media.
    Em face coplanar compartilhada, adota traco do lado positivo quando
    disponivel. Retorna vertices 2D, donos (indices Python) e areas em m2."""
    ax = [i for i in range(3) if i != eixo]
    coord = xyz[tet]
    dist = coord[:,:,eixo]-pos
    dist[np.abs(dist)<=eps] = 0.
    candidatos = np.flatnonzero((dist.min(axis=1)<=0)&(dist.max(axis=1)>=0))
    faces, itens = {}, []
    for e in candidatos:
        d, t = dist[e], coord[e]
        zeros = np.flatnonzero(d==0)
        pontos = [t[i,ax] for i in zeros]
        for i in range(4):
            for j in range(i+1,4):
                if d[i]*d[j]<0:
                    f=d[i]/(d[i]-d[j])
                    pontos.append((t[i]+f*(t[j]-t[i]))[ax])
        unicos = []
        for p in pontos:
            if not any(np.linalg.norm(p-q)<=eps for q in unicos):
                unicos.append(p)
        if len(unicos)<3:
            continue
        p = np.array(unicos)
        if len(p)>4:
            raise ValueError("Interseccao invalida com mais de quatro vertices.")
        v = p-p.mean(axis=0)
        p = p[np.argsort(np.arctan2(v[:,1],v[:,0]))]
        area = .5*abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))
        if area<=eps**2:
            continue
        if len(zeros)==3:
            chave = tuple(sorted(tet[e,zeros]))
            positivo = bool(d.max()>0)
            anterior = faces.get(chave)
            if anterior is None or (positivo and not anterior[0]):
                faces[chave] = (positivo, p, e, area)
        else:
            itens.append((p,e,area))
    itens.extend((p,e,a) for _,p,e,a in faces.values())
    if not itens:
        return [], np.empty(0,dtype=int), np.empty(0)
    polys, owners, areas = zip(*itens)
    return list(polys), np.array(owners), np.array(areas)


def plot_p0(ax, polys, values, norm, cmap, xr, yr, xlab, ylab):
    pc = PolyCollection([1e3*p for p in polys], array=values, cmap=cmap, norm=norm,
                        edgecolors="face", linewidths=.12)
    ax.add_collection(pc)
    ax.set(xlim=1e3*np.asarray(xr), ylim=1e3*np.asarray(yr), xlabel=xlab, ylabel=ylab)
    ax.set_aspect("equal")
    return pc


def figuras(meta, regs, X, Y, Xrec, Xproj, Yrec, scan, rows, pasta, ar, h, tests, mostrar):
    count=0
    def save(fig,name,keep=False):
        nonlocal count
        fig.savefig(pasta/name,dpi=DPI,bbox_inches="tight")
        count+=1
        if not (mostrar and keep):
            plt.close(fig)
    colors=["#2563eb","#16a34a","#ea580c"]
    grid=scan["grid"]
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for j,reg in enumerate(regs):
        for k,ls in enumerate(("--","-")):
            col=2*j+k
            for ax,y in zip(axes,(scan["res"][:,col],scan["erro"][:,col],scan["norma"][:,col])):
                ax.loglog(grid,np.maximum(y,1e-15),ls,color=colors[j],
                          label=reg["nome"]+" "+("linear","FEM")[k])
    for ax,title,ylabel in zip(axes,("Ajuste dos dados","Erro dos parametros","Norma da solucao"),
                               ("Erro relativo (%)","Erro euclidiano (%)","Norma euclidiana (S/m)")):
        ax.axvline(ar,color="black",ls=":",label="alpha escolhido")
        ax.set(xlabel="alpha/s1",ylabel=ylabel,title=title)
        ax.grid(True,which="both",alpha=.25)
    axes[0].legend(fontsize=7)
    save(fig,"01_varredura_tikhonov.png",True)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    for j,ax in enumerate(axes):
        for k,ls in enumerate(("--","-")):
            c=2*j+k
            ax.loglog(np.maximum(scan["res"][:,c],1e-15),scan["norma"][:,c],
                      ls+"o",ms=3,label=("Linear","FEM")[k])
            i=np.argmin(abs(grid-ar))
            ax.scatter(scan["res"][i,c],scan["norma"][i,c],marker="x",s=70,c="black",zorder=5)
        ax.set(title=regs[j]["nome"],xlabel="Residuo relativo (%)",ylabel="Norma da solucao (S/m)")
        ax.grid(True,which="both",alpha=.25); ax.legend()
    fig.suptitle("Curvas L - cruz: alpha/s1 escolhido")
    save(fig,"02_curvas_L.png")
    fig,axes=plt.subplots(3,2,figsize=(13,9),layout="constrained",sharex=True)
    p=meta["pidx"]
    for j in range(3):
        for k in range(2):
            c=2*j+k; ax=axes[j,k]
            ax.plot(np.arange(1,193),1e6*Y[:,c],label="Dados",lw=1.4)
            ax.plot(np.arange(1,193),1e6*Yrec[:,c],"--",label="J delta sigma rec",lw=1.1)
            for m in np.flatnonzero(np.diff(p))+1:
                ax.axvline(m+.5,color="grey",alpha=.16)
            ax.set(title=regs[j]["nome"]+" - "+("linear","FEM")[k],ylabel="Variacao (uV)")
            ax.grid(alpha=.2); ax.legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel("Medida diferencial")
    save(fig,"03_perfis_medidas.png",True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    index=np.arange(3)
    for k in range(2):
        rr=rows[k::2]
        label=("Linear","FEM")[k]
        axes[0].bar(index+(k-.5)*.33,[r["erro_medidas_pct"] for r in rr],.33,label=label)
        axes[1].bar(index+(k-.5)*.33,[r["erro_param_Eucl_pct"] for r in rr],.33,label=label)
    axes[1].scatter(index,[r["erro_minimo_Eucl_nucleo_pct"] for r in rows[::2]],
                    c="black",marker="_",s=200,label="Limite pelo nucleo")
    for ax,title in zip(axes,("Erro no espaco de medidas","Erro no espaco de parametros")):
        ax.set_xticks(index,["P1","P2","P3"])
        ax.set(title=title,ylabel="Erro relativo (%)")
        ax.grid(axis="y",alpha=.3);ax.legend()
    save(fig,"04_erros_espacos.png",True)
    xyz,tet=meta["coordenadas"],meta["tetra"]
    # Escalas conjuntas (todos os casos; zero mostrado explicitamente).
    fields=[X.reshape(len(tet),6,3),Xproj.reshape(len(tet),6,3),
            Xrec.reshape(len(tet),6,6)]
    vmax=max(float(np.max(mag(v.transpose(0,2,1)))) for v in fields)
    smax=max(float(np.max(np.abs(v))) for v in fields)
    norm_m=SymLogNorm(linthresh=max(vmax*1e-4,1e-15),vmin=0,vmax=vmax,base=10)
    norm_s=SymLogNorm(linthresh=max(smax*1e-4,1e-15),vmin=-smax,vmax=smax,base=10)
    cuts_info=[]
    for j,reg in enumerate(regs):
        x=X[:,j].reshape(-1,6); xp=Xproj[:,j].reshape(-1,6)
        a=Xrec[:,2*j].reshape(-1,6); b=Xrec[:,2*j+1].reshape(-1,6)
        fig,axes=plt.subplots(3,4,figsize=(14,10),layout="constrained")
        fig2,axes2=plt.subplots(3,6,figsize=(17,9),layout="constrained")
        # Planos atravessam o centro de cada inclusao; P2/P3 YZ em x=35 mm.
        for i,(eixo,plano) in enumerate(((2,"XY"),(1,"XZ"),(0,"YZ"))):
            pos=float(reg["centro"][eixo])
            polys,ids,areas=corte_p0(xyz,tet,eixo,pos)
            check(tests,reg["nome"]+" "+plano+": corte P0 valido",
                  len(ids)>0 and len(np.unique(ids))==len(ids) and
                  np.isfinite(areas).all() and np.all(areas>0) and
                  all(len(p) in (3,4) and np.isfinite(p).all() for p in polys))
            axes_idx=[k for k in range(3) if k!=eixo]
            xr=(xyz[:,axes_idx[0]].min(),xyz[:,axes_idx[0]].max())
            yr=(xyz[:,axes_idx[1]].min(),xyz[:,axes_idx[1]].max())
            xlab="xyz"[axes_idx[0]]+" (mm)";ylab="xyz"[axes_idx[1]]+" (mm)"
            for k,(name,field) in enumerate(zip(("Verdade","Projecao observavel",
                                                "Rec. linear","Rec. FEM"),(x,xp,a,b))):
                ax=axes[i,k]
                pc=plot_p0(ax,polys,mag(field[ids]),norm_m,"viridis",xr,yr,xlab,ylab)
                ax.set_title(f"{plano} {'xyz'[eixo]}={1e3*pos:g} mm | {name}",fontsize=10)
            for q,comp in enumerate(COMP):
                ax=axes2[i,q]
                ps=plot_p0(ax,polys,b[ids,q],norm_s,"coolwarm",xr,yr,xlab,ylab)
                ax.set_title(f"{plano} | {comp}",fontsize=10)
            cuts_info.append(dict(inclusao=reg["nome"],plano=plano,posicao_m=pos,
                                  n_poligonos=len(ids),area_m2=areas.sum()))
        fig.colorbar(pc,ax=axes,shrink=.7,label="Magnitude tensorial de Frobenius (S/m)")
        fig.suptitle(f"{reg['nome']} | h={h:g} S/m | alpha/s1={ar:g} | escala symlog comum")
        save(fig,f"05_{reg['nome']}_magnitudes.png",True)
        fig2.colorbar(ps,ax=axes2,shrink=.7,label="Perturbacao de condutividade (S/m)")
        fig2.suptitle(f"{reg['nome']} | seis componentes reconstruidas a partir de FEM | escala symlog comum")
        save(fig2,f"06_{reg['nome']}_componentes.png")
    csv_save(pasta/"cortes.csv",cuts_info)
    return count


def testes_unitarios():
    print("\nTESTES UNITARIOS")
    tests={}
    rng=np.random.default_rng(12014)
    u,_=np.linalg.qr(rng.normal(size=(8,4)))
    v,_=np.linalg.qr(rng.normal(size=(18,4)))
    s=np.array([4.,2.,.7,.02])
    A=(u*s)@v.T
    Y=rng.normal(size=(8,2))
    alpha=.12
    C=coef_tikhonov(s,u.T@Y,alpha)
    x=v@C
    dual=A.T@np.linalg.solve(A@A.T+alpha**2*np.eye(8),Y)
    primal=np.linalg.solve(A.T@A+alpha**2*np.eye(18),A.T@Y)
    check(tests,"solucao modal versus dual e primal em problema pequeno",
          rel(x,dual)<1e-11 and rel(x,primal)<1e-11)
    check(tests,"equacoes normais",np.linalg.norm(A.T@(A@x-Y)+alpha**2*x)<1e-12)
    source=rng.normal(size=(18,2))
    p=v.T@source
    xp=v@p
    check(tests,"nucleo e projecao observavel",
          rel(A@xp,A@source)<1e-12 and
          np.linalg.norm(v.T@(source-xp))<1e-12)
    check(tests,"identidade de Pitagoras no espaco de parametros",
          np.allclose(np.sum((x-source)**2,axis=0),
                      np.sum((C-p)**2,axis=0)+np.sum((source-xp)**2,axis=0),rtol=1e-13))
    check(tests,"recuperacao exata no subespaco observavel quando alpha tende a zero",
          rel(v@coef_tikhonov(s,u.T@(A@source),1e-9),xp)<1e-12)
    z=np.array([1.,2.,3.,4.,5.,6.])
    check(tests,"norma tensorial de Frobenius",
          np.isclose(mag(z),np.linalg.norm(tensores(z),"fro")))
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    tet=np.array([[0,1,2,3]])
    polys,ids,areas=corte_p0(xyz,tet,2,.25)
    check(tests,"corte triangular",len(polys)==1 and len(polys[0])==3 and np.isclose(areas[0],9/32))
    polys,ids,areas=corte_p0(xyz,tet,2,2.)
    check(tests,"plano exterior",len(ids)==0)
    xyz2=np.vstack([xyz,[0.,0.,-1.]])
    tet2=np.array([[0,1,2,4],[0,1,2,3]])
    polys,ids,areas=corte_p0(xyz2,tet2,2,0.)
    check(tests,"face coplanar compartilhada: traco positivo",len(ids)==1 and ids[0]==1 and np.isclose(areas[0],.5))
    xyz3=np.array([[0.,0.,-1.],[1.,0.,-1.],[0.,0.,1.],[0.,1.,1.]])
    polys,ids,areas=corte_p0(xyz3,tet,2,0.)
    check(tests,"corte quadrilateral",len(ids)==1 and len(polys[0])==4 and np.isclose(areas[0],.25))
    # Exercita a varredura e o pipeline em blocos com dados artificiais.
    X=rng.normal(size=(18,3))
    Y=np.repeat(A@X,2,axis=1)
    meta={"normas_elementos":np.linalg.norm(A,axis=0).reshape(3,6),"normas_linhas":np.linalg.norm(A,axis=1)}
    regs=[{"nome":n} for n in NOMES]
    p,JX=analisar_J(A,u,s,u,X,meta,tests)
    scan=varrer(u,s,X,Y,p,regs,.001,tests)
    xr,xp,yr,g=reconstruir(A,u,s,X,Y,p,scan,.001,tests)
    check(tests,"pipeline em blocos versus solucao dual",
          rel(xr,A.T@np.linalg.solve(A@A.T+(.001*s[0])**2*np.eye(8),Y))<1e-9)
    print(f"Testes unitarios e algebricos: {sum(tests.values())}/{len(tests)}")
    return {"unitario: "+k:v for k,v in tests.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasta-j",type=Path,default=PASTA_J)
    parser.add_argument("--pasta-espectral",type=Path,default=PASTA_ESPECTRAL)
    parser.add_argument("--pasta-linear",type=Path,default=PASTA_LINEAR)
    parser.add_argument("--saida",type=Path,default=PASTA_RESULTADOS)
    parser.add_argument("--h",type=float,default=H)
    parser.add_argument("--alpha-rel",type=float,default=ALPHA_REL)
    parser.add_argument("--sem-graficos",action="store_true",help="Salva PNGs sem abrir janelas.")
    parser.add_argument("--self-test",action="store_true",help="Executa apenas testes artificiais.")
    args=parser.parse_args()
    print("="*72+"\nETAPA 12.14 - INVERSO ANISOTROPICO 3D LINEARIZADO\n"+"="*72)
    t=perf_counter()
    tests=testes_unitarios()
    if args.self_test:
        return
    h,ar=args.h,args.alpha_rel
    if not np.isfinite(h) or h==0 or not np.isfinite(ar) or not (1e-6<=ar<=1e-1):
        raise ValueError("h deve ser nao nulo e alpha/s1 deve estar entre 1e-6 e 1e-1.")
    print("\nVALIDACAO DOS ARQUIVOS")
    meta,J,U,s,Q,regs,X,Y=carregar(args.pasta_j,args.pasta_espectral,args.pasta_linear,h,tests)
    print(f"J: {J.shape} | posto={len(s)} | nulidade={J.shape[1]-len(s)}")
    print(f"s1={s[0]:.9e} | alpha/s1={ar:g} | alpha={ar*s[0]:.9e} V/(S/m)")
    print("\nVALIDACAO DA BASE ESPECTRAL E DOS DADOS")
    proj,JX=analisar_J(J,U,s,Q,X,meta,tests)
    for j,n in enumerate(NOMES):
        check(tests,n+": J delta sigma verdadeiro reproduz dados lineares salvos",
              rel(JX[:,j],Y[:,2*j])<TOL)
    print("\nVARREDURA DE REGULARIZACAO")
    scan=varrer(U,s,X,Y,proj,regs,ar,tests)
    Xrec,Xproj,Yrec,grad=reconstruir(J,U,s,X,Y,proj,scan,ar,tests)
    pasta=pasta_nova(args.saida/f"{args.pasta_j.name}_h{h:+g}_arel{ar:g}")
    csv_save(pasta/"varredura_alpha.csv",scan["rows"])
    print("\nMETRICAS DA RECONSTRUCAO (alpha fixo)")
    rows=metricas(meta,regs,X,Y,Xrec,Xproj,Yrec,scan,grad,pasta,h,ar,tests)
    np.savez_compressed(pasta/"metadados_inverso.npz",coordenadas=meta["coordenadas"],
        tetra=meta["tetra"],volumes=meta["volumes"],sigma_ref=meta["sigma"],
        componentes=np.array(COMP),pidx=meta["pidx"],ridx=meta["ridx"],
        padroes=meta["padroes"],z_contact=meta["z_contact"],h_S_m=h,
        alpha_rel=ar,alpha=ar*s[0],valores_singulares=s,posto=len(s),
        origem_J=str(args.pasta_j.resolve()),origem_espectral=str(args.pasta_espectral.resolve()),
        origem_linearizacao=str(args.pasta_linear.resolve()))
    print("\nGERANDO FIGURAS...",flush=True)
    show=MOSTRAR_GRAFICOS and not args.sem_graficos
    nfig=figuras(meta,regs,X,Y,Xrec,Xproj,Yrec,scan,rows,pasta,ar,h,tests,show)
    csv_save(pasta/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    csv_save(pasta/"resumo_execucao.csv",[dict(testes_aprovados=sum(tests.values()),
        testes_total=len(tests),posto=len(s),n_parametros=J.shape[1],casos=6,
        alphas=len(scan["grid"]),figuras=nfig,tempo_s=perf_counter()-t)])
    print("\n"+"="*72)
    print(f"TESTES: {sum(tests.values())}/{len(tests)}")
    print(f"Casos: 6 | alphas: {len(scan['grid'])} | figuras: {nfig}")
    print("Nenhuma nova SVD de J, montagem de J, fatoracao ou solucao FEM.")
    print("Tempo antes da exibicao (s):",perf_counter()-t)
    print("Resultados em:",pasta)
    print("="*72)
    if show: plt.show()
    plt.close("all")


if __name__=="__main__":
    main()
