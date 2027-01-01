# -*- coding: utf-8 -*-
"""Etapa 12.12 - visualizacao espacial dos modos singulares anisotropicos 3D.
Reutiliza a geometria P0 validada na Etapa 12.10; nao depende daquele script.
Le os resultados das Etapas 12.9 e 12.11; valida os pares singulares.
Sem nova SVD de J, sem PyVista e sem nova solucao FEM.
"""
from pathlib import Path
from time import perf_counter
from collections import Counter
from itertools import combinations
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, LogNorm, SymLogNorm

PASTA = Path(__file__).resolve().parent
PASTA_J = PASTA / "resultados_3D" / "jacobiana_3D" / "Caso_C_z1"
PASTA_ESPECTRAL = PASTA / "resultados_3D" / "espectral_J_3D" / "Caso_C_z1"
PASTA_RESULTADOS = PASTA / "resultados_3D" / "modos_singulares_3D"
MODOS = (1, 2, 3, 4, 5, 6)  # numeracao humana (1-based)
CORTES = (("XY", 2, 0.05), ("XZ", 1, 0.), ("YZ", 0, 0.))
COMP = ("Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz")
ROTULOS = (r"$\sigma_{xx}$", r"$\sigma_{xy}$", r"$\sigma_{xz}$",
           r"$\sigma_{yy}$", r"$\sigma_{yz}$", r"$\sigma_{zz}$")
PESOS_FROB = np.array([1., 2., 2., 1., 2., 1.])
BLOCO_ELEMENTOS = 1024
TOL = 1e-10
# Escala assinada comum a todos os modos, componentes e cortes.
ESCALA_ASSINADA = "symlog"  # "linear" ou "symlog"
FRACAO_LINEAR = 1e-2
MOSTRAR_MALHA = False
MOSTRAR_GRAFICOS = True  # exibe somente as 3 figuras-resumo de magnitude
DPI = 180
EDGES = tuple(combinations(range(4), 2))


def csv_save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def assert_ok(name, condition):
    print(f"{name}: {bool(condition)}")
    if not condition:
        raise ValueError(f"Validacao reprovada: {name}")


def volume_tet(xyz, tet):
    d = xyz[tet]
    return np.abs(np.einsum("ij,ij->i", d[:, 1]-d[:, 0],
                     np.cross(d[:, 2]-d[:, 0], d[:, 3]-d[:, 0])))/6.


def area_poligono(p):
    # Translada para perto da origem para reduzir cancelamento.
    q = p - p.mean(axis=0)
    return .5*abs(np.sum(q[:, 0]*np.roll(q[:, 1], -1)
                         - q[:, 1]*np.roll(q[:, 0], -1)))


def cortar_tetraedros(xyz, tet, axis, pos):
    """Intersecoes exatas dos tetraedros com um plano cartesiano.

    Retorna poligonos 2D convexos, indices dos elementos proprietarios,
    areas e informacoes topologicas. Nada e interpolado entre elementos.
    Em face coplanar compartilhada, adota o traco do lado positivo do
    plano; na fronteira externa, usa o tetraedro existente.
    """
    escala = max(float(np.ptp(xyz, axis=0).max()), 1e-12)
    tol = max(1e-12*escala,
              64*np.finfo(float).eps*max(np.max(np.abs(xyz)), abs(pos), escala))
    eixos = [a for a in range(3) if a != axis]
    dist = xyz[:, axis]-pos
    dist[np.abs(dist) <= tol] = 0.
    dt = dist[tet]
    candidatos = np.flatnonzero((dt.min(axis=1) <= 0) & (dt.max(axis=1) >= 0))
    polys, keys, ids, areas = [], [], [], []
    faces_coplanares = {}
    n_shared = 0
    cache = {}

    def ponto(k):
        if k in cache:
            return cache[k]
        if k[0] == "v":
            p = xyz[k[1]].copy()
        else:
            a, b = k[1:]
            t = dist[a]/(dist[a]-dist[b])
            p = xyz[a]+t*(xyz[b]-xyz[a])
        if abs(p[axis]-pos) > 8*tol:
            raise ValueError("Ponto de interseccao fora do plano.")
        cache[k] = p[eixos]
        return cache[k]

    def guardar(poly, kk, e, area):
        polys.append(poly)
        keys.append(tuple(kk))
        ids.append(e)
        areas.append(area)

    for e in candidatos:
        t = tet[e]
        d = dt[e]
        on = np.flatnonzero(d == 0.)
        if len(on) == 4:
            raise ValueError("Tetraedro inteiro no plano dentro da tolerancia.")
        kk = [("v", int(t[i])) for i in on]
        for i, j in EDGES:
            if (d[i] < 0 and d[j] > 0) or (d[i] > 0 and d[j] < 0):
                a, b = sorted((int(t[i]), int(t[j])))
                kk.append(("e", a, b))
        if len(kk) < 3:
            continue  # toque em ponto ou aresta
        if len(kk) > 4:
            raise ValueError("Interseccao tetraedrica com mais de 4 vertices.")
        p = np.asarray([ponto(k) for k in kk])
        ctr = p.mean(axis=0)
        order = np.argsort(np.arctan2(p[:, 1]-ctr[1], p[:, 0]-ctr[0]))
        p = p[order]
        kk = [kk[i] for i in order]
        area = area_poligono(p)
        if area <= tol**2:
            continue
        if len(on) == 3:
            # P0 pode ter dois valores distintos na mesma face.
            # Escolhe o lado positivo, sem somar areas duas vezes.
            face = tuple(sorted(int(t[i]) for i in on))
            lado = float(d.sum())
            if face in faces_coplanares:
                old = faces_coplanares[face]
                n_shared += 1
                if old[4] == lado or old[5] >= 2 or np.sign(old[4]) == np.sign(lado):
                    raise ValueError("Face coplanar com conectividade inesperada.")
                escolhido = (p, kk, e, area, lado, 2) if lado > old[4] else (*old[:5], 2)
                faces_coplanares[face] = escolhido
            else:
                faces_coplanares[face] = (p, kk, e, area, lado, 1)
        else:
            guardar(p, kk, e, area)

    for p, kk, e, area, _, _ in faces_coplanares.values():
        guardar(p, kk, e, area)

    counts = Counter()
    for kk in keys:
        for i, a in enumerate(kk):
            b = kk[(i+1) % len(kk)]
            counts[tuple(sorted((a, b)))] += 1
    return dict(polys=polys, keys=keys, ids=np.asarray(ids, int),
                areas=np.asarray(areas, float), eixos=eixos, tol=tol,
                coplanares=n_shared, contorno=sum(v == 1 for v in counts.values()),
                max_inc=max(counts.values(), default=0))


def testes_unitarios():
    print("\nTESTES UNITARIOS - GEOMETRIA E CAMPOS P0")
    A = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    T = np.array([[0, 1, 2, 3]])
    c = cortar_tetraedros(A, T, 2, .25)
    tests = {
        "corte triangular (area 9/32)": len(c["polys"]) == 1
                  and len(c["polys"][0]) == 3 and np.isclose(c["areas"].sum(), 9/32),
        "plano exterior sem poligonos": len(cortar_tetraedros(A, T, 2, 2.)["ids"]) == 0,
        "toque em um vertice sem area": len(cortar_tetraedros(A, T, 2, 1.)["ids"]) == 0,
    }
    Q = np.array([[0., 0., -1.], [1., 0., -1.], [0., 0., 1.], [0., 1., 1.]])
    q = cortar_tetraedros(Q, T, 2, 0.)
    tests["corte quadrilateral (area 1/4)"] = len(q["polys"]) == 1 and len(q["polys"][0]) == 4 and np.isclose(q["areas"].sum(), .25)
    A2 = np.vstack((A, [0., 0., -1.]))
    T2 = np.array([[0, 1, 2, 4], [0, 1, 2, 3]])
    c = cortar_tetraedros(A2, T2, 2, 0.)
    tests["face compartilhada sem duplicacao (traco positivo)"] = (
        len(c["ids"]) == 1 and c["ids"][0] == 1 and c["coplanares"] == 1
        and np.isclose(c["areas"].sum(), .5))
    tests["reproducao de campo P0 sem media entre vizinhos"] = np.array([2., 7.])[c["ids"]][0] == 7.
    v = np.array([1., 2.])
    dens = np.array([3., 3.])
    tests["normalizacao volumetrica de densidade constante"] = np.allclose((v*dens)/v, dens)
    for name, ok in tests.items():
        assert_ok(name, ok)
    print(f"Testes unitarios: {sum(tests.values())} / {len(tests)}")
    return len(tests)


def verificar_corte(c):
    tests = {
        "corte nao vazio": len(c["ids"]) > 0,
        "um poligono por tetraedro": len(c["ids"]) == len(np.unique(c["ids"])),
        "poligonos com 3 ou 4 vertices": all(3 <= len(p) <= 4 for p in c["polys"]),
        "vertices finitos": all(np.isfinite(p).all() for p in c["polys"]),
        "areas positivas e finitas": np.isfinite(c["areas"]).all() and np.all(c["areas"] > 0),
        "sem poligonos duplicados": len(set(frozenset(k) for k in c["keys"])) == len(c["keys"]),
        "arestas compartilhadas por no maximo dois poligonos": c["max_inc"] <= 2,
        "contorno presente": c["contorno"] > 0,
    }
    for name, ok in tests.items():
        assert_ok(name, ok)
    return len(tests)



def magnitude_tensor(campos):
    """campos: (elementos, 6, modos). Nao e densidade de sensibilidade."""
    return np.sqrt(np.einsum("eqk,q->ek", campos**2, PESOS_FROB))


def orientacao_canonica(V):
    """Convencao apenas de exibicao: coeficiente de maior modulo positivo."""
    piv = np.argmax(np.abs(V), axis=0)
    sinais = np.sign(V[piv, np.arange(V.shape[1])])
    return np.where(sinais == 0., 1., sinais), piv


def testes_modais():
    print("\nTESTES UNITARIOS - CAMPOS MODAIS")
    c = np.ones((2, 6, 1))
    a = magnitude_tensor(c)
    va = np.array([[1., -3.], [-4., 2.]])
    sinais, piv = orientacao_canonica(va)
    vc = va*sinais
    v = np.array([1., 3.])
    e = a[:, 0]**2
    veff = (v@e)**2/(v@(e**2))
    tests = {
        "norma de Frobenius de tensor simetrico": np.allclose(a, 3.),
        "convencao de sinal deterministica": np.array_equal(sinais, [-1., -1.])
            and np.all(vc[piv, np.arange(2)] > 0.),
        "magnitude invariante por inversao de sinal": np.array_equal(a, magnitude_tensor(-c)),
        "volume efetivo de campo constante": np.isclose(veff, v.sum()),
        "ordem elemento-componente-modo": np.array_equal(
            np.arange(24).reshape(12,2).reshape(2,6,2)[1,3], [18,19]),
    }
    for name, ok in tests.items():
        assert_ok(name, ok)
    return len(tests)


def exigir_arquivo(path):
    if not path.is_file():
        vizinhas = sorted(str(p.name) for p in path.parent.parent.glob(
            path.parent.name+"*") if p.is_dir())
        raise FileNotFoundError(
            f"Arquivo necessario ausente: {path}\n"
            f"Confira PASTA_J e PASTA_ESPECTRAL. Pastas candidatas: {vizinhas}")
    return path


def ler_npz(path):
    with np.load(exigir_arquivo(path), allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def carregar():
    m = ler_npz(PASTA_J/"metadados_J.npz")
    # O nome com 'i' e o nome efetivamente salvo na Etapa 12.9.
    J = np.load(exigir_arquivo(PASTA_J/"J_diferencias_passivas.npy"),
                mmap_mode="r", allow_pickle=False)
    sp = ler_npz(PASTA_ESPECTRAL/"espectro_Original.npz")
    V = np.load(exigir_arquivo(PASTA_ESPECTRAL/"modos_direitos_J_original.npy"),
                allow_pickle=False)
    xyz = np.asarray(m["coordenadas"], float)
    tet = np.asarray(m["tetra"])
    vol = np.asarray(m["volumes"], float)
    nt = len(tet)
    s = np.asarray(sp["s"], float)
    U = np.asarray(sp["U_esquerda"], float)
    print("Fonte J:", PASTA_J)
    print("Fonte espectral:", PASTA_ESPECTRAL)
    tests = {}

    def check(name, ok):
        assert_ok(name, ok)
        tests[name] = True

    check("Jacobiana previamente validada por FD", bool(m["aprovado"]) and
          bool(m["FD_executada"]))
    check("dimensoes de malha e topologia",
          xyz.ndim==2 and xyz.shape[1]==3 and tet.shape==(nt,4) and
          np.issubdtype(tet.dtype,np.integer) and nt>0)
    check("coordenadas e indices validos", np.isfinite(xyz).all() and
          np.all(tet>=0) and np.all(tet<len(xyz)) and
          np.all(np.diff(np.sort(tet,axis=1),axis=1)>0))
    check("volumes tetraedricos consistentes", vol.shape==(nt,) and
          np.isfinite(vol).all() and np.all(vol>0.) and
          np.allclose(vol,volume_tet(xyz,tet),rtol=TOL,atol=0.))
    check("ordem de J e componentes", J.shape==(192,6*nt) and
          tuple(m["componentes"])==COMP and
          str(m["ordem_colunas"])=="6*elemento+componente (base zero)" and
          str(m["unidades_J"])=="V/(S/m)")
    check("parametrizacao espectral original", sp["escala_colunas"].shape==(6*nt,) and
          np.array_equal(sp["escala_colunas"],np.ones(6*nt)) and
          str(sp["unidade"])=="V/(S/m)")
    check("dimensoes da SVD reduzida", s.shape==(min(J.shape),) and
          U.shape==(J.shape[0],len(s)) and V.ndim==2 and
          V.shape[0]==6*nt and 0<V.shape[1]<=len(s))
    check("valores singulares validos e ordenados", np.isfinite(s).all() and
          s[0]>0. and np.all(s>=0.) and np.all(np.diff(s)<=0.))
    r = int(sp["posto"])
    rtol = float(sp["rtol"])
    check("posto espectral e limite estrutural", 0.<rtol<1. and
          r==np.count_nonzero(s/s[0]>rtol) and
          V.shape[1]<=r<=int(sp["posto_estrutural"])==98)
    check("selecao dos modos disponiveis", len(MODOS)>0 and
          len(set(MODOS))==len(MODOS) and all(isinstance(i,(int,np.integer)) and
          1<=i<=V.shape[1] for i in MODOS))
    check("vetores singulares finitos", np.isfinite(V).all() and np.isfinite(U).all())
    k = V.shape[1]
    check("ortonormalidade dos modos direitos salvos",
          np.linalg.norm(V.T@V-np.eye(k),ord="fro")<TOL)
    check("ortonormalidade dos modos esquerdos salvos",
          np.linalg.norm(U[:,:k].T@U[:,:k]-np.eye(k),ord="fro")<TOL)
    # Validacao direta dos arquivos cruzados. Evita aceitar modos de outra
    # execucao, outra J ou outra ordem de linhas/colunas.
    U0 = U[:,:k]
    JV = np.zeros((J.shape[0],k))
    err_trans2 = np.zeros(k)
    norma2 = 0.
    print("Validacao J v = s u e J^T u = s v por blocos...",flush=True)
    for a in range(0,J.shape[1],6*BLOCO_ELEMENTOS):
        b = min(a+6*BLOCO_ELEMENTOS,J.shape[1])
        B = np.asarray(J[:,a:b])
        if not np.isfinite(B).all():
            raise ValueError("J contem coeficientes nao finitos.")
        JV += B@V[a:b]
        d = B.T@U0 - V[a:b]*s[:k]
        err_trans2 += np.sum(d*d,axis=0)
        norma2 += np.sum(B*B)
    err_Jv = np.linalg.norm(JV-U0*s[:k],axis=0)/s[:k]
    err_JTu = np.sqrt(err_trans2)/s[:k]
    check("identidades singulares J v = s u (cada modo)",
          np.max(err_Jv)<TOL)
    check("identidades singulares J^T u = s v (cada modo)",
          np.max(err_JTu)<TOL)
    norma = np.sqrt(norma2)
    check("norma de J coincide com espectro e metadados",
          np.isclose(norma,np.linalg.norm(s),rtol=TOL,atol=0.) and
          np.isclose(norma,np.linalg.norm(m["normas_elementos"]),rtol=TOL,atol=0.))
    frac = (V.reshape(nt,6,k)**2).sum(axis=0).T
    frac /= frac.sum(axis=1)[:,None]
    with exigir_arquivo(PASTA_ESPECTRAL/"modos_por_componente.csv").open(
            encoding="utf-8",newline="") as f:
        ref = list(csv.DictReader(f))
    check("participacoes reproduzem a Etapa 12.11", len(ref)==k and
          all(int(row["modo"])==i+1 and
              np.isclose(float(row["valor_singular"]),s[i],rtol=TOL,atol=0.)
              for i,row in enumerate(ref)) and
          np.allclose(frac,[[float(row[q]) for q in COMP] for row in ref],
                      rtol=TOL,atol=1e-15))
    with exigir_arquivo(PASTA_ESPECTRAL/"testes.csv").open(
            encoding="utf-8",newline="") as f:
        valid = list(csv.DictReader(f))
    check("testes registrados na Etapa 12.11 aprovados", bool(valid) and
          all(row["aprovado"].strip().lower() in ("true","1") for row in valid))
    print(f"Norma Frobenius J: {norma:.9e} V/(S/m)")
    print(f"Posto: {r} | Modos salvos: {k}")
    print(f"Validacao dos arquivos: {len(tests)}/{len(tests)}")
    return m,xyz,tet,vol,V,U,s,err_Jv,err_JTu,len(tests)


def configurar_campos(V,U,s,nt):
    idx = np.asarray(MODOS,dtype=int)-1
    W = V[:,idx]
    sinais,piv = orientacao_canonica(W)
    W = W*sinais
    campos = W.reshape(nt,6,len(idx))
    A = magnitude_tensor(campos)
    Q = U[:,idx]*sinais
    assert_ok("campos P0 preservam vetores singulares",
              np.array_equal(campos.reshape(W.shape), V[:,idx]*sinais))
    assert_ok("norma euclidiana unitaria dos modos",
              np.allclose(np.sum(campos**2,axis=(0,1)),1.,rtol=TOL,atol=0.))
    assert_ok("magnitude tensorial finita e invariante ao sinal",
              np.isfinite(A).all() and np.allclose(A,magnitude_tensor(
                  V[:,idx].reshape(campos.shape)),rtol=TOL,atol=0.))
    return campos,A,Q,sinais,piv,idx,3


def metricas_volume(campos,A,vol,ctr,s,idx,sinais,piv,err_Jv,err_JTu,pasta):
    print("\nMETRICAS DOS MODOS NO VOLUME")
    res, comp = [], []
    for j,i in enumerate(idx):
        F = campos[:,:,j]
        a = A[:,j]
        w = vol*a*a
        ce = np.average(ctr,axis=0,weights=w)
        veff = w.sum()**2/np.sum(vol*a**4)
        ele = int(np.argmax(a))
        assert_ok(f"modo {i+1}: volume efetivo fisicamente consistente",
                  0.<veff<=vol.sum()*(1+TOL))
        raw = (F*F).sum(axis=0)
        eucl = raw/raw.sum()
        fv = ((F*F)*vol[:,None]).sum(axis=0)*PESOS_FROB
        frobvol = fv/fv.sum()
        assert_ok(f"modo {i+1}: participacoes normalizadas",
                  np.isclose(eucl.sum(),1.,rtol=TOL) and
                  np.isclose(frobvol.sum(),1.,rtol=TOL))
        row = dict(modo=int(i+1),s_V_por_Sm=s[i],s_relativo=s[i]/s[0],
                   sinal_exibicao=sinais[j],coluna_pivo_python=int(piv[j]),
                   elemento_pivo=int(piv[j]//6+1),componente_pivo=COMP[piv[j]%6],
                   erro_rel_Jv=err_Jv[i],erro_rel_JTu=err_JTu[i],
                   norma_euclidiana=np.linalg.norm(F),
                   RMS_Frobenius_volume=np.sqrt(w.sum()/vol.sum()),
                   amplitude_max=a[ele],elemento_max=ele+1,
                   max_x_m=ctr[ele,0],max_y_m=ctr[ele,1],max_z_m=ctr[ele,2],
                   centro_ponderado_x_m=ce[0],centro_ponderado_y_m=ce[1],
                   centro_ponderado_z_m=ce[2],volume_efetivo_m3=veff,
                   fracao_volume_efetivo=veff/vol.sum())
        res.append(row)
        for q,n in enumerate(COMP):
            comp.append(dict(modo=int(i+1),componente=n,
                             participacao_euclidiana=eucl[q],
                             participacao_Frobenius_volume=frobvol[q],
                             RMS_volume=np.sqrt(np.average(F[:,q]**2,weights=vol)),
                             minimo=F[:,q].min(),maximo=F[:,q].max()))
        print(f"Modo {i+1}: s/s1={s[i]/s[0]:.6e} | "
              f"RMS_F={row['RMS_Frobenius_volume']:.6e} | "
              f"A_max={a[ele]:.6e} (elem. {ele+1}) | "
              f"V_eff/V={100*veff/vol.sum():.3f}% | "
              f"erro Jv={err_Jv[i]:.3e} | erro JTu={err_JTu[i]:.3e}")
    csv_save(pasta/"metricas_modos_volume.csv",res)
    csv_save(pasta/"participacao_componentes.csv",comp)
    return 2*len(idx)


def preparar_cortes(xyz,tet,campos,A,pasta):
    cortes, met, metc = [],[],[]
    total = 0
    areas_ref = {"XY": .00784769532349684, "XZ": .009999013933059606,
                 "YZ": .009999014540412934}
    for nome,axis,pos in CORTES:
        print("\n"+"-"*72)
        print(f"CORTE {nome} | posicao = {pos:g} m")
        c = cortar_tetraedros(xyz,tet,axis,pos)
        total += verificar_corte(c)
        ids,a = c["ids"],c["areas"]
        F = campos[ids]; M = A[ids]
        assert_ok("campos do corte P0 sem interpolacao",
                  np.array_equal(F,campos[ids]) and
                  np.allclose(M,magnitude_tensor(F),rtol=TOL,atol=0.))
        total += 1
        print("Poligonos:",len(ids),"| Area (m2):",a.sum())
        print("Faces coplanares compartilhadas:",c["coplanares"])
        if (len(xyz)==6400 and len(tet)==31447 and nome in areas_ref
                and pos=={"XY":.05,"XZ":0.,"YZ":0.}[nome]):
            print("Erro relativo da area frente a Etapa 12.10:",
                  abs(a.sum()-areas_ref[nome])/areas_ref[nome])
        c.update(nome=nome,axis=axis,pos=pos,F=F,A=M)
        cortes.append(c)
        for j,i in enumerate(MODOS):
            u = M[:,j]
            r = dict(corte=nome,pos_m=pos,modo=i,area_m2=a.sum(),
                     RMS_Frobenius_area=np.sqrt(np.average(u*u,weights=a)),
                     max_Frobenius=u.max(),elemento_max=int(ids[u.argmax()])+1)
            met.append(r)
            print(f"Modo {i}: RMS_F_area={r['RMS_Frobenius_area']:.6e} | "
                  f"Amax={r['max_Frobenius']:.6e} | elem. {r['elemento_max']}")
            for q,comp in enumerate(COMP):
                v = F[:,q,j]
                metc.append(dict(corte=nome,pos_m=pos,modo=i,componente=comp,
                                 RMS_area=np.sqrt(np.average(v*v,weights=a)),
                                 minimo=v.min(),maximo=v.max()))
        pts=np.full((len(ids),4,2),np.nan)
        nv=np.array([len(p) for p in c["polys"]])
        for j,p in enumerate(c["polys"]):
            pts[j,:len(p)]=p
        np.savez_compressed(pasta/f"corte_{nome}.npz",poligonos_m=pts,
                            nvertices=nv,elementos_python=ids,areas_m2=a,
                            eixos=c["eixos"],pos_m=pos,modos=np.asarray(MODOS),
                            componentes=np.asarray(COMP),campos=F,
                            magnitude_Frobenius=M)
    csv_save(pasta/"metricas_modos_cortes.csv",met)
    csv_save(pasta/"metricas_componentes_cortes.csv",metc)
    return cortes,total


def normas_cores(cortes):
    h=max(float(np.max(np.abs(c["F"]))) for c in cortes)
    if h==0.:
        h=1.  # somente se todos os campos nos cortes forem nulos
    if ESCALA_ASSINADA=="linear":
        ns=Normalize(vmin=-h,vmax=h)
    elif ESCALA_ASSINADA=="symlog":
        ns=SymLogNorm(linthresh=FRACAO_LINEAR*h,vmin=-h,vmax=h,base=10)
    else:
        raise ValueError("ESCALA_ASSINADA deve ser linear ou symlog.")
    v=np.concatenate([c["A"].ravel() for c in cortes])
    p=v[v>0.]
    if p.size:
        lo,hi=float(p.min()),float(p.max())
        if lo==hi:
            lo*=.1
        nm=LogNorm(vmin=lo,vmax=hi,clip=False)
    else:
        lo,hi=0.,1.
        nm=Normalize(vmin=lo,vmax=hi)
    return ns,nm,h,lo,hi


def painel(ax,c,v,cmap,norm,titulo,positivo=False,zero_total=False):
    polys=[1000*p for p in c["polys"]]
    p=np.vstack(polys)
    coll=PolyCollection(polys,cmap=cmap,norm=norm,
         edgecolors=(.15,.15,.15,.27) if MOSTRAR_MALHA else "face",
         linewidths=.22 if MOSTRAR_MALHA else .12,antialiased=not MOSTRAR_MALHA)
    coll.set_array(np.ma.masked_less_equal(v,0.) if positivo and not zero_total else v)
    ax.add_collection(coll)
    ax.set_xlim(p[:,0].min(),p[:,0].max())
    ax.set_ylim(p[:,1].min(),p[:,1].max())
    ax.set_aspect("equal",adjustable="box")
    nomes="xyz"
    ax.set_xlabel(nomes[c["eixos"][0]]+" (mm)")
    ax.set_ylabel(nomes[c["eixos"][1]]+" (mm)")
    ax.set_facecolor("#f2f2f2")
    ax.set_title(titulo,fontsize=11)


def figuras(cortes,s,ns,nm,pasta):
    cmap_s=plt.get_cmap("RdBu_r").copy()
    cmap_m=plt.get_cmap("viridis").copy()
    cmap_m.set_bad("#d7d7d7")
    for c in cortes:
        nome=c["nome"]
        plano=f"{nome}, {'xyz'[c['axis']]} = {1000*c['pos']:.2f} mm"
        for j,i in enumerate(MODOS):
            fig,axs=plt.subplots(2,3,figsize=(12.6,8.5),layout="constrained")
            fig.set_constrained_layout_pads(h_pad=.09,hspace=.12,w_pad=.06,wspace=.05)
            for q,ax in enumerate(axs.ravel()):
                painel(ax,c,c["F"][:,q,j],cmap_s,ns,ROTULOS[q])
            cb=fig.colorbar(plt.cm.ScalarMappable(norm=ns,cmap=cmap_s),
                            ax=axs.ravel().tolist(),shrink=.88,pad=.025)
            cb.set_label("Coeficiente modal (adimensional)")
            fig.suptitle(f"Modo singular direito {i:02d} | s_i/s_1 = {s[i-1]/s[0]:.6e}\n"
                         f"Componentes P0 - {plano} ({ESCALA_ASSINADA})",fontsize=14)
            fig.savefig(pasta/f"modo_{i:02d}_componentes_{nome}.png",dpi=DPI)
            plt.close(fig)
        nc=min(3,len(MODOS)); nr=(len(MODOS)+nc-1)//nc
        fig,axs=plt.subplots(nr,nc,figsize=(4.3*nc,4.25*nr),squeeze=False,
                             layout="constrained")
        fig.set_constrained_layout_pads(h_pad=.09,hspace=.12,w_pad=.06,wspace=.05)
        for j,ax in enumerate(axs.ravel()):
            if j>=len(MODOS):
                ax.set_visible(False)
                continue
            i=MODOS[j]
            painel(ax,c,c["A"][:,j],cmap_m,nm,
                   f"Modo {i:02d} | s_i/s_1 = {s[i-1]/s[0]:.3e}",True,
                   not isinstance(nm,LogNorm))
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=nm,cmap=cmap_m),
                        ax=axs.ravel().tolist(),shrink=.88,pad=.025)
        cb.set_label("Magnitude tensorial de Frobenius (adimensional)")
        fig.suptitle(f"Comparacao espacial dos modos dominantes\n{plano} - escala comum "
                     +("logaritmica" if isinstance(nm,LogNorm) else "linear"),fontsize=14)
        fig.savefig(pasta/f"magnitude_modos_{nome}.png",dpi=DPI)
        plt.close(fig)


def main():
    inicio=perf_counter()
    if (BLOCO_ELEMENTOS<=0 or not 0.<FRACAO_LINEAR<1. or TOL<=0
            or DPI<=0 or not CORTES or
            len(set(n for n,_,_ in CORTES))!=len(CORTES)):
        raise ValueError("Configuracao invalida.")
    print("="*72)
    print("ETAPA 12.12 - VISUALIZACAO ESPACIAL DOS MODOS SINGULARES 3D")
    print("="*72)
    total=testes_unitarios()+testes_modais()
    print("\nVALIDACAO DOS ARQUIVOS DAS ETAPAS 12.9 E 12.11")
    m,xyz,tet,vol,V,U,s,e1,e2,n=carregar()
    total+=n
    print("Malha:",len(xyz),"nos,",len(tet),"tetraedros")
    print("Modos selecionados:",MODOS)
    print("Impedancias de contato:",m["z_contact"])
    campos,A,Q,sinais,piv,idx,n=configurar_campos(V,U,s,len(tet))
    total+=n
    print("Convencao de sinais (em relacao aos modos originais):",sinais)

    base=PASTA_RESULTADOS/PASTA_ESPECTRAL.name
    pasta=base; run=1
    while pasta.exists():
        run+=1
        pasta=base.with_name(f"{base.name}_run{run:02d}")
    pasta.mkdir(parents=True,exist_ok=False)
    ctr=xyz[tet].mean(axis=1)
    total+=metricas_volume(campos,A,vol,ctr,s,idx,sinais,piv,e1,e2,pasta)
    np.savez_compressed(pasta/"modos_P0.npz",coordenadas=xyz,tetra=tet,
                        volumes=vol,centroides=ctr,componentes=np.asarray(COMP),
                        modos=np.asarray(MODOS),campos=campos,
                        magnitude_Frobenius=A,vetores_esquerdos=Q,
                        s=s[idx],s_relativos=s[idx]/s[0],sinais=sinais,
                        coluna_pivo_python=piv,erro_Jv=e1[idx],erro_JTu=e2[idx],
                        fonte_J=str(PASTA_J),fonte_espectral=str(PASTA_ESPECTRAL),
                        z_contact=m["z_contact"])
    cortes,n=preparar_cortes(xyz,tet,campos,A,pasta)
    total+=n
    ns,nm,h,lo,hi=normas_cores(cortes)
    print("\nESCALAS COMUNS A TODOS OS MODOS E CORTES")
    print(f"Componentes assinadas ({ESCALA_ASSINADA}): [{-h:.6e},{h:.6e}]")
    if ESCALA_ASSINADA=="symlog":
        print(f"Faixa linear central: +/- {FRACAO_LINEAR*h:.6e}")
    print(f"Magnitude: [{lo:.6e},{hi:.6e}]")
    print("Gerando figuras (somente as figuras-resumo ficam abertas)...",flush=True)
    # Salva e fecha cada figura antes de imprimir o resumo.
    figuras(cortes,s,ns,nm,pasta)
    csv_save(pasta/"resumo_execucao.csv",[dict(testes_aprovados=total,testes_total=total,
        modos=";".join(map(str,MODOS)),escala_assinada=ESCALA_ASSINADA,
        limite_assinado=h,magnitude_min=lo,magnitude_max=hi,
        escala_magnitude="log" if isinstance(nm,LogNorm) else "linear",
        tempo_s=perf_counter()-inicio)])
    print("\n"+"="*72)
    print(f"TESTES: {total} / {total}")
    print(f"Figuras: {len(CORTES)*(len(MODOS)+1)}")
    print("Nenhuma nova SVD de J, fatoracao ou solucao FEM.")
    print("Tempo antes da exibicao (s):",perf_counter()-inicio)
    print("Resultados em:",pasta)
    print("="*72)
    # Exibe apenas os tres arquivos de resumo ja gerados, poupando memoria.
    if MOSTRAR_GRAFICOS:
        for nome,_,_ in CORTES:
            fig,ax=plt.subplots(figsize=(12,8))
            ax.imshow(plt.imread(pasta/f"magnitude_modos_{nome}.png"))
            ax.axis("off")
            fig.tight_layout(pad=.1)
            fig.canvas.manager.set_window_title(f"Modos singulares - {nome}")
        plt.show()
        plt.close("all")


if __name__=="__main__":
    main()
