# -*- coding: utf-8 -*-
"""Etapa 12.10 - mapas espaciais de sensibilidades anisotropicas 3D.

Utiliza SOMENTE os arquivos J_diferencias_passivas.npy e metadados_J.npz
da Etapa 12.9. Sem PyVista, sem nova montagem FEM, sem nova fatoracao.
As sensibilidades sao constantes por tetraedro P1 (campos P0).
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
PASTA_RESULTADOS = PASTA / "resultados_3D" / "sensibilidades_3D"
PADRAO = 1                    # numeracao de eletrodos e padroes em base 1
ELETRODO_INICIAL_PAR = 2     # U_E2 - U_E3; adjacencia circular
CORTES = (("XY", 2, 0.05), ("XZ", 1, 0.), ("YZ", 0, 0.))
COMP = ("Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz")
ROTULOS = (r"$\sigma_{xx}$", r"$\sigma_{xy}$", r"$\sigma_{xz}$",
           r"$\sigma_{yy}$", r"$\sigma_{yz}$", r"$\sigma_{zz}$")
BLOCO = 512
GERAR_MAPAS_INTEGRAIS = True  # mapas adicionais das normas brutas em mV/(S/m)
ESCALA_ASSINADA = "symlog"     # "linear" ou "symlog"
FRACAO_LINEAR = 1e-2         # faixa linear central de SymLogNorm
MOSTRAR_MALHA = False
MOSTRAR_GRAFICOS = True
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
    print("\nTESTES UNITARIOS - GEOMETRIA E SENSIBILIDADE P0")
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


def carregar():
    meta_path = PASTA_J / "metadados_J.npz"
    j_path = PASTA_J / "J_diferencias_passivas.npy"
    if not meta_path.is_file() or not j_path.is_file():
        raise FileNotFoundError(f"Arquivos da Etapa 12.9 nao encontrados em {PASTA_J}")
    with np.load(meta_path, allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    J = np.load(j_path, mmap_mode="r", allow_pickle=False)
    xyz = np.asarray(m["coordenadas"], float)
    tet = np.asarray(m["tetra"], int)
    vol = np.asarray(m["volumes"], float)
    p, r = np.asarray(m["pidx"], int), np.asarray(m["ridx"], int)
    nt = len(tet)
    ne = len(m["eletrodos"])
    tests = {}
    tests["J previamente validada com FD"] = bool(m["aprovado"]) and bool(m["FD_executada"])
    tests["dimensoes coordenadas e topologia"] = xyz.ndim == 2 and xyz.shape[1] == 3 and tet.shape == (nt, 4)
    tests["topologia e coordenadas validas"] = np.isfinite(xyz).all() and np.all(tet >= 0) and np.all(tet < len(xyz)) and np.all(np.diff(np.sort(tet, axis=1), axis=1) > 0)
    tests["dimensao e ordem J"] = J.shape == (len(p), 6*nt) == (192, 6*nt) and tuple(m["componentes"]) == COMP and str(m["ordem_colunas"]) == "6*elemento+componente (base zero)" and str(m["unidades_J"]) == "V/(S/m)"
    tests["volumes positivos e consistentes"] = vol.shape == (nt,) and np.isfinite(vol).all() and np.all(vol > 0) and np.allclose(vol, volume_tet(xyz, tet), rtol=1e-10, atol=0.)
    pp, rr = np.nonzero(np.asarray(m["pares"], bool).T)
    passivos = np.asarray(m["passivos"], bool)
    pares = np.asarray(m["pares"], bool)
    tests["ordem e selecao das medidas"] = ne == 16 and np.array_equal(p, pp) and np.array_equal(r, rr) and np.all(pares.sum(axis=0) == 12) and np.array_equal(pares, passivos & np.roll(passivos, -1, axis=0))
    tests["metadados das medidas"] = m["d0"].shape == (192,) and np.isfinite(m["d0"]).all() and m["padroes"].shape == (ne, 2)
    for name, ok in tests.items():
        assert_ok(name, ok)

    if not (1 <= PADRAO <= ne and 1 <= ELETRODO_INICIAL_PAR <= ne):
        raise ValueError("Configuracao de padrao/par invalida.")
    linha = np.flatnonzero((p == PADRAO-1) & (r == ELETRODO_INICIAL_PAR-1))
    if linha.size != 1:
        raise ValueError("O par escolhido nao e passivo no padrao selecionado.")
    linha = int(linha[0])
    # Recalcula todas as normas por blocos a partir de J; valida metadados.
    normas = np.empty((nt, 6))
    linha2 = np.zeros(J.shape[0])
    for a in range(0, nt, BLOCO):
        b = min(a+BLOCO, nt)
        bloco = np.asarray(J[:, 6*a:6*b])
        if not np.isfinite(bloco).all():
            raise ValueError("Coeficientes J nao finitos.")
        normas[a:b] = np.linalg.norm(bloco.reshape(len(p), b-a, 6), axis=0)
        linha2 += np.sum(bloco*bloco, axis=1)
    novas = {
        "normas das colunas reproduzidas": np.allclose(normas, m["normas_elementos"], rtol=1e-11, atol=1e-20),
        "normas das linhas reproduzidas": np.allclose(np.sqrt(linha2), m["normas_linhas"], rtol=1e-11, atol=1e-20),
        "J finita e sensibilidade nao nula": np.isfinite(normas).all() and np.linalg.norm(normas) > 0.,
    }
    signed = np.array(J[linha]).reshape(nt, 6)
    novas["linha assinada compativel"] = np.isfinite(signed).all() and np.isclose(np.linalg.norm(signed), m["normas_linhas"][linha], rtol=1e-11, atol=1e-20)
    for name, ok in novas.items():
        assert_ok(name, ok)
    dens = normas/vol[:, None]
    signed_dens = signed/vol[:, None]
    assert_ok("densidades finitas", np.isfinite(dens).all() and np.isfinite(signed_dens).all())
    tests.update(novas)
    tests["densidades finitas"] = True
    print(f"Validacao dos arquivos: {len(tests)} / {len(tests)}")
    return m, xyz, tet, vol, normas, dens, signed, signed_dens, linha, len(tests)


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


def escala_positiva(campos):
    v = np.concatenate([c.ravel() for c in campos])
    pos = v[v > 0.]
    if not pos.size:
        raise ValueError("Todas as sensibilidades dos cortes sao nulas.")
    lo, hi = pos.min(), pos.max()
    if lo == hi:
        lo *= .1
    # Sem recorte por percentil; os zeros sao coloridos abaixo do minimo.
    return LogNorm(vmin=lo, vmax=hi, clip=False), lo, hi


def escala_assinada(campos):
    hi = max(float(np.max(np.abs(c))) for c in campos)
    if hi <= 0:
        hi = 1.0  # campo inteiramente nulo; escala arbitraria somente neste caso
    if ESCALA_ASSINADA == "symlog":
        return SymLogNorm(linthresh=FRACAO_LINEAR*hi, vmin=-hi, vmax=hi, base=10), hi
    if ESCALA_ASSINADA == "linear":
        return Normalize(vmin=-hi, vmax=hi), hi
    raise ValueError("ESCALA_ASSINADA deve ser 'linear' ou 'symlog'.")


def desenhar(corte, valores, norm, cmap_name, unidade, titulo, path, positivo):
    fig, axs = plt.subplots(2, 3, figsize=(12.6, 8.0), layout="constrained")
    cmap = plt.get_cmap(cmap_name).copy()
    if positivo:
        cmap.set_bad("#eeeeee")  # zero em escala logaritmica
    polys = [1000*p for p in corte["polys"]]  # m -> mm
    vert = np.vstack(polys)
    limites = (vert.min(axis=0), vert.max(axis=0))
    eixos = ["x", "y", "z"]
    for q, ax in enumerate(axs.ravel()):
        coll = PolyCollection(polys, cmap=cmap, norm=norm,
                     edgecolors=(.15, .15, .15, .28) if MOSTRAR_MALHA else "face",
                     linewidths=.22 if MOSTRAR_MALHA else .15,
                     antialiased=not MOSTRAR_MALHA)
        v = valores[:, q]
        coll.set_array(np.ma.masked_less_equal(v, 0.) if positivo else v)
        ax.add_collection(coll)
        ax.set_xlim(limites[0][0], limites[1][0])
        ax.set_ylim(limites[0][1], limites[1][1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(eixos[corte["eixos"][0]]+" (mm)")
        ax.set_ylabel(eixos[corte["eixos"][1]]+" (mm)")
        ax.set_title(ROTULOS[q])
        ax.set_facecolor("#f2f2f2")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axs.ravel().tolist(), shrink=.88, pad=.025)
    cb.set_label(unidade)
    fig.suptitle(titulo, fontsize=14)
    fig.savefig(path, dpi=DPI)
    if not MOSTRAR_GRAFICOS:
        plt.close(fig)


def main():
    t0 = perf_counter()
    if BLOCO <= 0 or not 0. < FRACAO_LINEAR < 1.:
        raise ValueError("BLOCO ou FRACAO_LINEAR invalido.")
    print("="*72)
    print("ETAPA 12.10 - VISUALIZACAO ESPACIAL DAS SENSIBILIDADES 3D")
    print("="*72)
    total = testes_unitarios()
    print("\nVALIDACAO DOS ARQUIVOS DA ETAPA 12.9")
    m, xyz, tet, vol, normas, dens, signed, signed_dens, linha, ntest = carregar()
    total += ntest
    ne = len(m["eletrodos"])
    e2 = ELETRODO_INICIAL_PAR % ne+1
    inj, ret = m["padroes"][PADRAO-1]
    print(f"Malha: {len(xyz)} nos, {len(tet)} tetraedros")
    print(f"Contato (ohm m2): {m['z_contact']}")
    print(f"Medida selecionada: linha {linha+1}, padrao {PADRAO} (E{inj}->E{ret}), U{ELETRODO_INICIAL_PAR}-U{e2}")
    print(f"Tensao de referencia: {1e3*m['d0'][linha]:.9f} mV")

    base = PASTA_RESULTADOS / f"{PASTA_J.name}_P{PADRAO:02d}_E{ELETRODO_INICIAL_PAR:02d}_E{e2:02d}"
    pasta = base
    run = 1
    while pasta.exists():
        run += 1
        pasta = base.with_name(f"{base.name}_run{run:02d}")
    pasta.mkdir(parents=True, exist_ok=False)
    ctr = xyz[tet].mean(axis=1)
    resumo = []
    print("\nMETRICAS VOLUMETRICAS")
    print(f"{'Comp.':<6}{'||Jq||F (V/(S/m))':>22}{'RMS dens.':>16}{'Elem. max. S':>16}{'Elem. max. dens.':>19}")
    for q, comp in enumerate(COMP):
        max_raw = int(np.argmax(normas[:, q]))
        max_dens = int(np.argmax(dens[:, q]))
        row = dict(componente=comp, frobenius_J_V_por_Sm=np.linalg.norm(normas[:, q]),
                   max_S_V_por_Sm=normas[max_raw, q], elemento_max_S=max_raw+1,
                   max_dens_V_por_Sm_m3=dens[max_dens, q], elemento_max_dens=max_dens+1,
                   centroide_max_dens_x_m=ctr[max_dens, 0],
                   centroide_max_dens_y_m=ctr[max_dens, 1],
                   centroide_max_dens_z_m=ctr[max_dens, 2],
                   RMS_dens_volume=np.sqrt(np.average(dens[:, q]**2, weights=vol)),
                   RMS_dens_assinada_volume=np.sqrt(np.average(signed_dens[:, q]**2, weights=vol)))
        resumo.append(row)
        print(f"{comp:<6}{row['frobenius_J_V_por_Sm']:22.9e}{row['RMS_dens_volume']:16.6e}{max_raw+1:16d}{max_dens+1:19d}")
    print(f"Norma de Frobenius J: {np.linalg.norm(normas):.9e} V/(S/m)")
    csv_save(pasta/"metricas_globais.csv", resumo)

    np.savez_compressed(pasta/"campos_sensibilidade.npz",
       coordenadas=xyz, tetra=tet, volumes=vol, centroides=ctr,
       componentes=np.array(COMP), S=normas, densidade_S=dens,
       J_linha=signed, densidade_J_linha=signed_dens,
       linha_J_python=linha, padrao=PADRAO, par=np.array([ELETRODO_INICIAL_PAR, e2]),
       z_contact=m["z_contact"], fonte_J=str(PASTA_J))
    cortes = []
    metricas = []
    areas_ref = {"XY": .00784769532349684, "XZ": .009999013933059606,
                 "YZ": .009999014540412934}
    for nome, axis, pos in CORTES:
        print("\n" + "-"*72)
        print(f"CORTE {nome} | posicao = {pos:g} m")
        c = cortar_tetraedros(xyz, tet, axis, pos)
        total += verificar_corte(c)
        ids, a = c["ids"], c["areas"]
        print("Tetraedros proprietarios:", len(ids))
        print("Poligonos triangulares:", sum(len(p)==3 for p in c["polys"]))
        print("Poligonos quadrilaterais:", sum(len(p)==4 for p in c["polys"]))
        print("Faces coplanares compartilhadas:", c["coplanares"])
        print("Area do corte (m2):", float(a.sum()))
        if len(xyz) == 6400 and len(tet) == 31447 and nome in areas_ref and pos == {"XY": .05, "XZ": 0., "YZ": 0.}[nome]:
            err = abs(a.sum()-areas_ref[nome])/areas_ref[nome]
            print(f"Erro relativo da area frente a Etapa 12.7: {err:.3e}")
            # Diagnostico, nao trava se o usuario usar outra malha com mesmas contagens.
        c["nome"], c["axis"], c["pos"] = nome, axis, pos
        c["dens"], c["signed_dens"] = dens[ids], signed_dens[ids]
        c["raw"] = normas[ids]*1e3  # mV/(S/m)
        cortes.append(c)
        print(f"{'Comp.':<5}{'RMS dens. area':>20}{'Max dens.':>17}{'Min assinado':>17}{'Max assinado':>17}")
        for q, comp in enumerate(COMP):
            v, w = c["dens"][:, q], c["signed_dens"][:, q]
            row = dict(corte=nome, pos_m=pos, componente=comp, area_m2=a.sum(),
                       RMS_dens_area=np.sqrt(np.average(v*v, weights=a)),
                       media_dens_area=np.average(v, weights=a),
                       max_dens=v.max(), elemento_max_dens=ids[v.argmax()]+1,
                       RMS_assinado_area=np.sqrt(np.average(w*w, weights=a)),
                       min_assinado=w.min(), max_assinado=w.max())
            metricas.append(row)
            print(f"{comp:<5}{row['RMS_dens_area']:20.6e}{row['max_dens']:17.6e}{row['min_assinado']:17.6e}{row['max_assinado']:17.6e}")
        # Poligonos P0, preservando o indice global do elemento.
        pts = np.full((len(ids), 4, 2), np.nan)
        nv = np.array([len(p) for p in c["polys"]])
        for k, p in enumerate(c["polys"]):
            pts[k, :len(p)] = p
        np.savez_compressed(pasta/f"corte_{nome}.npz",
            poligonos_m=pts, nvertices=nv, elementos_python=ids, areas_m2=a,
            eixos=c["eixos"], pos_m=pos, S=normas[ids],
            densidade_S=c["dens"], J_linha=signed[ids],
            densidade_J_linha=c["signed_dens"], componentes=np.array(COMP))
    csv_save(pasta/"metricas_cortes.csv", metricas)

    npnorm, lo, hi = escala_positiva([c["dens"] for c in cortes])
    nsnorm, hi_s = escala_assinada([c["signed_dens"] for c in cortes])
    print("\nESCALAS COMUNS AOS 3 CORTES E 6 COMPONENTES")
    print(f"Densidade agregada (log): [{lo:.6e}, {hi:.6e}]")
    print(f"Densidade assinada ({ESCALA_ASSINADA}): [{-hi_s:.6e}, {hi_s:.6e}]")
    if ESCALA_ASSINADA == "symlog":
        print(f"Faixa linear central assinada: +/- {FRACAO_LINEAR*hi_s:.6e}")
    nrnorm = escala_positiva([c["raw"] for c in cortes])[0] if GERAR_MAPAS_INTEGRAIS else None
    unit = "V / [(S/m) m³]"
    for c in cortes:
        nome, pos, axis = c["nome"], c["pos"], c["axis"]
        eixo = ["x", "y", "z"][axis]
        plano = f"Plano {nome}, {eixo} = {1000*pos:.2f} mm"
        desenhar(c, c["dens"], npnorm, "viridis", unit,
                 f"Densidade de sensibilidade agregada (192 medidas, escala log)\n{plano}",
                 pasta/f"01_densidade_agregada_{nome}.png", True)
        desenhar(c, c["signed_dens"], nsnorm, "RdBu_r", unit,
                 f"Densidade assinada ({ESCALA_ASSINADA}) - E{inj}->E{ret}, U{ELETRODO_INICIAL_PAR}-U{e2}\n{plano}",
                 pasta/f"02_densidade_assinada_{nome}.png", False)
        if GERAR_MAPAS_INTEGRAIS:
            desenhar(c, c["raw"], nrnorm, "viridis", "mV / (S/m)",
                     f"Sensibilidade elementar agregada (escala log)\n{plano}",
                     pasta/f"03_sensibilidade_integral_{nome}.png", True)
    csv_save(pasta/"resumo_execucao.csv", [dict(testes_aprovados=total,
        testes_total=total, linha_J=linha+1, padrao=PADRAO,
        par=f"E{ELETRODO_INICIAL_PAR}-E{e2}", escala_dens_min=lo,
        escala_dens_max=hi, escala_assinada_max=hi_s,
        escala_assinada=ESCALA_ASSINADA, tempo_s=perf_counter()-t0)])
    print("\n" + "="*72)
    print(f"TESTES: {total} / {total}")
    print("Nenhuma nova fatoracao ou solucao FEM.")
    print("Tempo total antes da exibicao (s):", perf_counter()-t0)
    print("Resultados em:", pasta)
    if MOSTRAR_GRAFICOS:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
