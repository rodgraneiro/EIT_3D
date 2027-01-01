# -*- coding: utf-8 -*-
"""
Etapa 12.7 - Cortes internos dos potenciais eletricos 3D.

Interseccao exata (ate tolerancia geometrica) dos planos com os
tetraedros lineares originais. Interpolacao P1 nas arestas.
Nao usa PyVista, Gmsh, scipy, griddata nem nova triangulacao global.
Nao modifica os resultados do problema direto.

Dependencias: numpy e matplotlib.
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


# ================================================================
# 1. CONFIGURACAO
# ================================================================

PASTA = Path(__file__).resolve().parent
PASTA_RESULTADOS = PASTA / "resultados_3D"
PASTA_SAIDA = PASTA_RESULTADOS / "cortes_3D"

CASOS = {
    "A": "Caso_A_isotropico",
    "B": "Caso_B_anisotropico_diagonal",
    "C": "Caso_C_anisotropico_completo",
}

TENSORES = {
    "A": np.diag([3.0, 3.0, 3.0]),
    "B": np.diag([3.0, 2.0, 1.0]),
    "C": np.array([[3.0, 0.5, 0.4],
                   [0.5, 2.0, 0.3],
                   [0.4, 0.3, 1.0]]),
}

PADRAO_VISUALIZACAO = 1       # De 1 a 16.
Z_CORTE_XY = 0.05             # m
Y_CORTE_XZ = 0.0              # m
X_CORTE_YZ = 0.0              # m

MOSTRAR_GRAFICOS = True
SALVAR_GRAFICOS = True
MOSTRAR_MALHA = True         # Mostra os triangulos do corte.
NUMERO_NIVEIS = 41             # Niveis da escala de cores.
TOL_REL_GEOMETRIA = 1.0e-11    # Multiplicada pela extensao da malha.
TOL_POTENCIAL = 1.0e-10        # V

COMPARACOES = (("A", "B"), ("A", "C"), ("B", "C"))
ARESTAS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
EIXOS = {
    "XY": (2, (0, 1), ("x", "y"), "z"),
    "XZ": (1, (0, 2), ("x", "z"), "y"),
    "YZ": (0, (1, 2), ("y", "z"), "x"),
}


# ================================================================
# 2. LEITURA E COMPATIBILIDADE DOS RESULTADOS
# ================================================================

def LerResultados():
    casos = {}
    chaves = (
        "coordenadas", "tetraedros", "tensor", "sigma_vec", "corrente",
        "padroes", "nos_eletrodos", "z_vec", "gnd", "skip",
        "amplitude_corrente", "unidade_potencial",
    )

    for caso, pasta in CASOS.items():
        diretorio = PASTA_RESULTADOS / pasta
        arq_meta = diretorio / "dados_simulacao.npz"
        arq_phi = diretorio / "V_nos.npy"
        for arq in (arq_meta, arq_phi):
            if not arq.is_file():
                raise FileNotFoundError(
                    f"Caso {caso}: arquivo ausente: {arq}. "
                    "Execute o programa principal para esse caso."
                )

        phi = np.load(arq_phi, allow_pickle=False)
        with np.load(arq_meta, allow_pickle=False) as arq:
            ausentes = [k for k in chaves if k not in arq.files]
            if ausentes:
                raise ValueError(f"Caso {caso}: metadados ausentes: {ausentes}.")
            d = {k: arq[k].copy() for k in chaves}

        xyz = d["coordenadas"]
        tet = d["tetraedros"]
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 4:
            raise ValueError(f"Caso {caso}: coordenadas invalidas.")
        if not np.isfinite(xyz).all():
            raise ValueError(f"Caso {caso}: coordenadas nao finitas.")
        if (tet.ndim != 2 or tet.shape[1] != 4 or len(tet) == 0
                or not np.issubdtype(tet.dtype, np.integer)
                or np.any(tet < 0) or np.any(tet >= len(xyz))):
            raise ValueError(f"Caso {caso}: topologia tetraedrica invalida.")
        if (not np.issubdtype(phi.dtype, np.floating)
                or phi.shape != (len(xyz), 16)
                or not np.isfinite(phi).all()):
            raise ValueError(f"Caso {caso}: V_nos invalida.")
        if str(d["unidade_potencial"].item()) != "V":
            raise ValueError(f"Caso {caso}: potencial deve estar em volts.")
        gnd = d["gnd"]
        if (gnd.ndim != 0 or not np.issubdtype(gnd.dtype, np.integer)
                or not 0 <= int(gnd) < len(xyz)):
            raise ValueError(f"Caso {caso}: indice GND invalido.")
        if not np.allclose(phi[int(gnd)], 0.0, rtol=0, atol=TOL_POTENCIAL):
            raise ValueError(f"Caso {caso}: potencial GND nao nulo.")
        if (d["tensor"].shape != (3, 3) or not np.allclose(
                d["tensor"], TENSORES[caso], rtol=0, atol=1e-12)):
            raise ValueError(f"Caso {caso}: tensor incompativel.")
        tensor = TENSORES[caso]
        componentes = tensor[np.triu_indices(3)]
        if (d["sigma_vec"].shape != (len(tet), 6)
                or not np.allclose(d["sigma_vec"], componentes,
                                   rtol=0, atol=1e-12)):
            raise ValueError(f"Caso {caso}: sigma_vec incompativel.")
        padroes_ref = np.column_stack((
            np.arange(16) + 1, (np.arange(16) + 4) % 16 + 1
        ))
        if (d["skip"].ndim != 0 or float(d["skip"]) != 3.0
                or not np.array_equal(d["padroes"], padroes_ref)):
            raise ValueError(f"Caso {caso}: esperados os 16 padroes Skip-3.")
        I = d["amplitude_corrente"]
        if I.ndim != 0 or not np.isfinite(I) or float(I) <= 0:
            raise ValueError(f"Caso {caso}: corrente invalida.")
        if not np.array_equal(d["nos_eletrodos"], np.arange(len(xyz), len(xyz) + 16)):
            raise ValueError(f"Caso {caso}: nos virtuais invalidos.")
        B = np.zeros((len(xyz) + 16, 16))
        p = np.arange(16)
        B[len(xyz) + padroes_ref[:, 0] - 1, p] = float(I)
        B[len(xyz) + padroes_ref[:, 1] - 1, p] = -float(I)
        if not np.array_equal(B, d["corrente"]):
            raise ValueError(f"Caso {caso}: matriz de correntes invalida.")
        z = d["z_vec"]
        if z.shape != (16,) or not np.isfinite(z).all() or np.any(z <= 0):
            raise ValueError(f"Caso {caso}: impedancias invalidas.")

        d["phi"] = phi
        casos[caso] = d
        print(f"Caso {caso}: {len(xyz)} nos, {len(tet)} tetraedros, "
              f"V_nos {phi.shape}")

    # Comparacao exata dos dados que devem permanecer constantes.
    for caso in ("B", "C"):
        for k in chaves:
            if k in ("tensor", "sigma_vec"):
                continue
            if not np.array_equal(casos["A"][k], casos[caso][k]):
                raise ValueError(f"Casos A e {caso}: {k} diferente.")
    print("Compatibilidade da malha volumetrica e parametros: True")
    # Os metadados antigos nao incluem a topologia superficial dos
    # eletrodos; pressupoe-se o mesmo arquivo .msh usado nos tres casos.
    return casos


# ================================================================
# 3. GEOMETRIA DO CORTE E INTERPOLACAO NAS ARESTAS
# ================================================================

def AreasTriangulos(pontos2d, triangulos):
    p = pontos2d[triangulos]
    u = p[:, 1] - p[:, 0]
    v = p[:, 2] - p[:, 0]
    return 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])


def ConstruirCorte(xyz, tetra, plano, posicao):
    """
    Intersecta cada tetraedro com o plano.

    Cada ponto pertence a um no original ou a uma aresta original:
      r = (1-t)*r_i + t*r_j.
    O mesmo par de indices identifica a mesma interseccao em todos
    os tetraedros vizinhos. Poligonos de 3/4 vertices sao triangulados
    localmente. Faces coplanares repetidas sao contadas uma unica vez.
    """
    eixo, proj, _, _ = EIXOS[plano]
    posicao = float(posicao)
    if not np.isfinite(posicao):
        raise ValueError("Posicao do corte deve ser finita.")
    extensao = float(np.max(np.ptp(xyz, axis=0)))
    if extensao <= 0:
        raise ValueError("Extensao geometrica invalida.")
    tol = TOL_REL_GEOMETRIA * extensao
    d = xyz[:, eixo] - posicao
    sinal = np.sign(d).astype(np.int8)
    sinal[np.abs(d) <= tol] = 0

    sinais_tet = sinal[tetra]
    candidatos = np.flatnonzero(
        (sinais_tet.min(axis=1) <= 0) & (sinais_tet.max(axis=1) >= 0)
    )

    # Chave canonica: (i,i) para no; (i,j) com i<j para aresta.
    indice = {}
    origens = []
    pesos = []
    pontos = []
    tris = []
    triangulos_vistos = set()
    tet_com_area = 0

    def registrar(chave):
        if chave in indice:
            return indice[chave]
        i, j = chave
        if i == j:
            t = 0.0
        else:
            t = d[i] / (d[i] - d[j])
            if not 0.0 <= t <= 1.0:
                raise ValueError("Parametro de interseccao fora da aresta.")
        q = (1.0 - t) * xyz[i] + t * xyz[j]
        k = len(pontos)
        pontos.append(q)
        origens.append((i, j))
        pesos.append(t)
        indice[chave] = k
        return k

    for e in candidatos:
        nos = tetra[e]
        s = sinais_tet[e]
        if np.all(s == 0):
            raise ValueError(
                f"Tetraedro {e} inteiramente coplanar dentro da tolerancia."
            )

        chaves = {(int(nos[i]), int(nos[i])) for i in range(4) if s[i] == 0}
        for a, b in ARESTAS:
            if s[a] * s[b] < 0:
                chaves.add(tuple(sorted((int(nos[a]), int(nos[b])))))

        # Contato pontual ou por uma unica aresta: area nula.
        if len(chaves) < 3:
            continue
        if len(chaves) > 4:
            raise RuntimeError("Interseccao inesperada de um tetraedro.")

        # Ordenacao deterministica e angular em torno do centro do poligono.
        ids = np.array([registrar(k) for k in sorted(chaves)], dtype=int)
        p = np.asarray([pontos[k] for k in ids])[:, proj]
        centro = p.mean(axis=0)
        ordem = np.argsort(np.arctan2(p[:, 1] - centro[1],
                                     p[:, 0] - centro[0]))
        ids = ids[ordem]
        p = p[ordem]
        houve_area = False

        # Triangulacao em leque (poligono convexo).
        for i in range(1, len(ids) - 1):
            tri = (int(ids[0]), int(ids[i]), int(ids[i + 1]))
            u, v = p[i] - p[0], p[i + 1] - p[0]
            duas_areas = u[0] * v[1] - u[1] * v[0]
            if abs(duas_areas) <= np.finfo(float).tiny:
                continue
            if duas_areas < 0:
                tri = (tri[0], tri[2], tri[1])
            houve_area = True
            chave_tri = tuple(sorted(tri))
            if chave_tri not in triangulos_vistos:
                triangulos_vistos.add(chave_tri)
                tris.append(tri)
        if houve_area:
            tet_com_area += 1

    if len(tris) == 0:
        raise ValueError(f"Plano {plano} em {posicao} m: nao ha corte com area.")

    # Elimina pontos orfaos eventualmente registrados em poligonos sem area.
    triangulos = np.asarray(tris, dtype=int)
    usados, inverso = np.unique(triangulos, return_inverse=True)
    triangulos = inverso.reshape(triangulos.shape)
    pontos3d = np.asarray(pontos)[usados]
    origens = np.asarray(origens, dtype=int)[usados]
    t = np.asarray(pesos, dtype=float)[usados]
    pontos2d = pontos3d[:, proj]
    areas = AreasTriangulos(pontos2d, triangulos)

    return {
        "plano": plano, "posicao": posicao, "eixo": eixo, "tol": tol,
        "pontos3d": pontos3d, "pontos2d": pontos2d,
        "triangulos": triangulos, "origens": origens, "t": t,
        "areas": areas, "tet_com_area": tet_com_area,
    }


def InterpolarCampo(corte, campo):
    """
    Campo nodal escalar (N,) ou varios padroes (N,P).
    Usa os mesmos pesos geometricos para todos os campos.
    """
    campo = np.asarray(campo)
    i, j = corte["origens"].T
    t = corte["t"]
    if campo.ndim == 2:
        t = t[:, None]
    elif campo.ndim != 1:
        raise ValueError("Campo deve ter uma ou duas dimensoes.")
    return (1.0 - t) * campo[i] + t * campo[j]


# ================================================================
# 4. VALIDACAO DOS CORTES
# ================================================================

def ValidarCorte(corte, xyz):
    tri = corte["triangulos"]
    pts = corte["pontos3d"]
    areas = corte["areas"]
    t = corte["t"]
    eixo = corte["eixo"]
    tol = corte["tol"]

    arestas = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    _, contagens = np.unique(np.sort(arestas, axis=1), axis=0, return_counts=True)

    # Campos analiticos P1: devem ser reproduzidos pela interpolacao.
    campo_constante = np.full(len(xyz), 2.5)
    coef = np.array([0.7, -0.9, 1.3])
    campo_afim = 0.25 + xyz @ coef
    constante = InterpolarCampo(corte, campo_constante)
    afim = InterpolarCampo(corte, campo_afim)
    referencia = 0.25 + pts @ coef
    erro_afim = float(np.max(np.abs(afim - referencia)))
    escala = max(1.0, float(np.max(np.abs(referencia))))

    testes = {
        "Pontos finitos": np.isfinite(pts).all(),
        "Pontos no plano de corte":
            np.max(np.abs(pts[:, eixo] - corte["posicao"])) <= 2 * tol,
        "Origens e pesos de interpolacao validos":
            (np.issubdtype(corte["origens"].dtype, np.integer)
             and np.all(corte["origens"] >= 0)
             and np.all(corte["origens"] < len(xyz))
             and np.all((t >= 0) & (t <= 1))),
        "Triangulos com tres vertices distintos":
            np.all(np.diff(np.sort(tri, axis=1), axis=1) > 0),
        "Areas positivas e finitas":
            np.isfinite(areas).all() and np.all(areas > 0),
        "Triangulos sem duplicacao":
            len(np.unique(np.sort(tri, axis=1), axis=0)) == len(tri),
        "Arestas compartilhadas por no maximo dois triangulos":
            np.all(contagens <= 2),
        "Reproducao do campo constante":
            np.allclose(constante, 2.5, rtol=0, atol=1e-12),
        "Reproducao do campo afim":
            erro_afim <= 1e-12 * escala,
    }

    corte["arestas_contorno"] = int(np.sum(contagens == 1))
    corte["erro_afim"] = erro_afim
    print("\n" + "-" * 70)
    print(f"CORTE {corte['plano']} | posicao = {corte['posicao']:.9g} m")
    print("Tetraedros com interseccao de area positiva:", corte["tet_com_area"])
    print("Pontos unicos:", len(pts))
    print("Triangulos do corte:", len(tri))
    print("Arestas de contorno:", corte["arestas_contorno"])
    print("Area do corte (m2):", float(areas.sum()))
    print("Erro maximo do campo afim:", erro_afim)
    for nome, resultado in testes.items():
        print(f"{nome}: {bool(resultado)}")
    print(f"Testes geometricos e de interpolacao: "
          f"{sum(bool(v) for v in testes.values())} / {len(testes)}")
    if not all(testes.values()):
        raise RuntimeError(f"Falha de validacao do corte {corte['plano']}.")
    return testes


def TesteUnitarioCortes():
    """Referencias geometricas analiticas, independentes do cilindro."""
    # Tetraedro unitario: corte z=1/4 produz triangulo de catetos 3/4.
    xyz = np.array([[0., 0., 0.], [1., 0., 0.],
                    [0., 1., 0.], [0., 0., 1.]])
    tet = np.array([[0, 1, 2, 3]])
    c = ConstruirCorte(xyz, tet, "XY", 0.25)

    # Dois vertices abaixo e dois acima: quadrilatero de area 1/4.
    q = np.array([[0., 0., 0.], [1., 0., 0.],
                  [0., 0., 1.], [0., 1., 1.]])
    cq = ConstruirCorte(q, tet, "XY", 0.5)

    # Dois tetraedros com face compartilhada sobre o plano z=0.
    x2 = np.vstack((xyz, [0., 0., -1.]))
    t2 = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    cf = ConstruirCorte(x2, t2, "XY", 0.0)

    try:
        ConstruirCorte(xyz, tet, "XY", 2.0)
        fora = False
    except ValueError:
        fora = True

    testes = {
        "Corte triangular: area 9/32":
            len(c["triangulos"]) == 1 and np.isclose(c["areas"].sum(), 9/32),
        "Corte quadrilateral: area 1/4":
            len(cq["triangulos"]) == 2 and np.isclose(cq["areas"].sum(), 1/4),
        "Face coplanar compartilhada sem duplicacao":
            len(cf["triangulos"]) == 1 and np.isclose(cf["areas"].sum(), 1/2),
        "Plano exterior rejeitado": fora,
    }
    print("\nTESTES UNITARIOS - CORTE DE TETRAEDROS")
    for nome, resultado in testes.items():
        print(f"{nome}: {bool(resultado)}")
    print(f"Testes unitarios: {sum(bool(v) for v in testes.values())} / {len(testes)}")
    if not all(testes.values()):
        raise RuntimeError("Falha nos testes unitarios.")


# ================================================================
# 5. METRICAS PONDERADAS PELA AREA DO CORTE
# ================================================================

def IntegralQuadratica(corte, campo):
    """
    Integral de f_h^2 sobre a secao triangulada.
    Para um triangulo T com valores f1,f2,f3 nos vertices:
       integral_T f_h^2 = A_T/12 * ((f1+f2+f3)^2 + f1^2+f2^2+f3^2).
    A integracao e exata para o campo P1 restrito ao plano.
    """
    f = campo[corte["triangulos"]]
    return float(np.sum(corte["areas"] / 12.0
                        * ((f.sum(axis=1))**2 + np.sum(f*f, axis=1))))


def CalcularMetricas(corte, potenciais, p, registros_campos, registros_dif):
    area = float(corte["areas"].sum())
    print("\nPOTENCIAIS NO CORTE (mV)")
    for caso in CASOS:
        f = potenciais[caso][:, p]
        rms = np.sqrt(IntegralQuadratica(corte, f) / area)
        reg = {
            "plano": corte["plano"], "posicao_m": corte["posicao"],
            "padrao": p + 1, "caso": caso, "area_m2": area,
            "min_mV": 1e3 * f.min(), "max_mV": 1e3 * f.max(),
            "RMS_area_mV": 1e3 * rms,
        }
        registros_campos.append(reg)
        print(f"Caso {caso}: min={reg['min_mV']:.6f} | "
              f"max={reg['max_mV']:.6f} | RMS_area={reg['RMS_area_mV']:.6f}")

    print("\nDIFERENCAS PONDERADAS PELA AREA")
    print(f"{'Comparacao':12} {'Rel. (%)':>14} {'RMS (mV)':>14} {'Max (mV)':>14}")
    for ref, comp in COMPARACOES:
        f = potenciais[ref][:, p]
        dif = potenciais[comp][:, p] - f
        q_ref = IntegralQuadratica(corte, f)
        q_dif = IntegralQuadratica(corte, dif)
        reg = {
            "plano": corte["plano"], "posicao_m": corte["posicao"],
            "padrao": p + 1, "comparacao": f"{comp}-{ref}", "referencia": ref,
            "area_m2": area,
            "diferenca_relativa_L2_pct":
                100 * np.sqrt(q_dif / q_ref) if q_ref > 0 else np.nan,
            "RMS_area_mV": 1e3 * np.sqrt(q_dif / area),
            "max_abs_mV": 1e3 * np.max(np.abs(dif)),
        }
        registros_dif.append(reg)
        print(f"{reg['comparacao']:12} {reg['diferenca_relativa_L2_pct']:14.6f}"
              f" {reg['RMS_area_mV']:14.6f} {reg['max_abs_mV']:14.6f}")


# ================================================================
# 6. VISUALIZACAO SEM PYVISTA
# ================================================================

def PlotarCorte(corte, campos, titulos, limite_mV, titulo, unidade):
    pts = 1e3 * corte["pontos2d"]    # metros -> milimetros
    triangulacao = mtri.Triangulation(
        pts[:, 0], pts[:, 1], triangles=corte["triangulos"]
    )
    _, _, rotulos, normal = EIXOS[corte["plano"]]
    niveis = np.linspace(-limite_mV, limite_mV, NUMERO_NIVEIS)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.8), constrained_layout=True)

    for ax, campo, subtitulo in zip(axs, campos, titulos):
        v = 1e3 * campo   # volts -> milivolts apenas para visualizacao
        im = ax.tricontourf(triangulacao, v, levels=niveis,
                           cmap="coolwarm")
        if MOSTRAR_MALHA:
            ax.triplot(triangulacao, color="0.20", alpha=0.35, lw=0.25)
        ax.set_aspect("equal")
        ax.set(xlabel=f"{rotulos[0]} (mm)", ylabel=f"{rotulos[1]} (mm)",
               title=f"{subtitulo}\n[{v.min():+.3f}, {v.max():+.3f}] mV")
        ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
        ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
        ax.set_facecolor("#f4f4f4")

    fig.colorbar(im, ax=axs, shrink=0.80, label=unidade)
    fig.suptitle(f"{titulo} - Plano {corte['plano']}, "
                 f"{normal} = {1e3*corte['posicao']:.2f} mm")
    return fig


# ================================================================
# 7. ARMAZENAMENTO
# ================================================================

def SalvarCSV(caminho, registros):
    with caminho.open("w", newline="", encoding="utf-8-sig") as arq:
        escritor = csv.DictWriter(arq, fieldnames=list(registros[0]), delimiter=";")
        escritor.writeheader()
        escritor.writerows(registros)


def SalvarCorte(pasta, corte, potenciais, padroes):
    np.savez_compressed(
        pasta / f"corte_{corte['plano']}.npz",
        plano=corte["plano"], posicao_m=corte["posicao"],
        pontos3d_m=corte["pontos3d"], pontos2d_m=corte["pontos2d"],
        triangulos=corte["triangulos"], areas_m2=corte["areas"],
        nos_origem=corte["origens"], parametro_t=corte["t"],
        potenciais_A=potenciais["A"], potenciais_B=potenciais["B"],
        potenciais_C=potenciais["C"], padroes_corrente=padroes,
        unidade_potencial="V",
    )


# ================================================================
# 8. PROGRAMA PRINCIPAL
# ================================================================

def main():
    if not isinstance(PADRAO_VISUALIZACAO, (int, np.integer)) or not (
        1 <= PADRAO_VISUALIZACAO <= 16
    ):
        raise ValueError("PADRAO_VISUALIZACAO deve estar entre 1 e 16.")
    if NUMERO_NIVEIS < 3:
        raise ValueError("NUMERO_NIVEIS deve ser >= 3.")

    p = PADRAO_VISUALIZACAO - 1
    print("=" * 70)
    print("ETAPA 12.7 - VISUALIZACAO DOS CORTES INTERNOS 3D")
    print("=" * 70)
    TesteUnitarioCortes()
    casos = LerResultados()
    xyz = casos["A"]["coordenadas"]
    tetra = casos["A"]["tetraedros"]
    padroes = casos["A"]["padroes"]
    inj, ret = padroes[p]
    print(f"Padrao selecionado: {p+1} (E{inj} -> E{ret})")

    posicoes = {"XY": Z_CORTE_XY, "XZ": Y_CORTE_XZ, "YZ": X_CORTE_YZ}
    cortes = {}
    potenciais = {}
    registros_campos = []
    registros_dif = []
    registros_geo = []
    for plano, pos in posicoes.items():
        corte = ConstruirCorte(xyz, tetra, plano, pos)
        ValidarCorte(corte, xyz)
        pot = {c: InterpolarCampo(corte, casos[c]["phi"]) for c in CASOS}
        for c, valores in pot.items():
            phi = casos[c]["phi"]
            if not (valores.shape == (len(corte["pontos3d"]), 16)
                    and np.isfinite(valores).all()
                    and np.all(valores >= phi.min(axis=0) - TOL_POTENCIAL)
                    and np.all(valores <= phi.max(axis=0) + TOL_POTENCIAL)):
                raise RuntimeError(f"Interpolacao invalida: corte {plano}, caso {c}.")
        print("Potenciais interpolados finitos e dentro dos limites nodais: True")
        cortes[plano] = corte
        potenciais[plano] = pot

        registros_geo.append({
            "plano": plano, "posicao_m": pos,
            "tet_com_area": corte["tet_com_area"],
            "pontos": len(corte["pontos3d"]),
            "triangulos": len(corte["triangulos"]),
            "arestas_contorno": corte["arestas_contorno"],
            "area_m2": float(corte["areas"].sum()),
            "erro_afim": corte["erro_afim"],
        })
        CalcularMetricas(corte, pot, p, registros_campos, registros_dif)

    # Mesma escala para os 9 mapas de potencial e, separadamente,
    # mesma escala para os 9 mapas de diferencas.
    limite = max(np.max(np.abs(pot[c][:, p]))
                 for pot in potenciais.values() for c in CASOS) * 1e3
    limite_dif = max(np.max(np.abs(pot[c][:, p] - pot[r][:, p]))
                     for pot in potenciais.values() for r, c in COMPARACOES) * 1e3
    limite = max(float(limite), 1e-12)
    limite_dif = max(float(limite_dif), 1e-12)
    print("\nEscala comum dos potenciais (mV):", [-limite, limite])
    print("Escala comum das diferencas (mV):", [-limite_dif, limite_dif])

    # Selecao por padrao e posicao para evitar sobrescrever outros cortes.
    # A mesma configuracao, se repetida, substitui seus proprios resultados.
    nome = (f"Padrao_{p+1:02d}_"
            f"z{Z_CORTE_XY:.9g}_y{Y_CORTE_XZ:.9g}_x{X_CORTE_YZ:.9g}")
    pasta = PASTA_SAIDA / nome
    pasta.mkdir(parents=True, exist_ok=True)
    SalvarCSV(pasta / "geometria_cortes.csv", registros_geo)
    SalvarCSV(pasta / "metricas_potenciais.csv", registros_campos)
    SalvarCSV(pasta / "metricas_diferencas.csv", registros_dif)

    for plano, corte in cortes.items():
        pot = potenciais[plano]
        SalvarCorte(pasta, corte, pot, padroes)
        if not (MOSTRAR_GRAFICOS or SALVAR_GRAFICOS):
            continue
        subtitulo = f"Padrao {p+1} (E{inj} -> E{ret})"
        fig = PlotarCorte(corte, [pot[c][:, p] for c in CASOS],
                          [f"Caso {c}" for c in CASOS], limite,
                          f"Potenciais internos - {subtitulo}", "Potencial (mV)")
        fig_dif = PlotarCorte(
            corte, [pot[c][:, p] - pot[r][:, p] for r, c in COMPARACOES],
            [f"{c} - {r}" for r, c in COMPARACOES], limite_dif,
            f"Diferencas internas - {subtitulo}", "Diferenca (mV)"
        )
        if SALVAR_GRAFICOS:
            fig.savefig(pasta / f"potenciais_{plano}.png", dpi=200, bbox_inches="tight")
            fig_dif.savefig(pasta / f"diferencas_{plano}.png", dpi=200, bbox_inches="tight")
        if not MOSTRAR_GRAFICOS:
            plt.close(fig)
            plt.close(fig_dif)

    print("\n" + "=" * 70)
    print("CORTES E COMPARACAO CONCLUIDOS")
    print("Resultados em:", pasta)
    print("=" * 70)

    if MOSTRAR_GRAFICOS:
        plt.show()

    return cortes, potenciais, registros_dif


if __name__ == "__main__":
    cortes, potenciais_cortes, metricas_cortes = main()
