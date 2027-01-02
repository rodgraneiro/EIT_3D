# -*- coding: utf-8 -*-
"""Etapa 13.1.4: valida a montagem global 2D anisotropica e os eletrodos Hua.

Copiar para exemplos/biblioteca_Edson, junto de mesh.py e elements.py.
Executar normalmente (por exemplo, no Spyder), ou:
    python teste_13_1_4_montagem_global_hua.py --malhas CAMINHO --estrito

--somente-malha: dispensa as importacoes de forwardProblem e inverseProblem,
                  mas nao valida os metodos efetivamente usados no inverso.
--estrito: codigo de saida 1 se houver avisos defensivos.
Nao altera os arquivos da biblioteca nem cria arquivos de resultados.
"""
from pathlib import Path
from contextlib import redirect_stdout
import argparse
import io
import warnings

import numpy as np
import scipy
from scipy.linalg import cholesky
from scipy.sparse import csr_matrix, isspmatrix_csr
import meshio
import elements
import mesh

H = 0.02
Z0 = 1.0
NE = 16
RTOL = 5e-11
CASOS = {
    "Hua_domain16e_base_v2D.msh": (639, 1164, {1000: [3., 0.5, 2.]}),
    "Hua_cuba16eletrodos_3objetos_v4denso.msh": (
        1216, 2302, {1000: [3., 0., 3.],
                     1001: [2.5, 0.866025, 1.5],
                     1002: [2.5, -0.866025, 1.5],
                     1003: [3., 0., 1.]})
}


def verificar(cond, msg):
    if not cond:
        raise AssertionError(msg)


def erro_rel(a, b):
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(b), np.finfo(float).tiny))


def comparar(a, b, nome, tol=RTOL):
    e = erro_rel(a, b)
    verificar(np.isfinite(e) and e <= tol, f"{nome}: erro relativo {e:.8e}")
    return e


def hua_referencia(coords, h, zc):
    """Integracao independente por quadratura de Gauss de dois pontos."""
    L = np.linalg.norm(np.asarray(coords)[1, :2] - np.asarray(coords)[0, :2])
    xi = np.array([-1., 1.]) / np.sqrt(3.)
    N = np.column_stack(((1.-xi)/2., (1.+xi)/2., -np.ones(2)))
    return h*L/(2.*zc)*(N.T @ N), L


def criar_linha(coords, altura, zc=Z0, topo=(0, 1, 2)):
    e = elements.LinearLineHua()
    e.Coordinates = np.asarray(coords, dtype=float)
    e.Altura2D = altura
    e.Topology = np.asarray(topo, dtype=int)
    if hasattr(e, "ZContact"):
        e.ZContact = zc
    e.CalcKgeo()
    return e


def teste_hua():
    coords = np.array([[0., 0., 0.], [1., 0., 0.]])
    e = criar_linha(coords, 1.)
    K = e.KGeo
    K_exato = np.array([[2., 1., -3.], [1., 2., -3.], [-3., -3., 6.]])/6.
    comparar(K, K_exato, "Hua unitario")
    K_ref, _ = hua_referencia(coords, 1., Z0)
    comparar(K, K_ref, "Hua quadratura")
    eig = np.linalg.eigvalsh(K)
    verificar(abs(eig[0]) <= RTOL and eig[1] > 0 and eig[2] > 0,
              "Hua deve ter posto 2 e ser semidefinida positiva.")
    comparar(K, K.T, "Hua simetria")
    verificar(np.linalg.norm(K @ np.ones(3)) <= RTOL*np.linalg.norm(K),
              "Hua nao anula o modo constante.")
    e.CalcCentroid()
    np.testing.assert_allclose(e.Centroid, [0.5, 0., 0.])
    print("\nELEMENTO HUA UNITARIO (h = L = zc = 1)")
    print("K_Hua =\n", K)
    print("Autovalores =", eig)
    print("PASSOU: quadratura, simetria, posto 2, modo constante e centroide.")

    xy = np.array([[0.2, -0.4, 0.], [1.3, 0.6, 0.]])
    a = criar_linha(xy, H)
    Ka, _ = hua_referencia(xy, H, Z0)
    comparar(a.KGeo, Ka, "Linha obliqua")
    p = np.array([1, 0, 2])
    rev = criar_linha(xy, H, topo=p)
    comparar(rev.KGeo, a.KGeo[np.ix_(p, p)], "Inversao dos nos")
    mov = criar_linha(xy+[4., -3., 0.], H)
    comparar(mov.KGeo, Ka, "Translacao")
    comparar(criar_linha(xy, 2*H).KGeo, 2*Ka, "Altura")
    comparar(criar_linha(xy*1e-6, H).KGeo, 1e-6*Ka, "Escala do segmento")
    print("PASSOU: linha obliqua, ordem dos nos, translacao, altura e escala.")

    avisos = 0
    if hasattr(a, "ZContact"):
        for z in (0.25, 0.5, 2., 4.):
            b = criar_linha(xy, H, z)
            comparar(b.KGeo, Ka/z, f"Variacao de zc={z}")
        print("PASSOU: dependencia inversa da impedancia de contato.")
    else:
        avisos += 1
        print("ATENCAO: zc fixo em 1.0; parametrizacao individual indisponivel.")

    invalidos = [
        ("comprimento zero", coords[[0, 0]], 1., 1., (0, 1, 2)),
        ("coordenada NaN", [[0., 0., 0.], [np.nan, 0., 0.]], 1., 1., (0, 1, 2)),
        ("altura zero", coords, 0., 1., (0, 1, 2)),
        ("altura negativa", coords, -1., 1., (0, 1, 2)),
        ("altura NaN", coords, np.nan, 1., (0, 1, 2)),
        ("no fisico invalido", coords, 1., 1., (-1, 1, 2)),
        ("topologia incompleta", coords, 1., 1., (0, 1)),
    ]
    if hasattr(a, "ZContact"):
        invalidos += [(f"zc={z}", coords, 1., z, (0, 1, 2))
                      for z in (0., -1., np.nan, np.inf)]
    print("\nVERIFICACOES DEFENSIVAS DO ELEMENTO HUA")
    for nome, coord, h, z, topo in invalidos:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(all="ignore"):
                    criar_linha(coord, h, z, topo)
        except ValueError:
            print(f"PASSOU: {nome} rejeitado.")
        except Exception as ex:
            avisos += 1
            print(f"ATENCAO: {nome}: {type(ex).__name__}, sem ValueError explicito.")
        else:
            avisos += 1
            print(f"ATENCAO: {nome} nao rejeitado.")
    return avisos


def referencia_global(raw, sigmas, altura):
    """Monta matrizes independentes usando a conectividade do arquivo MSH."""
    xy = raw.points[:, :2]
    tri = raw.cells_dict["triangle"]
    linhas = raw.cells_dict["line"]
    tags = raw.cell_data_dict["gmsh:physical"]["line"]
    n = len(xy)
    Ko = np.zeros((n+NE, n+NE))
    Kh = np.zeros_like(Ko)
    compr = np.zeros(NE)
    for t, s in zip(tri, sigmas):
        local = xy[t] - xy[t[0]]
        M = np.column_stack((np.ones(3), local))
        B = np.linalg.solve(M, np.eye(3))[1:, :]
        A = 0.5*abs(np.linalg.det(M))
        T = np.array([[s[0], s[1]], [s[1], s[2]]])
        Ke = altura*A*(B.T @ T @ B)
        Ko[np.ix_(t, t)] += Ke
    for endpoints, tag in zip(linhas, tags):
        k = int(tag)-5001
        t = np.array([endpoints[0], endpoints[1], n+k], dtype=int)
        Ke, L = hua_referencia(raw.points[endpoints], altura, Z0)
        Kh[np.ix_(t, t)] += Ke
        compr[k] += L
    return Ko, Kh, compr


def diagnostico_global(K, gnd, titulo):
    verificar(np.isfinite(K).all(), titulo+": NaN ou infinito.")
    comparar(K, K.T, titulo+": simetria")
    e_const = np.linalg.norm(K @ np.ones(K.shape[0])) / np.linalg.norm(K)
    verificar(e_const <= RTOL, titulo+": modo constante incorreto.")
    verificar(np.all(np.any(K != 0., axis=1)), titulo+": linha nula.")
    eig = np.linalg.eigvalsh(K)
    tol = RTOL*max(abs(eig[-1]), np.finfo(float).tiny)
    verificar(abs(eig[0]) <= tol and eig[1] > tol,
              titulo+": esperava exatamente um modo nulo e demais autovalores positivos.")
    livres = np.arange(len(K)) != gnd
    # A submatriz principal livre deve ser definida positiva.
    cholesky(K[np.ix_(livres, livres)], lower=True)
    print(f"Erro relativo modo constante: {e_const:.8e}")
    print(f"Autovalores min / segundo / max: {eig[0]:.8e} / {eig[1]:.8e} / {eig[-1]:.8e}")
    print(f"Posto numerico sem GND: {len(K)-1}/{len(K)}")
    print("PASSOU: matriz simetrica, semidefinida positiva e Cholesky apos GND.")


def verificar_contorno(m, K, direto, inverso):
    # Testa GND zero e uma referencia nao nula (um unico no imposto).
    g = m.GndNode
    for v in (0., 0.125):
        esperado = K.copy()
        esperado[g, :] = 0.
        esperado[:, g] = 0.
        esperado[g, g] = 1.
        J = np.zeros((len(K), NE))
        k = np.arange(NE)
        J[m.ElectrodeNodes[k], k] = 1e-3
        J[m.ElectrodeNodes[(k+4)%NE], k] = -1e-3
        rhs = J-K[:, g:g+1]*v
        rhs[g, :] = v
        m.KGlobal = K.copy()
        f = direto(m, V_imposto=[[g, v]], SkipPattern=3, VirtualNode=True, I=1e-3)
        f.apply_boundary_conditions()
        comparar(f.corrente, J, "Corrente direta")
        comparar(f.KGlobal, esperado, "GND direto")
        comparar(f.vetor_corrente_cond_contorno, rhs, "RHS direto")
        i = inverso(m, V_imposto=[[g, v]], SkipPattern=3, VirtualNode=True, I=1e-3)
        comparar(i.corrente, J, "Corrente inversa")
        Gs = i.apply_boundary_conditions_sparse(csr_matrix(K))
        comparar(Gs.toarray(), esperado, "GND inverso esparso")
        comparar(i.vetor_corrente_cond_contorno, rhs, "RHS inverso esparso")
        Gd = i.apply_boundary_conditions(K.copy())
        comparar(Gd, esperado, "GND inverso denso")
        comparar(i.vetor_corrente_cond_contorno, rhs, "RHS inverso denso")
        comparar(m.KGlobal, K, "K antes das condicoes preservada")
        cholesky(esperado, lower=True)
    print("PASSOU: GND zero e nao nulo, matriz e RHS direto/inverso.")


def teste_malha(path, esperado, direto, inverso):
    n, nt, sigmas = esperado
    print("\n"+"="*70+"\n"+path.name+"\n"+"="*70)
    with redirect_stdout(io.StringIO()):
        raw = meshio.read(str(path))
        m = mesh.HuaElectrodes2DAnisotropic(NE, nome_msh=str(path), altura2D=H)
        m.ReadMesh()
        m.SetSigmaAnisotropicElementsHua(sigmas)
    verificar(m.NumberOfNodes == n+NE and m.NumberOfPhysicalElements == nt,
              "Numero de nos ou triangulos incorreto.")
    verificar(m.NumberOfElements == nt+64, "Quantidade de segmentos incorreta.")
    verificar(not m.FlagRhoBased, "A montagem anisotropica nao deve dividir por Rho.")
    tags_tri = raw.cell_data_dict["gmsh:physical"]["triangle"]
    s_ref = np.array([sigmas[int(tag)] for tag in tags_tri])
    comparar(m.sigma_vec, s_ref, "Mapeamento sigma")
    for e in m.Elements:
        e.CalcKgeo()
    m.CalcKGlobal()
    K = m.KGlobal.copy()
    Ko, Kh, compr = referencia_global(raw, s_ref, H)
    ref = Ko+Kh
    print(f"Nos fisicos/virtuais: {n}/{NE} | Triangulos/segmentos: {nt}/64")
    print(f"Dimensao K: {K.shape} | nnz: {np.count_nonzero(K)}")
    print(f"Erro relativo global vs referencia: {comparar(K, ref, 'K global'):.8e}")
    # Compara todos os elementos de linha e a sua contribuicao montada.
    kh_lib = np.zeros_like(K)
    max_hua = 0.
    for e in m.Elements:
        if e.FlagIsElectrode:
            t = e.Topology
            local, _ = hua_referencia(raw.points[t[:2]], H, Z0)
            max_hua = max(max_hua, comparar(e.KGeo, local, "Hua local"))
            kh_lib[np.ix_(t, t)] += e.KGeo
    print(f"Max erro relativo Hua local: {max_hua:.8e}")
    print(f"Erro relativo Hua global: {comparar(kh_lib, Kh, 'Hua global'):.8e}")
    comparar(K[:n, n:], Kh[:n, n:], "Bloco fisico-virtual")
    comparar(K[n:, :n], K[:n, n:].T, "Blocos de acoplamento")
    comparar(K[n:, n:], np.diag(H*compr/Z0), "Bloco virtual diagonal")
    print(f"Comprimento por eletrodo (m): {compr.min():.8e} a {compr.max():.8e}")
    print(f"Diagonal K_vv (S): {np.diag(K[n:, n:]).min():.8e} a {np.diag(K[n:, n:]).max():.8e}")
    print("PASSOU: todos os segmentos, blocos de acoplamento e diagonal virtual.")
    diagnostico_global(K, m.GndNode, path.name)

    m.CalcKGlobal()
    comparar(m.KGlobal, K, "Remontagem sem acumulacao")
    if inverso is not None:
        inv = inverso(m, SkipPattern=3, VirtualNode=True)
        Kd = inv.CalcTempKGlobalAnisotropicHua(s_ref)
        Ks = inv.CalcTempKGlobalAnisotropicHua_sparse(s_ref)
        verificar(isspmatrix_csr(Ks), "Montagem esparsa deve retornar CSR.")
        print(f"Erro relativo inverso denso: {comparar(Kd, K, 'Inverso denso'):.8e}")
        print(f"Erro relativo inverso CSR: {comparar(Ks.toarray(), K, 'Inverso CSR'):.8e}")
        bytes_csr = Ks.data.nbytes + Ks.indices.nbytes + Ks.indptr.nbytes
        print(f"Memoria K densa/CSR (bytes): {K.nbytes}/{bytes_csr}")
    else:
        print("NAO TESTADO: metodos do inverso (opcao --somente-malha).")

    # Perturbacao por elemento: testa atualização da matriz e invariancia de Hua.
    s2 = s_ref.copy()
    s2[:, 0] *= 1.0 + 0.1*np.linspace(0., 1., nt)
    s2[:, 1] += 0.05
    s2[:, 2] *= 1.1
    verificar(np.all(s2[:, 0]*s2[:, 2] - s2[:, 1]**2 > 0), "Tensor teste invalido.")
    Ko2, Kh2, _ = referencia_global(raw, s2, H)
    comparar(Kh2, Kh, "Hua referencia invariante")
    m.sigma_vec[:] = s2
    for idx in m.physical_elements_idx:
        m.Elements[idx].CalcKgeo()
    m.CalcKGlobal()
    print(f"Erro relativo remontagem com sigma alterado: {comparar(m.KGlobal, Ko2+Kh, 'K atualizada'):.8e}")
    comparar((m.KGlobal-K), (Ko2-Ko), "Variacao somente no dominio")
    if inverso is not None:
        # Compara usando sigma temporario diferente do estado interno da malha.
        m.sigma_vec[:] = s_ref
        for idx in m.physical_elements_idx:
            m.Elements[idx].CalcKgeo()
        m.CalcKGlobal()
        comparar(inv.CalcTempKGlobalAnisotropicHua(s2), Ko2+Kh, "Inverso denso atualizado")
        comparar(inv.CalcTempKGlobalAnisotropicHua_sparse(s2).toarray(), Ko2+Kh, "Inverso CSR atualizado")
        print("PASSOU: densa e CSR com sigma temporario independente; Hua constante.")
        verificar_contorno(m, K, direto, inverso)
    else:
        print("PASSOU: remontagem da malha com sigma alterado, Hua constante.")
        print("NAO TESTADO: metodos de condicao de contorno.")
    print("PASSOU: montagem global para esta malha.")


def localizar(pasta):
    candidatos = [pasta.resolve()] if pasta else [
        p/"malhasMSH" for p in Path(__file__).resolve().parents]
    for p in candidatos:
        if all((p/nome).is_file() for nome in CASOS):
            return p
    raise FileNotFoundError("Informe --malhas CAMINHO_DA_PASTA.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--malhas", type=Path)
    parser.add_argument("--somente-malha", action="store_true")
    parser.add_argument("--estrito", action="store_true")
    args = parser.parse_args()
    print("VALIDACAO 13.1.4 - MONTAGEM GLOBAL E ELETRODOS HUA")
    print(f"NumPy {np.__version__} | SciPy {scipy.__version__} | meshio {meshio.__version__}")
    print("Biblioteca de elementos:", Path(elements.__file__).resolve())
    print("Biblioteca de malha:", Path(mesh.__file__).resolve())
    direto = inverso = None
    if not args.somente_malha:
        import forwardProblem
        import inverseProblem_2D_Anisotropic_HuaSparse as invmod
        direto = forwardProblem.forward_problem
        inverso = invmod.inverse_problem
        print("Biblioteca direta:", Path(forwardProblem.__file__).resolve())
        print("Biblioteca inversa:", Path(invmod.__file__).resolve())
    avisos = teste_hua()
    pasta = localizar(args.malhas)
    for nome, esperado in CASOS.items():
        teste_malha(pasta/nome, esperado, direto, inverso)
    print(f"\nVerificacoes essenciais executadas: APROVADAS | Avisos defensivos: {avisos}")
    if args.somente_malha:
        print("VALIDACAO PARCIAL: metodos direto/inverso nao testados.")
    elif avisos:
        print("VALIDACAO NUMERICA APROVADA; protecoes/parametrizacao pendentes.")
    else:
        print("VALIDACAO COMPLETA APROVADA.")
    return int(args.estrito and avisos > 0)


if __name__ == "__main__":
    raise SystemExit(main())
