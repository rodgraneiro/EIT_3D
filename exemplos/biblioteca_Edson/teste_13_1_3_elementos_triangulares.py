# -*- coding: utf-8 -*-
"""Etapa 13.1.3 — Validacao independente de LinearTriangleAnisotropic.

Copiar ao lado de elements.py e mesh.py em biblioteca_Edson.
Sem argumentos, testa os casos unitarios e as duas malhas de referencia.
--malhas CAMINHO indica a pasta malhasMSH.
--somente-unitarios dispensa mesh.py e meshio.
--estrito retorna codigo 1 quando faltam verificacoes defensivas.
Nao altera os arquivos originais nem grava resultados.
"""
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import argparse
import io
import warnings

import numpy as np
import elements

ALTURA = 0.02
RTOL = 5e-11
TOL_DF = 1e-8
CASOS = {
    "Hua_domain16e_base_v2D.msh": (
        1164, {1000: [3.0, 0.5, 2.0]}
    ),
    "Hua_cuba16eletrodos_3objetos_v4denso.msh": (
        2302, {1000: [3.0, 0.0, 3.0],
               1001: [2.5, 0.866025, 1.5],
               1002: [2.5, -0.866025, 1.5],
               1003: [3.0, 0.0, 1.0]}
    ),
}
BASE_TENSORIAL = np.array([[[1., 0.], [0., 0.]],
                           [[0., 1.], [1., 0.]],
                           [[0., 0.], [0., 1.]]])


def verificar(condicao, mensagem):
    if not condicao:
        raise AssertionError(mensagem)


def erro_rel(a, b):
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(b), np.finfo(float).tiny))


def tensor(sigma):
    xx, xy, yy = sigma
    return np.array([[xx, xy], [xy, yy]], dtype=float)


def referencia(coordenadas, altura, sigma):
    """Gradientes por interpolacao independente: resolve M C = I."""
    xy = np.asarray(coordenadas, dtype=float)[:, :2]
    # Origem local: evita cancelamento desnecessario em coordenadas transladadas.
    xy_local = xy - xy[0]
    M = np.column_stack((np.ones(3), xy_local))
    C = np.linalg.solve(M, np.eye(3))
    B = C[1:, :]
    A = 0.5*abs(np.linalg.det(M))
    K = altura*A*(B.T @ tensor(sigma) @ B)
    dK = np.array([altura*A*(B.T @ T @ B) for T in BASE_TENSORIAL])
    # Particao da unidade, interpolacao nodal e reproducao de gradiente afim.
    np.testing.assert_allclose(M @ C, np.eye(3), rtol=0, atol=1e-11)
    np.testing.assert_allclose(B @ np.ones(3), np.zeros(2),
                               rtol=0, atol=1e-11*max(np.linalg.norm(B), 1.0))
    np.testing.assert_allclose(B @ xy_local, np.eye(2), rtol=0, atol=1e-11)
    return A, B, K, dK


def criar_elemento(coords, altura, sigma):
    malha = SimpleNamespace(sigma_vec=np.array([sigma], dtype=float))
    elem = elements.LinearTriangleAnisotropic(mymesh=malha)
    elem.Coordinates = np.array(coords, dtype=float)
    elem.Altura2D = altura
    elem.Topology = np.arange(3, dtype=int)
    elem.ElementIndex = 0
    elem.PhysicalEntity = 1000
    elem.CalcCentroid()
    elem.CalcKgeo()
    return elem


def testar_elemento(elem, coords, altura, sigma, diferencas_finitas=True):
    A, B, K_ref, D_ref = referencia(coords, altura, sigma)
    K = elem.KGeo.copy()
    D = np.array([elem.Kxx, elem.Kxy, elem.Kyy])
    verificar(np.isfinite(K).all() and np.isfinite(D).all(),
              "Matrizes com valores nao finitos.")
    e_K = erro_rel(K, K_ref)
    # Kxy pode ser indefinida: comparar a derivada, nao testar positividade.
    e_D = max(erro_rel(a, b) for a,b in zip(D, D_ref))
    verificar(e_K <= RTOL and e_D <= RTOL,
              f"Discordancia com B.T @ Sigma @ B: {e_K:.3e}, {e_D:.3e}")
    escala = max(np.linalg.norm(K), np.finfo(float).tiny)
    e_sim = float(np.linalg.norm(K-K.T)/escala)
    e_nulo = float(np.linalg.norm(K @ np.ones(3))/escala)
    verificar(e_sim <= RTOL and e_nulo <= RTOL, "Simetria ou modo constante incorreto.")
    for d in D:
        escala_d = max(np.linalg.norm(d), np.finfo(float).tiny)
        verificar(np.linalg.norm(d-d.T)/escala_d <= RTOL,
                  "Derivada nao simetrica.")
        verificar(np.linalg.norm(d @ np.ones(3))/escala_d <= RTOL,
                  "Derivada nao anula o modo constante.")
    aut = np.linalg.eigvalsh(K)
    verificar(abs(aut[0]) <= RTOL*escala and aut[1] > RTOL*escala
              and aut[2] > RTOL*escala,
              f"K_e deve ser semidefinida positiva de posto 2: {aut}")

    e_df = 0.0
    if diferencas_finitas:
        # Perturba o parametro armazenado no objeto real e recalcula KGeo.
        linha = elem.mymesh.sigma_vec[elem.ElementIndex]
        original = linha.copy()
        try:
            for j in range(3):
                eps = 1e-6*max(abs(original[j]), 1.0)
                linha[:] = original
                linha[j] += eps
                elem.CalcKgeo()
                kp = elem.KGeo.copy()
                linha[:] = original
                linha[j] -= eps
                elem.CalcKgeo()
                km = elem.KGeo.copy()
                df = (kp-km)/(2*eps)
                e_df = max(e_df, erro_rel(df, D[j]))
        finally:
            linha[:] = original
            elem.CalcKgeo()
        verificar(e_df <= TOL_DF, f"Erro de diferencas finitas: {e_df:.3e}")
    return dict(K=e_K, derivadas=e_D, simetria=e_sim,
                constante=e_nulo, DF=e_df), A, B, aut


def testar_unitarios():
    coords = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    sigma = np.array([3., 0.5, 2.])
    e = criar_elemento(coords, 1.0, sigma)
    D_exato = 0.5*np.array([[[1,-1,0],[-1,1,0],[0,0,0]],
                           [[2,-1,-1],[-1,0,1],[-1,1,0]],
                           [[1,0,-1],[0,0,0],[-1,0,1]]])
    K_exato = np.array([[3.,-1.75,-1.25],[-1.75,1.5,0.25],[-1.25,0.25,1.]])
    np.testing.assert_allclose([e.Kxx,e.Kxy,e.Kyy], D_exato, rtol=0, atol=1e-14)
    np.testing.assert_allclose(e.KGeo, K_exato, rtol=0, atol=1e-14)
    errs, A, B, aut = testar_elemento(e, coords, 1.0, sigma)
    np.testing.assert_allclose(e.Centroid, [1/3,1/3,0.])
    print("\nTRIANGULO UNITARIO ANISOTROPICO")
    print("Area =", A, "| Centroide =", e.Centroid)
    print("B_e =\n", B)
    for nome, mat in zip(("Kxx", "Kxy", "Kyy", "K_e"),
                         (e.Kxx, e.Kxy, e.Kyy, e.KGeo)):
        print(f"{nome} =\n", mat)
    print("Autovalores K_e =", aut)
    print(f"Erro derivadas DF = {errs['DF']:.8e}")
    print("PASSOU: matrizes analiticas exatas, gradientes, simetria, posto e DF.")

    coords2 = np.array([[0.2, -0.1, 0.], [1.3, 0.4, 0.], [0.5, 1.8, 0.]])
    s2 = np.array([2.5, -0.6, 1.5])
    e2 = criar_elemento(coords2, ALTURA, s2)
    testar_elemento(e2, coords2, ALTURA, s2)
    perm = np.array([0, 2, 1])
    rev = criar_elemento(coords2[perm], ALTURA, s2)
    testar_elemento(rev, coords2[perm], ALTURA, s2)
    for nome in ("KGeo", "Kxx", "Kxy", "Kyy"):
        np.testing.assert_allclose(getattr(rev, nome),
                                   getattr(e2, nome)[np.ix_(perm, perm)],
                                   rtol=RTOL, atol=1e-14)
    mov = criar_elemento(coords2 + [2.7,-1.4,0], ALTURA, s2)
    dobrado = criar_elemento(coords2, 2*ALTURA, s2)
    micro = criar_elemento(coords2*1e-6, ALTURA, s2)
    for nome in ("KGeo", "Kxx", "Kxy", "Kyy"):
        np.testing.assert_allclose(getattr(mov, nome), getattr(e2,nome),
                                   rtol=RTOL, atol=1e-14)
        np.testing.assert_allclose(getattr(dobrado,nome), 2*getattr(e2,nome),
                                   rtol=RTOL, atol=1e-14)
        np.testing.assert_allclose(getattr(micro,nome), getattr(e2,nome),
                                   rtol=RTOL, atol=1e-14)
    # Rotacao conjunta da geometria e do tensor: K permanece invariante.
    theta = np.deg2rad(37.)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    coords_rot = coords2.copy()
    coords_rot[:, :2] = coords2[:, :2] @ R.T
    Srot = R @ tensor(s2) @ R.T
    rot = criar_elemento(coords_rot, ALTURA, [Srot[0,0], Srot[0,1], Srot[1,1]])
    np.testing.assert_allclose(rot.KGeo, e2.KGeo, rtol=RTOL, atol=1e-14)
    print("PASSOU: triangulo escaleno, permutacao horaria, translacao, escala micrometrica, altura e rotacao conjunta.")

    iso = criar_elemento(coords2, ALTURA, [2.,0.,2.])
    iso_legacy = elements.LinearTriangleEdson()
    iso_legacy.Coordinates = coords2.copy()
    iso_legacy.Topology = np.arange(3, dtype=int)
    iso_legacy.Altura2D = ALTURA
    iso_legacy.CalcKgeo()
    np.testing.assert_allclose(iso.KGeo, 2*iso_legacy.KGeo, rtol=RTOL, atol=1e-14)
    print("PASSOU: reducao isotropica (LinearTriangleEdson).")


def testar_invalidos():
    base = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    casos = [
        ("colinear", np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]), 1.),
        ("quase colinear", np.array([[0.,0.,0.],[1.,0.,0.],[2.,1e-16,0.]]), 1.),
        ("nos coincidentes", base[[0,1,1]], 1.),
        ("coordenada nao finita", np.array([[0.,0.,0.],[1.,0.,0.],[0.,np.nan,0.]]), 1.),
        ("altura zero", base, 0.),
        ("altura negativa", base, -1.),
        ("altura nao finita", base, np.nan),
    ]
    avisos = 0
    print("\nVERIFICACOES DEFENSIVAS")
    for nome, coords, h in casos:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(all="ignore"):
                    e = criar_elemento(coords, h, [3.,0.5,2.])
        except ValueError as exc:
            print(f"PASSOU: {nome} rejeitado ({exc})")
        except Exception as exc:
            # Um erro inesperado nao demonstra validacao intencional.
            avisos += 1
            print(f"ATENCAO: {nome}: excecao nao especifica ({type(exc).__name__}: {exc})")
        else:
            avisos += 1
            finito = bool(np.isfinite(e.KGeo).all())
            print(f"ATENCAO: {nome} nao rejeitado | K_e finita: {finito}")
    return avisos


def localizar_malhas(pasta):
    candidatos = ([pasta.expanduser().resolve()] if pasta is not None else
                  [p/"malhasMSH" for p in Path(__file__).resolve().parents])
    for p in candidatos:
        if all((p/nome).is_file() for nome in CASOS):
            return p
    raise FileNotFoundError("Informe --malhas CAMINHO_DA_PASTA.")


def testar_malhas(pasta):
    import mesh
    print("Biblioteca de malha:", Path(mesh.__file__).resolve())
    total = 0
    for nome, (n_tri, sigmas) in CASOS.items():
        m = mesh.HuaElectrodes2DAnisotropic(16, nome_msh=str(pasta/nome), altura2D=ALTURA)
        with redirect_stdout(io.StringIO()):
            m.ReadMesh()
            m.SetSigmaAnisotropicElementsHua(sigmas)
        verificar(m.NumberOfPhysicalElements == n_tri, "Numero de triangulos incorreto.")
        maxima = dict(K=0., derivadas=0., simetria=0., constante=0., DF=0.)
        for idx in m.physical_elements_idx:
            elem = m.Elements[idx]
            elem.CalcKgeo()
            coords = m.Coordinates[elem.Topology]
            sigma = m.sigma_vec[elem.ElementIndex].copy()
            erros, _, _, _ = testar_elemento(elem, coords, ALTURA, sigma)
            for k, val in erros.items():
                maxima[k] = max(maxima[k], val)
        print(f"\n{nome}")
        print(f"PASSOU: {n_tri} triangulos; todas as tres derivadas por DF.")
        print(f"Max erro relativo K_e: {maxima['K']:.8e}")
        print(f"Max erro relativo derivadas matriciais: {maxima['derivadas']:.8e}")
        print(f"Max erro relativo simetria: {maxima['simetria']:.8e}")
        print(f"Max erro relativo modo constante: {maxima['constante']:.8e}")
        print(f"Max erro relativo diferencas finitas: {maxima['DF']:.8e}")
        total += n_tri
    print(f"\nTOTAL DE TRIANGULOS VALIDADOS NAS MALHAS: {total}")
    print(f"TOTAL DE DERIVADAS POR DIFERENCAS FINITAS: {3*total}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--malhas", type=Path)
    parser.add_argument("--somente-unitarios", action="store_true")
    parser.add_argument("--estrito", action="store_true")
    args = parser.parse_args()
    print("VALIDACAO 13.1.3 - ELEMENTOS TRIANGULARES ANISOTROPICOS")
    print(f"NumPy {np.__version__}")
    print("Biblioteca de elementos:", Path(elements.__file__).resolve())
    testar_unitarios()
    if not args.somente_unitarios:
        testar_malhas(localizar_malhas(args.malhas))
    avisos = testar_invalidos()
    print(f"\nVerificacoes essenciais: APROVADAS | Avisos defensivos: {avisos}")
    print("VALIDACAO COMPLETA APROVADA." if not avisos else
          "VALIDACAO NUMERICA APROVADA; protecoes defensivas pendentes.")
    return int(args.estrito and avisos > 0)


if __name__ == "__main__":
    raise SystemExit(main())
