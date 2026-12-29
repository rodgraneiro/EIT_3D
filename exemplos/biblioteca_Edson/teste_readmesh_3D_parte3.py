# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 21:36:06 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import mesh
import elements

np.set_printoptions(
    precision=8,
    suppress=True
)

# ============================================================
# 1. Arquivo de malha
# ============================================================

nome_msh = "cubo_teste_3D_eletrodos.msh"

# ============================================================
# 2. Instanciacao da classe
# ============================================================

mymesh = mesh.HuaElectrodes3DAnisotropic(
    NumberOfEletrodes=2,
    nome_msh=nome_msh
)

# ============================================================
# 3. Leitura completa da malha
# ============================================================

mymesh.ReadMesh()

# ============================================================
# 4. Valores teoricos
# ============================================================

volume_ref = 0.1**3

areas_ref = np.array([
    0.01,
    0.01
])

area_total_ref = np.sum(areas_ref)

sigma_ref = np.array([
    1.0, 0.0, 0.0,
    1.0, 0.0, 1.0
])

tolerancia = 1e-10

# ============================================================
# 5. Separacao dos elementos
# ============================================================

elementos_volume = [
    mymesh.Elements[idx]
    for idx in mymesh.physical_elements_idx
]

elementos_superficie = [
    mymesh.Elements[idx]
    for idx in mymesh.electrode_elements_idx
]

# ============================================================
# 6. Testes gerais
# ============================================================

testes = {

    "Quantidade total de elementos":
        len(mymesh.Elements) ==
        mymesh.NumberOfElements,

    "Todos os elementos instanciados":
        all(
            elem is not None
            for elem in mymesh.Elements
        ),

    "Quantidade de tetraedros":
        len(elementos_volume) ==
        mymesh.NumberOfPhysicalElements,

    "Quantidade de elementos superficiais":
        len(elementos_superficie) ==
        mymesh.NumberOfElectrodeElements,

    "Classe dos elementos tetraedricos":
        all(
            isinstance(
                elem,
                elements.LinearTetrahedronAnisotropic
            )
            for elem in elementos_volume
        ),

    "Classe dos elementos superficiais":
        all(
            isinstance(
                elem,
                elements.LinearSurfaceHua
            )
            for elem in elementos_superficie
        ),

    "Flag dos elementos volumetricos":
        all(
            not elem.FlagIsElectrode
            for elem in elementos_volume
        ),

    "Flag dos elementos superficiais":
        all(
            elem.FlagIsElectrode
            for elem in elementos_superficie
        ),

    "Indices globais dos elementos":
        all(
            elem.ElementIndex == idx
            for idx, elem in enumerate(mymesh.Elements)
        ),

    "Compatibilidade do GND":
        mymesh.GndNode == mymesh.GNDNode,

    "Coordenadas compartilhadas corretamente":
        all(
            elem.Coordinates is mymesh.Coordinates
            for elem in mymesh.Elements
        ),

    "Contagem das faces tetraedricas":
        (
            mymesh.NumberOfBoundaryFaces
            + 2 * mymesh.NumberOfInternalFaces
        ) == 4 * mymesh.NumberOfPhysicalElements
}

# ============================================================
# 7. Validacao geometrica
# ============================================================

testes["Volumes individuais positivos"] = (
    np.all(mymesh.ElementVolumes > 0)
)

testes["Volume total do cubo"] = np.isclose(
    mymesh.TotalVolume,
    volume_ref,
    rtol=tolerancia,
    atol=1e-14
)

testes["Areas superficiais positivas"] = (
    np.all(mymesh.ElementSurfaceAreas > 0)
)

testes["Area total dos eletrodos"] = np.isclose(
    mymesh.TotalElectrodeArea,
    area_total_ref,
    rtol=tolerancia,
    atol=1e-14
)

# ============================================================
# 8. Validacao das areas individuais dos eletrodos
# ============================================================

areas_calculadas = np.zeros(
    mymesh.NumberOfElectrodes
)

for elem in elementos_superficie:

    k = elem.PhysicalEntity - 5001

    areas_calculadas[k] += elem.Area

testes["Areas individuais dos eletrodos"] = (
    np.allclose(
        areas_calculadas,
        areas_ref,
        rtol=tolerancia,
        atol=1e-14
    )
)

# ============================================================
# 9. Validacao do vetor de condutividades
# ============================================================

testes["Dimensao de sigma_vec"] = (
    mymesh.sigma_vec.shape ==
    (mymesh.NumberOfPhysicalElements, 6)
)

testes["Condutividades iniciais"] = (
    np.allclose(
        mymesh.sigma_vec,
        sigma_ref
    )
)

testes["Tensores iniciais dos tetraedros"] = all(

    np.allclose(
        elem.SigmaTensor,
        np.eye(3)
    )

    for elem in elementos_volume
)

# ============================================================
# 10. Validacao das matrizes elementares
# ============================================================

nomes_matrizes = [
    "Kxx", "Kxy", "Kxz",
    "Kyy", "Kyz", "Kzz"
]

testes["Seis matrizes geometricas por tetraedro"] = all(

    getattr(elem, nome).shape == (4, 4)

    for elem in elementos_volume

    for nome in nomes_matrizes
)

testes["Dimensao das matrizes KGeo"] = all(

    elem.KGeo.shape == (4, 4)

    for elem in mymesh.Elements
)

testes["Dimensao das matrizes KHua"] = all(

    elem.KHua.shape == (4, 4)

    for elem in elementos_superficie
)

# ============================================================
# 11. Comparacao com a formulacao direta
# ============================================================

erros_volume = []

for elem in elementos_volume:

    K_ref = elem.Volume * (
        elem.B.T
        @ elem.SigmaTensor
        @ elem.B
    )

    erro = np.linalg.norm(
        elem.KGeo - K_ref,
        ord='fro'
    )

    erro_relativo = erro / np.linalg.norm(
        K_ref,
        ord='fro'
    )

    erros_volume.append(erro_relativo)

erro_maximo_volume = max(erros_volume)

testes["Equivalencia das matrizes tetraedricas"] = (
    erro_maximo_volume <= tolerancia
)

# ============================================================
# 12. Validacao das matrizes superficiais
# ============================================================

mHua = np.array([
    [ 2.0,  1.0,  1.0, -4.0],
    [ 1.0,  2.0,  1.0, -4.0],
    [ 1.0,  1.0,  2.0, -4.0],
    [-4.0, -4.0, -4.0, 12.0]
])

erros_superficie = []

for elem in elementos_superficie:

    K_ref = (
        elem.Area /
        (12.0 * elem.ZContact)
    ) * mHua

    erro = np.linalg.norm(
        elem.KHua - K_ref,
        ord='fro'
    )

    erro_relativo = erro / np.linalg.norm(
        K_ref,
        ord='fro'
    )

    erros_superficie.append(erro_relativo)

erro_maximo_superficie = max(
    erros_superficie
)

testes["Equivalencia das matrizes superficiais"] = (
    erro_maximo_superficie <= tolerancia
)

# ============================================================
# 13. Propriedades das matrizes elementares
# ============================================================

matrizes = [
    elem.KGeo
    for elem in elementos_volume
] + [
    elem.KHua
    for elem in elementos_superficie
]

testes["Matrizes finitas"] = all(

    np.all(np.isfinite(K))

    for K in matrizes
)

testes["Simetria das matrizes"] = all(

    np.allclose(
        K,
        K.T,
        rtol=tolerancia,
        atol=1e-14
    )

    for K in matrizes
)

testes["Soma das linhas nula"] = all(

    np.linalg.norm(K @ np.ones(4))
    <= tolerancia * np.linalg.norm(K, ord=2)

    for K in matrizes
)

testes["Matrizes positivas semidefinidas"] = all(

    np.min(np.linalg.eigvalsh(K))
    >= -tolerancia * np.linalg.norm(K, ord=2)

    for K in matrizes
)

testes["Posto numerico igual a tres"] = all(

    np.count_nonzero(
        np.linalg.eigvalsh(K)
        > tolerancia * np.linalg.norm(K, ord=2)
    ) == 3

    for K in matrizes
)

# ============================================================
# 14. Apresentacao dos resultados geometricos
# ============================================================

print("\n" + "=" * 65)

print("RESULTADOS GEOMETRICOS")

print("Volume teorico:", volume_ref)

print("Volume calculado:", mymesh.TotalVolume)

print(
    "Erro absoluto do volume:",
    abs(mymesh.TotalVolume - volume_ref)
)

print("Areas teoricas:", areas_ref)

print("Areas calculadas:", areas_calculadas)

print("Area total teorica:", area_total_ref)

print(
    "Area total calculada:",
    mymesh.TotalElectrodeArea
)

print(
    "Erro relativo maximo - tetraedros:",
    erro_maximo_volume
)

print(
    "Erro relativo maximo - superficies:",
    erro_maximo_superficie
)

# ============================================================
# 15. Resultado final da validacao
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO - READMESH PARTE 3")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

print("-" * 65)

print(
    "Testes aprovados:",
    sum(bool(v) for v in testes.values()),
    "/",
    len(testes)
)

print(
    "Validacao completa:",
    all(testes.values())
)

print("=" * 65)