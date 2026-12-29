# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 15:06:10 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import mesh

np.set_printoptions(
    precision=8,
    suppress=True
)

# ============================================================
# 1. Leitura da malha
# ============================================================

nome_msh = "cubo_teste_3D_eletrodos.msh"

mymesh = mesh.HuaElectrodes3DAnisotropic(
    NumberOfEletrodes=2,
    nome_msh=nome_msh
)

mymesh.ReadMesh()

Ne = mymesh.NumberOfPhysicalElements

tolerancia = 1e-10

testes = {}

# ============================================================
# 2. Atribuicao de um tensor anisotropico volumetrico
# ============================================================

sigma_vec = np.tile(
    [3.0, 0.5, 0.4, 2.0, 0.3, 1.0],
    (Ne, 1)
)

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_vec
)

# ============================================================
# 3. Separacao dos elementos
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
# 4. Armazenamento das propriedades originais
# ============================================================

sigma_original = mymesh.sigma_vec.copy()

tensores_originais = [
    elem.SigmaTensor.copy()
    for elem in elementos_volume
]

matrizes_volume_originais = [
    elem.KGeo.copy()
    for elem in elementos_volume
]

matrizes_superficie_originais = [
    elem.KGeo.copy()
    for elem in elementos_superficie
]

areas_originais = np.array([
    elem.Area
    for elem in elementos_superficie
])

centroides_originais = np.array([
    elem.Centroid.copy()
    for elem in elementos_superficie
])

topologias_originais = [
    elem.Topology.copy()
    for elem in elementos_superficie
]

# ============================================================
# 5. Matriz de referencia superficial
# ============================================================

mHua = np.array([
    [ 2.0,  1.0,  1.0, -4.0],
    [ 1.0,  2.0,  1.0, -4.0],
    [ 1.0,  1.0,  2.0, -4.0],
    [-4.0, -4.0, -4.0, 12.0]
])

# ============================================================
# 6. Funcao auxiliar de validacao
# ============================================================

def validar_caso(nome, z_vec):

    print("\n" + "=" * 65)

    print(nome)

    mymesh.SetZContactElectrodes3D(
        z_vec
    )

    erros_relativos = []

    impedancias_corretas = True

    propriedades_corretas = True

    matrizes_validas = True

    for elem in elementos_superficie:

        k = elem.PhysicalEntity - 5001

        z_ref = z_vec[k]

        # Matriz superficial de referencia

        K_ref = (
            elem.Area /
            (12.0 * z_ref)
        ) * mHua

        erro = np.linalg.norm(
            elem.KHua - K_ref,
            ord='fro'
        )

        erro_relativo = erro / np.linalg.norm(
            K_ref,
            ord='fro'
        )

        erros_relativos.append(
            erro_relativo
        )

        # Verificacao da impedancia de contato

        impedancias_corretas = (
            impedancias_corretas
            and np.isclose(
                elem.ZContact,
                z_ref,
                rtol=tolerancia,
                atol=0.0
            )
        )

        # Verificacao das propriedades eletricas

        propriedades_corretas = (
            propriedades_corretas
            and np.isclose(
                elem.Rho,
                z_ref,
                rtol=tolerancia,
                atol=0.0
            )
            and np.isclose(
                elem.Sigma,
                1.0 / z_ref,
                rtol=tolerancia,
                atol=0.0
            )
        )

        # Verificacao das propriedades de KHua

        K = elem.KHua

        escala = np.linalg.norm(
            K,
            ord=2
        )

        autovalores = np.linalg.eigvalsh(
            K
        )

        matrizes_validas = (

            matrizes_validas

            and np.all(np.isfinite(K))

            and np.allclose(
                K,
                K.T,
                rtol=tolerancia,
                atol=tolerancia * escala
            )

            and (
                np.linalg.norm(
                    K @ np.ones(4)
                )
                <= tolerancia * escala
            )

            and (
                np.min(autovalores)
                >= -tolerancia * escala
            )

            and (
                np.count_nonzero(
                    autovalores >
                    tolerancia * escala
                ) == 3
            )
        )

    erro_maximo = max(
        erros_relativos
    )

    testes[nome] = (

        impedancias_corretas

        and propriedades_corretas

        and matrizes_validas

        and erro_maximo <= tolerancia

        and np.array_equal(
            mymesh.ZContactElectrodes,
            z_vec
        )
    )

    print(
        "Impedancias atribuidas:",
        mymesh.ZContactElectrodes
    )

    print(
        "Erro relativo maximo:",
        erro_maximo
    )

    # Primeiro elemento de cada eletrodo

    for k in range(
        mymesh.NumberOfElectrodes
    ):

        tag = 5001 + k

        elem = next(

            elem

            for elem in elementos_superficie

            if elem.PhysicalEntity == tag
        )

        print("-" * 65)

        print("Eletrodo:", k + 1)

        print("Grupo fisico:", tag)

        print("Indice do elemento:", elem.ElementIndex)

        print("Area:", elem.Area)

        print("ZContact:", elem.ZContact)

        print("Sigma:", elem.Sigma)

        print("KHua:")

        print(elem.KHua)

    print(
        "Resultado:",
        testes[nome]
    )

# ============================================================
# 7. Teste A - Impedancias unitarias
# ============================================================

z_A = np.array([
    1.0,
    1.0
])

validar_caso(
    "Teste A - Impedancias unitarias",
    z_A
)

KHua_A = [
    elem.KHua.copy()
    for elem in elementos_superficie
]

# ============================================================
# 8. Teste B - Impedancias iguais
# ============================================================

z_B = np.array([
    0.1,
    0.1
])

validar_caso(
    "Teste B - Impedancias iguais",
    z_B
)

# ============================================================
# 9. Verificacao da proporcionalidade inversa
# ============================================================

# A impedancia foi reduzida de 1.0 para 0.1.
# Portanto, KHua deve aumentar dez vezes.

testes["Proporcionalidade inversa - Teste B"] = all(

    np.allclose(
        elem.KHua,
        10.0 * KHua_A[idx],
        rtol=tolerancia,
        atol=1e-14
    )

    for idx, elem in enumerate(
        elementos_superficie
    )
)

# ============================================================
# 10. Teste C - Impedancias diferentes
# ============================================================

z_C = np.array([
    0.1,
    0.2
])

validar_caso(
    "Teste C - Impedancias diferentes",
    z_C
)

KHua_C = [
    elem.KHua.copy()
    for elem in elementos_superficie
]

# ============================================================
# 11. Teste D - Inversao das impedancias
# ============================================================

z_D = np.array([
    0.2,
    0.1
])

validar_caso(
    "Teste D - Inversao das impedancias",
    z_D
)

# ============================================================
# 12. Verificacao da inversao das impedancias
# ============================================================

testes["Proporcionalidade inversa - Teste D"] = all(

    np.allclose(

        elem.KHua,

        (
            z_C[elem.PhysicalEntity - 5001]
            /
            z_D[elem.PhysicalEntity - 5001]
        ) * KHua_C[idx],

        rtol=tolerancia,

        atol=1e-14
    )

    for idx, elem in enumerate(
        elementos_superficie
    )
)

# ============================================================
# 13. Teste E - Grande contraste de impedancias
# ============================================================

z_E = np.array([
    0.01,
    10.0
])

validar_caso(
    "Teste E - Grande contraste de impedancias",
    z_E
)

# ============================================================
# 14. Verificacao da preservacao da geometria
# ============================================================

testes["Preservacao das matrizes geometricas"] = all(

    np.array_equal(
        elem.KGeo,
        matrizes_superficie_originais[idx]
    )

    for idx, elem in enumerate(
        elementos_superficie
    )
)

testes["Preservacao das areas superficiais"] = (

    np.array_equal(

        np.array([
            elem.Area
            for elem in elementos_superficie
        ]),

        areas_originais
    )
)

testes["Preservacao dos centroides"] = (

    np.array_equal(

        np.array([
            elem.Centroid
            for elem in elementos_superficie
        ]),

        centroides_originais
    )
)

testes["Preservacao das topologias"] = all(

    np.array_equal(
        elem.Topology,
        topologias_originais[idx]
    )

    for idx, elem in enumerate(
        elementos_superficie
    )
)

# ============================================================
# 15. Verificacao da preservacao dos tetraedros
# ============================================================

testes["Preservacao de sigma_vec"] = (

    np.array_equal(
        mymesh.sigma_vec,
        sigma_original
    )
)

testes["Preservacao dos tensores volumetricos"] = all(

    np.array_equal(
        elem.SigmaTensor,
        tensores_originais[idx]
    )

    for idx, elem in enumerate(
        elementos_volume
    )
)

testes["Preservacao das matrizes volumetricas"] = all(

    np.array_equal(
        elem.KGeo,
        matrizes_volume_originais[idx]
    )

    for idx, elem in enumerate(
        elementos_volume
    )
)

# ============================================================
# 16. Independencia do vetor externo
# ============================================================

z_externo = z_E.copy()

mymesh.SetZContactElectrodes3D(
    z_externo
)

z_externo[0] = 999.0

testes["Independencia do vetor externo"] = (

    np.array_equal(
        mymesh.ZContactElectrodes,
        z_E
    )
)

# ============================================================
# 17. Definicao das entradas invalidas
# ============================================================

casos_invalidos = {

    "Quantidade incorreta": np.array([
        0.1
    ]),

    "Dimensao incorreta": np.array([
        [0.1],
        [0.2]
    ]),

    "Impedancia nula": np.array([
        0.1,
        0.0
    ]),

    "Impedancia negativa": np.array([
        0.1,
        -0.2
    ]),

    "Valor NaN": np.array([
        0.1,
        np.nan
    ]),

    "Valor infinito": np.array([
        0.1,
        np.inf
    ]),

    "Impedancia extremamente pequena": np.array([
        0.1,
        1e-320
    ])
}

# ============================================================
# 18. Validacao das entradas invalidas
# ============================================================

print("\n" + "=" * 65)

print("TESTES COM IMPEDANCIAS INVALIDAS")

for nome, z_invalido in casos_invalidos.items():

    z_anterior = (
        mymesh.ZContactElectrodes.copy()
    )

    propriedades_anteriores = [

        (
            elem.ZContact,
            elem.Rho,
            elem.Sigma
        )

        for elem in elementos_superficie
    ]

    matrizes_anteriores = [
        elem.KHua.copy()
        for elem in elementos_superficie
    ]

    rejeitado = False

    try:

        mymesh.SetZContactElectrodes3D(
            z_invalido
        )

    except ValueError as erro:

        rejeitado = True

        print("\nEntrada invalida:", nome)

        print("Mensagem:", erro)

    estado_preservado = (

        np.array_equal(
            mymesh.ZContactElectrodes,
            z_anterior
        )

        and all(

            (
                elem.ZContact,
                elem.Rho,
                elem.Sigma
            ) == propriedades_anteriores[idx]

            and np.array_equal(
                elem.KHua,
                matrizes_anteriores[idx]
            )

            for idx, elem in enumerate(
                elementos_superficie
            )
        )
    )

    testes[f"Rejeicao - {nome}"] = (

        rejeitado

        and estado_preservado
    )

    print(
        "Estado anterior preservado:",
        estado_preservado
    )

# ============================================================
# 19. Validacao da invalidacao das matrizes globais
# ============================================================

# Matrizes ficticias utilizadas exclusivamente
# para testar a invalidacao dos atributos.

mymesh.KGlobal = np.eye(2)

mymesh.KGlobalVolume = np.eye(2)

mymesh.KGlobalElectrodes = np.eye(2)

K_volume_anterior = (
    mymesh.KGlobalVolume
)

mymesh.SetZContactElectrodes3D(
    z_C
)

testes["Invalidacao da matriz global"] = (

    mymesh.KGlobal is None
)

testes["Invalidacao da matriz global dos eletrodos"] = (

    mymesh.KGlobalElectrodes is None
)

testes["Preservacao da matriz global volumetrica"] = (

    mymesh.KGlobalVolume
    is K_volume_anterior
)

# Remove a matriz ficticia

mymesh.KGlobalVolume = None

# ============================================================
# 20. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO - ZCONTACT 3D")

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