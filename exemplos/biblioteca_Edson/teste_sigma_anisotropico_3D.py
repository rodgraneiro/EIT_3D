# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 14:11:52 2026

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
# 2. Separacao dos elementos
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
# 3. Armazenamento das propriedades geometricas
# ============================================================

nomes_matrizes = [
    "Kxx", "Kxy", "Kxz",
    "Kyy", "Kyz", "Kzz"
]

geometria_original = [

    {
        nome: getattr(elem, nome).copy()
        for nome in nomes_matrizes
    }

    for elem in elementos_volume
]

volumes_originais = np.array([
    elem.Volume
    for elem in elementos_volume
])

gradientes_originais = [
    elem.B.copy()
    for elem in elementos_volume
]

matrizes_eletrodos_originais = [
    elem.KHua.copy()
    for elem in elementos_superficie
]

# ============================================================
# 4. Funcao auxiliar para construir o tensor
# ============================================================

def construir_tensor(sigma):

    Sxx, Sxy, Sxz, Syy, Syz, Szz = sigma

    return np.array([
        [Sxx, Sxy, Sxz],
        [Sxy, Syy, Syz],
        [Sxz, Syz, Szz]
    ])

# ============================================================
# 5. Funcao auxiliar para validar as matrizes
# ============================================================

def validar_caso(nome, sigma_vec):

    print("\n" + "=" * 65)

    print(nome)

    mymesh.SetSigmaAnisotropicElementsHua3D(
        sigma_vec
    )

    erros_relativos = []

    tensores_corretos = True

    autovalores_positivos = True

    for idx, elem in enumerate(elementos_volume):

        tensor_ref = construir_tensor(
            sigma_vec[idx]
        )

        K_ref = elem.Volume * (
            elem.B.T
            @ tensor_ref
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

        erros_relativos.append(
            erro_relativo
        )

        tensores_corretos = (
            tensores_corretos
            and np.allclose(
                elem.SigmaTensor,
                tensor_ref,
                rtol=tolerancia,
                atol=1e-14
            )
        )

        autovalores_positivos = (
            autovalores_positivos
            and np.all(
                np.linalg.eigvalsh(
                    elem.SigmaTensor
                ) > 0
            )
        )

    erro_maximo = max(erros_relativos)

    testes[nome] = (
        tensores_corretos
        and autovalores_positivos
        and erro_maximo <= tolerancia
        and np.array_equal(
            mymesh.sigma_vec,
            sigma_vec
        )
    )

    print("Primeiro tensor:")

    print(elementos_volume[0].SigmaTensor)

    print("Ultimo tensor:")

    print(elementos_volume[-1].SigmaTensor)

    print(
        "Autovalores do primeiro tensor:",
        np.linalg.eigvalsh(
            elementos_volume[0].SigmaTensor
        )
    )

    print(
        "Erro relativo maximo:",
        erro_maximo
    )

    print(
        "Resultado:",
        testes[nome]
    )

# ============================================================
# 6. Teste A - Tensor isotropico
# ============================================================

sigma_A = np.tile(
    [3.0, 0.0, 0.0, 3.0, 0.0, 3.0],
    (Ne, 1)
)

validar_caso(
    "Teste A - Isotropico",
    sigma_A
)

# ============================================================
# 7. Teste B - Tensor anisotropico diagonal
# ============================================================

sigma_B = np.tile(
    [3.0, 0.0, 0.0, 2.0, 0.0, 1.0],
    (Ne, 1)
)

validar_caso(
    "Teste B - Anisotropico diagonal",
    sigma_B
)

# ============================================================
# 8. Teste C - Tensor anisotropico nao diagonal
# ============================================================

sigma_C = np.tile(
    [3.0, 0.5, 0.4, 2.0, 0.3, 1.0],
    (Ne, 1)
)

validar_caso(
    "Teste C - Anisotropico nao diagonal",
    sigma_C
)

# ============================================================
# 9. Teste D - Tensor rotacionado
# ============================================================

theta = np.deg2rad(30.0)

Rz = np.array([
    [np.cos(theta), -np.sin(theta), 0.0],
    [np.sin(theta),  np.cos(theta), 0.0],
    [0.0,            0.0,           1.0]
])

sigma_principal = np.diag([
    3.0, 1.0, 2.0
])

tensor_rotacionado = (
    Rz
    @ sigma_principal
    @ Rz.T
)

sigma_D = np.tile(
    [
        tensor_rotacionado[0, 0],
        tensor_rotacionado[0, 1],
        tensor_rotacionado[0, 2],
        tensor_rotacionado[1, 1],
        tensor_rotacionado[1, 2],
        tensor_rotacionado[2, 2]
    ],
    (Ne, 1)
)

validar_caso(
    "Teste D - Tensor rotacionado",
    sigma_D
)

# ============================================================
# 10. Teste E - Distribuicao heterogenea
# ============================================================

sigma_E = np.zeros(
    (Ne, 6),
    dtype=float
)

centroides = np.array([
    elem.Centroid
    for elem in elementos_volume
])

mask_esquerda = (
    centroides[:, 0] < 0.05
)

mask_direita = ~mask_esquerda

# Regiao esquerda - isotropica

sigma_E[mask_esquerda] = [
    3.0, 0.0, 0.0,
    3.0, 0.0, 3.0
]

# Regiao direita - anisotropica

sigma_E[mask_direita] = [
    3.0, 0.5, 0.4,
    2.0, 0.3, 1.0
]

validar_caso(
    "Teste E - Distribuicao heterogenea",
    sigma_E
)

print(
    "Tetraedros na regiao esquerda:",
    np.count_nonzero(mask_esquerda)
)

print(
    "Tetraedros na regiao direita:",
    np.count_nonzero(mask_direita)
)

testes["Existencia das duas regioes"] = (
    np.any(mask_esquerda)
    and np.any(mask_direita)
)

# ============================================================
# 11. Verificacao da preservacao da geometria
# ============================================================

testes["Preservacao das matrizes geometricas"] = all(

    np.array_equal(
        getattr(elem, nome),
        geometria_original[idx][nome]
    )

    for idx, elem in enumerate(elementos_volume)

    for nome in nomes_matrizes
)

testes["Preservacao dos volumes"] = np.array_equal(

    np.array([
        elem.Volume
        for elem in elementos_volume
    ]),

    volumes_originais
)

testes["Preservacao dos gradientes"] = all(

    np.array_equal(
        elem.B,
        gradientes_originais[idx]
    )

    for idx, elem in enumerate(elementos_volume)
)

testes["Preservacao das matrizes dos eletrodos"] = all(

    np.array_equal(
        elem.KHua,
        matrizes_eletrodos_originais[idx]
    )

    for idx, elem in enumerate(elementos_superficie)
)

# ============================================================
# 12. Teste de independencia da matriz externa
# ============================================================

sigma_externo = sigma_E.copy()

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_externo
)

sigma_externo[0, 0] = 999.0

testes["Independencia da matriz externa"] = (
    np.array_equal(
        mymesh.sigma_vec,
        sigma_E
    )
)

# ============================================================
# 13. Testes com entradas invalidas
# ============================================================

sigma_dimensao = np.ones(
    (Ne, 3)
)

sigma_nan = sigma_E.copy()

sigma_nan[-1, 0] = np.nan

sigma_infinito = sigma_E.copy()

sigma_infinito[-1, 0] = np.inf

sigma_negativo = sigma_E.copy()

sigma_negativo[-1] = [
    -1.0, 0.0, 0.0,
     2.0, 0.0, 1.0
]

sigma_singular = sigma_E.copy()

sigma_singular[-1] = [
    1.0, 1.0, 0.0,
    1.0, 0.0, 1.0
]

sigma_indefinido = sigma_E.copy()

sigma_indefinido[-1] = [
    1.0, 2.0, 0.0,
    1.0, 0.0, 1.0
]

casos_invalidos = {

    "Dimensao incorreta": sigma_dimensao,

    "Valor NaN": sigma_nan,

    "Valor infinito": sigma_infinito,

    "Condutividade negativa": sigma_negativo,

    "Tensor singular": sigma_singular,

    "Tensor indefinido": sigma_indefinido
}

# ============================================================
# 14. Validacao da rejeicao de entradas invalidas
# ============================================================

print("\n" + "=" * 65)

print("TESTES COM ENTRADAS INVALIDAS")

for nome, sigma_invalido in casos_invalidos.items():

    sigma_anterior = mymesh.sigma_vec.copy()

    tensores_anteriores = [
        elem.SigmaTensor.copy()
        for elem in elementos_volume
    ]

    matrizes_anteriores = [
        elem.KGeo.copy()
        for elem in elementos_volume
    ]

    rejeitado = False

    try:

        mymesh.SetSigmaAnisotropicElementsHua3D(
            sigma_invalido
        )

    except ValueError as erro:

        rejeitado = True

        print("\nEntrada invalida:", nome)

        print("Mensagem:", erro)

    estado_preservado = (

        np.array_equal(
            mymesh.sigma_vec,
            sigma_anterior
        )

        and all(

            np.array_equal(
                elem.SigmaTensor,
                tensores_anteriores[idx]
            )

            and np.array_equal(
                elem.KGeo,
                matrizes_anteriores[idx]
            )

            for idx, elem in enumerate(
                elementos_volume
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
# 15. Validacao da invalidacao das matrizes globais
# ============================================================

# Matrizes ficticias utilizadas apenas para testar
# a invalidacao dos atributos.

mymesh.KGlobal = np.eye(2)

mymesh.KGlobalVolume = np.eye(2)

mymesh.KGlobalElectrodes = np.eye(2)

K_eletrodos_anterior = (
    mymesh.KGlobalElectrodes
)

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_E
)

testes["Invalidacao da matriz global"] = (
    mymesh.KGlobal is None
)

testes["Invalidacao da matriz global volumetrica"] = (
    mymesh.KGlobalVolume is None
)

testes["Preservacao da matriz global dos eletrodos"] = (
    mymesh.KGlobalElectrodes
    is K_eletrodos_anterior
)

# Remove a matriz ficticia

mymesh.KGlobalElectrodes = None

# ============================================================
# 16. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO - SIGMA ANISOTROPICO 3D")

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