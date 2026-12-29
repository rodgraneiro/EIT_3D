# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 19:30:21 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import isspmatrix_csr
from scipy.sparse.linalg import norm as sparse_norm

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

N = mymesh.NumberOfNodes

Np = mymesh.NumberOfPhysicalNodes

Ne = mymesh.NumberOfPhysicalElements

tolerancia = 1e-10

testes = {}

# ============================================================
# 2. Definicao dos tensores de condutividade
# ============================================================

sigma_1 = np.array([
    3.0, 0.0, 0.0,
    3.0, 0.0, 3.0
])

sigma_2 = np.array([
    3.0, 0.5, 0.4,
    2.0, 0.3, 1.0
])

sigma_vec = np.tile(
    sigma_1,
    (Ne, 1)
)

centroides = np.array([

    mymesh.Elements[idx].Centroid

    for idx in mymesh.physical_elements_idx
])

regiao_direita = centroides[:, 0] >= 0.05

sigma_vec[regiao_direita] = sigma_2

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_vec
)

# ============================================================
# 3. Atribuicao das impedancias de contato
# ============================================================

z_vec = np.array([
    0.1,
    0.2
])

mymesh.SetZContactElectrodes3D(
    z_vec
)

# ============================================================
# 4. Montagem esparsa
# ============================================================

K_global = mymesh.CalcKGlobalSparse3D()

K_volume = mymesh.KGlobalVolume

K_electrodes = mymesh.KGlobalElectrodes

print("\n" + "=" * 65)

print("MONTAGEM ESPARSA 3D")

print("Dimensao global:", K_global.shape)

print("Formato:", K_global.format)

print("NNZ volumetrica:", K_volume.nnz)

print("NNZ superficial:", K_electrodes.nnz)

print("NNZ global:", K_global.nnz)

# ============================================================
# 5. Verificacao dos formatos
# ============================================================

testes["Formato CSR global"] = (
    isspmatrix_csr(K_global)
)

testes["Formato CSR volumetrico"] = (
    isspmatrix_csr(K_volume)
)

testes["Formato CSR superficial"] = (
    isspmatrix_csr(K_electrodes)
)

# ============================================================
# 6. Verificacao das dimensoes
# ============================================================

testes["Dimensoes das matrizes"] = all(

    K.shape == (N, N)

    for K in (
        K_global,
        K_volume,
        K_electrodes
    )
)

# ============================================================
# 7. Verificacao dos valores numericos
# ============================================================

testes["Valores finitos"] = all(

    np.all(np.isfinite(K.data))

    for K in (
        K_global,
        K_volume,
        K_electrodes
    )
)

# ============================================================
# 8. Montagem densa independente
# ============================================================

# A montagem densa sera utilizada exclusivamente
# como referencia para esta pequena malha.

K_volume_ref = np.zeros(
    (N, N),
    dtype=float
)

K_electrodes_ref = np.zeros(
    (N, N),
    dtype=float
)

# ============================================================
# 9. Contribuicoes volumetricas de referencia
# ============================================================

for idx in mymesh.physical_elements_idx:

    elem = mymesh.Elements[idx]

    topology = elem.Topology

    # Formulacao matricial direta

    K_local = (

        elem.Volume

        * elem.B.T

        @ elem.SigmaTensor

        @ elem.B
    )

    for i in range(4):

        for j in range(4):

            K_volume_ref[
                topology[i],
                topology[j]
            ] += K_local[i, j]

# ============================================================
# 10. Contribuicoes superficiais de referencia
# ============================================================

mHua = np.array([

    [ 2.0,  1.0,  1.0, -4.0],

    [ 1.0,  2.0,  1.0, -4.0],

    [ 1.0,  1.0,  2.0, -4.0],

    [-4.0, -4.0, -4.0, 12.0]
])

for idx in mymesh.electrode_elements_idx:

    elem = mymesh.Elements[idx]

    topology = elem.Topology

    k = elem.PhysicalEntity - 5001

    K_local = (

        elem.Area

        / (12.0 * z_vec[k])

    ) * mHua

    for i in range(4):

        for j in range(4):

            K_electrodes_ref[
                topology[i],
                topology[j]
            ] += K_local[i, j]

K_global_ref = (
    K_volume_ref
    + K_electrodes_ref
)

# ============================================================
# 11. Funcao de erro relativo de Frobenius
# ============================================================

def erro_relativo(K, K_ref):

    if hasattr(K, "toarray"):

        K = K.toarray()

    if hasattr(K_ref, "toarray"):

        K_ref = K_ref.toarray()

    return (

        np.linalg.norm(
            K - K_ref,
            ord='fro'
        )

        / np.linalg.norm(
            K_ref,
            ord='fro'
        )
    )

# ============================================================
# 12. Comparacao entre montagem densa e esparsa
# ============================================================

erro_volume = erro_relativo(
    K_volume,
    K_volume_ref
)

erro_electrodes = erro_relativo(
    K_electrodes,
    K_electrodes_ref
)

erro_global = erro_relativo(
    K_global,
    K_global_ref
)

testes["Equivalencia volumetrica"] = (
    erro_volume <= tolerancia
)

testes["Equivalencia superficial"] = (
    erro_electrodes <= tolerancia
)

testes["Equivalencia global"] = (
    erro_global <= tolerancia
)

print("\n" + "=" * 65)

print("COMPARACAO DENSA E ESPARSA")

print("Erro volumetrico:", erro_volume)

print("Erro superficial:", erro_electrodes)

print("Erro global:", erro_global)

# ============================================================
# 13. Verificacao da simetria
# ============================================================

matrizes = {

    "Volume": K_volume,

    "Eletrodos": K_electrodes,

    "Global": K_global
}

for nome, K in matrizes.items():

    erro_simetria = (

        sparse_norm(
            K - K.T,
            ord='fro'
        )

        / sparse_norm(
            K,
            ord='fro'
        )
    )

    testes[f"Simetria - {nome}"] = (
        erro_simetria <= tolerancia
    )

    print(
        f"Erro de simetria - {nome}:",
        erro_simetria
    )

# ============================================================
# 14. Verificacao da conservacao de corrente
# ============================================================

vetor_unitario = np.ones(N)

for nome, K in matrizes.items():

    erro_conservacao = (

        np.linalg.norm(
            K @ vetor_unitario
        )

        / (

            sparse_norm(K, ord='fro')

            * np.linalg.norm(vetor_unitario)
        )
    )

    testes[f"Conservacao - {nome}"] = (
        erro_conservacao <= tolerancia
    )

    print(
        f"Erro de conservacao - {nome}:",
        erro_conservacao
    )

# ============================================================
# 15. Verificacao da estrutura volumetrica
# ============================================================

testes["Volume sem contribuicoes virtuais"] = (

    K_volume[Np:, :].nnz == 0

    and K_volume[:, Np:].nnz == 0
)

# ============================================================
# 16. Extracao dos blocos da matriz global
# ============================================================

K_phi_phi = K_global[:Np, :Np]

K_phi_U = K_global[:Np, Np:]

K_U_phi = K_global[Np:, :Np]

K_U_U = K_global[Np:, Np:]

testes["Simetria dos blocos de acoplamento"] = (

    np.allclose(

        K_phi_U.toarray(),

        K_U_phi.T.toarray(),

        rtol=tolerancia,

        atol=1e-14
    )
)

# ============================================================
# 17. Validacao analitica do bloco K_U_U
# ============================================================

K_U_U_ref = np.diag(
    mymesh.ElectrodeAreas / z_vec
)

testes["Bloco virtual diagonal correto"] = (

    np.allclose(

        K_U_U.toarray(),

        K_U_U_ref,

        rtol=tolerancia,

        atol=1e-14
    )
)

print("\n" + "=" * 65)

print("ESTRUTURA EM BLOCOS")

print("K_phi_phi:", K_phi_phi.shape)

print("K_phi_U:", K_phi_U.shape)

print("K_U_phi:", K_U_phi.shape)

print("K_U_U:", K_U_U.shape)

print("\nBloco K_U_U calculado:")

print(K_U_U.toarray())

print("\nBloco K_U_U teorico:")

print(K_U_U_ref)

# ============================================================
# 18. Verificacao dos autovalores
# ============================================================

K_densa = K_global.toarray()

autovalores = np.linalg.eigvalsh(
    K_densa
)

escala = np.max(
    np.abs(autovalores)
)

tol_autovalores = (
    tolerancia * escala
)

numero_autovalores_nulos = np.count_nonzero(

    np.abs(autovalores)
    <= tol_autovalores
)

posto_numerico = np.count_nonzero(

    np.abs(autovalores)
    > tol_autovalores
)

testes["Positividade semidefinida"] = (

    np.min(autovalores)
    >= -tol_autovalores
)

testes["Um autovalor nulo"] = (

    numero_autovalores_nulos == 1
)

testes["Posto numerico N-1"] = (

    posto_numerico == N - 1
)

print("\n" + "=" * 65)

print("ANALISE ESPECTRAL")

print("Cinco menores autovalores:")

print(autovalores[:5])

print("Maior autovalor:", autovalores[-1])

print("Autovalores nulos:", numero_autovalores_nulos)

print("Posto numerico:", posto_numerico)

# ============================================================
# 19. Densidade e armazenamento da matriz
# ============================================================

densidade = (

    K_global.nnz

    / (N * N)
)

esparsidade = 1.0 - densidade

memoria_densa = K_densa.nbytes

memoria_esparsa = (

    K_global.data.nbytes

    + K_global.indices.nbytes

    + K_global.indptr.nbytes
)

fator_reducao = (

    memoria_densa

    / memoria_esparsa
)

print("\n" + "=" * 65)

print("ARMAZENAMENTO DA MATRIZ GLOBAL")

print("Componentes totais:", N * N)

print("Componentes nao nulos:", K_global.nnz)

print("Densidade (%):", 100.0 * densidade)

print("Esparsidade (%):", 100.0 * esparsidade)

print("Memoria densa (bytes):", memoria_densa)

print("Memoria CSR (bytes):", memoria_esparsa)

print("Fator de reducao:", fator_reducao)

testes["Reducao de armazenamento"] = (

    memoria_esparsa < memoria_densa
)

# ============================================================
# 20. Reutilizacao sem alteracoes
# ============================================================

K_reutilizada = mymesh.CalcKGlobalSparse3D()

testes["Reutilizacao da matriz global"] = (

    K_reutilizada is K_global
)

# ============================================================
# 21. Atualizacao das condutividades
# ============================================================

K_volume_anterior = mymesh.KGlobalVolume

K_electrodes_anterior = mymesh.KGlobalElectrodes

K_global_anterior = mymesh.KGlobal

# Multiplicacao de todos os tensores por dois

mymesh.SetSigmaAnisotropicElementsHua3D(

    2.0 * sigma_vec
)

K_global_nova = mymesh.CalcKGlobalSparse3D()

testes["Reconstrucao da matriz volumetrica"] = (

    mymesh.KGlobalVolume
    is not K_volume_anterior
)

testes["Reutilizacao da matriz superficial"] = (

    mymesh.KGlobalElectrodes
    is K_electrodes_anterior
)

testes["Nova matriz global apos sigma"] = (

    K_global_nova
    is not K_global_anterior
)

testes["Proporcionalidade volumetrica"] = (

    erro_relativo(

        mymesh.KGlobalVolume,

        2.0 * K_volume_anterior

    ) <= tolerancia
)

K_ref_sigma = (

    2.0 * K_volume_anterior

    + K_electrodes_anterior
)

testes["Atualizacao global apos sigma"] = (

    erro_relativo(

        K_global_nova,

        K_ref_sigma

    ) <= tolerancia
)

# ============================================================
# 22. Atualizacao das impedancias de contato
# ============================================================

K_volume_anterior = mymesh.KGlobalVolume

K_electrodes_anterior = mymesh.KGlobalElectrodes

K_global_anterior = mymesh.KGlobal

# Duplicacao das impedancias de contato

mymesh.SetZContactElectrodes3D(

    2.0 * z_vec
)

K_global_nova = mymesh.CalcKGlobalSparse3D()

testes["Reutilizacao da matriz volumetrica"] = (

    mymesh.KGlobalVolume
    is K_volume_anterior
)

testes["Reconstrucao da matriz superficial"] = (

    mymesh.KGlobalElectrodes
    is not K_electrodes_anterior
)

testes["Nova matriz global apos z"] = (

    K_global_nova
    is not K_global_anterior
)

testes["Proporcionalidade superficial"] = (

    erro_relativo(

        mymesh.KGlobalElectrodes,

        0.5 * K_electrodes_anterior

    ) <= tolerancia
)

K_ref_z = (

    K_volume_anterior

    + 0.5 * K_electrodes_anterior
)

testes["Atualizacao global apos z"] = (

    erro_relativo(

        K_global_nova,

        K_ref_z

    ) <= tolerancia
)

# ============================================================
# 23. Restauracao das propriedades originais
# ============================================================

mymesh.SetSigmaAnisotropicElementsHua3D(

    sigma_vec
)

mymesh.SetZContactElectrodes3D(

    z_vec
)

K_restaurada = mymesh.CalcKGlobalSparse3D()

testes["Restauracao da matriz global"] = (

    erro_relativo(

        K_restaurada,

        K_global

    ) <= tolerancia
)

# ============================================================
# 24. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO - MONTAGEM ESPARSA 3D")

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

# ============================================================
# 25. Visualizacao das matrizes esparsas
# ============================================================

matrizes_plot = {

    "Matriz volumetrica": K_volume,

    "Matriz dos eletrodos": K_electrodes,

    "Matriz global": K_global
}

for titulo, K in matrizes_plot.items():

    plt.figure(figsize=(7, 7))

    plt.spy(

        K,

        markersize=1.5,

        color='tab:blue'
    )

    plt.title(

        f"{titulo}\n"

        f"Dimensao: {K.shape} | NNZ: {K.nnz}"
    )

    plt.xlabel("Indice da coluna")

    plt.ylabel("Indice da linha")

    plt.tight_layout()

# ============================================================
# 26. Visualizacao dos autovalores
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(

    np.arange(1, N + 1),

    autovalores,

    color='tab:blue'
)

plt.xlabel("Indice do autovalor")

plt.ylabel("Autovalor")

plt.title("Espectro da matriz de rigidez global")

plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.show()