# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 21:23:18 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp

from scipy.sparse.linalg import norm as sparse_norm
from scipy.sparse.linalg import eigsh
from time import perf_counter

import mesh

np.set_printoptions(precision=8, suppress=True)

# ============================================================
# 1. Parametros gerais
# ============================================================

nome_msh = "cilindro_3D_16eletrodos.msh"

Ne = 16

tolerancia = 1e-10

tolerancia_espectral = 1e-8

testes = {}

tempos = {}

# ============================================================
# 2. Funcoes auxiliares
# ============================================================

def erro_relativo_esparso(A, B):

    denominador = sparse_norm(B, ord='fro')

    if denominador == 0:

        return sparse_norm(A - B, ord='fro')

    return sparse_norm(A - B, ord='fro') / denominador


def erro_simetria(K):

    return erro_relativo_esparso(K, K.T)


def erro_conservacao(K):

    vetor_unitario = np.ones(K.shape[0])

    numerador = np.linalg.norm(K @ vetor_unitario)

    denominador = (
        sparse_norm(K, ord='fro')
        * np.linalg.norm(vetor_unitario)
    )

    return numerador / denominador


def memoria_CSR(K):

    return (
        K.data.nbytes
        + K.indices.nbytes
        + K.indptr.nbytes
    )


def verificar_matriz(K, nome):

    testes[f"{nome} - Formato CSR"] = (
        sp.isspmatrix_csr(K)
    )

    testes[f"{nome} - Dimensao correta"] = (
        K.shape == (Ntotal, Ntotal)
    )

    testes[f"{nome} - Valores finitos"] = (
        np.all(np.isfinite(K.data))
    )

    erro_sim = erro_simetria(K)

    erro_cons = erro_conservacao(K)

    testes[f"{nome} - Simetria"] = (
        erro_sim <= tolerancia
    )

    testes[f"{nome} - Conservacao"] = (
        erro_cons <= tolerancia
    )

    print(f"\nMatriz: {nome}")
    print("Dimensao:", K.shape)
    print("NNZ:", K.nnz)
    print("Erro de simetria:", erro_sim)
    print("Erro de conservacao:", erro_cons)


# ============================================================
# 3. Leitura da malha tridimensional
# ============================================================

t0 = perf_counter()

mymesh = mesh.HuaElectrodes3DAnisotropic(
    NumberOfEletrodes=Ne,
    nome_msh=nome_msh
)

mymesh.ReadMesh()

tempos["Leitura e instanciacao"] = (
    perf_counter() - t0
)

Nfisicos = mymesh.NumberOfPhysicalNodes

Nvirtuais = mymesh.NumberOfVirtualNodes

Ntotal = mymesh.NumberOfNodes

Ntetra = mymesh.NumberOfPhysicalElements

Ntriangulos = mymesh.NumberOfElectrodeElements

# ============================================================
# 4. Validacao das dimensoes da malha
# ============================================================

testes["Numero de nos fisicos"] = (
    Nfisicos == 6400
)

testes["Numero de nos virtuais"] = (
    Nvirtuais == 16
)

testes["Numero total de nos"] = (
    Ntotal == 6416
)

testes["Numero de tetraedros"] = (
    Ntetra == 31447
)

testes["Numero de triangulos"] = (
    Ntriangulos == 608
)

testes["Numero total de elementos"] = (
    mymesh.NumberOfElements == 32055
)

testes["Indices dos nos virtuais"] = (
    np.array_equal(
        mymesh.ElectrodeNodes,
        np.arange(Nfisicos, Ntotal)
    )
)

testes["Grupos fisicos dos eletrodos"] = (
    np.array_equal(
        mymesh.electrode_physical_tags,
        np.arange(5001, 5017)
    )
)

# ============================================================
# 5. CONFIGURACAO A
# Meio homogeneo isotropico
# ============================================================

print("\n" + "=" * 65)
print("CONFIGURACAO A - MEIO ISOTROPICO")

sigma_A = np.array([
    3.0, 0.0, 0.0,
    3.0, 0.0, 3.0
])

sigma_vec_A = np.tile(
    sigma_A,
    (Ntetra, 1)
)

z_vec_A = np.full(Ne, 0.01)

t0 = perf_counter()

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_vec_A
)

tempos["Atribuicao de sigma A"] = (
    perf_counter() - t0
)

t0 = perf_counter()

mymesh.SetZContactElectrodes3D(
    z_vec_A
)

tempos["Atribuicao de z A"] = (
    perf_counter() - t0
)

# ============================================================
# 6. Montagem esparsa inicial
# ============================================================

t0 = perf_counter()

mymesh.CalcKGlobalSparse3D()

tempos["Montagem global A"] = (
    perf_counter() - t0
)

KVolume_A = mymesh.KGlobalVolume

KEletrodos_A = mymesh.KGlobalElectrodes

KGlobal_A = mymesh.KGlobal

# ============================================================
# 7. Validacao das matrizes da configuracao A
# ============================================================

verificar_matriz(
    KVolume_A,
    "A - Volume"
)

verificar_matriz(
    KEletrodos_A,
    "A - Eletrodos"
)

verificar_matriz(
    KGlobal_A,
    "A - Global"
)

erro_soma_A = erro_relativo_esparso(
    KGlobal_A,
    KVolume_A + KEletrodos_A
)

testes["A - Soma das contribuicoes"] = (
    erro_soma_A <= tolerancia
)

# ============================================================
# 8. Validacao da estrutura em blocos
# ============================================================

K_phi_phi = KGlobal_A[
    :Nfisicos, :Nfisicos
]

K_phi_U = KGlobal_A[
    :Nfisicos, Nfisicos:
]

K_U_phi = KGlobal_A[
    Nfisicos:, :Nfisicos
]

K_U_U = KGlobal_A[
    Nfisicos:, Nfisicos:
]

print("\n" + "=" * 65)
print("ESTRUTURA EM BLOCOS")

print("K_phi_phi:", K_phi_phi.shape)
print("K_phi_U:", K_phi_U.shape)
print("K_U_phi:", K_U_phi.shape)
print("K_U_U:", K_U_U.shape)

testes["Dimensoes dos blocos"] = (

    K_phi_phi.shape == (Nfisicos, Nfisicos)

    and K_phi_U.shape == (Nfisicos, Ne)

    and K_U_phi.shape == (Ne, Nfisicos)

    and K_U_U.shape == (Ne, Ne)
)

# ============================================================
# 9. Ausencia de contribuicoes volumetricas virtuais
# ============================================================

volume_virtual_linhas = KVolume_A[
    Nfisicos:, :
]

volume_virtual_colunas = KVolume_A[
    :, Nfisicos:
]

testes["Volume sem contribuicoes virtuais"] = (

    sparse_norm(volume_virtual_linhas) == 0

    and sparse_norm(volume_virtual_colunas) == 0
)

# ============================================================
# 10. Simetria dos blocos de acoplamento
# ============================================================

erro_acoplamento = erro_relativo_esparso(
    K_phi_U,
    K_U_phi.T
)

testes["Simetria dos blocos de acoplamento"] = (
    erro_acoplamento <= tolerancia
)

# ============================================================
# 11. Validacao do bloco virtual
# ============================================================

K_U_U_teorico = np.diag(
    mymesh.ElectrodeAreas / z_vec_A
)

# Apenas o bloco 16 x 16 e convertido para denso.

K_U_U_calculado = K_U_U.toarray()

erro_bloco_virtual = (

    np.linalg.norm(
        K_U_U_calculado - K_U_U_teorico,
        ord='fro'
    )

    / np.linalg.norm(
        K_U_U_teorico,
        ord='fro'
    )
)

testes["A - Bloco virtual correto"] = (
    erro_bloco_virtual <= tolerancia
)

print("\nDiagonal virtual calculada:")
print(np.diag(K_U_U_calculado))

print("\nDiagonal virtual teorica:")
print(np.diag(K_U_U_teorico))

print("\nErro do bloco virtual:")
print(erro_bloco_virtual)

# ============================================================
# 12. Analise espectral esparsa
# ============================================================

def analisar_espectro(K, nome):

    print("\n" + "=" * 65)
    print("ANALISE ESPECTRAL -", nome)

    t0 = perf_counter()

    # Simetrizacao apenas para a analise espectral.
    # A matriz original permanece inalterada.

    K_espectral = 0.5 * (K + K.T)

    menores = eigsh(
        K_espectral,
        k=6,
        which='SA',
        return_eigenvectors=False,
        tol=1e-10,
        maxiter=100000
    )

    maiores = eigsh(
        K_espectral,
        k=1,
        which='LA',
        return_eigenvectors=False,
        tol=1e-10,
        maxiter=100000
    )

    menores = np.sort(menores)

    lambda_max = maiores[0]

    limite_nulo = (
        tolerancia_espectral * abs(lambda_max)
    )

    numero_nulos = np.count_nonzero(
        np.abs(menores) <= limite_nulo
    )

    testes[f"{nome} - Sem autovalores negativos"] = (
        menores[0] >= -limite_nulo
    )

    testes[f"{nome} - Um autovalor nulo"] = (
        numero_nulos == 1
    )

    testes[f"{nome} - Segundo autovalor positivo"] = (
        menores[1] > limite_nulo
    )

    print("Seis menores autovalores:")
    print(menores)

    print("Maior autovalor:", lambda_max)

    print("Limite numerico para zero:", limite_nulo)

    print("Autovalores nulos encontrados:", numero_nulos)

    if menores[1] > limite_nulo:

        condicionamento = (
            lambda_max / menores[1]
        )

        print(
            "Condicionamento espectral efetivo:",
            condicionamento
        )

    tempos[f"Analise espectral {nome}"] = (
        perf_counter() - t0
    )

    return menores, lambda_max


autovalores_A, lambda_max_A = analisar_espectro(
    KGlobal_A,
    "A"
)

# ============================================================
# 13. Verificacao da reutilizacao das matrizes
# ============================================================

t0 = perf_counter()

mymesh.CalcKGlobalSparse3D()

tempos["Reutilizacao global"] = (
    perf_counter() - t0
)

testes["Reutilizacao da matriz global A"] = (
    mymesh.KGlobal is KGlobal_A
)

# ============================================================
# 14. CONFIGURACAO B
# Meio homogeneo anisotropico
# ============================================================

print("\n" + "=" * 65)
print("CONFIGURACAO B - MEIO ANISOTROPICO")

sigma_B = np.array([
    3.0, 0.5, 0.4,
    2.0, 0.3, 1.0
])

sigma_vec_B = np.tile(
    sigma_B,
    (Ntetra, 1)
)

t0 = perf_counter()

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_vec_B
)

tempos["Atribuicao de sigma B"] = (
    perf_counter() - t0
)

t0 = perf_counter()

mymesh.CalcKGlobalSparse3D()

tempos["Montagem global B"] = (
    perf_counter() - t0
)

KVolume_B = mymesh.KGlobalVolume

KEletrodos_B = mymesh.KGlobalElectrodes

KGlobal_B = mymesh.KGlobal

# ============================================================
# 15. Validacao da configuracao B
# ============================================================

verificar_matriz(
    KGlobal_B,
    "B - Global"
)

testes["B - Reconstrucao da matriz volumetrica"] = (
    KVolume_B is not KVolume_A
)

testes["B - Reutilizacao da matriz superficial"] = (
    KEletrodos_B is KEletrodos_A
)

testes["B - Nova matriz global"] = (
    KGlobal_B is not KGlobal_A
)

erro_soma_B = erro_relativo_esparso(
    KGlobal_B,
    KVolume_B + KEletrodos_B
)

testes["B - Soma das contribuicoes"] = (
    erro_soma_B <= tolerancia
)

erro_alteracao_sigma = erro_relativo_esparso(
    KGlobal_B - KGlobal_A,
    KVolume_B - KVolume_A
)

testes["B - Alteracao exclusivamente volumetrica"] = (
    erro_alteracao_sigma <= tolerancia
)

testes["B - Matriz volumetrica modificada"] = (
    erro_relativo_esparso(
        KVolume_B,
        KVolume_A
    ) > tolerancia
)

autovalores_B, lambda_max_B = analisar_espectro(
    KGlobal_B,
    "B"
)

# ============================================================
# 16. CONFIGURACAO C
# Impedancias de contato diferentes
# ============================================================

print("\n" + "=" * 65)
print("CONFIGURACAO C - IMPEDANCIAS DIFERENTES")

z_vec_C = np.linspace(
    0.01,
    0.025,
    Ne
)

print("Impedancias de contato:")
print(z_vec_C)

t0 = perf_counter()

mymesh.SetZContactElectrodes3D(
    z_vec_C
)

tempos["Atribuicao de z C"] = (
    perf_counter() - t0
)

t0 = perf_counter()

mymesh.CalcKGlobalSparse3D()

tempos["Montagem global C"] = (
    perf_counter() - t0
)

KVolume_C = mymesh.KGlobalVolume

KEletrodos_C = mymesh.KGlobalElectrodes

KGlobal_C = mymesh.KGlobal

# ============================================================
# 17. Validacao da configuracao C
# ============================================================

verificar_matriz(
    KGlobal_C,
    "C - Global"
)

testes["C - Reutilizacao da matriz volumetrica"] = (
    KVolume_C is KVolume_B
)

testes["C - Reconstrucao da matriz superficial"] = (
    KEletrodos_C is not KEletrodos_B
)

testes["C - Nova matriz global"] = (
    KGlobal_C is not KGlobal_B
)

erro_soma_C = erro_relativo_esparso(
    KGlobal_C,
    KVolume_C + KEletrodos_C
)

testes["C - Soma das contribuicoes"] = (
    erro_soma_C <= tolerancia
)

erro_alteracao_z = erro_relativo_esparso(
    KGlobal_C - KGlobal_B,
    KEletrodos_C - KEletrodos_B
)

testes["C - Alteracao exclusivamente superficial"] = (
    erro_alteracao_z <= tolerancia
)

testes["C - Matriz superficial modificada"] = (
    erro_relativo_esparso(
        KEletrodos_C,
        KEletrodos_B
    ) > tolerancia
)

# ============================================================
# 18. Bloco virtual com impedancias diferentes
# ============================================================

K_U_U_C = KGlobal_C[
    Nfisicos:, Nfisicos:
].toarray()

K_U_U_C_teorico = np.diag(
    mymesh.ElectrodeAreas / z_vec_C
)

erro_bloco_C = (

    np.linalg.norm(
        K_U_U_C - K_U_U_C_teorico,
        ord='fro'
    )

    / np.linalg.norm(
        K_U_U_C_teorico,
        ord='fro'
    )
)

testes["C - Bloco virtual correto"] = (
    erro_bloco_C <= tolerancia
)

print("\nDiagonal virtual calculada:")
print(np.diag(K_U_U_C))

print("\nDiagonal virtual teorica:")
print(np.diag(K_U_U_C_teorico))

print("\nErro do bloco virtual:", erro_bloco_C)

autovalores_C, lambda_max_C = analisar_espectro(
    KGlobal_C,
    "C"
)

# ============================================================
# 19. Restauracao das propriedades iniciais
# ============================================================

print("\n" + "=" * 65)
print("RESTAURACAO DA CONFIGURACAO A")

mymesh.SetSigmaAnisotropicElementsHua3D(
    sigma_vec_A
)

mymesh.SetZContactElectrodes3D(
    z_vec_A
)

mymesh.CalcKGlobalSparse3D()

erro_restauracao = erro_relativo_esparso(
    mymesh.KGlobal,
    KGlobal_A
)

testes["Restauracao da matriz global A"] = (
    erro_restauracao <= tolerancia
)

print("Erro de restauracao:", erro_restauracao)

# ============================================================
# 20. Analise do armazenamento
# ============================================================

print("\n" + "=" * 65)
print("ARMAZENAMENTO DAS MATRIZES")

Ncomponentes = Ntotal**2

memoria_densa = (
    Ncomponentes * np.dtype(np.float64).itemsize
)

for nome, K in [

    ("Volumetrica", KVolume_A),

    ("Eletrodos", KEletrodos_A),

    ("Global", KGlobal_A)

]:

    memoria_esparsa = memoria_CSR(K)

    densidade = 100 * K.nnz / Ncomponentes

    esparsidade = 100 - densidade

    fator_reducao = (
        memoria_densa / memoria_esparsa
    )

    print("\nMatriz:", nome)

    print("Componentes totais:", Ncomponentes)

    print("Componentes nao nulos:", K.nnz)

    print("Densidade (%):", densidade)

    print("Esparsidade (%):", esparsidade)

    print("Memoria densa (bytes):", memoria_densa)

    print("Memoria CSR (bytes):", memoria_esparsa)

    print("Fator de reducao:", fator_reducao)

testes["Reducao de armazenamento global"] = (
    memoria_CSR(KGlobal_A) < memoria_densa
)

# ============================================================
# 21. Tempos de processamento
# ============================================================

print("\n" + "=" * 65)
print("TEMPOS DE PROCESSAMENTO")

for nome, tempo in tempos.items():

    print(f"{nome}: {tempo:.6f} s")

# ============================================================
# 22. Resultado final
# ============================================================

print("\n" + "=" * 65)
print("RESULTADO DA VALIDACAO - 16 ELETRODOS 3D")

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
# 23. Visualizacao das matrizes esparsas
# ============================================================

for nome, K in [

    ("Matriz volumetrica", KVolume_A),

    ("Matriz dos eletrodos", KEletrodos_A),

    ("Matriz global", KGlobal_A)

]:

    fig, ax = plt.subplots(
        figsize=(9, 9)
    )

    ax.spy(
        K,
        markersize=0.5,
        color='tab:blue'
    )

    ax.set_title(
        f"{nome}\n"
        f"Dimensao: {K.shape} | NNZ: {K.nnz}"
    )

    ax.set_xlabel("Indice da coluna")

    ax.set_ylabel("Indice da linha")

    plt.tight_layout()

# ============================================================
# 24. Visualizacao dos menores autovalores
# ============================================================

plt.figure(figsize=(9, 6))

indices = np.arange(1, 7)

plt.plot(
    indices,
    autovalores_A,
    'o-',
    label='A - Isotropico'
)

plt.plot(
    indices,
    autovalores_B,
    's-',
    label='B - Anisotropico'
)

plt.plot(
    indices,
    autovalores_C,
    '^-',
    label='C - Impedancias diferentes'
)

plt.axhline(
    0,
    color='black',
    linestyle='--',
    linewidth=0.8
)

plt.xlabel("Indice do autovalor")

plt.ylabel("Autovalor")

plt.title("Seis menores autovalores da matriz global")

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

# ============================================================
# 25. Comparacao do armazenamento
# ============================================================

plt.figure(figsize=(8, 6))

memorias_MB = [

    memoria_densa / 1e6,

    memoria_CSR(KGlobal_A) / 1e6

]

barras = plt.bar(
    ["Densa", "CSR"],
    memorias_MB,
    color=['gray', 'tab:blue']
)

plt.bar_label(
    barras,
    fmt='%.3f MB'
)

plt.ylabel("Memoria (MB)")

plt.title("Armazenamento da matriz global")

plt.yscale('log')

plt.grid(
    axis='y',
    alpha=0.3
)

plt.tight_layout()

# ============================================================
# 26. Tempos de processamento
# ============================================================

plt.figure(figsize=(11, 7))

plt.barh(
    list(tempos.keys()),
    list(tempos.values()),
    color='tab:blue'
)

plt.xlabel("Tempo (s)")

plt.title("Tempos de processamento - MEF 3D")

plt.grid(
    axis='x',
    alpha=0.3
)

plt.tight_layout()

plt.show()