# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 23:02:04 2026

@author: rodgr
"""


# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

from types import SimpleNamespace

from forwardProblem_3D import forward_problem_3D

# =============================================================
# 1. Parametros da malha de referencia
# =============================================================

Nfisicos = 6400

Nel = 16

N = Nfisicos + Nel

I = 1.0e-3

SkipPattern = 3

tol = 1.0e-12

# =============================================================
# 2. Nos virtuais
# =============================================================

ElectrodeNodes = np.arange(
    Nfisicos,
    N,
    dtype=int
)

ElectrodeTagToNode = {

    5001 + k: int(ElectrodeNodes[k])

    for k in range(Nel)

}

# =============================================================
# 3. Objeto simplificado da malha
# =============================================================

MinhaMalha = SimpleNamespace(

    dim=3,

    NumberOfPhysicalNodes=Nfisicos,

    NumberOfNodes=N,

    NumberOfElectrodes=Nel,

    NumberOfVirtualNodes=Nel,

    ElectrodeNodes=ElectrodeNodes,

    ElectrodeTagToNode=ElectrodeTagToNode,

    GndNode=0,

    KGlobal=None

)

# =============================================================
# 4. Criacao do problema direto
# =============================================================

fwd = forward_problem_3D(

    MinhaMalha,

    Pcorrente=None,

    SkipPattern=SkipPattern,

    VirtualNode=True,

    I=I

)

B = fwd.corrente

BU = B[ElectrodeNodes, :]

# =============================================================
# 5. Apresentacao dos resultados
# =============================================================

print("=" * 65)

print("MATRIZ DE CORRENTES - PROBLEMA DIRETO 3D")

print("Numero de nos fisicos:", Nfisicos)

print("Numero de nos virtuais:", Nel)

print("Numero total de nos:", N)

print("Numero de padroes:", fwd.NumberOfPatterns)

print("SkipPattern:", fwd.SkipPattern)

print("Corrente de injecao (A):", fwd.I)

print("Dimensao da matriz global:", B.shape)

print("Dimensao da matriz dos eletrodos:", BU.shape)

print("Componentes nao nulos:", np.count_nonzero(B))

print("Memoria (bytes):", B.nbytes)

# =============================================================
# 6. Apresentacao dos padroes
# =============================================================

print("=" * 65)

print("PADROES DE INJECAO")

for p in range(Nel):

    e_inj = fwd.CurrentPatterns[p, 0]

    e_ret = fwd.CurrentPatterns[p, 1]

    noh_inj = fwd.InjectionNodes[p]

    noh_ret = fwd.ReturnNodes[p]

    print(

        f"Padrao {p + 1:02d} | "

        f"Eletrodos: {e_inj:02d} -> {e_ret:02d} | "

        f"Nos: {noh_inj} -> {noh_ret}"

    )

# =============================================================
# 7. Matriz teorica independente
# =============================================================

B_ref = np.zeros(
    (N, Nel),
    dtype=float
)

pares_ref = np.array([

    [1, 5],

    [2, 6],

    [3, 7],

    [4, 8],

    [5, 9],

    [6, 10],

    [7, 11],

    [8, 12],

    [9, 13],

    [10, 14],

    [11, 15],

    [12, 16],

    [13, 1],

    [14, 2],

    [15, 3],

    [16, 4]

], dtype=int)

for p in range(Nel):

    e_inj = pares_ref[p, 0]

    e_ret = pares_ref[p, 1]

    B_ref[Nfisicos + e_inj - 1, p] = I

    B_ref[Nfisicos + e_ret - 1, p] = -I

# =============================================================
# 8. Erro relativo
# =============================================================

erro_relativo = (

    np.linalg.norm(B - B_ref, ord="fro")

    / np.linalg.norm(B_ref, ord="fro")

)

print("=" * 65)

print("COMPARACAO COM A MATRIZ TEORICA")

print("Erro relativo:", erro_relativo)

print("Soma das correntes por padrao:")

print(np.sum(B, axis=0))

print("Soma das correntes por eletrodo:")

print(np.sum(BU, axis=1))

print("Matriz de correntes dos eletrodos (mA):")

print(BU * 1.0e3)

# =============================================================
# 9. Testes do padrao Skip-3
# =============================================================

testes = {}

testes["Dimensao da matriz global"] = (
    B.shape == (N, Nel)
)

testes["Dimensao da matriz dos eletrodos"] = (
    BU.shape == (Nel, Nel)
)

testes["Numero de padroes"] = (
    fwd.NumberOfPatterns == Nel
)

testes["Valores finitos"] = (
    np.all(np.isfinite(B))
)

testes["Equivalencia com a matriz teorica"] = (
    erro_relativo <= tol
)

testes["Padroes de injecao corretos"] = (
    np.array_equal(
        fwd.CurrentPatterns,
        pares_ref
    )
)

testes["Nos fisicos sem corrente externa"] = (
    np.count_nonzero(B[:Nfisicos, :]) == 0
)

testes["No GND sem corrente externa"] = (
    np.count_nonzero(B[MinhaMalha.GndNode, :]) == 0
)

testes["Dois componentes nao nulos por coluna"] = (
    np.all(
        np.count_nonzero(B, axis=0) == 2
    )
)

testes["Uma corrente positiva por coluna"] = (
    np.all(
        np.count_nonzero(B > 0.0, axis=0) == 1
    )
)

testes["Uma corrente negativa por coluna"] = (
    np.all(
        np.count_nonzero(B < 0.0, axis=0) == 1
    )
)

testes["Amplitude positiva correta"] = (
    np.allclose(
        B[B > 0.0],
        I,
        rtol=0.0,
        atol=tol * I
    )
)

testes["Amplitude negativa correta"] = (
    np.allclose(
        B[B < 0.0],
        -I,
        rtol=0.0,
        atol=tol * I
    )
)

testes["Conservacao por padrao"] = (
    np.allclose(
        np.sum(B, axis=0),
        0.0,
        rtol=0.0,
        atol=tol * I
    )
)

testes["Conservacao por eletrodo"] = (
    np.allclose(
        np.sum(BU, axis=1),
        0.0,
        rtol=0.0,
        atol=tol * I
    )
)

testes["Numero total de componentes nao nulos"] = (
    np.count_nonzero(B) == 2 * Nel
)

testes["Cada eletrodo injeta uma vez"] = (
    np.all(
        np.count_nonzero(BU > 0.0, axis=1) == 1
    )
)

testes["Cada eletrodo retorna uma vez"] = (
    np.all(
        np.count_nonzero(BU < 0.0, axis=1) == 1
    )
)

testes["Nos de injecao corretos"] = (
    np.array_equal(
        fwd.InjectionNodes,
        Nfisicos + pares_ref[:, 0] - 1
    )
)

testes["Nos de retorno corretos"] = (
    np.array_equal(
        fwd.ReturnNodes,
        Nfisicos + pares_ref[:, 1] - 1
    )
)

# =============================================================
# 10. Validacao de outros padroes Skip
# =============================================================

print("=" * 65)

print("VALIDACAO DE OUTROS PADROES SKIP")

for skip in [0, 1, 7, 14]:

    fwd.SkipPattern = skip

    fwd.BuildCurrentPatterns()

    separacao = (

        fwd.CurrentPatterns[:, 1]

        - fwd.CurrentPatterns[:, 0]

    ) % Nel

    resultado = (

        np.all(separacao == skip + 1)

        and np.all(
            np.count_nonzero(
                fwd.corrente,
                axis=0
            ) == 2
        )

        and np.allclose(
            np.sum(fwd.corrente, axis=0),
            0.0,
            rtol=0.0,
            atol=tol * I
        )

    )

    testes[f"Padrao Skip-{skip}"] = resultado

    print(f"Skip-{skip}: {resultado}")

# =============================================================
# 11. Testes com entradas invalidas
# =============================================================

print("=" * 65)

print("TESTES COM ENTRADAS INVALIDAS")

for skip_invalido in [-1, 15, 16, 2.5]:

    fwd.SkipPattern = skip_invalido

    try:

        fwd.BuildCurrentPatterns()

        rejeitado = False

    except (ValueError, TypeError) as erro:

        rejeitado = True

        print(
            f"Skip invalido {skip_invalido}: {erro}"
        )

    testes[
        f"Rejeicao de Skip {skip_invalido}"
    ] = rejeitado

# =============================================================
# 12. Testes com correntes invalidas
# =============================================================

fwd.SkipPattern = 3

for I_invalido in [0.0, -1.0e-3, np.nan, np.inf]:

    fwd.I = I_invalido

    try:

        fwd.BuildCurrentPatterns()

        rejeitado = False

    except ValueError as erro:

        rejeitado = True

        print(
            f"Corrente invalida {I_invalido}: {erro}"
        )

    testes[
        f"Rejeicao de corrente {I_invalido}"
    ] = rejeitado

# =============================================================
# 13. Teste de associacao incorreta de eletrodo
# =============================================================

fwd.I = I

MinhaMalha.ElectrodeTagToNode[5001] = 6401

try:

    fwd.BuildCurrentPatterns()

    rejeitado = False

except ValueError as erro:

    rejeitado = True

    print("Associacao invalida:", erro)

testes["Rejeicao de associacao incorreta"] = rejeitado

MinhaMalha.ElectrodeTagToNode[5001] = 6400

# =============================================================
# 14. Teste de matriz fornecida externamente
# =============================================================

B_externa = B_ref.copy()

fwd_externo = forward_problem_3D(

    MinhaMalha,

    Pcorrente=B_externa,

    SkipPattern=3,

    VirtualNode=True,

    I=I

)

testes["Matriz externa aceita corretamente"] = (
    np.array_equal(
        fwd_externo.corrente,
        B_ref
    )
)

B_externa[6400, 0] = 999.0

testes["Independencia da matriz externa"] = (
    np.array_equal(
        fwd_externo.corrente,
        B_ref
    )
)

# =============================================================
# 15. Restauracao do padrao original
# =============================================================

fwd.SkipPattern = 3

fwd.I = I

fwd.BuildCurrentPatterns()

testes["Restauracao do padrao Skip-3"] = (
    np.array_equal(
        fwd.corrente,
        B_ref
    )
)

# =============================================================
# 16. Invalidacao dos resultados anteriores
# =============================================================

fwd.KGlobal = np.eye(2)

fwd.Solver = object()

fwd.Vmedido = np.ones((2, 2))

fwd.Vmedido_eletrodos = np.ones((2, 2))

fwd.vetor_corrente_cond_contorno = B_ref.copy()

fwd.BuildCurrentPatterns()

testes["Invalidacao da matriz condicionada"] = (
    fwd.KGlobal is None
)

testes["Invalidacao do Solver"] = (
    fwd.Solver is None
)

testes["Invalidacao dos potenciais anteriores"] = (

    fwd.Vmedido is None

    and fwd.Vmedido_eletrodos is None

)

testes["Invalidacao do RHS anterior"] = (
    fwd.vetor_corrente_cond_contorno is None
)

# =============================================================
# 17. Analise do posto da matriz de correntes
# =============================================================

BU = fwd.corrente[ElectrodeNodes, :]

posto = np.linalg.matrix_rank(BU)

print("=" * 65)

print("ANALISE DA MATRIZ DE CORRENTES")

print("Posto numerico:", posto)

print("Posto teorico esperado:", 12)

testes["Posto numerico correto"] = (
    posto == 12
)

# =============================================================
# 18. Resultado final
# =============================================================

print("=" * 65)

print("RESULTADO DA VALIDACAO - ETAPA 12.2")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

aprovados = sum(
    bool(v) for v in testes.values()
)

print("-" * 65)

print(
    f"Testes aprovados: {aprovados} / {len(testes)}"
)

print(
    f"Validacao completa: {all(testes.values())}"
)

print("=" * 65)

# =============================================================
# 19. Visualizacao da matriz de correntes
# =============================================================

fig, ax = plt.subplots(
    figsize=(9, 8)
)

imagem = ax.imshow(

    BU * 1.0e3,

    cmap="RdBu_r",

    vmin=-1.0,

    vmax=1.0,

    interpolation="nearest"

)

ax.set_xticks(np.arange(Nel))

ax.set_yticks(np.arange(Nel))

ax.set_xticklabels(np.arange(1, Nel + 1))

ax.set_yticklabels(np.arange(1, Nel + 1))

ax.set_xlabel("Padrao de injecao")

ax.set_ylabel("Eletrodo")

ax.set_title(
    "Matriz de correntes dos eletrodos - Skip-3"
)

for i in range(Nel):

    for j in range(Nel):

        valor = BU[i, j] * 1.0e3

        if valor != 0.0:

            ax.text(

                j,

                i,

                f"{valor:+.0f}",

                ha="center",

                va="center",

                color="white"

            )

cbar = fig.colorbar(
    imagem,
    ax=ax
)

cbar.set_label("Corrente (mA)")

plt.tight_layout()

plt.show()

# =============================================================
# 20. Visualizacao de um padrao de corrente
# =============================================================

padrao_exemplo = 0

fig, ax = plt.subplots(
    figsize=(10, 4)
)

ax.stem(

    np.arange(1, Nel + 1),

    BU[:, padrao_exemplo] * 1.0e3

)

ax.set_xticks(
    np.arange(1, Nel + 1)
)

ax.set_xlabel("Eletrodo")

ax.set_ylabel("Corrente (mA)")

ax.set_title(
    f"Padrao de injecao {padrao_exemplo + 1} - Skip-3"
)

ax.set_ylim(-1.2, 1.2)

ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.show()