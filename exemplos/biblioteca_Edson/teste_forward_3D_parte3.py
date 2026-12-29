# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 20:19:26 2026

@author: rodgr
"""


# -*- coding: utf-8 -*-

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from types import SimpleNamespace

from forwardProblem_3D import forward_problem_3D


# =============================================================
# 1. Parametros da validacao
# =============================================================

N = 4

Nel = 2

I = 1.0e-3

tol = 1.0e-12


# =============================================================
# 2. Matriz global original
# =============================================================

K_original = sp.csr_matrix([

    [ 2.0, -1.0, -1.0,  0.0],

    [-1.0,  2.0,  0.0, -1.0],

    [-1.0,  0.0,  2.0, -1.0],

    [ 0.0, -1.0, -1.0,  2.0]

])


# =============================================================
# 3. Matriz global condicionada teorica
# =============================================================

K_ref = sp.csr_matrix([

    [1.0, 0.0, 0.0,  0.0],

    [0.0, 2.0, 0.0, -1.0],

    [0.0, 0.0, 2.0, -1.0],

    [0.0, -1.0, -1.0, 2.0]

])


# =============================================================
# 4. Matriz de correntes
# =============================================================

B = np.array([

    [ 0.0,  0.0],

    [ 0.0,  0.0],

    [   I,   -I],

    [  -I,    I]

], dtype=float)


# =============================================================
# 5. Objeto simplificado da malha
# =============================================================

MinhaMalha = SimpleNamespace(

    dim=3,

    NumberOfPhysicalNodes=2,

    NumberOfVirtualNodes=2,

    NumberOfNodes=N,

    NumberOfElectrodes=Nel,

    ElectrodeNodes=np.array([2, 3], dtype=int),

    ElectrodeTagToNode={5001: 2, 5002: 3},

    GndNode=0,

    KGlobal=K_original

)


# =============================================================
# 6. Criacao do problema direto
# =============================================================

fwd = forward_problem_3D(

    MinhaMalha,

    Pcorrente=B,

    SkipPattern=0,

    VirtualNode=True,

    I=I

)


# =============================================================
# 7. Atribuicao da matriz condicionada
# =============================================================

# Utilizamos diretamente a matriz teorica para
# isolar o teste de fatoracao.

fwd.KGlobal = K_ref.copy()

fwd.vetor_corrente_cond_contorno = B.copy()

K_antes = fwd.KGlobal.copy()

B_antes = B.copy()


# =============================================================
# 8. Fatoracao esparsa
# =============================================================

solver1 = fwd.FactorizeKGlobal()

tempo_primeira_fatoracao = fwd.FactorizationTime

testes = {}

testes["Solver criado"] = (

    solver1 is not None

    and callable(solver1)

)

testes["Formato CSR preservado"] = (

    sp.isspmatrix_csr(fwd.KGlobal)

)

testes["Matriz condicionada preservada"] = (

    (fwd.KGlobal - K_antes).nnz == 0

)

testes["Matriz original preservada"] = (

    (MinhaMalha.KGlobal - K_original).nnz == 0

)

testes["Matriz de correntes preservada"] = (

    np.array_equal(

        fwd.vetor_corrente_cond_contorno,

        B_antes

    )

)

testes["Primeira fatoracao contabilizada"] = (

    fwd.NumberOfFactorizations == 1

)

testes["Tempo de fatoracao valido"] = (

    np.isfinite(fwd.FactorizationTime)

    and fwd.FactorizationTime >= 0.0

)


# =============================================================
# 9. Solucao dos sistemas lineares
# =============================================================

V = np.zeros((N, Nel), dtype=float)

for p in range(Nel):

    V[:, p] = solver1(B[:, p])


# =============================================================
# 10. Solucao densa independente
# =============================================================

V_denso = np.linalg.solve(

    K_ref.toarray(),

    B

)


# =============================================================
# 11. Solucao analitica
# =============================================================

V_ref = 1.0e-3 * np.array([

    [ 0.00,  0.00],

    [-0.25,  0.25],

    [ 0.25, -0.25],

    [-0.50,  0.50]

])


# =============================================================
# 12. Calculo dos erros relativos
# =============================================================

erro_denso = (

    np.linalg.norm(V - V_denso, ord="fro")

    / np.linalg.norm(V_denso, ord="fro")

)

erro_analitico = (

    np.linalg.norm(V - V_ref, ord="fro")

    / np.linalg.norm(V_ref, ord="fro")

)


# =============================================================
# 13. Calculo do residuo
# =============================================================

R = fwd.KGlobal @ V - B

erro_residuo = (

    np.linalg.norm(R, ord="fro")

    / np.linalg.norm(B, ord="fro")

)


# =============================================================
# 14. Apresentacao dos resultados
# =============================================================

print("=" * 65)

print("SOLUCAO ESPARSA (V)")

print(V)

print("=" * 65)

print("SOLUCAO DENSA (V)")

print(V_denso)

print("=" * 65)

print("SOLUCAO ANALITICA (V)")

print(V_ref)

print("=" * 65)

print("MATRIZ DE RESIDUOS")

print(R)

print("Erro relativo - solucao densa:", erro_denso)

print("Erro relativo - solucao analitica:", erro_analitico)

print("Residuo relativo:", erro_residuo)


# =============================================================
# 15. Testes numericos
# =============================================================

testes["Dimensao dos potenciais"] = (

    V.shape == (N, Nel)

)

testes["Potenciais finitos"] = (

    np.all(np.isfinite(V))

)

testes["Equivalencia com solucao densa"] = (

    erro_denso <= tol

)

testes["Equivalencia com solucao analitica"] = (

    erro_analitico <= tol

)

testes["Residuo relativo aceitavel"] = (

    erro_residuo <= tol

)

testes["Potencial GND nulo"] = (

    np.allclose(

        V[MinhaMalha.GndNode, :],

        0.0,

        rtol=0.0,

        atol=tol

    )

)

testes["Simetria por inversao da corrente"] = (

    np.allclose(

        V[:, 0],

        -V[:, 1],

        rtol=tol,

        atol=tol * I

    )

)


# =============================================================
# 16. Teste de reutilizacao da fatoracao
# =============================================================

solver2 = fwd.FactorizeKGlobal()

testes["Reutilizacao do mesmo Solver"] = (

    solver2 is solver1

)

testes["Contador preservado na reutilizacao"] = (

    fwd.NumberOfFactorizations == 1

)

testes["Tempo preservado na reutilizacao"] = (

    fwd.FactorizationTime == tempo_primeira_fatoracao

)


# =============================================================
# 17. Teste de linearidade
# =============================================================

B_dobrado = 2.0 * B

V_dobrado = np.column_stack([

    solver2(B_dobrado[:, p])

    for p in range(Nel)

])

testes["Linearidade da solucao"] = (

    np.allclose(

        V_dobrado,

        2.0 * V,

        rtol=tol,

        atol=tol * I

    )

)

testes["Nova corrente sem nova fatoracao"] = (

    fwd.NumberOfFactorizations == 1

)


# =============================================================
# 18. Teste de fatoracao forcada
# =============================================================

solver3 = fwd.FactorizeKGlobal(force=True)

testes["Nova fatoracao forcada"] = (

    solver3 is not solver2

)

testes["Contador atualizado"] = (

    fwd.NumberOfFactorizations == 2

)

testes["Solucao preservada apos refatoracao"] = (

    np.allclose(

        solver3(B[:, 0]),

        V[:, 0],

        rtol=tol,

        atol=tol * I

    )

)


# =============================================================
# 19. Teste com uma nova matriz global
# =============================================================

K_nova = 2.0 * K_ref

# A diagonal do no GND deve permanecer igual a 1.

K_nova = K_nova.tolil()

K_nova[0, 0] = 1.0

fwd.KGlobal = K_nova.tocsr()

solver4 = fwd.FactorizeKGlobal()

V_novo = np.column_stack([

    solver4(B[:, p])

    for p in range(Nel)

])

testes["Refatoracao apos troca da matriz"] = (

    solver4 is not solver3

    and fwd.NumberOfFactorizations == 3

)

testes["Proporcionalidade inversa dos potenciais"] = (

    np.allclose(

        V_novo,

        0.5 * V,

        rtol=tol,

        atol=tol * I

    )

)


# =============================================================
# 20. Preparacao de matrizes invalidas
# =============================================================

K_nan = K_ref.copy()

K_nan.data[0] = np.nan

K_inf = K_ref.copy()

K_inf.data[0] = np.inf

# Matriz singular mesmo com o GND aplicado.

K_singular = sp.diags(

    [1.0, 0.0, 2.0, 2.0],

    format="csr"

)

entradas_invalidas = {

    "Matriz inexistente": None,

    "Matriz densa": K_ref.toarray(),

    "Dimensao incorreta": sp.eye(3, format="csr"),

    "Valor NaN": K_nan,

    "Valor infinito": K_inf,

    "Matriz sem referencia GND": K_original,

    "Matriz singular": K_singular

}


# =============================================================
# 21. Testes com entradas invalidas
# =============================================================

print("=" * 65)

print("TESTES COM MATRIZES INVALIDAS")

for nome, matriz in entradas_invalidas.items():

    fwd.KGlobal = matriz

    try:

        fwd.FactorizeKGlobal(force=True)

        rejeitado = False

    except (ValueError, TypeError, RuntimeError) as erro:

        rejeitado = True

        print(f"{nome}: {erro}")

    testes[f"Rejeicao - {nome}"] = rejeitado


# =============================================================
# 22. Restauracao da matriz original condicionada
# =============================================================

fwd.KGlobal = K_ref.copy()

solver_final = fwd.FactorizeKGlobal()

V_final = np.column_stack([

    solver_final(B[:, p])

    for p in range(Nel)

])

testes["Restauracao da solucao"] = (

    np.allclose(

        V_final,

        V_ref,

        rtol=tol,

        atol=tol * I

    )

)

testes["Numero final de fatoracoes"] = (

    fwd.NumberOfFactorizations == 4

)


# =============================================================
# 23. Resultado final da validacao
# =============================================================

print("=" * 65)

print("RESULTADO DA VALIDACAO - ETAPA 12.3")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

aprovados = sum(

    bool(resultado)

    for resultado in testes.values()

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
# 24. Visualizacao dos potenciais
# =============================================================

fig, ax = plt.subplots(figsize=(9, 5))

nos = np.arange(N)

ax.plot(

    nos,

    V[:, 0] * 1.0e3,

    "o-",

    label="Padrao 1 - Esparso"

)

ax.plot(

    nos,

    V[:, 1] * 1.0e3,

    "s-",

    label="Padrao 2 - Esparso"

)

ax.plot(

    nos,

    V_ref[:, 0] * 1.0e3,

    "kx",

    markersize=10,

    label="Solucao analitica"

)

ax.plot(

    nos,

    V_ref[:, 1] * 1.0e3,

    "kx",

    markersize=10

)

ax.set_xticks(nos)

ax.set_xlabel("Indice do no")

ax.set_ylabel("Potencial eletrico (mV)")

ax.set_title("Validacao da fatoracao esparsa")

ax.axhline(0.0, color="gray", linestyle="--")

ax.grid(True, alpha=0.3)

ax.legend()

plt.tight_layout()

plt.show()


# =============================================================
# 25. Visualizacao dos residuos absolutos
# =============================================================

fig, ax = plt.subplots(figsize=(9, 5))

largura = 0.35

ax.bar(

    nos - largura / 2,

    np.abs(R[:, 0]),

    largura,

    label="Padrao 1"

)

ax.bar(

    nos + largura / 2,

    np.abs(R[:, 1]),

    largura,

    label="Padrao 2"

)

ax.set_xticks(nos)

ax.set_xlabel("Indice do no")

ax.set_ylabel("Residuo absoluto (A)")

ax.set_title("Residuo do sistema linear")

ax.ticklabel_format(

    axis="y",

    style="sci",

    scilimits=(0, 0)

)

ax.grid(True, alpha=0.3)

ax.legend()

if np.all(R == 0.0):

    ax.text(
        0.5,
        0.5,
        "Todos os residuos sao nulos",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=14
    )

    ax.set_ylim(0.0, 1.0e-15)
    
plt.tight_layout()

plt.show()
