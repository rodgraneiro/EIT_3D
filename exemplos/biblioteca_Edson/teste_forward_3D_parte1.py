# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 22:25:04 2026

@author: rodgr
"""


# -*- coding: utf-8 -*-

import numpy as np
import scipy.sparse as sp

from types import SimpleNamespace
from scipy.sparse.linalg import eigsh

from forwardProblem_3D import forward_problem_3D


# =============================================================
# 1. Matriz global de referencia
# =============================================================

K_ref = np.array([

    [ 2.0, -1.0, -1.0,  0.0],

    [-1.0,  2.0,  0.0, -1.0],

    [-1.0,  0.0,  2.0, -1.0],

    [ 0.0, -1.0, -1.0,  2.0]

])


# =============================================================
# 2. Objeto de malha simplificado
# =============================================================

MinhaMalha = SimpleNamespace(

    dim=3,

    NumberOfNodes=4,

    NumberOfElectrodes=2,

    GndNode=0,

    ElectrodeNodes=np.array([2, 3]),

    KGlobal=sp.csr_matrix(K_ref)

)


# =============================================================
# 3. Matriz de correntes
# =============================================================

corrente = np.array([

    [0.0,  0.0],

    [0.0,  0.0],

    [1.0, -1.0],

    [-1.0, 1.0]

]) * 1.0e-3


# =============================================================
# 4. Criacao do problema direto
# =============================================================

fwd = forward_problem_3D(

    MinhaMalha,

    Pcorrente=corrente,

    V_imposto=[[0, 0.0]],

    SkipPattern=3,

    VirtualNode=True,

    I=1.0e-3

)


# =============================================================
# 5. Aplicacao do GND
# =============================================================

fwd.apply_boundary_conditions_sparse()

K_CC = fwd.KGlobal.toarray()

RHS = fwd.vetor_corrente_cond_contorno


# =============================================================
# 6. Matriz modificada teorica
# =============================================================

K_CC_ref = np.array([

    [1.0,  0.0,  0.0,  0.0],

    [0.0,  2.0,  0.0, -1.0],

    [0.0,  0.0,  2.0, -1.0],

    [0.0, -1.0, -1.0,  2.0]

])


# =============================================================
# 7. Apresentacao dos resultados
# =============================================================

print("=" * 65)
print("MATRIZ GLOBAL ORIGINAL")
print(K_ref)

print("=" * 65)
print("MATRIZ GLOBAL MODIFICADA")
print(K_CC)

print("=" * 65)
print("MATRIZ GLOBAL MODIFICADA TEORICA")
print(K_CC_ref)

print("=" * 65)
print("MATRIZ DE CORRENTES MODIFICADA")
print(RHS)


# =============================================================
# 8. Analise espectral
# =============================================================

autovalores_originais = np.linalg.eigvalsh(K_ref)

autovalores_modificados = np.linalg.eigvalsh(K_CC)

print("=" * 65)

print("Autovalores originais:")

print(autovalores_originais)

print("Autovalores modificados:")

print(autovalores_modificados)


# =============================================================
# 9. Testes com potencial de referencia nulo
# =============================================================

tol = 1.0e-12

testes = {}

testes["Formato CSR"] = sp.isspmatrix_csr(
    fwd.KGlobal
)

testes["Dimensao preservada"] = (
    fwd.KGlobal.shape == (4, 4)
)

testes["Matriz original preservada"] = np.array_equal(
    MinhaMalha.KGlobal.toarray(),
    K_ref
)

testes["Matriz de correntes original preservada"] = (
    np.array_equal(fwd.corrente, corrente)
)

testes["Matriz modificada correta"] = np.allclose(
    K_CC,
    K_CC_ref,
    rtol=0.0,
    atol=tol
)

testes["Simetria preservada"] = np.allclose(
    K_CC,
    K_CC.T,
    rtol=0.0,
    atol=tol
)

testes["Linha GND correta"] = np.allclose(
    K_CC[0, :],
    [1.0, 0.0, 0.0, 0.0],
    rtol=0.0,
    atol=tol
)

testes["Coluna GND correta"] = np.allclose(
    K_CC[:, 0],
    [1.0, 0.0, 0.0, 0.0],
    rtol=0.0,
    atol=tol
)

testes["Potencial de referencia nulo"] = np.allclose(
    RHS[0, :],
    0.0,
    rtol=0.0,
    atol=tol
)

testes["Correntes restantes preservadas"] = np.allclose(
    RHS[1:, :],
    corrente[1:, :],
    rtol=0.0,
    atol=tol
)

testes["Matriz original singular"] = (
    np.count_nonzero(
        np.abs(autovalores_originais) < tol
    ) == 1
)

testes["Matriz modificada positiva definida"] = np.all(
    autovalores_modificados > tol
)


# =============================================================
# 10. Teste com potencial imposto nao nulo
# =============================================================

fwd.V_imposto = [[0, 2.0]]

fwd.apply_boundary_conditions_sparse()

RHS_nao_nulo = (
    fwd.vetor_corrente_cond_contorno
)

RHS_ref = corrente.copy()

RHS_ref[0, :] = 2.0

RHS_ref[1, :] += 2.0

RHS_ref[2, :] += 2.0

print("=" * 65)

print("RHS com potencial imposto de 2 V:")

print(RHS_nao_nulo)

print("RHS teorico:")

print(RHS_ref)

testes["Correcao para potencial nao nulo"] = (
    np.allclose(
        RHS_nao_nulo,
        RHS_ref,
        rtol=0.0,
        atol=tol
    )
)

testes["Matriz independente do valor imposto"] = (
    np.allclose(
        fwd.KGlobal.toarray(),
        K_CC_ref,
        rtol=0.0,
        atol=tol
    )
)


# =============================================================
# 11. Teste com multiplos potenciais impostos
# =============================================================

fwd.V_imposto = [

    [0, 2.0],

    [3, 1.0]

]

fwd.apply_boundary_conditions_sparse()

K_multi_ref = np.diag(

    [1.0, 2.0, 2.0, 1.0]

)

RHS_multi_ref = corrente.copy()

RHS_multi_ref[0, :] = 2.0

RHS_multi_ref[1, :] += 3.0

RHS_multi_ref[2, :] += 3.0

RHS_multi_ref[3, :] = 1.0

testes["Multiplos potenciais - matriz"] = np.allclose(

    fwd.KGlobal.toarray(),

    K_multi_ref,

    rtol=0.0,

    atol=tol

)

testes["Multiplos potenciais - RHS"] = np.allclose(

    fwd.vetor_corrente_cond_contorno,

    RHS_multi_ref,

    rtol=0.0,

    atol=tol

)


# =============================================================
# 12. Restauracao da referencia original
# =============================================================

fwd.V_imposto = [[0, 0.0]]

fwd.apply_boundary_conditions_sparse()

testes["Restauracao da matriz modificada"] = np.allclose(

    fwd.KGlobal.toarray(),

    K_CC_ref,

    rtol=0.0,

    atol=tol

)

testes["Restauracao do RHS"] = np.allclose(

    fwd.vetor_corrente_cond_contorno,

    corrente,

    rtol=0.0,

    atol=tol

)


# =============================================================
# 13. Resultado final
# =============================================================

print("=" * 65)

print("RESULTADO DA VALIDACAO - ETAPA 12.1")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

aprovados = sum(bool(v) for v in testes.values())

print("-" * 65)

print(f"Testes aprovados: {aprovados} / {len(testes)}")

print(f"Validacao completa: {all(testes.values())}")

print("=" * 65)
