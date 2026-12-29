# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 17:41:02 2026

@author: rodgr
"""

import numpy as np
import elements

np.set_printoptions(precision=8, suppress=True)

# ============================================================
# 1. Geometria do tetraedro
# ============================================================

coordinates = np.array([
    [0.0, 0.0, 0.0],  # noh_l
    [1.0, 0.0, 0.0],  # noh_m
    [0.0, 1.0, 0.0],  # noh_n
    [0.0, 0.0, 1.0]   # noh_p
])

elem = elements.LinearTetrahedronAnisotropic()

elem.Coordinates = coordinates

elem.Topology = np.array([0, 1, 2, 3])

elem.CalcCentroid()

elem.CalcKgeo()

# ============================================================
# 2. Tensor de condutividade elétrica anisotrópico
# ============================================================

# Ordem: Sxx, Sxy, Sxz, Syy, Syz, Szz

sigma = np.array([
    3.0, 0.5, 0.4, 2.0, 0.3, 1.0
])

elem.SetSigmaTensor(sigma)

# ============================================================
# 3. Formulação matricial direta
# ============================================================

K_direta = elem.Volume * (
    elem.B.T @ elem.SigmaTensor @ elem.B
)

# ============================================================
# 4. Formulação por decomposição anisotrópica
# ============================================================

K_decomp = elem.KGeo.copy()

# ============================================================
# 5. Comparação entre as formulações
# ============================================================

diferenca = K_direta - K_decomp

erro_Frobenius = np.linalg.norm(
    diferenca, ord='fro'
)

erro_relativo = erro_Frobenius / np.linalg.norm(
    K_direta, ord='fro'
)

# ============================================================
# 6. Autovalores
# ============================================================

autovalores_sigma = np.linalg.eigvalsh(
    elem.SigmaTensor
)

autovalores_K = np.linalg.eigvalsh(K_decomp)

# ============================================================
# 7. Apresentação dos resultados
# ============================================================

print("\nVolume:")
print(elem.Volume)

print("\nCentroide:")
print(elem.Centroid)

print("\nMatriz B:")
print(elem.B)

print("\nTensor de condutividade:")
print(elem.SigmaTensor)

print("\nDeterminante do tensor:")
print(np.linalg.det(elem.SigmaTensor))

print("\nAutovalores do tensor:")
print(autovalores_sigma)

print("\nMatriz de rigidez - formulação direta:")
print(K_direta)

print("\nMatriz de rigidez - decomposição:")
print(K_decomp)

print("\nDiferença entre as matrizes:")
print(diferenca)

print("\nErro de Frobenius:")
print(erro_Frobenius)

print("\nErro relativo:")
print(erro_relativo)

print("\nSoma das linhas:")
print(np.sum(K_decomp, axis=1))

print("\nAutovalores da matriz de rigidez:")
print(autovalores_K)

# ============================================================
# 8. Validação
# ============================================================

print("\nTensor positivo definido:")
print(np.all(autovalores_sigma > 0))

print("\nMatriz de rigidez simétrica:")
print(np.allclose(K_decomp, K_decomp.T))

print("\nSoma das linhas aproximadamente nula:")
print(np.allclose(np.sum(K_decomp, axis=1), 0.0))

print("\nMatriz de rigidez positiva semidefinida:")
print(np.all(autovalores_K >= -1e-12))

print("\nEquivalência entre as formulações:")
print(np.allclose(
    K_direta, K_decomp,
    rtol=1e-12, atol=1e-12
))