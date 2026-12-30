# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 21:47:29 2026

@author: rodgr
"""
# DEPENDENCIA_LINEAR_SKIP_3
import numpy as np

# Grupos de padroes linearmente dependentes
# Indices Python: 0 a 15

grupos = [
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15]
]

tol = 1.0e-10

resultados = []

print("=" * 65)
print("DEPENDENCIA LINEAR DOS PADROES SKIP-3")
print("=" * 65)

for k, grupo in enumerate(grupos):

    # Potenciais dos quatro padroes
    V_grupo = V[:, grupo]

    # Soma dos potenciais
    residuo = np.sum(V_grupo, axis=1)

    # Norma absoluta
    erro_absoluto = np.linalg.norm(residuo)

    # Norma de referencia
    norma_ref = np.linalg.norm(V_grupo, ord="fro")

    # Erro relativo
    erro_relativo = erro_absoluto / norma_ref

    # Validacao
    resultado = erro_relativo <= tol

    resultados.append(resultado)

    print(f"\nGrupo {k + 1}")
    print("Padroes:", np.array(grupo) + 1)
    print("Erro absoluto:", erro_absoluto)
    print("Erro relativo:", erro_relativo)
    print("Resultado:", resultado)

print("=" * 65)

# Posto numerico da matriz de potenciais
posto_V = np.linalg.matrix_rank(V)

print("Posto numerico de V:", posto_V)
print("Posto teorico esperado:", 12)
print("Posto correto:", posto_V == 12)

print("Validacao completa:",
      all(resultados) and posto_V == 12)

print("=" * 65)