# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 21:22:23 2026

@author: rodgr
"""
# ImplementacaoPythonTesteLinearidade
import numpy as np
from scipy.sparse.linalg import factorized

# Fatoracao da matriz global condicionada
Solver = factorized(KGlobalCondicionada.tocsc())

# Correntes originais: 1 mA
B1 = B.copy()

# Correntes duplicadas: 2 mA
B2 = 2.0 * B1

# Solucao para os 16 padroes originais
V1 = np.column_stack([
    Solver(B1[:, k])
    for k in range(B1.shape[1])
])

# Solucao para os 16 padroes duplicados
# Reutilizando a mesma fatoracao
V2 = np.column_stack([
    Solver(B2[:, k])
    for k in range(B2.shape[1])
])

# Solucao teorica esperada
V2_teorico = 2.0 * V1

# Erro absoluto
erro_absoluto = np.linalg.norm(
    V2 - V2_teorico, ord="fro"
)

# Erro relativo
erro_relativo = (
    erro_absoluto /
    np.linalg.norm(V2_teorico, ord="fro")
)

# Tolerancia numerica
tol = 1.0e-10

# Validacao
validacao = erro_relativo <= tol

print("Erro absoluto:", erro_absoluto)
print("Erro relativo:", erro_relativo)
print("Linearidade validada:", validacao)