# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 17:54:28 2026

@author: rodgr
"""

import numpy as np
import elements

np.set_printoptions(precision=8, suppress=True)

# ============================================================
# 1. Configuração dos parâmetros
# ============================================================

delta = 1e-6

tolerancia = 1e-8

# Ordem: Sxx, Sxy, Sxz, Syy, Syz, Szz

sigma = np.array([
    3.0, 0.5, 0.4, 2.0, 0.3, 1.0
], dtype=float)

componentes = [
    "Sxx", "Sxy", "Sxz",
    "Syy", "Syz", "Szz"
]

# ============================================================
# 2. Coordenadas dos tetraedros
# ============================================================

coordinates_unitario = np.array([
    [0.0, 0.0, 0.0],  # noh_l
    [1.0, 0.0, 0.0],  # noh_m
    [0.0, 1.0, 0.0],  # noh_n
    [0.0, 0.0, 1.0]   # noh_p
])

coordinates_irregular = np.array([
    [0.1, 0.2, 0.3],  # noh_l
    [1.2, 0.1, 0.4],  # noh_m
    [0.3, 1.4, 0.2],  # noh_n
    [0.4, 0.3, 1.5]   # noh_p
])

# ============================================================
# 3. Função para calcular a matriz de rigidez diretamente
# ============================================================

def CalcKDireta(elem, sigma):

    Sxx, Sxy, Sxz, Syy, Syz, Szz = sigma

    SigmaTensor = np.array([
        [Sxx, Sxy, Sxz],
        [Sxy, Syy, Syz],
        [Sxz, Syz, Szz]
    ], dtype=float)

    K_direta = elem.Volume * (
        elem.B.T @ SigmaTensor @ elem.B
    )

    return K_direta

# ============================================================
# 4. Função para validação das derivadas
# ============================================================

def TesteDerivadas(coordinates, nome_tetraedro):

    print("\n" + "=" * 65)
    print(nome_tetraedro)
    print("=" * 65)

    # Criação do elemento tetraédrico

    elem = elements.LinearTetrahedronAnisotropic()

    elem.Coordinates = coordinates

    elem.Topology = np.array([0, 1, 2, 3])

    elem.CalcCentroid()

    elem.CalcKgeo()

    elem.SetSigmaTensor(sigma)

    print("\nVolume:")
    print(elem.Volume)

    print("\nCentroide:")
    print(elem.Centroid)

    print("\nMatriz B:")
    print(elem.B)

    print("\nTensor de condutividade:")
    print(elem.SigmaTensor)

    # Matrizes de derivadas analíticas

    derivadas_analiticas = [
        elem.Kxx,
        elem.Kxy,
        elem.Kxz,
        elem.Kyy,
        elem.Kyz,
        elem.Kzz
    ]

    erros_absolutos = np.zeros(6)

    erros_relativos = np.zeros(6)

    resultados = np.zeros(6, dtype=bool)

    # ========================================================
    # 5. Perturbação individual das componentes
    # ========================================================

    for q in range(6):

        sigma_mais = sigma.copy()

        sigma_menos = sigma.copy()

        sigma_mais[q] += delta

        sigma_menos[q] -= delta

        # Matrizes de rigidez perturbadas

        K_mais = CalcKDireta(elem, sigma_mais)

        K_menos = CalcKDireta(elem, sigma_menos)

        # Derivada por diferenças finitas centrais

        D_numerica = (
            K_mais - K_menos
        ) / (2.0 * delta)

        # Derivada analítica

        D_analitica = derivadas_analiticas[q]

        # Diferença entre as derivadas

        diferenca = D_numerica - D_analitica

        # Erro absoluto de Frobenius

        erro_absoluto = np.linalg.norm(
            diferenca, ord='fro'
        )

        # Erro relativo de Frobenius

        erro_relativo = erro_absoluto / np.linalg.norm(
            D_analitica, ord='fro'
        )

        erros_absolutos[q] = erro_absoluto

        erros_relativos[q] = erro_relativo

        # Critério de aprovação

        aprovado = erro_relativo <= tolerancia

        resultados[q] = aprovado

        # ====================================================
        # 6. Apresentação dos resultados individuais
        # ====================================================

        print("\n" + "-" * 65)

        print(f"Derivada em relação a {componentes[q]}")

        print("\nDerivada analítica:")
        print(D_analitica)

        print("\nDerivada numérica:")
        print(D_numerica)

        print("\nDiferença:")
        print(diferenca)

        print(f"\nErro absoluto: {erro_absoluto:.6e}")

        print(f"Erro relativo: {erro_relativo:.6e}")

        print(f"Aprovado: {aprovado}")

    # ========================================================
    # 7. Resumo dos resultados
    # ========================================================

    print("\n" + "=" * 65)

    print("RESUMO DOS RESULTADOS")

    print("=" * 65)

    print(
        f"{'Componente':<12}"
        f"{'Erro absoluto':>18}"
        f"{'Erro relativo':>18}"
        f"{'Aprovado':>12}"
    )

    for q in range(6):

        print(
            f"{componentes[q]:<12}"
            f"{erros_absolutos[q]:>18.6e}"
            f"{erros_relativos[q]:>18.6e}"
            f"{str(resultados[q]):>12}"
        )

    print("\nMaior erro absoluto:")
    print(np.max(erros_absolutos))

    print("\nMaior erro relativo:")
    print(np.max(erros_relativos))

    print("\nTodas as derivadas aprovadas:")
    print(np.all(resultados))

    return np.all(resultados)

# ============================================================
# 8. Execução dos testes
# ============================================================

resultado_unitario = TesteDerivadas(
    coordinates_unitario,
    "TESTE 1 - TETRAEDRO UNITARIO"
)

resultado_irregular = TesteDerivadas(
    coordinates_irregular,
    "TESTE 2 - TETRAEDRO IRREGULAR"
)

# ============================================================
# 9. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO FINAL DA VALIDACAO")

print("=" * 65)

print("Tetraedro unitario:", resultado_unitario)

print("Tetraedro irregular:", resultado_irregular)

print(
    "Validacao completa:",
    resultado_unitario and resultado_irregular
)