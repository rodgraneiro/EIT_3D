# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 21:00:29 2026

@author: rodgr
"""

import numpy as np
import matplotlib.pyplot as plt


def ValidarSolucao3D(
        problema,
        gnd_node=0,
        tol=1.0e-10):

    # =========================================================
    # 1. Matrizes do problema direto
    # =========================================================

    V = problema.V

    K = problema.KGlobal

    B = problema.vetor_corrente_cond_contorno

    # =========================================================
    # 2. Residuos
    # =========================================================

    R = K @ V - B

    erro_residuo = (
        np.linalg.norm(R, ord="fro") /
        np.linalg.norm(B, ord="fro")
    )

    residuos_individuais = (
        np.linalg.norm(R, axis=0) /
        np.linalg.norm(B, axis=0)
    )

    # =========================================================
    # 3. Reciprocidade eletrica
    # =========================================================

    M = B.T @ V

    erro_reciprocidade = (
        np.linalg.norm(M - M.T, ord="fro") /
        np.linalg.norm(M, ord="fro")
    )

    # =========================================================
    # 4. Linearidade
    # =========================================================

    fatoracoes_antes = (
        problema.NumberOfFactorizations
    )

    V_duplo = np.column_stack([

        problema.Solver(2.0 * B[:, p])

        for p in range(B.shape[1])

    ])

    erro_linearidade = (
        np.linalg.norm(
            V_duplo - 2.0 * V,
            ord="fro"
        ) /
        np.linalg.norm(
            2.0 * V,
            ord="fro"
        )
    )

    # =========================================================
    # 5. Inversao da corrente
    # =========================================================

    V_negativo = np.column_stack([

        problema.Solver(-B[:, p])

        for p in range(B.shape[1])

    ])

    erro_inversao = (
        np.linalg.norm(
            V_negativo + V,
            ord="fro"
        ) /
        np.linalg.norm(
            V,
            ord="fro"
        )
    )

    # =========================================================
    # 6. Dependencia linear do Skip-3
    # =========================================================

    erros_skip = []

    for k in range(4):

        indices = [
            k,
            k + 4,
            k + 8,
            k + 12
        ]

        soma_potenciais = np.sum(
            V[:, indices],
            axis=1
        )

        denominador = np.sum(
            np.linalg.norm(
                V[:, indices],
                axis=0
            )
        )

        erro = (
            np.linalg.norm(soma_potenciais) /
            denominador
        )

        erros_skip.append(erro)

    erros_skip = np.asarray(erros_skip)

    # =========================================================
    # 7. Posto numerico
    # =========================================================

    posto_B = np.linalg.matrix_rank(
        B,
        tol=tol * np.linalg.norm(B, ord=2)
    )

    posto_V = np.linalg.matrix_rank(
        V,
        tol=tol * np.linalg.norm(V, ord=2)
    )

    # =========================================================
    # 8. Potencias eletricas
    # =========================================================

    potencias = np.sum(
        V * B,
        axis=0
    )

    # =========================================================
    # 9. Apresentacao dos resultados
    # =========================================================

    print("=" * 65)

    print("VALIDACAO DA SOLUCAO DIRETA 3D")

    print(
        "Dimensao de V:",
        V.shape
    )

    print(
        "Erro relativo do residuo:",
        erro_residuo
    )

    print(
        "Maior residuo individual:",
        np.max(residuos_individuais)
    )

    print(
        "Erro de reciprocidade:",
        erro_reciprocidade
    )

    print(
        "Erro de linearidade:",
        erro_linearidade
    )

    print(
        "Erro de inversao:",
        erro_inversao
    )

    print(
        "Erros de dependencia Skip-3:",
        erros_skip
    )

    print(
        "Posto da matriz de correntes:",
        posto_B
    )

    print(
        "Posto da matriz de potenciais:",
        posto_V
    )

    print(
        "Potenciais no GND:",
        V[gnd_node, :]
    )

    print(
        "Potencias eletricas (W):",
        potencias
    )

    # =========================================================
    # 10. Testes
    # =========================================================

    testes = {

        "Dimensao dos potenciais":
            V.shape == (6416, 16),

        "Numero de potenciais":
            V.size == 102656,

        "Potenciais finitos":
            np.all(np.isfinite(V)),

        "Potenciais nao nulos":
            np.linalg.norm(V) > 0.0,

        "Potencial GND nulo":
            np.allclose(
                V[gnd_node, :],
                0.0,
                atol=tol,
                rtol=0.0
            ),

        "Residuo global aceitavel":
            erro_residuo <= tol,

        "Residuos individuais aceitaveis":
            np.all(
                residuos_individuais <= tol
            ),

        "Reciprocidade eletrica":
            erro_reciprocidade <= tol,

        "Linearidade da solucao":
            erro_linearidade <= tol,

        "Inversao da corrente":
            erro_inversao <= tol,

        "Dependencia linear - Grupo 1":
            erros_skip[0] <= tol,

        "Dependencia linear - Grupo 2":
            erros_skip[1] <= tol,

        "Dependencia linear - Grupo 3":
            erros_skip[2] <= tol,

        "Dependencia linear - Grupo 4":
            erros_skip[3] <= tol,

        "Posto correto das correntes":
            posto_B == 12,

        "Posto correto dos potenciais":
            posto_V == 12,

        "Potencias eletricas positivas":
            np.all(potencias > 0.0),

        "Reutilizacao da fatoracao":
            problema.NumberOfFactorizations
            == fatoracoes_antes

    }

    print("=" * 65)

    print("RESULTADO DA VALIDACAO - ETAPA 12.4")

    for nome, resultado in testes.items():

        print(f"{nome}: {resultado}")

    aprovados = sum(
        bool(resultado)
        for resultado in testes.values()
    )

    print("-" * 65)

    print(
        f"Testes aprovados: "
        f"{aprovados} / {len(testes)}"
    )

    print(
        "Validacao completa:",
        all(testes.values())
    )

    print("=" * 65)

    # =========================================================
    # 11. Grafico dos residuos individuais
    # =========================================================

    padroes = np.arange(1, B.shape[1] + 1)

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.semilogy(
        padroes,
        np.maximum(
            residuos_individuais,
            np.finfo(float).tiny
        ),
        "o-",
        label="Residuo relativo"
    )

    ax.axhline(
        tol,
        color="red",
        linestyle="--",
        label="Tolerancia"
    )

    ax.set_xlabel("Padrao de injecao")

    ax.set_ylabel("Residuo relativo")

    ax.set_title(
        "Residuos dos sistemas lineares 3D"
    )

    ax.set_xticks(padroes)

    ax.grid(True, which="both", alpha=0.3)

    ax.legend()

    plt.tight_layout()

    # =========================================================
    # 12. Matriz de reciprocidade
    # =========================================================

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    im = ax.imshow(
        M * 1.0e6,
        cmap="coolwarm"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Potencia mutua (uW)"
    )

    ax.set_title(
        "Matriz de reciprocidade eletrica"
    )

    ax.set_xlabel("Padrao de injecao")

    ax.set_ylabel("Padrao de injecao")

    ax.set_xticks(np.arange(16))

    ax.set_yticks(np.arange(16))

    ax.set_xticklabels(padroes)

    ax.set_yticklabels(padroes)

    plt.tight_layout()

    # =========================================================
    # 13. Valores singulares
    # =========================================================

    valores_singulares = np.linalg.svd(
        V,
        compute_uv=False
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.semilogy(
        padroes,
        np.maximum(
            valores_singulares,
            np.finfo(float).tiny
        ),
        "o-"
    )

    ax.axhline(
        tol * valores_singulares[0],
        color="red",
        linestyle="--",
        label="Tolerancia do posto"
    )

    ax.set_title(
        "Valores singulares da matriz de potenciais"
    )

    ax.set_xlabel("Indice")

    ax.set_ylabel("Valor singular (V)")

    ax.set_xticks(padroes)

    ax.grid(True, which="both", alpha=0.3)

    ax.legend()

    plt.tight_layout()

    plt.show()

    return testes



















