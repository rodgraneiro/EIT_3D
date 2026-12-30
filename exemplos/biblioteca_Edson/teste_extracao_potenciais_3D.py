# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 22:50:26 2026

@author: rodgr
"""


import numpy as np

from visualizacao_potenciais_3D import CriarMalhaPyVista


def ValidarExtracaoPotenciais3D(
    problema,
    tol=1.0e-10
):

    # =====================================================
    # 1. Extracao dos potenciais
    # =====================================================

    V_nos, V_FEM = problema.ExtractPotentials()

    V = problema.V

    mymesh = problema.mymesh

    Nn = mymesh.NumberOfPhysicalNodes
    Nel = mymesh.NumberOfElectrodes
    Ntotal = mymesh.NumberOfNodes

    Npatterns = V.shape[1]

    gnd = mymesh.GndNode

    # =====================================================
    # 2. Reconstrucao da matriz original
    # =====================================================

    V_reconstruida = np.vstack(
        (V_nos, V_FEM)
    )

    erro_abs = np.linalg.norm(
        V_reconstruida - V
    )

    erro_rel = erro_abs / max(
        np.linalg.norm(V),
        np.finfo(float).tiny
    )

    # =====================================================
    # 3. Validacao da malha PyVista
    # =====================================================

    grid = CriarMalhaPyVista(
        mymesh,
        V_nos,
        padrao=1
    )

    # =====================================================
    # 4. Testes
    # =====================================================

    testes = {

        "Dimensao da matriz global":
            V.shape == (Ntotal, Npatterns),

        "Dimensao dos potenciais fisicos":
            V_nos.shape == (Nn, Npatterns),

        "Dimensao dos potenciais dos eletrodos":
            V_FEM.shape == (Nel, Npatterns),

        "Dezesseis padroes de injecao":
            Npatterns == 16,

        "Dezesseis eletrodos":
            Nel == 16,

        "Potenciais fisicos finitos":
            np.all(np.isfinite(V_nos)),

        "Potenciais dos eletrodos finitos":
            np.all(np.isfinite(V_FEM)),

        "Extracao correta dos nos fisicos":
            np.array_equal(V_nos, V[:Nn, :]),

        "Extracao correta dos nos virtuais":
            np.array_equal(
                V_FEM,
                V[mymesh.ElectrodeNodes, :]
            ),

        "Reconstrucao da matriz original":
            erro_rel <= tol,

        "Potencial GND nulo":
            np.allclose(
                V_nos[gnd, :],
                0.0,
                rtol=0.0,
                atol=tol
            ),

        "Independencia dos potenciais fisicos":
            not np.shares_memory(V_nos, V),

        "Independencia dos potenciais virtuais":
            not np.shares_memory(V_FEM, V),

        "Numero de pontos PyVista":
            grid.n_points == Nn,

        "Numero de tetraedros PyVista":
            grid.n_cells ==
            mymesh.NumberOfPhysicalElements,

        "Celulas tetraedricas":
            np.all(grid.celltypes == 10),

        "Potenciais nodais PyVista":
            np.array_equal(
                grid.point_data["Potencial (mV)"],
                1000.0 * V_nos[:, 0]
            ),

        "Coordenadas PyVista corretas":
            np.array_equal(
                grid.points,
                mymesh.Coordinates[:Nn, :3]
            ),

        "Grupos fisicos preservados":
            np.array_equal(
                grid.cell_data["Grupo fisico"],
                mymesh.msh_physical_groups
            )
    }

    # =====================================================
    # 5. Apresentacao dos resultados
    # =====================================================

    print("=" * 65)
    print("POTENCIAIS DOS ELETRODOS (mV)")
    print("=" * 65)

    with np.printoptions(
        precision=6,
        suppress=True,
        linewidth=180
    ):

        print(1000.0 * V_FEM)

    print("=" * 65)
    print("VALIDACAO DA EXTRACAO")
    print("=" * 65)

    print("Erro absoluto:", erro_abs)
    print("Erro relativo:", erro_rel)

    print("Pontos PyVista:", grid.n_points)
    print("Celulas PyVista:", grid.n_cells)

    print("=" * 65)
    print("RESULTADO DA VALIDACAO - ETAPA 12.5")
    print("=" * 65)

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

    return testes
