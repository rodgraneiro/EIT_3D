# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 22:41:19 2026

@author: rodgr
"""


import numpy as np
import matplotlib.pyplot as plt


def PlotPotenciaisEletrodos(
    V_FEM,
    padrao=1,
    SkipPattern=3
):

    """
    Visualiza os potenciais eletricos dos eletrodos
    para um determinado padrao de injecao.

    Os potenciais de entrada devem estar em volts.
    """

    V_FEM = np.asarray(V_FEM, dtype=float)

    Nel, Npatterns = V_FEM.shape

    if not 1 <= padrao <= Npatterns:

        raise ValueError(
            "Padrao de injecao invalido."
        )

    if not 0 <= SkipPattern <= Nel - 2:

        raise ValueError(
            "SkipPattern invalido."
        )

    # Indice Python do padrao
    p = padrao - 1

    # Eletrodos de injecao e retorno
    injecao = p % Nel

    retorno = (
        injecao + SkipPattern + 1
    ) % Nel

    # Numeracao dos eletrodos
    eletrodos = np.arange(1, Nel + 1)

    # Conversao de V para mV
    potenciais = 1000.0 * V_FEM[:, p]

    # =====================================================
    # Grafico
    # =====================================================

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        eletrodos,
        potenciais,
        "o-",
        label="Potenciais FEM"
    )

    ax.scatter(
        injecao + 1,
        potenciais[injecao],
        color="red",
        s=100,
        zorder=5,
        label="Injecao"
    )

    ax.scatter(
        retorno + 1,
        potenciais[retorno],
        color="blue",
        s=100,
        zorder=5,
        label="Retorno"
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_xlabel("Eletrodo")
    ax.set_ylabel("Potencial eletrico (mV)")

    ax.set_title(
        f"Potenciais nos eletrodos - Padrao {padrao}"
        f" - Skip-{SkipPattern}"
    )

    ax.set_xticks(eletrodos)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    plt.show()



def PlotMatrizPotenciaisEletrodos(V_FEM):

    """
    Visualiza a matriz completa de potenciais
    eletricos dos eletrodos em milivolts.
    """

    V_FEM = np.asarray(V_FEM, dtype=float)

    Nel, Npatterns = V_FEM.shape

    V_mV = 1000.0 * V_FEM

    vmax = np.max(np.abs(V_mV))

    if vmax == 0:

        vmax = 1.0

    fig, ax = plt.subplots(figsize=(9, 8))

    im = ax.imshow(
        V_mV,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
        aspect="auto"
    )

    ax.set_xticks(np.arange(Npatterns))
    ax.set_yticks(np.arange(Nel))

    ax.set_xticklabels(
        np.arange(1, Npatterns + 1)
    )

    ax.set_yticklabels(
        np.arange(1, Nel + 1)
    )

    ax.set_xlabel("Padrao de injecao")
    ax.set_ylabel("Eletrodo")

    ax.set_title(
        "Matriz de potenciais eletricos - FEM 3D"
    )

    cbar = fig.colorbar(im, ax=ax)

    cbar.set_label("Potencial eletrico (mV)")

    fig.tight_layout()

    plt.show()



def CriarMalhaPyVista(mymesh, V_nos, padrao=1):

    """
    Converte a malha tetraedrica FEM em uma
    UnstructuredGrid do PyVista.
    """

    import pyvista as pv

    V_nos = np.asarray(V_nos, dtype=float)

    Nn = mymesh.NumberOfPhysicalNodes

    if V_nos.ndim != 2 or V_nos.shape[0] != Nn:

        raise ValueError(
            "Dimensao incorreta de V_nos."
        )

    if not 1 <= padrao <= V_nos.shape[1]:

        raise ValueError(
            "Padrao de injecao invalido."
        )

    # Coordenadas dos nos fisicos
    points = np.asarray(
        mymesh.Coordinates[:Nn, :3],
        dtype=float
    )

    # Topologia dos tetraedros
    topology = np.asarray(
        mymesh.msh_topology,
        dtype=np.int64
    )

    Ne = topology.shape[0]

    # Formato de conectividade VTK:
    # [4, no1, no2, no3, no4]
    cells = np.column_stack(
        (
            np.full(Ne, 4, dtype=np.int64),
            topology
        )
    ).ravel()

    # Tipo de elemento tetraedrico VTK
    celltypes = np.full(
        Ne,
        pv.CellType.TETRA,
        dtype=np.uint8
    )

    # Criacao da malha
    grid = pv.UnstructuredGrid(
        cells,
        celltypes,
        points
    )

    # Potenciais em milivolts
    grid.point_data["Potencial (mV)"] = (
        1000.0 * V_nos[:, padrao - 1]
    )

    # Grupos fisicos dos tetraedros
    grid.cell_data["Grupo fisico"] = (
        mymesh.msh_physical_groups.copy()
    )

    return grid


def PlotPotencial3D(
    mymesh,
    V_nos,
    padrao=1,
    mostrar_malha=False
):

    import pyvista as pv

    grid = CriarMalhaPyVista(
        mymesh,
        V_nos,
        padrao
    )

    plotter = pv.Plotter()

    plotter.add_mesh(
        grid,
        scalars="Potencial (mV)",
        cmap="RdBu_r",
        show_edges=mostrar_malha,
        scalar_bar_args={
            "title": "Potencial (mV)"
        }
    )

    plotter.add_text(
        f"Potencial eletrico 3D - Padrao {padrao}",
        font_size=12
    )

    plotter.add_axes()

    plotter.show_bounds(
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z (m)"
    )

    plotter.view_isometric()

    plotter.show()



def PlotCortesPotencial3D(
    mymesh,
    V_nos,
    padrao=1
):

    import pyvista as pv

    grid = CriarMalhaPyVista(
        mymesh,
        V_nos,
        padrao
    )

    centro = grid.center

    # Corte transversal XY
    corte_xy = grid.slice(
        normal=(0, 0, 1),
        origin=centro
    )

    # Corte longitudinal XZ
    corte_xz = grid.slice(
        normal=(0, 1, 0),
        origin=centro
    )

    # Corte longitudinal YZ
    corte_yz = grid.slice(
        normal=(1, 0, 0),
        origin=centro
    )

    # Escala de cores comum aos tres cortes
    valores = grid.point_data["Potencial (mV)"]

    vmax = np.max(np.abs(valores))

    if vmax == 0:

        vmax = 1.0

    clim = (-vmax, vmax)

    plotter = pv.Plotter(
        shape=(1, 3),
        window_size=(1400, 500)
    )

    cortes = [
        (corte_xy, "Corte XY", "xy"),
        (corte_xz, "Corte XZ", "xz"),
        (corte_yz, "Corte YZ", "yz")
    ]

    for k, (corte, titulo, vista) in enumerate(cortes):

        plotter.subplot(0, k)

        plotter.add_mesh(
            corte,
            scalars="Potencial (mV)",
            cmap="RdBu_r",
            clim=clim,
            show_edges=False,
            scalar_bar_args={
                "title": "Potencial (mV)"
            }
        )

        plotter.add_text(
            f"{titulo} - Padrao {padrao}",
            font_size=11
        )

        plotter.add_axes()

        if vista == "xy":

            plotter.view_xy()

        elif vista == "xz":

            plotter.view_xz()

        else:

            plotter.view_yz()

        plotter.enable_parallel_projection()

    plotter.show()



































