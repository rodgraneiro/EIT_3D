# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 20:22:09 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import mesh

# ============================================================
# 1. Arquivo de malha
# ============================================================

nome_msh = "cubo_teste_3D_V2.msh"

# ============================================================
# 2. Instanciacao da classe
# ============================================================

mymesh = mesh.HuaElectrodes3DAnisotropic(
    NumberOfEletrodes=16,
    nome_msh=nome_msh
)

# ============================================================
# 3. Leitura da malha
# ============================================================

mymesh.ReadMesh()

# ============================================================
# 4. Validacao dos resultados
# ============================================================

testes = {

    "Dimensao 3D":
        mymesh.dim == 3,

    "Elementos tetraedricos":
        mymesh.element_type == 'tetra',

    "Existencia de nos fisicos":
        mymesh.NumberOfPhysicalNodes > 0,

    "Existencia de tetraedros":
        mymesh.NumberOfPhysicalElements > 0,

    "Dimensao das coordenadas":
        mymesh.Coordinates.shape == (
            mymesh.NumberOfPhysicalNodes, 3
        ),

    "Dimensao da topologia":
        mymesh.msh_topology.shape == (
            mymesh.NumberOfPhysicalElements, 4
        ),

    "Dimensao dos grupos fisicos":
        mymesh.msh_physical_groups.shape == (
            mymesh.NumberOfPhysicalElements,
        ),

    "Grupo fisico background":
        1000 in mymesh.physical_tags,

    "Ausencia de nos virtuais":
        mymesh.NumberOfVirtualNodes == 0,

    "Ausencia de elementos superficiais instanciados":
        mymesh.NumberOfElectrodeElements == 0,

    "Quantidade total de nos":
        mymesh.NumberOfNodes ==
        mymesh.NumberOfPhysicalNodes,

    "Quantidade total de elementos":
        mymesh.NumberOfElements ==
        mymesh.NumberOfPhysicalElements
}

# ============================================================
# 5. Verificacao das dimensoes geometricas do cubo
# ============================================================

coordenadas_minimas = np.min(
    mymesh.Coordinates,
    axis=0
)

coordenadas_maximas = np.max(
    mymesh.Coordinates,
    axis=0
)

dimensoes = (
    coordenadas_maximas -
    coordenadas_minimas
)

testes["Dimensoes geometricas do cubo"] = np.allclose(
    dimensoes,
    [0.1, 0.1, 0.1],
    rtol=1e-12,
    atol=1e-12
)

print("\nDimensoes geometricas do cubo:")

print(dimensoes)

# ============================================================
# 6. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO - READMESH PARTE 1")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

print("-" * 65)

print("Validacao completa:", all(testes.values()))

print("=" * 65)