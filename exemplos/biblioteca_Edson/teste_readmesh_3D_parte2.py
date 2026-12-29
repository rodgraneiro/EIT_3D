# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 21:09:36 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import mesh

# ============================================================
# 1. Arquivo de malha
# ============================================================

nome_msh = "cubo_teste_3D_eletrodos.msh"

# ============================================================
# 2. Instanciacao da classe
# ============================================================

mymesh = mesh.HuaElectrodes3DAnisotropic(
    NumberOfEletrodes=2,
    nome_msh=nome_msh
)

# ============================================================
# 3. Leitura da malha
# ============================================================

mymesh.ReadMesh()

# ============================================================
# 4. Valores teoricos
# ============================================================

areas_ref = np.array([
    0.01,
    0.01
])

centroides_ref = np.array([
    [0.0, 0.05, 0.05],
    [0.1, 0.05, 0.05]
])

gnd_ref = np.array([
    0.0, 0.0, 0.0
])

tolerancia = 1e-10

# ============================================================
# 5. Validacao dos resultados
# ============================================================

testes = {

    "Dimensao 3D":
        mymesh.dim == 3,

    "Grupo fisico background":
        1000 in mymesh.physical_tags,

    "Numero de eletrodos":
        mymesh.NumberOfElectrodes == 2,

    "Grupos fisicos dos eletrodos":
        np.array_equal(
            mymesh.electrode_physical_tags,
            [5001, 5002]
        ),

    "Existencia de triangulos superficiais":
        mymesh.NumberOfElectrodeElements > 0,

    "Numero de nos virtuais":
        mymesh.NumberOfVirtualNodes == 2,

    "Quantidade total de nos":
        mymesh.NumberOfNodes ==
        mymesh.NumberOfPhysicalNodes + 2,

    "Quantidade total de elementos":
        mymesh.NumberOfElements ==
        mymesh.NumberOfPhysicalElements
        + mymesh.NumberOfElectrodeElements,

    "Dimensao das coordenadas":
        mymesh.Coordinates.shape == (
            mymesh.NumberOfNodes, 3
        ),

    "Dimensao da topologia volumetrica":
        mymesh.msh_topology.shape == (
            mymesh.NumberOfPhysicalElements, 4
        ),

    "Dimensao da topologia superficial":
        mymesh.electrodes_topology.shape == (
            mymesh.NumberOfElectrodeElements, 4
        ),

    "Indices dos nos virtuais":
        np.array_equal(
            mymesh.ElectrodeNodes,
            [
                mymesh.NumberOfPhysicalNodes,
                mymesh.NumberOfPhysicalNodes + 1
            ]
        ),

    "Areas dos eletrodos":
        np.allclose(
            mymesh.ElectrodeAreas,
            areas_ref,
            rtol=tolerancia,
            atol=tolerancia
        ),

    "Centroides dos eletrodos":
        np.allclose(
            mymesh.VirtualNodeCoordinates,
            centroides_ref,
            rtol=tolerancia,
            atol=tolerancia
        ),

    "Coordenadas do GND":
        np.allclose(
            mymesh.Coordinates[mymesh.GNDNode],
            gnd_ref,
            rtol=0,
            atol=tolerancia
        ),

    "Nos volumetricos exclusivamente fisicos":
        np.all(
            mymesh.msh_topology
            < mymesh.NumberOfPhysicalNodes
        ),

    "Tres primeiros nos superficiais fisicos":
        np.all(
            mymesh.electrodes_topology[:, :3]
            < mymesh.NumberOfPhysicalNodes
        ),

    "Ultimo no superficial virtual":
        np.all(
            np.isin(
                mymesh.electrodes_topology[:, 3],
                mymesh.ElectrodeNodes
            )
        )
}

# ============================================================
# 6. Validacao individual dos eletrodos
# ============================================================

for tag in [5001, 5002]:

    mask = (
        mymesh.electrode_physical_groups == tag
    )

    virtual_nodes = (
        mymesh.electrodes_topology[mask, 3]
    )

    expected_node = (
        mymesh.ElectrodeTagToNode[tag]
    )

    testes[f"Associacao do eletrodo {tag}"] = (
        virtual_nodes.size > 0
        and np.all(
            virtual_nodes == expected_node
        )
    )

# ============================================================
# 7. Resultados geometricos
# ============================================================

print("\nAREAS DOS ELETRODOS")

print("Referencia:", areas_ref)

print("Calculado:", mymesh.ElectrodeAreas)

print("\nCENTROIDES DOS ELETRODOS")

print("Referencia:")

print(centroides_ref)

print("Calculado:")

print(mymesh.VirtualNodeCoordinates)

# ============================================================
# 8. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO - READMESH PARTE 2")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

print("-" * 65)

print("Testes aprovados:",
      sum(bool(v) for v in testes.values()),
      "/",
      len(testes))

print("Validacao completa:", all(testes.values()))

print("=" * 65)