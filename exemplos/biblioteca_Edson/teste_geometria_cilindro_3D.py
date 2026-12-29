# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 20:18:31 2026

@author: rodgr
"""

# -*- coding: utf-8 -*-

import numpy as np
import meshio

np.set_printoptions(
    precision=8,
    suppress=True
)

# ============================================================
# 1. Parametros geometricos de referencia
# ============================================================

R = 0.05

H = 0.10

Ne = 16

AlturaEletrodo = 0.02

AnguloEletrodo = np.deg2rad(10.0)

Volume_ref = np.pi * R**2 * H

AreaEletrodo_ref = (

    R

    * AnguloEletrodo

    * AlturaEletrodo
)

AreaTotal_ref = Ne * AreaEletrodo_ref

# Tolerancia geometrica inicial de 1%

tolerancia = 0.01

testes = {}

# ============================================================
# 2. Leitura da malha
# ============================================================

nome_msh = "cilindro_3D_16eletrodos.msh"

msh = meshio.read(nome_msh)

coordinates = msh.points

cells = msh.cells_dict

physical_data = msh.cell_data_dict["gmsh:physical"]

print("=" * 65)

print("VALIDACAO GEOMETRICA DO CILINDRO 3D")

print("Tipos de elementos:", list(cells.keys()))

print("Numero de nos:", len(coordinates))

print("\nGrupos fisicos:")

for nome, dados in msh.field_data.items():

    print(nome, ":", dados)

# ============================================================
# 3. Identificacao dos elementos
# ============================================================

tetra = cells["tetra"]

triangles = cells["triangle"]

vertices = cells["vertex"]

tetra_tags = physical_data["tetra"]

triangle_tags = physical_data["triangle"]

vertex_tags = physical_data["vertex"]

expected_tags = np.arange(5001, 5017)

print("\nNumero de tetraedros:", len(tetra))

print("Numero de triangulos:", len(triangles))

print("Grupos volumetricos:", np.unique(tetra_tags))

print("Grupos superficiais:", np.unique(triangle_tags))

print("Grupos pontuais:", np.unique(vertex_tags))

testes["Grupo volumetrico correto"] = (

    np.array_equal(

        np.unique(tetra_tags),

        np.array([1000])
    )
)

testes["Dezesseis grupos de eletrodos"] = (

    np.array_equal(

        np.unique(triangle_tags),

        expected_tags
    )
)

# ============================================================
# 4. Calculo dos volumes tetraedricos
# ============================================================

r = coordinates[tetra]

a = r[:, 1, :] - r[:, 0, :]

b = r[:, 2, :] - r[:, 0, :]

c = r[:, 3, :] - r[:, 0, :]

volumes = np.abs(

    np.einsum(

        'ij,ij->i',

        a,

        np.cross(b, c)
    )

) / 6.0

Volume_total = np.sum(volumes)

erro_volume = (

    abs(Volume_total - Volume_ref)

    / Volume_ref
)

testes["Volumes positivos"] = (

    np.all(volumes > 0)
)

testes["Volume total correto"] = (

    erro_volume <= tolerancia
)

print("\n" + "=" * 65)

print("VALIDACAO DO VOLUME")

print("Volume teorico:", Volume_ref)

print("Volume discretizado:", Volume_total)

print("Erro relativo (%):", 100 * erro_volume)

print("Volume minimo:", np.min(volumes))

print("Volume maximo:", np.max(volumes))

# ============================================================
# 5. Calculo das areas triangulares
# ============================================================

r = coordinates[triangles]

a = r[:, 1, :] - r[:, 0, :]

b = r[:, 2, :] - r[:, 0, :]

areas = 0.5 * np.linalg.norm(

    np.cross(a, b),

    axis=1
)

centroides = np.mean(

    r,

    axis=1
)

testes["Areas positivas"] = (

    np.all(areas > 0)
)

# ============================================================
# 6. Calculo das areas e centroides dos eletrodos
# ============================================================

ElectrodeAreas = np.zeros(Ne)

ElectrodeCentroids = np.zeros((Ne, 3))

ElectrodeAngles = np.zeros(Ne)

NumberOfTriangles = np.zeros(Ne, dtype=int)

print("\n" + "=" * 65)

print("VALIDACAO DOS ELETRODOS")

for k, tag in enumerate(expected_tags):

    mask = triangle_tags == tag

    if not np.any(mask):

        raise ValueError(

            f"Eletrodo {tag} sem triangulos."
        )

    areas_k = areas[mask]

    centroides_k = centroides[mask]

    NumberOfTriangles[k] = np.count_nonzero(mask)

    ElectrodeAreas[k] = np.sum(areas_k)

    ElectrodeCentroids[k] = (

        np.sum(

            areas_k[:, None] * centroides_k,

            axis=0

        )

        / ElectrodeAreas[k]
    )

    x = ElectrodeCentroids[k, 0]

    y = ElectrodeCentroids[k, 1]

    ElectrodeAngles[k] = (

        np.degrees(np.arctan2(y, x)) % 360
    )

    erro_area = (

        abs(ElectrodeAreas[k] - AreaEletrodo_ref)

        / AreaEletrodo_ref
    )

    print(

        f"Eletrodo {k+1:02d} | "

        f"Tag: {tag} | "

        f"Triangulos: {NumberOfTriangles[k]} | "

        f"Area: {ElectrodeAreas[k]:.8e} | "

        f"Angulo: {ElectrodeAngles[k]:.4f} | "

        f"Erro area (%): {100*erro_area:.6f}"
    )

# ============================================================
# 7. Validacao das areas
# ============================================================

erros_areas = (

    np.abs(ElectrodeAreas - AreaEletrodo_ref)

    / AreaEletrodo_ref
)

AreaTotal = np.sum(ElectrodeAreas)

erro_area_total = (

    abs(AreaTotal - AreaTotal_ref)

    / AreaTotal_ref
)

testes["Todos os eletrodos possuem triangulos"] = (

    np.all(NumberOfTriangles > 0)
)

testes["Areas individuais corretas"] = (

    np.all(erros_areas <= tolerancia)
)

testes["Area total correta"] = (

    erro_area_total <= tolerancia
)

print("\nArea teorica individual:", AreaEletrodo_ref)

print("Area total teorica:", AreaTotal_ref)

print("Area total discretizada:", AreaTotal)

print("Erro maximo das areas (%):", 100*np.max(erros_areas))

print("Erro da area total (%):", 100*erro_area_total)

# ============================================================
# 8. Validacao da numeracao angular
# ============================================================

angulos_ref = np.arange(Ne) * 360.0 / Ne

# Diferenca angular considerando a periodicidade

erros_angulares = (

    (ElectrodeAngles - angulos_ref + 180)

    % 360

    - 180
)

testes["Numeracao angular correta"] = (

    np.max(np.abs(erros_angulares)) <= 0.5
)

print("\nAngulos teoricos:")

print(angulos_ref)

print("\nAngulos calculados:")

print(ElectrodeAngles)

print(

    "Erro angular maximo (graus):",

    np.max(np.abs(erros_angulares))
)

# ============================================================
# 9. Validacao da altura dos eletrodos
# ============================================================

z_ref = H / 2

testes["Altura central dos eletrodos"] = (

    np.allclose(

        ElectrodeCentroids[:, 2],

        z_ref,

        rtol=0,

        atol=1e-4
    )
)

print("\nCentroides dos eletrodos:")

print(ElectrodeCentroids)

# ============================================================
# 10. Validacao do GND
# ============================================================

gnd_mask = vertex_tags == 10000

gnd_nodes = np.unique(

    vertices[gnd_mask].ravel()
)

testes["Um unico no GND"] = (

    gnd_nodes.size == 1
)

testes["GND na base inferior"] = (

    gnd_nodes.size == 1

    and np.allclose(

        coordinates[gnd_nodes[0]],

        [0.0, 0.0, 0.0],

        atol=1e-12,

        rtol=0
    )
)

testes["GND conectado ao dominio"] = (

    gnd_nodes.size == 1

    and np.any(tetra == gnd_nodes[0])
)

print("\nNo GND:", gnd_nodes)

print("Coordenadas GND:", coordinates[gnd_nodes])

# ============================================================
# 11. Validacao das dimensoes geometricas
# ============================================================

raios = np.linalg.norm(

    coordinates[:, :2],

    axis=1
)

testes["Raio externo correto"] = (

    np.isclose(

        np.max(raios),

        R,

        atol=1e-10,

        rtol=0
    )
)

testes["Altura do cilindro correta"] = (

    np.isclose(

        np.min(coordinates[:, 2]),

        0.0,

        atol=1e-10

    )

    and np.isclose(

        np.max(coordinates[:, 2]),

        H,

        atol=1e-10
    )
)

# ============================================================
# 12. Resultado final
# ============================================================

print("\n" + "=" * 65)

print("RESULTADO DA VALIDACAO GEOMETRICA")

for nome, resultado in testes.items():

    print(f"{nome}: {resultado}")

print("-" * 65)

print(

    "Testes aprovados:",

    sum(bool(v) for v in testes.values()),

    "/",

    len(testes)
)

print(

    "Validacao completa:",

    all(testes.values())
)

print("=" * 65)


# ============================================================
# 13. Visualizacao tridimensional dos eletrodos
# ============================================================

import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

fig = plt.figure(figsize=(9, 9))

ax = fig.add_subplot(111, projection='3d')

# ============================================================
# Superficies dos eletrodos
# ============================================================

for k, tag in enumerate(expected_tags):

    mask = triangle_tags == tag

    faces = coordinates[triangles[mask]]

    collection = Poly3DCollection(

        faces,

        facecolor='tab:blue',

        edgecolor='black',

        linewidth=0.3,

        alpha=0.8
    )

    ax.add_collection3d(collection)

    x, y, z = ElectrodeCentroids[k]

    ax.text(

        1.15*x,

        1.15*y,

        z,

        str(k+1),

        color='black',

        fontsize=10
    )

# ============================================================
# Representacao do cilindro
# ============================================================

theta = np.linspace(0, 2*np.pi, 100)

x = R * np.cos(theta)

y = R * np.sin(theta)

ax.plot(

    x,

    y,

    np.zeros_like(theta),

    color='tab:blue',

    alpha=0.5
)

ax.plot(

    x,

    y,

    H*np.ones_like(theta),

    color='tab:blue',

    alpha=0.5
)

for theta_k in np.linspace(

    0,

    2*np.pi,

    16,

    endpoint=False
):

    ax.plot(

        [R*np.cos(theta_k)]*2,

        [R*np.sin(theta_k)]*2,

        [0, H],

        color='gray',

        alpha=0.2
    )

# ============================================================
# Representacao do GND
# ============================================================

ax.scatter(

    0, 0, 0,

    color='red',

    s=40,

    label='GND'
)

# ============================================================
# Configuracao dos eixos
# ============================================================

ax.set_xlim(-1.3*R, 1.3*R)

ax.set_ylim(-1.3*R, 1.3*R)

ax.set_zlim(0, H)

ax.set_box_aspect((2.6*R, 2.6*R, H))

ax.set_xlabel('x (m)')

ax.set_ylabel('y (m)')

ax.set_zlabel('z (m)')

ax.set_title(

    'Phantom cilindrico 3D - 16 eletrodos'
)

ax.view_init(

    elev=25,

    azim=35
)

ax.legend()

plt.tight_layout()

plt.show()