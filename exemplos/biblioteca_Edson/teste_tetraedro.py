# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 13:27:22 2026

@author: rodgr
"""

import numpy as np
import elements

coordinates = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])

elem = elements.LinearTetrahedronAnisotropic()

elem.Coordinates = coordinates

elem.Topology = np.array([0, 1, 2, 3])

elem.CalcCentroid()

elem.CalcKgeo()

# Tensor isotrópico unitário
sigma = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
#sigma = [3.0, 0.5, 0.4, 2.0, 0.3, 1.0]


elem.SetSigmaTensor(sigma)

print("Volume:")
print(elem.Volume)

print("\nCentroide:")
print(elem.Centroid)

print("\nMatriz B:")
print(elem.B)

print("\nMatriz de rigidez:")
print(elem.KGeo)

print("\nSoma das linhas:")
print(np.sum(elem.KGeo, axis=1))

print("\nAutovalores:")
print(np.linalg.eigvalsh(elem.KGeo))

print("\nMatriz simétrica:")
print(np.allclose(elem.KGeo, elem.KGeo.T))

# Comparação com o elemento isotrópico
elem_iso = elements.LinearTetrahedron()

elem_iso.Coordinates = coordinates
elem_iso.Topology = elem.Topology.copy()

elem_iso.CalcKgeo()

print("\nEquivalência isotrópica:")
print(np.allclose(elem.KGeo, elem_iso.KGeo))