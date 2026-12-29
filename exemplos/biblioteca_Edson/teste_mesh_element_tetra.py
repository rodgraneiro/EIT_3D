# -*- coding: utf-8 -*-
"""
Created on Sun Dec 27 19:51:42 2026

@author: rodgr
"""

import mesh

mymesh = mesh.HuaElectrodes3DAnisotropic(NumberOfEletrodes=16)
print("Dimensao:", mymesh.dim)
print("Tipo de elemento volumetrico:", mymesh.element_type)
print("Tipo de elemento superficial:", mymesh.electrode_element_type)
print("Numero de eletrodos:", mymesh.NumberOfElectrodes)
print("Impedancias de contato:", mymesh.ZContactElectrodes)