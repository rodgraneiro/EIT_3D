# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 20:35:29 2025

@author: rodgr
"""

import numpy as np
import meshio
import elements
#from scipy.sparse import coo_matrix
from scipy.sparse import csr_matrix
from scipy.sparse import csc_matrix
from scipy.sparse import coo_matrix, isspmatrix_csr
from scipy.sparse.linalg import norm
from scipy.sparse.linalg import eigsh

class MyMesh:
    def __init__(self, nome_msh=None):
        if not(nome_msh is None):
            self.MshFileName = nome_msh
        else:
            self.MshFileName = ""
        
        self.NumberOfElements = 0
        self.NumberOfElectrodes = 0
        self.NumberOfNodes = 0

        self.Elements = None
        self.dim = 0

        self.GndNode = 0
        self.FlagRhoBased = False
        self.KGlobal = None

        self.element_type = ''

        self.Coordinates = None
        self.ElectrodeNodes = None
        
        self.msh_physical_groups = None
        self.msh_topology = None
        self.sigma_vec = None
        self.z_contact_eletrode = None


    # Ajusta um valor por elemento
    # Cada elemento tem um valor distinto
    # - array: vetor de dimensão NumberOfElements
    def SetRhoElements(self, array):
        for idx in range(self.NumberOfElements):
            self.Elements[idx].SetRho(array[idx])

    # Ajusta um valor por elemento
    # Cada elemento tem um valor distinto
    # - array: vetor de dimensão NumberOfElements
    def SetSigmaElements(self, array):
        for idx in range(self.NumberOfElements):
            self.Elements[idx].SetSigma(array[idx])

    # Ajusta um valor igual para todos os elementos
    # - array: valor escalar (float)
    def SetRhoValue(self, value):
        for idx in range(self.NumberOfElements):
            self.Elements[idx].SetRho(value)
    
    # Ajusta um valor igual para todos os elementos
    # - array: valor escalar (float)
    def SetSigmaValue(self, value):
        for idx in range(self.NumberOfElements):
            self.Elements[idx].SetSigma(value)

    # Ajusta valor por physical entity:
    # dic: dicionário
    # ex:
    # dic = {}
    # dic[1] = 5 
    # dic[2] = 10
    def SetRhoPhysicaEntity(self, dic):
        for idx in range(self.NumberOfElements):
            tag = self.Elements[idx].PhysicalEntity
            self.Elements[idx].SetRho(dic[tag])

    # Ajusta valor por physical entity:
    # dic: dicionário
    # ex:
    # dic = {}
    # dic[1] = 0.2 
    # dic[2] = 0.1
    def SetSigmaPhysicaEntity(self, dic):
        self.sigma_vec = np.zeros(self.NumberOfElements, dtype=float)
        #print("CHAVES recebidas em dic:", sorted(dic.keys()))
        for idx in range(self.NumberOfElements):
            tag = self.Elements[idx].PhysicalEntity
            sigma_value = dic.get(tag, 0.0)  # retorna 0.0 se tag não existir
            if tag == 5001:
                self.z_contact_eletrode = sigma_value
                #print('tag',sigma_value)
            self.Elements[idx].SetSigma(dic[tag])
            #banana = self.Elements[idx].SetSigma(dic[tag])
            
            self.sigma_vec[idx] = sigma_value
        print(f"Vetor global de condutividades (sigma_vec):\n{self.sigma_vec}")


    def SetSigmaAnisotropicPhysicaEntity(self, dic):
        for idx in range(self.NumberOfElements):
            elem = self.Elements[idx]
            tag = elem.PhysicalEntity

            if tag not in dic:
                continue

            valor = dic[tag]

            # eletrodos linha: pode manter sigma escalar alto
            if elem.FlagIsElectrode:
                if isinstance(valor, (list, tuple, np.ndarray)):
                    elem.Sigma = float(valor[0])
                else:
                    elem.Sigma = float(valor)
                elem.Rho = 1.0 / elem.Sigma
                continue

            # triângulos anisotrópicos: espera [Sxx, Sxy, Syy]
            if isinstance(valor, (list, tuple, np.ndarray)) and len(valor) == 3:
                Sxx, Sxy, Syy = valor
                elem.SigmaTensor = np.array([[Sxx, Sxy],
                                            [Sxy, Syy]], dtype=float)
                elem.Sigma = 1.0
                elem.Rho = 1.0
            else:
                raise ValueError(f"Tag {tag}: esperado [Sxx, Sxy, Syy], recebido {valor}")
   
    def SetSigmaAnisotropicElements(self, dic):
        self.sigma_vec = np.zeros((self.NumberOfElements, 3), dtype=float)
        for idx in range(self.NumberOfElements):
            tag = self.Elements[idx].PhysicalEntity
            #print("tag 11111:", tag)
            sigma_value = dic.get(tag, 0.0)  # retorna 0.0 se tag não existir
            #print("sigma_value 11111:", sigma_value)
            self.Elements[idx].SetSigma(dic[tag])
            self.sigma_vec[idx] = sigma_value
        #print(f"Vetor global de condutividades (sigma_vec SetSigmaAnisotropicElements):\n{self.sigma_vec}")

        #self.sigma_vec = np.array(sigma_array, dtype=float)

        if self.sigma_vec.shape != (self.NumberOfElements, 3):
            raise ValueError("sigma_array deve ter dimensão (NumberOfElements, 3)")
        #print('SetSigmaAnisotropicElements sigma_vec', self.sigma_vec)
    def SetSigmaAnisotropicElementsHua(self, dic):
        """
        Guarda sigma apenas dos elementos físicos triangulares.
        Eletrodos Hua não entram como parâmetro de reconstrução.
        """

        self.physical_elements_idx = []

        for idx in range(self.NumberOfElements):
            elem = self.Elements[idx]

            if not elem.FlagIsElectrode:
                self.physical_elements_idx.append(idx)

        n_elem_phys = len(self.physical_elements_idx)
        self.sigma_vec = np.zeros((n_elem_phys, 3), dtype=float)

        k_phys = 0
        for idx in self.physical_elements_idx:
            elem = self.Elements[idx]
            tag = elem.PhysicalEntity

            if tag not in dic:
                raise ValueError(f"Tag física {tag} não encontrada no dicionário de sigmas.")

            valor = np.asarray(dic[tag], dtype=float)

            if valor.shape != (3,):
                raise ValueError(
                    f"Para a tag {tag}, esperado [sxx, sxy, syy], recebido {valor}"
                )

            # =================================================
            # Verificação do tensor de condutividade elétrica
            # =================================================

            # Verifica se todas as componentes são finitas
            if not np.all(np.isfinite(valor)):
                raise ValueError(
                    f"Tensor inválido no elemento {idx}."
                )

            Sxx, Sxy, Syy = valor

            # Determinante do tensor de condutividade
            det_sigma = Sxx * Syy - Sxy**2

            # Verifica se o tensor é positivo definido
            if Sxx <= 0 or det_sigma <= 0:
                raise ValueError(
                    f"Tensor não positivo definido no elemento {idx}."
                )

            # =================================================
            # Armazenamento das componentes do tensor
            # =================================================

            self.sigma_vec[k_phys] = valor

            # No problema anisotrópico, KGeo do triângulo será montado separadamente
            # por combinação de Kxx, Kxy, Kyy no inverso.
            elem.Sigma = 1.0
            elem.Rho = 1.0

            k_phys += 1

        # Eletrodos Hua não entram em sigma_vec
        for idx in range(self.NumberOfElements):
            elem = self.Elements[idx]
            if elem.FlagIsElectrode:
                elem.Sigma = 1.0
                elem.Rho = 1.0

        self.NumberOfPhysicalElements = n_elem_phys

        print("Número de elementos físicos =", self.NumberOfPhysicalElements)
        print("sigma_vec.shape =", self.sigma_vec.shape)
 


    def CalcKGlobal(self):
        if self.KGlobal is None:
            self.KGlobal = np.zeros((self.NumberOfNodes, self.NumberOfNodes), dtype=float)
        else:
            self.KGlobal.fill(0.0)

        for elem in range(self.NumberOfElements):
            topo = self.Elements[elem].Topology
            Ke = self.Elements[elem].KGeo

            for i in range(len(topo)):
                no_i = topo[i]
                for j in range(len(topo)):
                    no_j = topo[j]

                    if self.FlagRhoBased:
                        valor = Ke[i, j] / self.Elements[elem].Rho
                    else:
                        # No anisotrópico, KGeo dos triângulos já vem completo
                        valor = Ke[i, j]

                    self.KGlobal[no_i, no_j] += valor
        #np.savetxt("matrizKGlobalAnisotropica.txt", self.KGlobal, fmt="%.6f")
    def ReadMesh(self):
        raise NotImplementedError("A função ReadMesh() tem que ser implementada na subclasse.")




'''
    Malhas 2D do Edson onde os eletrodos são os primeiros x pontos do msh
    Os elementos são sempre triangulares.
    Não possui modelo de eletrodo.
    O corpo (background) é physical_group 1.
    O índice do GND é o ponto = (número de eletrodos) + 1
    Os objetos são physical_group 2, 3, 4 etc.
'''
class PointElectrodes2DMeshEdson(MyMesh):
    def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1, useEdson=True):
        super().__init__(nome_msh)

        if type(NumberOfEletrodes) == int:
            self.NumberOfElectrodes = NumberOfEletrodes
        else:
            raise Exception("PointElectrodes2DMeshEdson(): Invalid NumberOfEletrodes.")

        self.altura2D = altura2D
        self.useEdson = useEdson
    

    '''
    - O corpo (background) é physical_group 1.
    - Os objetos são physical_group 2, 3, 4 etc.
    - os eletrodos são os primeiros (n_elect) pontos do msh
    - O índice do GND é o ponto = (n_elect) + 1
    '''
    def ReadMesh(self):
        if self.MshFileName == "":
            raise Exception("PointElectrodes2DMeshEdson(): MshFileName not defined.")

        print(f"Reading {self.MshFileName}.")
        self.__mshdata = meshio.read(self.MshFileName)

        # Check msh dimension
        if 'gmsh:physical' in self.__mshdata.cell_data_dict.keys():
            if 'tetra' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                raise Exception("PointElectrodes2DMeshEdson(): dimension identification error. Should be 2D mesh.")
            elif 'triangle' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                self.dim = 2 # 2D mesh
                self.element_type = 'triangle'
            else:
                raise Exception("PointElectrodes2DMeshEdson(): dimension identification error.")
        else:
            raise Exception("PointElectrodes2DMeshEdson(): invalid mesh (no physical entities found).")        

        self.Coordinates = self.__mshdata.points
        self.msh_topology = self.__mshdata.cells_dict[self.element_type]
        self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]
        self.physical_tags = np.unique(self.msh_physical_groups)
        physical_tags_points = np.unique(self.__mshdata.cell_data_dict["gmsh:physical"]['vertex'])     # só dos pontos (GND = 10000)
        
        print(f"msh_physical_groups found (type {self.element_type}): {self.msh_physical_groups}.")
        print(f"Physical tags found: {self.physical_tags}.")
        print(f"Physical tags points: {physical_tags_points}")

        # Verifica se o physical do GND está no arquivo msh
        if not (10000 in physical_tags_points):
            raise Exception("PointElectrodes2DMeshEdson(): GND vertex not found.")  

        n_electrodes = len(physical_tags_points) -1
        print(f"{n_electrodes} electrodes found.")

        self.NumberOfNodes = self.Coordinates.shape[0]
        self.NumberOfElements = self.msh_topology.shape[0]

        print(f"MSH file with {self.NumberOfElements} elements and {self.NumberOfNodes} nodes.")


        self.ElectrodeNodes = np.arange(self.NumberOfElectrodes, dtype=int)
        self.GndNode = self.NumberOfElectrodes

        print(f"ElectrodeNodes: {self.ElectrodeNodes}")
        print(f"GndNode: {self.GndNode}")

        self.Elements = [None] * self.NumberOfElements # alocando vetor de elementos

        if self.useEdson:
            elements.LinearTriangleEdson.Coordinates = self.Coordinates
            elements.LinearTriangleEdson.Altura2D = self.altura2D # define a altura padrão como 1cm
        else:
            elements.LinearTriangle.Coordinates = self.Coordinates
            elements.LinearTriangle.Altura2D = self.altura2D # define a altura padrão como 1cm
        for idx in range(self.NumberOfElements):
            if self.useEdson:
                self.Elements[idx] = elements.LinearTriangleEdson()
            else:
                self.Elements[idx] = elements.LinearTriangle()
            self.Elements[idx].Topology = self.msh_topology[idx]
            self.Elements[idx].PhysicalEntity = self.msh_physical_groups[idx]
        

            self.Elements[idx].CalcCentroid()
            self.Elements[idx].CalcKgeo()



'''
    Malhas 2D do Edson onde os eletrodos são definidos por linhas para implementação do modelo Hua.
    - Os elementos são sempre triangulares.
    - Usa modelo de eletrodo Hua.
    - O corpo (background) é physical_group 1000.
    - Os objetos são physical_group 1001, 1002, 1003...
    - Os eletrodos são physical_group 5001, 5002, 5003 etc...
    - O gnd está o physical_group 10000.
'''
class HuaElectrodes2DMeshEdson(MyMesh):
    def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1):
        super().__init__(nome_msh)

        if type(NumberOfEletrodes) == int:
            self.NumberOfElectrodes = NumberOfEletrodes
        else:
            raise Exception("HuaElectrodes2DMeshEdson(): Invalid NumberOfEletrodes.")

        self.altura2D = altura2D
    
    '''
    - O corpo (background) é physical_group 1000 formado por triângulos.
    - Os objetos são physical_group 1001, 1002, 1003... formados por triângulos.
    - Os eletrodos linhas identificadas por physical_group 5001, 5002, 5003 etc...
    - O gnd está o physical_group 10000.
    '''
    def ReadMesh(self):
        if self.MshFileName == "":
            raise Exception("HuaElectrodes2DMeshEdson(): MshFileName not defined.")

        print(f"Reading {self.MshFileName}.")
        self.__mshdata = meshio.read(self.MshFileName)

        # Check msh dimension
        if 'gmsh:physical' in self.__mshdata.cell_data_dict.keys():
            if 'tetra' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                raise Exception("HuaElectrodes2DMeshEdson(): dimension identification error. Should be 2D mesh.")
                
            elif 'triangle' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                self.dim = 2 # 2D mesh
                self.element_type = 'triangle'
            else:
                raise Exception("HuaElectrodes2DMeshEdson(): dimension identification error.")
                
        else:
            raise Exception("HuaElectrodes2DMeshEdson(): invalid mesh (no physical entities found).")  
            
        # Verifica se tem as linhas dos eletrodos
        if not ('line' in self.__mshdata.cell_data_dict["gmsh:physical"].keys()):
            raise Exception("HuaElectrodes2DMeshEdson(): Não encontrei as linhas.")    
        
        self.Coordinates = self.__mshdata.points
        self.msh_topology = self.__mshdata.cells_dict[self.element_type]   # só dos triângulos

        self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]   # só dos triângulos
        self.physical_tags = np.unique(self.msh_physical_groups)
        print(f"msh_physical_groups found (type {self.element_type}): {self.msh_physical_groups}.")
        print(f"Physical tags found (type {self.element_type}): {self.physical_tags}.")

        # pegando informações dos eletrodos (elementos linha)
        physical_groups_lines = self.__mshdata.cell_data_dict["gmsh:physical"]['line']                 # só das linhas (eletrodos = 500X)
        physical_tags_lines = np.unique(physical_groups_lines)
        physical_tags_points = np.unique(self.__mshdata.cell_data_dict["gmsh:physical"]['vertex'])     # só dos pontos (GND = 10000)
        print(f"Physical tags: lines: {physical_tags_lines}; points: {physical_tags_points}")

        # Verifica se o physical do GND está no arquivo msh
        if not (10000 in physical_tags_points):
            raise Exception("HuaElectrodes2DMeshEdson(): GND vertex not found.")  

        n_electrodes = len(physical_tags_lines)
        print(f"{n_electrodes} electrodes found.")

        n_nohs_msh = self.Coordinates.shape[0]
        n_elementos_msh = self.msh_topology.shape[0] 
        print(f"MSH file with {n_elementos_msh} elements and {n_nohs_msh} nodes.")

        self.NumberOfNodes = n_nohs_msh + n_electrodes # incluindo os nós virtuais
        self.ElectrodeNodes = np.arange(n_nohs_msh, n_nohs_msh + n_electrodes, dtype=int) # nessa malha os eletrodos são os últimos nós (virtuais))

        print(f"ElectrodeNodes: {self.ElectrodeNodes}")

        electrodes_topology = self.__mshdata.cells_dict['line'] # só linhas dos eletrodos
        points_topology = self.__mshdata.cells_dict['vertex']   # só pontos (deveria ser só o GND)

        n_elementos_eletrodos = electrodes_topology.shape[0] # só linhas 

        self.NumberOfElements = n_elementos_msh + n_elementos_eletrodos # inclui triângulos  e as linhas dos eletrodos

        print(f"{self.NumberOfElements} Elements and {self.NumberOfNodes} Nodes found on model.")

        self.GndNode = points_topology[0][0] # o primeiro noh do primeiro physical vertex
        print(f'GndNode: {self.GndNode}')

        self.Elements = [None] * self.NumberOfElements # alocando vetor de elementos (triângulos do meio + elementos dos eletrodos)

        # Setando variáveis das classes elemento (a mesma variável para toda a classe)
        elements.LinearTriangle.Coordinates = self.Coordinates
        elements.LinearTriangle.Altura2D = self.altura2D # define a altura padrão como 1cm

        elements.LinearLineHua.Coordinates = self.Coordinates
        elements.LinearLineHua.Altura2D = self.altura2D # define a altura padrão como 1cm

        # Pegando elementos triangulares:
        for idx in range(n_elementos_msh):
            self.Elements[idx] = elements.LinearTriangle()
            self.Elements[idx].mymesh = self
            self.Elements[idx].Topology = self.msh_topology[idx]                           # só dos triângulos
            self.Elements[idx].PhysicalEntity = self.msh_physical_groups[idx]         # só dos triângulos
            self.Elements[idx].CalcCentroid()
            self.Elements[idx].CalcKgeo()

        # Pegando elementos dos eletrodos:
        for idy in range(n_elementos_eletrodos): # idy começa em zero
            idx = idy + n_elementos_msh          # idx continua a partir de n_elementos_msh
            self.Elements[idx] = elements.LinearLineHua()
            self.Elements[idx].mymesh = self
            self.Elements[idx].PhysicalEntity = physical_groups_lines[idy]
            noh_virtual = self.ElectrodeNodes[self.Elements[idx].PhysicalEntity - 5001]
            self.Elements[idx].Topology = np.append(electrodes_topology[idy], noh_virtual)
            self.Elements[idx].CalcCentroid()
            self.Elements[idx].CalcKgeo()

####################################################################
# A seguinte classe PointElectrodes1DMeshEdson() lê uma malha unidimensional
# - O corpo possui XXX physicals (1, 2, 3, 4 etc)
# - Pode ter YYY eletrodos (nós de medida ou injeção)
# - O gnd é sempre o primeiro noh do primeiro physical vertex
###################################################################

class PointElectrodes1DMeshEdson(MyMesh):
    
    def __init__(self, ElectrodeNodes, nome_msh=None, altura2D = 0.1):
    
        super().__init__(nome_msh)

        if ( type(ElectrodeNodes) == list ) or ( type(ElectrodeNodes) == np.ndarray ):
            self.NumberOfElectrodes = len(ElectrodeNodes)
            self.ElectrodeNodes = ElectrodeNodes
        else:
            raise Exception("PointElectrodes1DMeshEdson(): Invalid ElectrodeNodes.")
        
        print(f'NumberOfElectrodes: {self.NumberOfElectrodes}')

        self.altura1D = altura2D


    '''
    - O corpo possui XXX physicals (1, 2, 3, 4 etc)
    - Pode ter YYY eletrodos (nós de medida ou injeção)
    - O gnd é sempre o primeiro noh do primeiro physical vertex
    '''
    def ReadMesh(self):
        if self.MshFileName == "":
            raise Exception("PointElectrodes1DMeshEdson(): MshFileName not defined.")

        print(f"Reading {self.MshFileName}.")
        self.__mshdata = meshio.read(self.MshFileName)
        
        # Check msh dimension
        if 'gmsh:physical' in self.__mshdata.cell_data_dict.keys():
            if 'tetra' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                raise Exception("PointElectrodes1DMeshEdson(): dimension identification error. Should be 1D mesh.")
            elif 'triangle' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                raise Exception("PointElectrodes1DMeshEdson(): dimension identification error. Should be 1D mesh.")
            elif 'line' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                self.dim = 1 # 1D mesh
                self.element_type = 'line'
            else:
                raise Exception("PointElectrodes1DMeshEdson(): dimension identification error.")
        else:
            raise Exception("PointElectrodes1DMeshEdson(): invalid mesh (no physical entities found).")  
        
        
        self.Coordinates = self.__mshdata.points
        self.msh_topology = self.__mshdata.cells_dict[self.element_type]
        
        self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]
        self.physical_tags = np.unique(self.msh_physical_groups)
        print(f"msh_physical_groups found (type {self.element_type}): {self.msh_physical_groups}.")
        print(f"Physical tags found (type {self.element_type}): {self.physical_tags}.")
        
        n_nohs_msh = self.Coordinates.shape[0]
        n_elementos_msh = self.msh_topology.shape[0] 
        print(f"MSH file with {n_elementos_msh} elements and {n_nohs_msh} nodes.")
        
        self.GndNode = self.msh_topology[0][0] # o primeiro noh do primeiro physical vertex
        print(f'GndNode: {self.GndNode}')
        
        self.NumberOfNodes = n_nohs_msh
        self.NumberOfElements = n_elementos_msh
        self.Elements = [None] * self.NumberOfElements # alocando vetor de elementos
        
        elements.LinearLineEdson.Coordinates = self.Coordinates
        elements.LinearLineEdson.Altura2D = self.altura1D # define a altura padrão como 1cm
        print(f'first five coordinates: {elements.LinearLineEdson.Coordinates[:5]}')
        print(f'Altura1D: {elements.LinearLineEdson.Altura2D}')
        
        # Pegando elementos lineares 'lines':
        for idx in range(n_elementos_msh):
            self.Elements[idx] = elements.LinearLineEdson()
            self.Elements[idx].Topology = self.msh_topology[idx]
            #print(f'ElementsTopo1 {self.Elements[idx].Topology}')
            self.Elements[idx].PhysicalEntity = self.msh_physical_groups[idx]
            self.Elements[idx].CalcCentroid()
            self.Elements[idx].CalcKgeo()


################################################################################
################################################################################
######################## ANISOTROPICO ##########################################
################################################################################


class PointElectrodes2DMeshAnisotropic(MyMesh):
    #def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1, thetaAngle=None, sigmaX = None, sigmaY = None, useEdson=True):
    def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1, useEdson=True):
        super().__init__(nome_msh)

        if type(NumberOfEletrodes) == int:
            self.NumberOfElectrodes = NumberOfEletrodes
        else:
            raise Exception("PointElectrodes2DMeshAnisotropic(): Invalid NumberOfEletrodes.")

        self.altura2D = altura2D
        self.useEdson = useEdson
        #self.thetaAngle = thetaAngle
        #self.sigmaX = sigmaX
        #self.sigmaY = sigmaY

    '''
    - O corpo (background) é physical_group 1.
    - Os objetos são physical_group 2, 3, 4 etc.
    - os eletrodos são os primeiros (n_elect) pontos do msh
    - O índice do GND é o ponto = (n_elect) + 1
    '''
    def ReadMesh(self):
        if self.MshFileName == "":
            raise Exception("PointElectrodes2DMeshAnisotropic(): MshFileName not defined.")

        print(f"Reading {self.MshFileName}.")
        self.__mshdata = meshio.read(self.MshFileName)

        # Check msh dimension
        if 'gmsh:physical' in self.__mshdata.cell_data_dict.keys():
            if 'tetra' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                raise Exception("PointElectrodes2DMeshAnisotropic(): dimension identification error. Should be 2D mesh.")
            elif 'triangle' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                self.dim = 2 # 2D mesh
                self.element_type = 'triangle'
            else:
                raise Exception("PointElectrodes2DMeshAnisotropic(): dimension identification error.")
        else:
            raise Exception("PointElectrodes2DMeshAnisotropic(): invalid mesh (no physical entities found).")        

        self.Coordinates = self.__mshdata.points
        self.msh_topology = self.__mshdata.cells_dict[self.element_type]
        self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]
        self.physical_tags = np.unique(self.msh_physical_groups)
        physical_tags_points = np.unique(self.__mshdata.cell_data_dict["gmsh:physical"]['vertex'])     # só dos pontos (GND = 10000)
        
        print(f"msh_physical_groups found (type {self.element_type}): {self.msh_physical_groups}.")
        print(f"Physical tags found: {self.physical_tags}.")
        print(f"Physical tags points: {physical_tags_points}")

        # Verifica se o physical do GND está no arquivo msh
        if not (10000 in physical_tags_points):
            raise Exception("PointElectrodes2DMeshAnisotropic(): GND vertex not found.")  

        n_electrodes = len(physical_tags_points) -1
        print(f"{n_electrodes} electrodes found.")

        self.NumberOfNodes = self.Coordinates.shape[0]
        self.NumberOfElements = self.msh_topology.shape[0]

        print(f"MSH file with {self.NumberOfElements} elements and {self.NumberOfNodes} nodes.")


        self.ElectrodeNodes = np.arange(self.NumberOfElectrodes, dtype=int)
        self.GndNode = self.NumberOfElectrodes

        print(f"ElectrodeNodes: {self.ElectrodeNodes}")
        print(f"GndNode: {self.GndNode}")

        self.Elements = [None] * self.NumberOfElements # alocando vetor de elementos

        if self.useEdson:
            elements.LinearTriangleAnisotropic.Coordinates = self.Coordinates
            elements.LinearTriangleAnisotropic.Altura2D = self.altura2D # define a altura padrão como 1cm
            elements.LinearTriangleAnisotropic.thetaAngle = self.thetaAngle # define a altura padrão como 1cm
            elements.LinearTriangleAnisotropic.sigmaX = self.sigmaX # define a altura padrão como 1cm
            elements.LinearTriangleAnisotropic.sigmaY = self.sigmaY # define a altura padrão como 1cm
           
        else:
            elements.LinearTriangle.Coordinates = self.Coordinates
            elements.LinearTriangle.Altura2D = self.altura2D # define a altura padrão como 1cm
        for idx in range(self.NumberOfElements):
            if self.useEdson:
                self.Elements[idx] = elements.LinearTriangleAnisotropic()
            else:
                self.Elements[idx] = elements.LinearTriangle()
            self.Elements[idx].Topology = self.msh_topology[idx]
            self.Elements[idx].PhysicalEntity = self.msh_physical_groups[idx]
        

            self.Elements[idx].CalcCentroid()
            self.Elements[idx].CalcKgeo()
          

################################################################################
################################################################################
#    Malhas 2D do Edson onde os eletrodos são definidos por linhas para implementação do modelo Hua.
#    - Os elementos são sempre triangulares.
#    - Usa modelo de eletrodo Hua.
#    - O corpo (background) é physical_group 1000.
#    - Os objetos são physical_group 1001, 1002, 1003...
#    - Os eletrodos são physical_group 5001, 5002, 5003 etc...
################################################################################
class HuaElectrodes2DAnisotropic(MyMesh):
    #def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1):
    #    super().__init__(nome_msh)

    #    if type(NumberOfEletrodes) == int:
    #        self.NumberOfElectrodes = NumberOfEletrodes
    #    else:
    #        raise Exception("HuaElectrodes2DAnisotropic(): Invalid NumberOfEletrodes.")

    #    self.altura2D = altura2D
    
    #def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1, thetaAngle=None, sigmaX = None, sigmaY = None, useEdson=True):
    def __init__(self, NumberOfEletrodes, nome_msh=None, altura2D = 0.1, useEdson=True):
        super().__init__(nome_msh)

        if type(NumberOfEletrodes) == int:
            self.NumberOfElectrodes = NumberOfEletrodes
        else:
            raise Exception("PointElectrodes2DMeshAnisotropic(): Invalid NumberOfEletrodes.")

        self.altura2D = altura2D
        self.useEdson = useEdson
        #self.thetaAngle = thetaAngle
        #self.sigmaX = sigmaX
        #self.sigmaY = sigmaY
        
    '''
    - O corpo (background) é physical_group 1000 formado por triângulos.
    - Os objetos são physical_group 1001, 1002, 1003... formados por triângulos.
    - Os eletrodos linhas identificadas por physical_group 5001, 5002, 5003 etc...
    - O gnd está o physical_group 10000.
    '''
    def ReadMesh(self):
        if self.MshFileName == "":
            raise Exception("HuaElectrodes2DAnisotropic(): MshFileName not defined.")

        print(f"Reading {self.MshFileName}.")
        self.__mshdata = meshio.read(self.MshFileName)

        # Check msh dimension
        if 'gmsh:physical' in self.__mshdata.cell_data_dict.keys():
            if 'tetra' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                raise Exception("HuaElectrodes2DAnisotropic(): dimension identification error. Should be 2D mesh.")
            elif 'triangle' in self.__mshdata.cell_data_dict["gmsh:physical"].keys():
                self.dim = 2 # 2D mesh
                self.element_type = 'triangle'
            else:
                raise Exception("HuaElectrodes2DAnisotropic(): dimension identification error.")
        else:
            raise Exception("HuaElectrodes2DAnisotropic(): invalid mesh (no physical entities found).")  
        
        # Verifica se tem as linhas dos eletrodos
        if not ('line' in self.__mshdata.cell_data_dict["gmsh:physical"].keys()):
            raise Exception("HuaElectrodes2DAnisotropic(): Não encontrei as linhas.")    
        
        self.Coordinates = self.__mshdata.points
        self.msh_topology = self.__mshdata.cells_dict[self.element_type]   # só dos triângulos

        self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]   # só dos triângulos
        self.physical_tags = np.unique(self.msh_physical_groups)
        print(f"msh_physical_groups found (type {self.element_type}): {self.msh_physical_groups}.")
        print(f"Physical tags found (type {self.element_type}): {self.physical_tags}.")

        # pegando informações dos eletrodos (elementos linha)
        physical_groups_lines = self.__mshdata.cell_data_dict["gmsh:physical"]['line']                 # só das linhas (eletrodos = 500X)
        physical_tags_lines = np.unique(physical_groups_lines)
        physical_tags_points = np.unique(self.__mshdata.cell_data_dict["gmsh:physical"]['vertex'])     # só dos pontos (GND = 10000)
        print(f"Physical tags: lines: {physical_tags_lines}; points: {physical_tags_points}")
        
        # Identificação do nó de referência (GND)
        points_topology = self.__mshdata.cells_dict['vertex']    
        physical_groups_points = (self.__mshdata.cell_data_dict["gmsh:physical"]["vertex"])
        gnd_nodes = points_topology[physical_groups_points == 10000].ravel()
        if gnd_nodes.size != 1:
            raise ValueError("O grupo físico 10000 deve conter exatamente um nó.")
        self.GndNode = int(gnd_nodes[0])
        print(f'GndNode: {self.GndNode}')
        
        ## Verifica se o physical do GND está no arquivo msh
        #if not (10000 in physical_tags_points):
        #    raise Exception("HuaElectrodes2DAnisotropic(): GND vertex not found.")  

        n_electrodes = len(physical_tags_lines)
        print(f"{n_electrodes} electrodes found.")

        n_nohs_msh = self.Coordinates.shape[0]
        n_elementos_msh = self.msh_topology.shape[0] 
        print(f"MSH file with {n_elementos_msh} elements and {n_nohs_msh} nodes.")

        self.NumberOfNodes = n_nohs_msh + n_electrodes # incluindo os nós virtuais
        self.ElectrodeNodes = np.arange(n_nohs_msh, n_nohs_msh + n_electrodes, dtype=int) # nessa malha os eletrodos são os últimos nós (virtuais))

        print(f"ElectrodeNodes: {self.ElectrodeNodes}")

        electrodes_topology = self.__mshdata.cells_dict['line'] # só linhas dos eletrodos

        n_elementos_eletrodos = electrodes_topology.shape[0] # só linhas 

        self.NumberOfElements = n_elementos_msh + n_elementos_eletrodos # inclui triângulos  e as linhas dos eletrodos

        print(f"{self.NumberOfElements} Elements and {self.NumberOfNodes} Nodes found on model.")

        #self.GndNode = points_topology[0][0] # o primeiro noh do primeiro physical vertex
        #print(f'GndNode: {self.GndNode}')

        self.Elements = [None] * self.NumberOfElements # alocando vetor de elementos (triângulos do meio + elementos dos eletrodos)

        # Setando variáveis das classes elemento (a mesma variável para toda a classe)
        #elements.LinearTriangleAnisotropic.Coordinates = self.Coordinates
        #elements.LinearTriangleAnisotropic.Altura2D = self.altura2D # define a altura padrão como 1cm
        #elements.LinearTriangleAnisotropic.thetaAngle = self.thetaAngle # define a altura padrão como 1cm
        #elements.LinearTriangleAnisotropic.sigmaX = self.sigmaX # define a altura padrão como 1cm
        #elements.LinearTriangleAnisotropic.sigmaY = self.sigmaY # define a altura padrão como 1cm

        #elements.LinearLineHua.Coordinates = self.Coordinates
        #elements.LinearLineHua.Altura2D = self.altura2D # define a altura padrão como 1cm
        

        # Pegando elementos triangulares:
        for idx in range(n_elementos_msh):
            self.Elements[idx] = elements.LinearTriangleAnisotropic()
            self.Elements[idx].mymesh = self
            self.Elements[idx].Coordinates = self.Coordinates
            self.Elements[idx].Altura2D = self.altura2D
            self.Elements[idx].ElementIndex = idx
            self.Elements[idx].Topology = self.msh_topology[idx]
            self.Elements[idx].PhysicalEntity = self.msh_physical_groups[idx]
            self.Elements[idx].CalcCentroid()

        # Pegando elementos dos eletrodos:
        # Pegando elementos dos eletrodos:
        for idy in range(n_elementos_eletrodos):
            idx = idy + n_elementos_msh
            self.Elements[idx] = elements.LinearLineHua()
            self.Elements[idx].mymesh = self
            self.Elements[idx].Coordinates = self.Coordinates
            self.Elements[idx].Altura2D = self.altura2D
            self.Elements[idx].ElementIndex = idx
            self.Elements[idx].PhysicalEntity = physical_groups_lines[idy]
            noh_virtual = self.ElectrodeNodes[self.Elements[idx].PhysicalEntity - 5001]
            self.Elements[idx].Topology = np.append(electrodes_topology[idy], noh_virtual)
            self.Elements[idx].CalcCentroid()
            self.Elements[idx].CalcKgeo()
            self.Elements[idx].Sigma = 1.0
            self.Elements[idx].Rho = 1.0
            
            
            
################################################################################
######################## ANISOTROPICO 3D #######################################
################################################################################
################################################################################
######################## ANISOTROPICO 3D #######################################
################################################################################

class HuaElectrodes3DAnisotropic(MyMesh):

    def __init__(self, NumberOfEletrodes, nome_msh=None):

        super().__init__(nome_msh)

        # Verificacao do numero de eletrodos
        if (
            not isinstance(NumberOfEletrodes, (int, np.integer))
            or isinstance(NumberOfEletrodes, bool)
            or NumberOfEletrodes <= 0
        ):
            raise ValueError(
                "HuaElectrodes3DAnisotropic(): "
                "Numero de eletrodos invalido."
            )

        self.NumberOfElectrodes = int(NumberOfEletrodes)

        # Dimensao espacial
        self.dim = 3

        # Tipo de elemento volumetrico
        self.element_type = 'tetra'

        # Tipo de elemento superficial
        self.electrode_element_type = 'triangle'

        # Quantidade de nos
        self.NumberOfPhysicalNodes = 0
        self.NumberOfVirtualNodes = 0

        # Quantidade de elementos
        self.NumberOfPhysicalElements = 0
        self.NumberOfElectrodeElements = 0

        # Indices dos elementos
        self.physical_elements_idx = []
        self.electrode_elements_idx = []

        # Topologia dos elementos superficiais
        self.electrodes_topology = None

        # Grupos fisicos dos eletrodos
        self.electrode_physical_groups = None
        self.electrode_physical_tags = None

        # Associacao entre grupos fisicos e nos virtuais
        self.ElectrodeTagToNode = {}

        # Impedancias de contato
        self.ZContactElectrodes = np.ones(
            self.NumberOfElectrodes,
            dtype=float
        )

        # Matrizes globais
        self.KGlobalVolume = None
        self.KGlobalElectrodes = None

    # ========================================================
    # ReadMesh() - Parte 1
    # Leitura e identificacao da malha tridimensional
    # ========================================================

    def ReadMesh(self):

        # ====================================================
        # 1. Verificacao do nome do arquivo
        # ====================================================

        if not self.MshFileName:

            raise ValueError(
                "HuaElectrodes3DAnisotropic(): "
                "MshFileName not defined."
            )

        # ====================================================
        # 2. Leitura do arquivo de malha
        # ====================================================

        print("=" * 65)

        print("LEITURA DA MALHA ANISOTROPICA 3D")

        print(f"Reading {self.MshFileName}.")

        self.__mshdata = meshio.read(
            self.MshFileName
        )

        # ====================================================
        # 3. Identificacao dos tipos de elementos
        # ====================================================

        cells_dict = self.__mshdata.cells_dict

        print(
            "Tipos de elementos encontrados:",
            list(cells_dict.keys())
        )

        # Verifica a existencia de tetraedros lineares

        if 'tetra' not in cells_dict:

            raise ValueError(
                "HuaElectrodes3DAnisotropic(): "
                "A malha nao possui tetraedros lineares."
            )

        # Rejeita outros tipos de elementos volumetricos
        # nao suportados nesta implementacao

        unsupported_types = [
            cell_type
            for cell_type in cells_dict
            if (
                cell_type.startswith(
                    ('tetra', 'hexahedron', 'wedge',
                     'pyramid', 'voxel', 'polyhedron')
                )
                and cell_type != 'tetra'
            )
        ]

        if unsupported_types:

            raise ValueError(
                "Tipos volumetricos nao suportados: "
                f"{unsupported_types}"
            )

        self.dim = 3

        self.element_type = 'tetra'

        self.electrode_element_type = 'triangle'

        # ====================================================
        # 4. Verificacao dos grupos fisicos
        # ====================================================

        cell_data_dict = self.__mshdata.cell_data_dict

        if "gmsh:physical" not in cell_data_dict:

            raise ValueError(
                "HuaElectrodes3DAnisotropic(): "
                "Grupos fisicos nao encontrados."
            )

        physical_data = cell_data_dict["gmsh:physical"]

        if self.element_type not in physical_data:

            raise ValueError(
                "Grupos fisicos volumetricos "
                "nao encontrados."
            )

        # ====================================================
        # 5. Coordenadas dos nos fisicos
        # ====================================================

        self.Coordinates = np.asarray(
            self.__mshdata.points,
            dtype=float
        )

        if (
            self.Coordinates.ndim != 2
            or self.Coordinates.shape[1] != 3
            or self.Coordinates.shape[0] == 0
        ):

            raise ValueError(
                "Matriz de coordenadas invalida."
            )

        if not np.all(np.isfinite(self.Coordinates)):

            raise ValueError(
                "Coordenadas nao finitas encontradas."
            )

        # ====================================================
        # 6. Topologia dos elementos tetraedricos
        # ====================================================

        self.msh_topology = np.asarray(
            cells_dict[self.element_type],
            dtype=int
        )

        if (
            self.msh_topology.ndim != 2
            or self.msh_topology.shape[1] != 4
            or self.msh_topology.shape[0] == 0
        ):

            raise ValueError(
                "Topologia tetraedrica invalida."
            )

        # ====================================================
        # 7. Grupos fisicos volumetricos
        # ====================================================

        self.msh_physical_groups = np.asarray(
            physical_data[self.element_type],
            dtype=int
        )

        if self.msh_physical_groups.shape != (
            self.msh_topology.shape[0],
        ):

            raise ValueError(
                "Quantidade de grupos fisicos "
                "incompativel com os tetraedros."
            )

        self.physical_tags = np.unique(
            self.msh_physical_groups
        )
        
        print("Grupos fisicos encontrados:", self.physical_tags)

        print("Primeiros grupos fisicos:",
      self.msh_physical_groups[:20])
        # Verificacao do background

        if 1000 not in self.physical_tags:

            raise ValueError(
                "Grupo fisico 1000 (background) "
                "nao encontrado."
            )

        # ====================================================
        # 8. Quantidade de nos e elementos fisicos
        # ====================================================

        self.NumberOfPhysicalNodes = (
            self.Coordinates.shape[0]
        )

        self.NumberOfPhysicalElements = (
            self.msh_topology.shape[0]
        )

        # Nesta etapa ainda nao existem nos virtuais

        self.NumberOfVirtualNodes = 0

        self.NumberOfElectrodeElements = 0

        self.NumberOfNodes = (
            self.NumberOfPhysicalNodes
        )

        self.NumberOfElements = (
            self.NumberOfPhysicalElements
        )

        # ====================================================
        # 9. Verificacao dos indices de conectividade
        # ====================================================

        if (
            np.any(self.msh_topology < 0)
            or np.any(
                self.msh_topology >=
                self.NumberOfPhysicalNodes
            )
        ):

            raise ValueError(
                "Indices invalidos na topologia "
                "dos tetraedros."
            )

        # Verifica se existem nos repetidos
        # dentro de um mesmo tetraedro

        topology_sorted = np.sort(
            self.msh_topology,
            axis=1
        )

        if np.any(
            np.diff(topology_sorted, axis=1) == 0
        ):

            raise ValueError(
                "Tetraedros com nos repetidos."
            )

        # ====================================================
        # 10. Indices dos elementos volumetricos
        # ====================================================

        self.physical_elements_idx = list(
            range(self.NumberOfPhysicalElements)
        )

        self.electrode_elements_idx = []

        # ====================================================
        # 11. Apresentacao dos resultados
        # ====================================================

        print("-" * 65)

        print("Dimensao:", self.dim)

        print(
            "Tipo de elemento volumetrico:",
            self.element_type
        )

        print(
            "Numero de nos fisicos:",
            self.NumberOfPhysicalNodes
        )

        print(
            "Numero de elementos tetraedricos:",
            self.NumberOfPhysicalElements
        )

        print(
            "Coordinates.shape:",
            self.Coordinates.shape
        )

        print(
            "msh_topology.shape:",
            self.msh_topology.shape
        )

        print(
            "msh_physical_groups.shape:",
            self.msh_physical_groups.shape
        )

        print(
            "Grupos fisicos volumetricos:",
            self.physical_tags
        )

        # Quantidade de tetraedros por grupo fisico

        tags, counts = np.unique(
            self.msh_physical_groups,
            return_counts=True
        )

        print("-" * 65)

        print("TETRAEDROS POR GRUPO FISICO")

        for tag, count in zip(tags, counts):

            print(f"Grupo {tag}: {count} tetraedros")

        print("-" * 65)

        print("Primeiras coordenadas:")

        print(self.Coordinates[:5])

        print("Primeiras topologias:")

        print(self.msh_topology[:5])

        print("=" * 65)

        print("ReadMesh() - Parte 1 concluida.")

        print("=" * 65)
            
        # ====================================================
        # ReadMesh() - Parte 2
        # Eletrodos superficiais e nos virtuais
        # ====================================================

        print("\n" + "=" * 65)

        print("IDENTIFICACAO DOS ELETRODOS 3D")

        # ====================================================
        # 12. Verificacao dos elementos superficiais
        # ====================================================

        if self.electrode_element_type not in cells_dict:

            raise ValueError(
                "Elementos triangulares superficiais "
                "nao encontrados."
            )

        if self.electrode_element_type not in physical_data:

            raise ValueError(
                "Grupos fisicos superficiais "
                "nao encontrados."
            )

        surface_topology = np.asarray(
            cells_dict[self.electrode_element_type],
            dtype=int
        )

        surface_physical_groups = np.asarray(
            physical_data[self.electrode_element_type],
            dtype=int
        )

        if (
            surface_topology.ndim != 2
            or surface_topology.shape[1] != 3
        ):

            raise ValueError(
                "Topologia superficial invalida."
            )

        if surface_physical_groups.shape != (
            surface_topology.shape[0],
        ):

            raise ValueError(
                "Quantidade de grupos fisicos "
                "superficiais incompativel."
            )

        # ====================================================
        # 13. Identificacao dos grupos fisicos dos eletrodos
        # ====================================================

        expected_electrode_tags = np.arange(
            5001,
            5001 + self.NumberOfElectrodes,
            dtype=int
        )

        electrode_mask = np.isin(
            surface_physical_groups,
            expected_electrode_tags
        )

        electrode_topology_physical = (
            surface_topology[electrode_mask].copy()
        )

        self.electrode_physical_groups = (
            surface_physical_groups[electrode_mask].copy()
        )

        self.electrode_physical_tags = np.unique(
            self.electrode_physical_groups
        )

        # Verifica se todos os eletrodos foram encontrados

        if not np.array_equal(
            self.electrode_physical_tags,
            expected_electrode_tags
        ):

            missing_tags = np.setdiff1d(
                expected_electrode_tags,
                self.electrode_physical_tags
            )

            raise ValueError(
                "Grupos fisicos de eletrodos ausentes: "
                f"{missing_tags}"
            )

        # ====================================================
        # 14. Verificacao da conectividade superficial
        # ====================================================

        if (
            np.any(electrode_topology_physical < 0)
            or np.any(
                electrode_topology_physical >=
                self.NumberOfPhysicalNodes
            )
        ):

            raise ValueError(
                "Indices invalidos nos elementos "
                "superficiais dos eletrodos."
            )

        topology_sorted = np.sort(
            electrode_topology_physical,
            axis=1
        )

        if np.any(
            np.diff(topology_sorted, axis=1) == 0
        ):

            raise ValueError(
                "Triangulos superficiais "
                "com nos repetidos."
            )

        # ====================================================
        # 15. Identificacao do no GND
        # ====================================================

        if 'vertex' not in cells_dict:

            raise ValueError(
                "Elemento vertex do GND nao encontrado."
            )

        if 'vertex' not in physical_data:

            raise ValueError(
                "Grupos fisicos dos vertices "
                "nao encontrados."
            )

        vertex_topology = np.asarray(
            cells_dict['vertex'],
            dtype=int
        )

        vertex_physical_groups = np.asarray(
            physical_data['vertex'],
            dtype=int
        )

        if (
            vertex_topology.ndim != 2
            or vertex_topology.shape[1] != 1
            or vertex_physical_groups.shape != (
                vertex_topology.shape[0],
            )
        ):

            raise ValueError(
                "Dados topologicos dos vertices invalidos."
            )

        gnd_mask = (
            vertex_physical_groups == 10000
        )

        gnd_nodes = np.unique(
            vertex_topology[gnd_mask].ravel()
        )

        if gnd_nodes.size != 1:

            raise ValueError(
                "O grupo fisico 10000 deve conter "
                "exatamente um no GND."
            )

        gnd_node = int(gnd_nodes[0])

        if (
            gnd_node < 0
            or gnd_node >= self.NumberOfPhysicalNodes
        ):

            raise ValueError(
                "Indice do no GND invalido."
            )

        self.GNDNode = gnd_node

        # ====================================================
        # 16. Quantidade de elementos superficiais
        # ====================================================

        self.NumberOfElectrodeElements = (
            electrode_topology_physical.shape[0]
        )

        self.NumberOfVirtualNodes = (
            self.NumberOfElectrodes
        )

        # ====================================================
        # 17. Criacao dos nos virtuais
        # ====================================================

        self.VirtualNodeCoordinates = np.zeros(
            (self.NumberOfVirtualNodes, 3),
            dtype=float
        )

        self.ElectrodeAreas = np.zeros(
            self.NumberOfElectrodes,
            dtype=float
        )

        self.ElectrodeTagToNode = {}

        virtual_node_indices = np.zeros(
            self.NumberOfElectrodeElements,
            dtype=int
        )

        # ====================================================
        # 18. Processamento individual dos eletrodos
        # ====================================================

        for k, tag in enumerate(
            self.electrode_physical_tags
        ):

            # Identificacao dos triangulos do eletrodo k

            mask_k = (
                self.electrode_physical_groups == tag
            )

            topology_k = (
                electrode_topology_physical[mask_k]
            )

            # Coordenadas dos triangulos superficiais

            coordinates_k = (
                self.Coordinates[topology_k]
            )

            # Vetores geometricos dos triangulos

            a = (
                coordinates_k[:, 1, :]
                - coordinates_k[:, 0, :]
            )

            b = (
                coordinates_k[:, 2, :]
                - coordinates_k[:, 0, :]
            )

            # Areas individuais dos triangulos

            areas_k = 0.5 * np.linalg.norm(
                np.cross(a, b),
                axis=1
            )

            if (
                not np.all(np.isfinite(areas_k))
                or np.any(areas_k <= 0)
            ):

                raise ValueError(
                    "Triangulos superficiais invalidos "
                    f"no eletrodo {tag}."
                )

            # Centroides individuais

            centroids_k = np.mean(
                coordinates_k,
                axis=1
            )

            # Area total do eletrodo

            area_total = np.sum(areas_k)

            self.ElectrodeAreas[k] = area_total

            # Centroide ponderado pela area

            centroid_electrode = (
                np.sum(
                    areas_k[:, None] * centroids_k,
                    axis=0
                )
                / area_total
            )

            self.VirtualNodeCoordinates[k] = (
                centroid_electrode
            )

            # Indice global do no virtual

            virtual_node = (
                self.NumberOfPhysicalNodes + k
            )

            self.ElectrodeTagToNode[int(tag)] = (
                virtual_node
            )

            # Associa todos os triangulos do eletrodo
            # ao mesmo no virtual

            virtual_node_indices[mask_k] = (
                virtual_node
            )

        # ====================================================
        # 19. Atualizacao das coordenadas globais
        # ====================================================

        self.Coordinates = np.vstack(
            (
                self.Coordinates,
                self.VirtualNodeCoordinates
            )
        )

        # ====================================================
        # 20. Topologia superficial com os nos virtuais
        # ====================================================

        self.electrodes_topology = np.column_stack(
            (
                electrode_topology_physical,
                virtual_node_indices
            )
        )

        # ====================================================
        # 21. Atualizacao dos contadores globais
        # ====================================================

        self.NumberOfNodes = (
            self.NumberOfPhysicalNodes
            + self.NumberOfVirtualNodes
        )

        self.NumberOfElements = (
            self.NumberOfPhysicalElements
            + self.NumberOfElectrodeElements
        )

        # Indices globais dos elementos superficiais

        self.electrode_elements_idx = list(
            range(
                self.NumberOfPhysicalElements,
                self.NumberOfElements
            )
        )

        # Indices dos nos virtuais, ordenados por eletrodo

        self.ElectrodeNodes = np.arange(
            self.NumberOfPhysicalNodes,
            self.NumberOfNodes,
            dtype=int
        )

        # ====================================================
        # 22. Apresentacao dos resultados
        # ====================================================

        print("-" * 65)

        print(
            "Grupos fisicos dos eletrodos:",
            self.electrode_physical_tags
        )

        print(
            "Numero de eletrodos:",
            self.NumberOfElectrodes
        )

        print(
            "Numero de triangulos superficiais:",
            self.NumberOfElectrodeElements
        )

        print(
            "Numero de nos fisicos:",
            self.NumberOfPhysicalNodes
        )

        print(
            "Numero de nos virtuais:",
            self.NumberOfVirtualNodes
        )

        print(
            "Numero total de nos:",
            self.NumberOfNodes
        )

        print(
            "Numero total de elementos:",
            self.NumberOfElements
        )

        print("No GND:", self.GNDNode)

        print(
            "Coordenadas do GND:",
            self.Coordinates[self.GNDNode]
        )

        print(
            "Indices dos nos virtuais:",
            self.ElectrodeNodes
        )

        print(
            "Associacao grupo fisico - no virtual:",
            self.ElectrodeTagToNode
        )

        print(
            "Areas dos eletrodos:",
            self.ElectrodeAreas
        )

        print("Coordenadas dos nos virtuais:")

        print(self.VirtualNodeCoordinates)

        print("Primeiras topologias superficiais:")

        print(self.electrodes_topology[:5])

        print("=" * 65)

        print("ReadMesh() - Parte 2 concluida.")

        print("=" * 65)            
            
        # ====================================================
        # ReadMesh() - Parte 3
        # Instanciacao dos elementos tridimensionais
        # ====================================================

        print("\n" + "=" * 65)

        print("INSTANCIACAO DOS ELEMENTOS 3D")

        # ====================================================
        # 23. Identificacao das faces dos tetraedros
        # ====================================================

        faces_tetra = np.vstack((
            self.msh_topology[:, [0, 1, 2]],
            self.msh_topology[:, [0, 1, 3]],
            self.msh_topology[:, [0, 2, 3]],
            self.msh_topology[:, [1, 2, 3]]
        ))

        # Ordenacao dos indices de cada face

        faces_tetra = np.sort(
            faces_tetra,
            axis=1
        )

        # Identificacao das faces unicas e suas ocorrencias

        unique_faces, face_counts = np.unique(
            faces_tetra,
            axis=0,
            return_counts=True
        )

        # Verificacao da conectividade topologica

        if np.any(face_counts > 2):

            raise ValueError(
                "Faces compartilhadas por mais "
                "de dois tetraedros."
            )

        # Identificacao das faces externas

        boundary_faces = unique_faces[
            face_counts == 1
        ]

        self.NumberOfBoundaryFaces = (
            boundary_faces.shape[0]
        )

        self.NumberOfInternalFaces = int(
            np.count_nonzero(face_counts == 2)
        )

        # Conjunto de faces externas

        boundary_faces_set = {
            tuple(face)
            for face in boundary_faces
        }

        # ====================================================
        # 24. Verificacao das faces dos eletrodos
        # ====================================================

        electrode_faces = np.sort(
            self.electrodes_topology[:, :3],
            axis=1
        )

        # Verifica se existem faces superficiais duplicadas

        if np.unique(
            electrode_faces,
            axis=0
        ).shape[0] != self.NumberOfElectrodeElements:

            raise ValueError(
                "Faces superficiais duplicadas "
                "nos eletrodos."
            )

        # Verifica se cada triangulo pertence a fronteira

        for idx, face in enumerate(electrode_faces):

            if tuple(face) not in boundary_faces_set:

                raise ValueError(
                    f"Elemento superficial {idx} "
                    "nao pertence a fronteira "
                    "do dominio tetraedrico."
                )

        print(
            "Faces externas:",
            self.NumberOfBoundaryFaces
        )

        print(
            "Faces internas:",
            self.NumberOfInternalFaces
        )

        print(
            "Faces dos eletrodos validadas:",
            self.NumberOfElectrodeElements
        )

        # ====================================================
        # 25. Compatibilidade do atributo GND
        # ====================================================

        # MyMesh utiliza o atributo GndNode

        self.GndNode = self.GNDNode

        # ====================================================
        # 26. Alocacao da lista global de elementos
        # ====================================================

        self.Elements = [None] * self.NumberOfElements

        # ====================================================
        # 27. Tensor inicial de condutividade eletrica
        # ====================================================

        # Ordem dos parametros:
        # Sxx, Sxy, Sxz, Syy, Syz, Szz

        sigma_inicial = np.array([
            1.0, 0.0, 0.0,
            1.0, 0.0, 1.0
        ], dtype=float)

        # Um tensor para cada elemento volumetrico

        self.sigma_vec = np.tile(
            sigma_inicial,
            (self.NumberOfPhysicalElements, 1)
        )

        # ====================================================
        # 28. Instanciacao dos elementos tetraedricos
        # ====================================================

        print("-" * 65)

        print("Criando elementos tetraedricos...")

        for idx in self.physical_elements_idx:

            elem = elements.LinearTetrahedronAnisotropic(
                mymesh=self
            )

            # Identificacao global do elemento

            elem.ElementIndex = idx

            elem.FlagIsElectrode = False

            # Coordenadas globais

            elem.Coordinates = self.Coordinates

            # Topologia do tetraedro

            elem.Topology = (
                self.msh_topology[idx].copy()
            )

            # Grupo fisico volumetrico

            elem.PhysicalEntity = int(
                self.msh_physical_groups[idx]
            )

            # Calculo do centroide

            elem.CalcCentroid()

            # Calculo da geometria e das seis matrizes

            elem.CalcKgeo()

            # Atribuicao do tensor inicial

            elem.SetSigmaTensor(
                self.sigma_vec[idx]
            )

            # Armazenamento na lista global

            self.Elements[idx] = elem

        # ====================================================
        # 29. Instanciacao dos elementos superficiais
        # ====================================================

        print("Criando elementos superficiais...")

        for idy, idx in enumerate(
            self.electrode_elements_idx
        ):

            elem = elements.LinearSurfaceHua(
                mymesh=self
            )

            # Identificacao global do elemento

            elem.ElementIndex = idx

            elem.FlagIsElectrode = True

            # Coordenadas globais

            elem.Coordinates = self.Coordinates

            # Tres nos fisicos e um no virtual

            elem.Topology = (
                self.electrodes_topology[idy].copy()
            )

            # Grupo fisico do eletrodo

            elem.PhysicalEntity = int(
                self.electrode_physical_groups[idy]
            )

            # Indice do eletrodo

            k = elem.PhysicalEntity - 5001

            # Impedancia de contato

            elem.SetZContact(
                self.ZContactElectrodes[k]
            )

            # Calculo do centroide superficial

            elem.CalcCentroid()

            # Calculo das matrizes KGeo e KHua

            elem.CalcKgeo()

            # Armazenamento na lista global

            self.Elements[idx] = elem

        # ====================================================
        # 30. Verificacao da lista global
        # ====================================================

        if any(
            elem is None
            for elem in self.Elements
        ):

            raise ValueError(
                "Existem elementos nao instanciados."
            )

        # ====================================================
        # 31. Extracao dos volumes dos tetraedros
        # ====================================================

        self.ElementVolumes = np.array([
            self.Elements[idx].Volume
            for idx in self.physical_elements_idx
        ], dtype=float)

        self.TotalVolume = np.sum(
            self.ElementVolumes
        )

        # ====================================================
        # 32. Extracao das areas superficiais
        # ====================================================

        self.ElementSurfaceAreas = np.array([
            self.Elements[idx].Area
            for idx in self.electrode_elements_idx
        ], dtype=float)

        self.TotalElectrodeArea = np.sum(
            self.ElementSurfaceAreas
        )

        # ====================================================
        # 33. Reinicializacao das matrizes globais
        # ====================================================

        self.KGlobal = None

        self.KGlobalVolume = None

        self.KGlobalElectrodes = None

        self.FlagRhoBased = False

        # ====================================================
        # 34. Apresentacao dos resultados
        # ====================================================

        print("-" * 65)

        print(
            "Elementos tetraedricos instanciados:",
            self.NumberOfPhysicalElements
        )

        print(
            "Elementos superficiais instanciados:",
            self.NumberOfElectrodeElements
        )

        print(
            "Total de elementos instanciados:",
            len(self.Elements)
        )

        print(
            "Dimensao de sigma_vec:",
            self.sigma_vec.shape
        )

        print(
            "Volume minimo:",
            np.min(self.ElementVolumes)
        )

        print(
            "Volume maximo:",
            np.max(self.ElementVolumes)
        )

        print(
            "Volume total:",
            self.TotalVolume
        )

        print(
            "Area total dos eletrodos:",
            self.TotalElectrodeArea
        )

        print("-" * 65)

        print("Primeiro elemento tetraedrico:")

        elem = self.Elements[0]

        print("Tipo:", type(elem).__name__)

        print("Indice:", elem.ElementIndex)

        print("Grupo fisico:", elem.PhysicalEntity)

        print("Topologia:", elem.Topology)

        print("Centroide:", elem.Centroid)

        print("Volume:", elem.Volume)

        print("Tensor de condutividade:")

        print(elem.SigmaTensor)

        print("KGeo:")

        print(elem.KGeo)

        print("-" * 65)

        print("Primeiro elemento superficial:")

        elem = self.Elements[
            self.electrode_elements_idx[0]
        ]

        print("Tipo:", type(elem).__name__)

        print("Indice:", elem.ElementIndex)

        print("Grupo fisico:", elem.PhysicalEntity)

        print("Topologia:", elem.Topology)

        print("Centroide:", elem.Centroid)

        print("Area:", elem.Area)

        print("Impedancia de contato:", elem.ZContact)

        print("KGeo:")

        print(elem.KGeo)

        print("KHua:")

        print(elem.KHua)

        print("=" * 65)

        print("ReadMesh() - Parte 3 concluida.")

        print("=" * 65)
            
                
    def SetSigmaAnisotropicElementsHua3D(self, sigma_vec):

        # ====================================================
        # 1. Verificacao da leitura da malha
        # ====================================================

        if self.NumberOfPhysicalElements <= 0:

            raise ValueError(
                "A malha volumetrica ainda nao foi "
                "carregada."
            )

        if (
            not hasattr(self, "Elements")
            or self.Elements is None
            or len(self.Elements) != self.NumberOfElements
        ):

            raise ValueError(
                "Os elementos da malha ainda nao foram "
                "instanciados."
            )

        # ====================================================
        # 2. Conversao da matriz de condutividades
        # ====================================================

        sigma_vec = np.array(
            sigma_vec,
            dtype=float,
            copy=True
        )

        # ====================================================
        # 3. Verificacao das dimensoes
        # ====================================================

        expected_shape = (
            self.NumberOfPhysicalElements,
            6
        )

        if sigma_vec.shape != expected_shape:

            raise ValueError(
                "Dimensao incorreta de sigma_vec. "
                f"Esperado: {expected_shape}. "
                f"Recebido: {sigma_vec.shape}."
            )

        # ====================================================
        # 4. Verificacao dos valores numericos
        # ====================================================

        if not np.all(np.isfinite(sigma_vec)):

            raise ValueError(
                "sigma_vec possui valores NaN "
                "ou infinitos."
            )

        # ====================================================
        # 5. Verificacao dos elementos volumetricos
        # ====================================================

        if self.physical_elements_idx != list(
            range(self.NumberOfPhysicalElements)
        ):

            raise ValueError(
                "Indices dos elementos volumetricos "
                "incompativeis com sigma_vec."
            )

        for idx in self.physical_elements_idx:

            elem = self.Elements[idx]

            if not isinstance(
                elem,
                elements.LinearTetrahedronAnisotropic
            ):

                raise TypeError(
                    f"Elemento {idx} nao corresponde "
                    "a um tetraedro anisotropico."
                )

            if elem.FlagIsElectrode:

                raise ValueError(
                    f"Elemento volumetrico {idx} "
                    "identificado como eletrodo."
                )

            # Verifica se as matrizes geometricas
            # ja foram calculadas

            for nome in (
                "Kxx", "Kxy", "Kxz",
                "Kyy", "Kyz", "Kzz"
            ):

                matriz = getattr(elem, nome, None)

                if (
                    matriz is None
                    or matriz.shape != (4, 4)
                    or not np.all(np.isfinite(matriz))
                ):

                    raise ValueError(
                        f"Matriz {nome} invalida "
                        f"no elemento {idx}."
                    )

        # ====================================================
        # 6. Construcao dos tensores tridimensionais
        # ====================================================

        tensors = np.zeros(
            (
                self.NumberOfPhysicalElements,
                3,
                3
            ),
            dtype=float
        )

        tensors[:, 0, 0] = sigma_vec[:, 0]

        tensors[:, 0, 1] = sigma_vec[:, 1]
        tensors[:, 1, 0] = sigma_vec[:, 1]

        tensors[:, 0, 2] = sigma_vec[:, 2]
        tensors[:, 2, 0] = sigma_vec[:, 2]

        tensors[:, 1, 1] = sigma_vec[:, 3]

        tensors[:, 1, 2] = sigma_vec[:, 4]
        tensors[:, 2, 1] = sigma_vec[:, 4]

        tensors[:, 2, 2] = sigma_vec[:, 5]

        # ====================================================
        # 7. Verificacao da positividade dos tensores
        # ====================================================

        # Todos os tensores sao validados antes de
        # modificar qualquer elemento da malha.

        for idx, tensor in enumerate(tensors):

            try:

                np.linalg.cholesky(tensor)

            except np.linalg.LinAlgError as erro:

                autovalores = np.linalg.eigvalsh(
                    tensor
                )

                raise ValueError(
                    f"Tensor de condutividade invalido "
                    f"no elemento {idx}. "
                    f"Autovalores: {autovalores}. "
                    "O tensor deve ser positivo definido."
                ) from erro

        # ====================================================
        # 8. Atualizacao dos elementos volumetricos
        # ====================================================

        for idx in self.physical_elements_idx:

            elem = self.Elements[idx]

            elem.SetSigmaTensor(
                sigma_vec[idx]
            )

        # ====================================================
        # 9. Atualizacao da matriz de condutividades
        # ====================================================

        self.sigma_vec = sigma_vec

        self.FlagRhoBased = False

        # ====================================================
        # 10. Invalidacao das matrizes globais
        # ====================================================

        # A matriz volumetrica anterior nao corresponde
        # mais aos novos tensores de condutividade.

        self.KGlobalVolume = None

        # A matriz global completa tambem deve
        # ser recalculada.

        self.KGlobal = None

        # KGlobalElectrodes permanece inalterada,
        # pois as impedancias de contato nao mudaram.            
            
            
    def SetZContactElectrodes3D(self, ZContactElectrodes):

        # ====================================================
        # 1. Verificacao da leitura da malha
        # ====================================================

        if self.NumberOfElectrodeElements <= 0:

            raise ValueError(
                "Os elementos superficiais dos "
                "eletrodos ainda nao foram carregados."
            )

        if (
            not hasattr(self, "Elements")
            or self.Elements is None
            or len(self.Elements) != self.NumberOfElements
        ):

            raise ValueError(
                "Os elementos da malha ainda nao "
                "foram instanciados."
            )

        # ====================================================
        # 2. Conversao do vetor de impedancias
        # ====================================================

        ZContactElectrodes = np.array(
            ZContactElectrodes,
            dtype=float,
            copy=True
        )

        # ====================================================
        # 3. Verificacao das dimensoes
        # ====================================================

        expected_shape = (
            self.NumberOfElectrodes,
        )

        if ZContactElectrodes.shape != expected_shape:

            raise ValueError(
                "Dimensao incorreta do vetor "
                "ZContactElectrodes. "
                f"Esperado: {expected_shape}. "
                f"Recebido: {ZContactElectrodes.shape}."
            )

        # ====================================================
        # 4. Verificacao dos valores numericos
        # ====================================================

        if not np.all(
            np.isfinite(ZContactElectrodes)
        ):

            raise ValueError(
                "ZContactElectrodes possui valores "
                "NaN ou infinitos."
            )

        # ====================================================
        # 5. Verificacao da positividade
        # ====================================================

        if np.any(ZContactElectrodes <= 0):

            indices_invalidos = np.flatnonzero(
                ZContactElectrodes <= 0
            )

            raise ValueError(
                "As impedancias de contato devem "
                "ser estritamente positivas. "
                f"Indices invalidos: {indices_invalidos}."
            )

        # ====================================================
        # 6. Verificacao dos indices superficiais
        # ====================================================

        expected_indices = list(range(
            self.NumberOfPhysicalElements,
            self.NumberOfElements
        ))

        if self.electrode_elements_idx != expected_indices:

            raise ValueError(
                "Indices dos elementos superficiais "
                "incompativeis com a malha."
            )

        # ====================================================
        # 7. Validacao dos elementos superficiais
        # ====================================================

        electrode_indices = []

        for idx in self.electrode_elements_idx:

            elem = self.Elements[idx]

            # Verificacao da classe do elemento

            if not isinstance(
                elem,
                elements.LinearSurfaceHua
            ):

                raise TypeError(
                    f"Elemento {idx} nao corresponde "
                    "a um elemento LinearSurfaceHua."
                )

            # Verificacao da identificacao do eletrodo

            if not elem.FlagIsElectrode:

                raise ValueError(
                    f"Elemento {idx} nao identificado "
                    "como eletrodo."
                )

            # Verificacao da matriz geometrica

            if (
                elem.KGeo is None
                or elem.KGeo.shape != (4, 4)
                or not np.all(np.isfinite(elem.KGeo))
            ):

                raise ValueError(
                    f"Matriz KGeo invalida "
                    f"no elemento {idx}."
                )

            # Identificacao do grupo fisico

            tag = elem.PhysicalEntity

            # Indice correspondente ao eletrodo

            k = tag - 5001

            if k < 0 or k >= self.NumberOfElectrodes:

                raise ValueError(
                    f"Grupo fisico invalido "
                    f"no elemento {idx}: {tag}."
                )

            # Verificacao da associacao com o no virtual

            if tag not in self.ElectrodeTagToNode:

                raise ValueError(
                    f"Grupo fisico {tag} sem "
                    "no virtual associado."
                )

            expected_virtual_node = (
                self.ElectrodeTagToNode[tag]
            )

            if elem.Topology[-1] != expected_virtual_node:

                raise ValueError(
                    f"No virtual incorreto "
                    f"no elemento {idx}."
                )

            electrode_indices.append(k)

        # ====================================================
        # 8. Verificacao da representacao dos eletrodos
        # ====================================================

        electrode_indices = np.asarray(
            electrode_indices,
            dtype=int
        )

        expected_electrodes = np.arange(
            self.NumberOfElectrodes
        )

        if not np.array_equal(
            np.unique(electrode_indices),
            expected_electrodes
        ):

            raise ValueError(
                "Existem eletrodos sem elementos "
                "superficiais associados."
            )

        # ====================================================
        # 9. Verificacao da estabilidade numerica
        # ====================================================

        # Impedancias extremamente pequenas podem
        # produzir valores infinitos em 1/zc ou KHua.

        try:

            with np.errstate(
                divide='raise',
                over='raise',
                invalid='raise'
            ):

                conductancias = (
                    1.0 / ZContactElectrodes
                )

                if not np.all(
                    np.isfinite(conductancias)
                ):

                    raise ValueError(
                        "Condutancia especifica de "
                        "contato nao finita."
                    )

                for idy, idx in enumerate(
                    self.electrode_elements_idx
                ):

                    elem = self.Elements[idx]

                    k = electrode_indices[idy]

                    KHua_temp = (
                        elem.KGeo /
                        ZContactElectrodes[k]
                    )

                    if not np.all(
                        np.isfinite(KHua_temp)
                    ):

                        raise ValueError(
                            f"Matriz KHua nao finita "
                            f"no elemento {idx}."
                        )

        except FloatingPointError as erro:

            raise ValueError(
                "Impedancia de contato fora "
                "do intervalo numerico admissivel."
            ) from erro

        # ====================================================
        # 10. Atualizacao dos elementos superficiais
        # ====================================================

        # Todos os valores foram validados antes
        # de modificar os elementos.

        for idy, idx in enumerate(
            self.electrode_elements_idx
        ):

            elem = self.Elements[idx]

            k = electrode_indices[idy]

            elem.SetZContact(
                ZContactElectrodes[k]
            )

        # ====================================================
        # 11. Atualizacao do vetor de impedancias
        # ====================================================

        self.ZContactElectrodes = (
            ZContactElectrodes
        )

        # ====================================================
        # 12. Invalidacao das matrizes globais
        # ====================================================

        self.KGlobalElectrodes = None

        self.KGlobal = None

        # KGlobalVolume permanece inalterada,
        # pois os tensores de condutividade
        # volumetrica nao foram modificados.            
            
            
    def _AssembleSparseMatrix3D(self, element_indices, matrix_attribute):

        # ====================================================
        # 1. Identificacao das dimensoes
        # ====================================================

        N = self.NumberOfNodes

        Ne = len(element_indices)

        # Cada elemento possui uma matriz 4 x 4.
        # Portanto, existem 16 contribuicoes por elemento.

        NumberOfContributions = 16 * Ne

        # ====================================================
        # 2. Alocacao dos vetores COO
        # ====================================================

        rows = np.empty(
            NumberOfContributions,
            dtype=np.int64
        )

        cols = np.empty(
            NumberOfContributions,
            dtype=np.int64
        )

        data = np.empty(
            NumberOfContributions,
            dtype=float
        )

        # ====================================================
        # 3. Percurso dos elementos
        # ====================================================

        for idy, idx in enumerate(element_indices):

            # Verificacao do indice global do elemento

            if idx < 0 or idx >= len(self.Elements):

                raise ValueError(
                    f"Indice de elemento invalido: {idx}."
                )

            elem = self.Elements[idx]

            if elem is None:

                raise ValueError(
                    f"Elemento {idx} nao instanciado."
                )

            # =================================================
            # 4. Obtencao da topologia
            # =================================================

            topology = np.asarray(
                elem.Topology
            )

            if topology.shape != (4,):

                raise ValueError(
                    f"Topologia invalida no elemento {idx}."
                )

            if not np.issubdtype(
                topology.dtype,
                np.integer
            ):

                raise ValueError(
                    f"Indices nao inteiros no elemento {idx}."
                )

            if (
                np.any(topology < 0)
                or np.any(topology >= N)
            ):

                raise ValueError(
                    f"Indices nodais invalidos "
                    f"no elemento {idx}."
                )

            if np.unique(topology).size != 4:

                raise ValueError(
                    f"Nos repetidos no elemento {idx}."
                )

            # =================================================
            # 5. Obtencao da matriz elementar
            # =================================================

            K_local = getattr(elem, matrix_attribute, None)
            # O comando getattr permite acessar dinamicamente o atributo desejado.
            # Portanto, podemos utilizar o mesmo algoritmo de montagem para os dois tipos de elementos.
            if K_local is None:

                raise ValueError(
                    f"Matriz {matrix_attribute} "
                    f"nao calculada no elemento {idx}."
                )

            K_local = np.asarray(
                K_local,
                dtype=float
            )

            if K_local.shape != (4, 4):

                raise ValueError(
                    f"Dimensao incorreta da matriz "
                    f"elementar {idx}."
                )

            if not np.all(np.isfinite(K_local)):

                raise ValueError(
                    f"Matriz elementar nao finita "
                    f"no elemento {idx}."
                )

            # =================================================
            # 6. Posicao nos vetores COO
            # =================================================

            inicio = 16 * idy

            fim = inicio + 16

            # =================================================
            # 7. Armazenamento dos indices globais
            # =================================================

            rows[inicio:fim] = np.repeat(
                topology,
                4
            )

            cols[inicio:fim] = np.tile(
                topology,
                4
            )

            # =================================================
            # 8. Armazenamento dos valores elementares
            # =================================================

            data[inicio:fim] = K_local.ravel(
                order='C'
            )

        # ====================================================
        # 9. Criacao da matriz esparsa COO
        # ====================================================

        K_coo = coo_matrix(
            (data, (rows, cols)),
            shape=(N, N),
            dtype=float
        )

        # ====================================================
        # 10. Conversao para o formato CSR
        # ====================================================

        K_csr = K_coo.tocsr()

        # Soma das contribuicoes repetidas

        K_csr.sum_duplicates()

        # Remocao dos zeros explicitamente armazenados

        K_csr.eliminate_zeros()

        # Ordenacao dos indices das colunas

        K_csr.sort_indices()

        # ====================================================
        # 11. Verificacao da matriz resultante
        # ====================================================

        if not np.all(np.isfinite(K_csr.data)):

            raise ValueError(
                "A montagem esparsa produziu "
                "valores nao finitos."
            )

        # ====================================================
        # 12. Retorno da matriz esparsa
        # ====================================================

        return K_csr            
            
            
    def CalcKGlobalSparse3D(self):

        # ====================================================
        # 1. Verificacao da leitura da malha
        # ====================================================

        if self.NumberOfPhysicalElements <= 0:

            raise ValueError(
                "Os elementos volumetricos "
                "ainda nao foram carregados."
            )

        if self.NumberOfElectrodeElements <= 0:

            raise ValueError(
                "Os elementos superficiais "
                "ainda nao foram carregados."
            )

        if (
            self.Elements is None
            or len(self.Elements) != self.NumberOfElements
        ):

            raise ValueError(
                "Os elementos da malha "
                "ainda nao foram instanciados."
            )

        # ====================================================
        # 2. Verificacao das dimensoes globais
        # ====================================================

        N = self.NumberOfNodes

        expected_shape = (N, N)

        if N != (
            self.NumberOfPhysicalNodes
            + self.NumberOfVirtualNodes
        ):

            raise ValueError(
                "Quantidade total de nos "
                "incompativel com a malha."
            )

        # ====================================================
        # 3. Verificacao dos indices dos elementos
        # ====================================================

        expected_volume_indices = list(range(
            self.NumberOfPhysicalElements
        ))

        expected_electrode_indices = list(range(
            self.NumberOfPhysicalElements,
            self.NumberOfElements
        ))

        if list(self.physical_elements_idx) != expected_volume_indices:

            raise ValueError(
                "Indices volumetricos invalidos."
            )

        if list(self.electrode_elements_idx) != expected_electrode_indices:

            raise ValueError(
                "Indices superficiais invalidos."
            )

        if self.NumberOfElements != (
            self.NumberOfPhysicalElements
            + self.NumberOfElectrodeElements
        ):

            raise ValueError(
                "Quantidade total de elementos invalida."
            )

        # ====================================================
        # 4. Verificacao das matrizes armazenadas
        # ====================================================

        for nome in (
            "KGlobalVolume",
            "KGlobalElectrodes",
            "KGlobal"
        ):

            K = getattr(self, nome, None)

            if K is not None:

                if (
                    not isspmatrix_csr(K)
                    or K.shape != expected_shape
                ):

                    raise ValueError(
                        f"Matriz armazenada invalida: {nome}."
                    )

        # ====================================================
        # 5. Reutilizacao da matriz global
        # ====================================================

        if (
            self.KGlobal is not None
            and self.KGlobalVolume is not None
            and self.KGlobalElectrodes is not None
        ):

            return self.KGlobal

        # ====================================================
        # 6. Montagem da contribuicao volumetrica
        # ====================================================

        K_volume = self.KGlobalVolume

        if K_volume is None:

            K_volume = self._AssembleSparseMatrix3D(
                self.physical_elements_idx,
                "KGeo"
            )

        # ====================================================
        # 7. Montagem da contribuicao superficial
        # ====================================================

        K_electrodes = self.KGlobalElectrodes

        if K_electrodes is None:

            K_electrodes = self._AssembleSparseMatrix3D(
                self.electrode_elements_idx,
                "KHua"
            )

        # ====================================================
        # 8. Montagem da matriz global
        # ====================================================

        K_global = (
            K_volume
            + K_electrodes
        ).tocsr()

        K_global.sum_duplicates()

        K_global.eliminate_zeros()

        K_global.sort_indices()

        # ====================================================
        # 9. Verificacao dos valores numericos
        # ====================================================

        if not np.all(np.isfinite(K_global.data)):

            raise ValueError(
                "A matriz global possui "
                "valores NaN ou infinitos."
            )

        # ====================================================
        # 10. Armazenamento das matrizes
        # ====================================================

        self.KGlobalVolume = K_volume

        self.KGlobalElectrodes = K_electrodes

        self.KGlobal = K_global

        # ====================================================
        # 11. Retorno da matriz global
        # ====================================================

        return self.KGlobal            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            