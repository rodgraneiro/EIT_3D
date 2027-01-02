# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 20:33:28 2025

@author: rodgr
"""

import numpy as np


class MyElement:
    Coordinates = None
    Altura2D = None
    Altura1D = None
    thetaAngle = None
    sigmaX = None
    sigmaY = None
    #element_type = None
       
        
    def __init__(self, mymesh=None):
        self.mymesh = mymesh
        self.Centroid = None
        self.ElementType = 0
        self.PhysicalEntity = None
        self.FlagIsElectrode = False

        self.Topology = None
        self.KGeo = None
        self.KHua = None ########################################################
        self.Rho = 0.0
        self.Sigma = 0.0
        
        self.msh_physical_groups = None  ########################################################
        #self.element_type = None
        self.element_type = self.__class__.__name__  # automático
        self.msh_physical_groups = self.__class__.__name__  # automático
        self.physical_tags = self.__class__.__name__  # automático
        self.PhysicalEntity = self.__class__.__name__  # automático

    def SetRho(self, value):
        if value == 0:
            raise Exception("MyElement(): SetRho(): value não pode ser 0.")
        self.Rho = value
        self.Sigma = 1.0/value

    def SetSigma(self, value):
        if value == 0:
            raise Exception("MyElement(): SetRho(): value não pode ser 0.")
        self.Sigma = value
        #self.Rho = 1.0/value


    def CalcCentroid(self):
        if self.Topology is None:
            raise Exception("MyElement(): CalcCentroid(): Topology not defined.")
        
        self.Centroid = np.zeros(3, dtype=float)

        for i in range(self.Topology.size):
            self.Centroid[0] += self.Coordinates[int(self.Topology[i])][0]
            self.Centroid[1] += self.Coordinates[int(self.Topology[i])][1]
            self.Centroid[2] += self.Coordinates[int(self.Topology[i])][2]
        
        self.Centroid[0] /= self.Topology.size
        self.Centroid[1] /= self.Topology.size
        self.Centroid[2] /= self.Topology.size


    def CalcKgeo(self):
        raise NotImplementedError("A função CalcKgeo() tem que ser implementada na subclasse.")
    
    def CalcKHua(self):
        raise NotImplementedError("A função CalcKgeo() tem que ser implementada na subclasse.")

class LinearTriangle(MyElement):
    #Altura2D = 1.0

    def __init__(self):
        super().__init__()

    # Gera a matriz local dos elementos triangulares lineares com 3 nohs
    # Equacionamento deduzido na tese do Fernando Moura, Apendice A.1.1
    # OBS: só parte geométrica (que nunca muda), sem multiplicar por sigma (que muda)
    #def CalcKgeo(self, elem):

    # Gera a matriz local dos elementos triangulares lineares com 3 nohs
    # Equacionamento deduzido na tese do Fernando Moura, Apendice A.1.1
    def CalcKgeo(self):
        area = 0.0
        mat_area = np.zeros((3, 3), dtype=float)
        coeficientes = np.zeros((2, 3), dtype=float)
        
        for i in range(3):
            mat_area[i][0] = 1.0
            mat_area[i][1] = self.Coordinates[self.Topology[i]][0]
            mat_area[i][2] = self.Coordinates[self.Topology[i]][1]
        
        area = np.linalg.det(mat_area) / 2.0
        
        if area < 0:
            area *= -1
        
        coeficientes[0][0] = self.Coordinates[self.Topology[1]][1] - self.Coordinates[self.Topology[2]][1]
        coeficientes[0][1] = self.Coordinates[self.Topology[2]][1] - self.Coordinates[self.Topology[0]][1]
        coeficientes[0][2] = self.Coordinates[self.Topology[0]][1] - self.Coordinates[self.Topology[1]][1]
        coeficientes[1][0] = self.Coordinates[self.Topology[2]][0] - self.Coordinates[self.Topology[1]][0]
        coeficientes[1][1] = self.Coordinates[self.Topology[0]][0] - self.Coordinates[self.Topology[2]][0]
        coeficientes[1][2] = self.Coordinates[self.Topology[1]][0] - self.Coordinates[self.Topology[0]][0]
        
        # MATRIZ DE RIGIDEZ DO ELEMENTO TRIANGULAR
        self.KGeo = np.zeros((3, 3), dtype=float)
        
        for i in range(3):
            for j in range(i, 3):
                value = (self.Altura2D / (4.0 * area)) * (coeficientes[0][i] * coeficientes[0][j] + coeficientes[1][i] * coeficientes[1][j])
                self.KGeo[j][i] = value
                self.KGeo[i][j] = value



class LinearTriangleEdson(MyElement):
    #Altura2D = 1.0

    def __init__(self):
        super().__init__()

    # Gera a matriz local dos elementos triangulares lineares com 3 nohs
    # Equacionamento deduzido no livro "Numerical techniques in electromagnetics-Sadiku(2000)"
    # Seção 6.2.2. Veja equacionamento  em  "Método Elementos Finitos 2D - Triângulos.pdf"
    ###############################################################################
    # Esta função calcula a matriz local de condutividade da malha de elementos
    # finitos
    #
    #            sigma_i                                      
    # Y_local = ------------- * [matriz 2d ***completar***]             
    #             4*A_i                                             
    ###############################################################################
    # OBS: só parte geométrica (que nunca muda), sem multiplicar por sigma (que muda)
    #def CalcKgeo(self, elem):
    
    def CalcKgeo(self):
        noh_l = int(self.Topology[0])
        noh_m = int(self.Topology[1])
        noh_n = int(self.Topology[2])
        #print(nohnoh_l1, noh_m, noh_n)
        
        x = [self.Coordinates[noh_l][0], self.Coordinates[noh_m][0], self.Coordinates[noh_n][0]]
        y = [self.Coordinates[noh_l][1], self.Coordinates[noh_m][1], self.Coordinates[noh_n][1]]

        triangulo = np.array([ [1, x[0],  y[0]], [1, x[1],  y[1]], [1, x[2],  y[2]]], dtype=np.float64)
        area_triangulo = abs((np.linalg.det(triangulo))/2)
    
        Y_11 =  ( y[1]-y[2])**2 + (x[2]-x[1])**2
        Y_12 =  ( y[1]-y[2])*(y[2]-y[0])+(x[2]-x[1])*(x[0]-x[2])          #Y_21 = Y_12
        Y_13 =  ( y[1]-y[2])*(y[0]-y[1])+(x[2]-x[1])*(x[1]-x[0])          #Y_31 = Y_13
        Y_22 =  (y[2]-y[0])**2 + (x[0]-x[2])**2                           #Y_32 = Y_23
        #Y_23 =  (y[2]-y[0])*(y[1]- y[1])+(x[0]-x[2])*(x[1]-x[0])          # O ERRO ESTAVA AQUI. Onde lê-se "(y[1]- y[1])",
                                                                           # leia-se (y[0]- y[1])
        Y_23 =  (y[2]-y[0])*(y[0]- y[1])+(x[0]-x[2])*(x[1]-x[0])          # 
        Y_33 =  (y[0]- y[1])**2 + (x[1]-x[0])**2  

        
        self.KGeo = (self.Altura2D /(4.0*area_triangulo))*np.array([[Y_11, Y_12, Y_13], 
                                        [Y_12, Y_22, Y_23],      
                                        [Y_13, Y_23, Y_33]       
                                        ])


        #print('x',x)
        #print('y',y)
        #print('KGeo1 zz \n', self.KGeo)
    

# Equacionamento deduzido na tese do Fernando Moura, Apendice A.2.1
class LinearLineHua(MyElement):
    

    #sigma_linha = 0.1
    
    def __init__(self):
        super().__init__()
        self.FlagIsElectrode = True
        self.ZContact = 1.0
        #self.Sigma = 1.0
        #self.Rho = 1.0
        
        # Modelo completo eletrodo Hua
        #K_electrode = (b*a)/(6*t*rho) * np.array([  [2, 1, -3],
        #                                            [1, 2, -3],
        #                                            [-3, -3, 6]])
        #- rho = resistividade do material do eletrodo
        #- t = espessura
        #- a, b = dimensões geométricas do elemento

    '''
    def CalcKgeo(self):

        zc = 1.0
        #zc = self.mymesh.z_contact_eletrode 
        #print('zc =', zc)
        mtrz_lenth_a = np.zeros((2, 2), dtype=float)
        coeficientes = np.zeros((2,2), dtype=float)
        #self.Topology = np.append(self.Topology, (17))
        #self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]
        for i in range(2):
            mtrz_lenth_a[i][0] =self.Coordinates[self.Topology[i]][0]
            mtrz_lenth_a[i][1] =self.Coordinates[self.Topology[i]][1]
            #node1 = self.Topology[i]
            #self.msh_physical_groups = self.__mshdata.cell_data_dict["gmsh:physical"][self.element_type]
            #print('self.msh_physical_groups ???', self.msh_physical_groups)
            #print('nodes', node1)
            
        # comprimento 'a' sqtr( (x2-x1)^2 + (y2-y1)^2) )

        lenth_a = np.sqrt((mtrz_lenth_a[1][0] - mtrz_lenth_a[0][0])**2 +(mtrz_lenth_a[1][1] - mtrz_lenth_a[0][1])**2)            
        #print('lenth_a', lenth_a)
        #print('self.Altura2D', self.Altura2D)
        self.KGeo = np.zeros((3, 3), dtype=float)
        mHua = np.array([[2.0,1.0,-3.0],[1.0,2.0,-3.0],[-3.0,-3.0,6.0]])
        
        # MATRIZ DE RIGIDEZ DO ELEMENTO Hua
        #self.KGeo = ((self.Altura2D*lenth_a)/6)*mHua
        #print('KGeo_Hua', self.KGeo)
        self.KGeo = ((self.Altura2D * lenth_a) / (6.0 * zc)) * mHua
        #print('KGeo_Hua', self.KGeo)
    '''
    def CalcKgeo(self):

        h = float(self.Altura2D)
        zc = float(self.ZContact)
    
        # Validação da altura e da impedância de contato
        if not np.isfinite(h) or h <= 0:
            raise ValueError("Altura2D deve ser finita e positiva.")
        if not np.isfinite(zc) or zc <= 0:
            raise ValueError("ZContact deve ser finita e positiva.")
    
        # Validação da topologia
        topo = np.asarray(self.Topology)
    
        if (topo.shape != (3,) or not np.issubdtype(topo.dtype, np.integer)):
            raise ValueError("Hua: esperado dois nos fisicos e um virtual.")
    
        # Validação das coordenadas
        coords = np.asarray(self.Coordinates, dtype=float)
    
        if coords.ndim != 2 or coords.shape[1] < 2:
            raise ValueError("Hua: coordenadas invalidas.")
    
        if (np.any(topo[:2] < 0) or np.any(topo[:2] >= len(coords))
            or topo[0] == topo[1] or topo[2] < len(coords)):
            raise ValueError("Hua: indices de nos invalidos.")
        if (self.mymesh is not None and topo[2] >= self.mymesh.NumberOfNodes):
            raise ValueError("Hua: indice virtual fora da malha.")
    
        # Coordenadas dos dois nós físicos
        xy = coords[topo[:2], :2]
    
        if not np.all(np.isfinite(xy)):
            raise ValueError("Hua: coordenadas nao finitas.")
    
        # Comprimento do elemento de linha
        L = np.linalg.norm(xy[1] - xy[0])
    
        if not np.isfinite(L) or L <= 0:
            raise ValueError("Hua: comprimento invalido.")
    
        # Matriz elementar de Hua
        mHua = np.array([
            [ 2.,  1., -3.],
            [ 1.,  2., -3.],
            [-3., -3.,  6.]
        ])
    
        self.KGeo = (h * L / (6.0 * zc)) * mHua    
        
    def CalcCentroid(self):
        if self.Topology is None:
            raise ValueError("Topology not defined.")
        physical_nodes = self.Topology[:-1]
        self.Centroid = np.mean(
            self.Coordinates[physical_nodes],
            axis=0
        )

# Elemento linear unidimensional
# Equacionamento deduzido em ..

class LinearLineEdson(MyElement):
    
    def __init__(self):
        super().__init__()
        
        
    def CalcKgeo(self):
        mtrz_lenth_a = np.zeros((2, 2), dtype=float)
        coeficientes = np.zeros((2,2), dtype=float)
                    
        for i in range(2):
            mtrz_lenth_a[i][0] =self.Coordinates[self.Topology[i]][0]
            #print(f'mtrz_lenth_a {mtrz_lenth_a[i][0]}')
            mtrz_lenth_a[i][1] =self.Coordinates[self.Topology[i]][1]
            #print(f'mtrz_lenth_a {mtrz_lenth_a[i][1]}')
            node1 = self.Topology
            
            #print(f'node1 {node1}')
            #print('self.msh_physical_groups ???', self.msh_physical_groups)
        #print('nodes', node1)
            #print(f'groups_lines {self.PhysicalEntity[i]}')
            #n_nohs_msh = self.Coordinates.shape[0] 
        #print(f'mtrz_lenth_a {mtrz_lenth_a}')
        
        # comprimento 'a' sqtr( (x2-x1)^2 + (y2-y1)^2) )
    
        lenth_a = np.sqrt((mtrz_lenth_a[1][0] - mtrz_lenth_a[0][0])**2 +(mtrz_lenth_a[1][1] - mtrz_lenth_a[0][1])**2)            
        #print(f'lenth_a {lenth_a}')
###############################################################################
# Esta função calcula a matriz local de condutividade da malha de elementos
# finitos
#
#               A_i                                       
# Y_local = ------------- * [[1, -1], [-1, 1]]             
#                L                                             
###############################################################################        
        self.KGeo = np.zeros((2, 2), dtype=float)
        mtz = np.array([[1.0,-1.0],[-1.0,1.0]])
              
        
        # MATRIZ DE RIGIDEZ DO ELEMENTO Hua
        self.KGeo = ((self.Altura2D/lenth_a))*mtz
        #print('KGeo \n', self.KGeo)
        
       
################################################################################
######################## ANISOTROPICO ##########################################
################################################################################




class LinearTriangleAnisotropic(MyElement):
    #Altura2D = 1.0

    def __init__(self, mymesh=None):
        super().__init__()
        self.mymesh = mymesh
    # Gera a matriz local dos elementos triangulares lineares com 3 nohs
    # Equacionamento deduzido no livro "Numerical techniques in electromagnetics-Sadiku(2000)"
    # Seção 6.2.2. Veja equacionamento  em  "Método Elementos Finitos 2D - Triângulos.pdf"
    ###############################################################################
    # Esta função calcula a matriz local de condutividade da malha de elementos
    # finitos
    #
    #            sigma_i                                      
    # Y_local = ------------- * [matriz 2d ***completar***]             
    #             4*A_i                                             
    ###############################################################################
    # OBS: só parte geométrica (que nunca muda), sem multiplicar por sigma (que muda)
    #def CalcKgeo(self, elem):

    def CalcKgeo(self):
        noh_l = int(self.Topology[0])
        noh_m = int(self.Topology[1])
        noh_n = int(self.Topology[2])
    
        x = [self.Coordinates[noh_l][0], self.Coordinates[noh_m][0], self.Coordinates[noh_n][0]]
        y = [self.Coordinates[noh_l][1], self.Coordinates[noh_m][1], self.Coordinates[noh_n][1]]
    
        #triangulo = np.array([
        #    [1, x[0], y[0]],
        #    [1, x[1], y[1]],
        #    [1, x[2], y[2]]
        #], dtype=np.float64)
    
        #area_triangulo = abs(np.linalg.det(triangulo) / 2.0)
        
        # ============================================================
        # Validação geométrica e da altura
        # ============================================================
        
        if not np.isfinite(self.Altura2D) or self.Altura2D <= 0:
            raise ValueError("Altura2D deve ser finita e positiva.")
        
        xy = np.column_stack((x, y))
        
        if not np.all(np.isfinite(xy)):
            raise ValueError("Coordenadas triangulares nao finitas.")
        
        v_m = xy[1] - xy[0]
        v_n = xy[2] - xy[0]
        
        # Dobro da área orientada
        D_e = v_m[0]*v_n[1] - v_m[1]*v_n[0]
        
        # Escala geométrica do elemento
        escala2 = max(np.dot(v_m, v_m), np.dot(v_n, v_n), np.dot(v_n - v_m, v_n - v_m))
        tol = 64.0 * np.finfo(float).eps # adotado como margem numérica conservadora 
                                         # para esse teste, não como critério universal de qualidade da malha.
        if (not np.isfinite(D_e) or not np.isfinite(escala2) or escala2 <= 0.0 or abs(D_e) <= tol * escala2): 
            raise ValueError("Elemento triangular degenerado ou quase degenerado.")
        
        area_triangulo = 0.5 * abs(D_e)
    
        B_l = y[1] - y[2]
        B_m = y[2] - y[0]
        B_n = y[0] - y[1]
    
        G_l = x[2] - x[1]
        G_m = x[0] - x[2]
        G_n = x[1] - x[0]
    
        fator = self.Altura2D / (4.0 * area_triangulo)
 
        b = np.array([B_l, B_m, B_n], dtype=float)
        g = np.array([G_l, G_m, G_n], dtype=float)        
        self.Kxx = fator * np.outer(b, b)        
        self.Kxy = fator * (np.outer(b, g) + np.outer(g, b))     
        self.Kyy = fator * np.outer(g, g)
        
        # Se houver sigma definido, monta também a matriz local completa
        if self.PhysicalEntity >= 1000 and self.mymesh.sigma_vec is not None:
    
            sigma = self.mymesh.sigma_vec[self.ElementIndex]
            
            
            sigma_xx = sigma[0]
            sigma_xy = sigma[1]
            sigma_yy = sigma[2]            
            
            
            
            self.KGeo = (
                sigma_xx * self.Kxx
                + sigma_xy * self.Kxy
                + sigma_yy * self.Kyy )
            


        #print('KGeo1', self.KGeo)
        
class LinearTetrahedron(MyElement):

    def __init__(self, mymesh=None):
        super().__init__(mymesh)

        self.Volume = None
        self.B = None

    def CalcGeometry(self):

        if self.Topology is None:
            raise ValueError("Topology not defined.")

        if len(self.Topology) != 4:
            raise ValueError(
                "O tetraedro deve possuir quatro nós."
            )

        coordinates = np.asarray(
            self.Coordinates[self.Topology, :3],
            dtype=float
        )

        if not np.all(np.isfinite(coordinates)):
            raise ValueError("Coordenadas inválidas.")

        # Coordenadas relativas ao primeiro nó
        relative_coordinates = coordinates - coordinates[0]

        M = np.column_stack((
            np.ones(4),
            relative_coordinates
        ))

        det_M = np.linalg.det(M)

        self.Volume = abs(det_M) / 6.0

        if self.Volume <= 0 or not np.isfinite(self.Volume):
            raise ValueError("Tetraedro degenerado.")

        # Coeficientes das funções de forma
        coefficients = np.linalg.solve(M, np.eye(4))

        # Gradientes das funções de forma
        self.B = coefficients[1:, :]

    def CalcKgeo(self):

        self.CalcGeometry()

        self.KGeo = (
            self.Volume * (self.B.T @ self.B)
        )
       
class LinearTetrahedronAnisotropic(LinearTetrahedron):

    def __init__(self, mymesh=None):
        super().__init__(mymesh)

        self.Kxx = None
        self.Kxy = None
        self.Kxz = None
        self.Kyy = None
        self.Kyz = None
        self.Kzz = None

        self.SigmaTensor = None

    def CalcKgeo(self):

        self.CalcGeometry()

        bx = self.B[0, :]
        by = self.B[1, :]
        bz = self.B[2, :]

        V = self.Volume

        # Componentes diagonais

        self.Kxx = V * np.outer(bx, bx)

        self.Kyy = V * np.outer(by, by)

        self.Kzz = V * np.outer(bz, bz)

        # Componentes fora da diagonal

        self.Kxy = V * (
            np.outer(bx, by) +
            np.outer(by, bx)
        )

        self.Kxz = V * (
            np.outer(bx, bz) +
            np.outer(bz, bx)
        )

        self.Kyz = V * (
            np.outer(by, bz) +
            np.outer(bz, by)
        )

        # Atualiza a matriz completa, caso sigma já exista
        if self.SigmaTensor is not None:

            self.UpdateKgeo()

    def SetSigmaTensor(self, sigma):

        sigma = np.asarray(sigma, dtype=float)

        if sigma.shape != (6,):
            raise ValueError(
                "Esperado [Sxx, Sxy, Sxz, Syy, Syz, Szz]."
            )

        if not np.all(np.isfinite(sigma)):
            raise ValueError("Tensor inválido.")

        Sxx, Sxy, Sxz, Syy, Syz, Szz = sigma

        tensor = np.array([
            [Sxx, Sxy, Sxz],
            [Sxy, Syy, Syz],
            [Sxz, Syz, Szz]
        ], dtype=float)

        # Verificação da definição positiva
        try:
            np.linalg.cholesky(tensor)

        except np.linalg.LinAlgError:
            raise ValueError(
                "Tensor de condutividade não positivo definido."
            )

        self.SigmaTensor = tensor

        self.Sigma = 1.0
        self.Rho = 1.0

        if self.Kxx is not None:

            self.UpdateKgeo()

    def UpdateKgeo(self):

        if self.SigmaTensor is None:
            raise ValueError("Tensor não definido.")

        if self.Kxx is None:
            raise ValueError("Geometria não calculada.")

        Sxx = self.SigmaTensor[0, 0]
        Sxy = self.SigmaTensor[0, 1]
        Sxz = self.SigmaTensor[0, 2]

        Syy = self.SigmaTensor[1, 1]
        Syz = self.SigmaTensor[1, 2]

        Szz = self.SigmaTensor[2, 2]

        self.KGeo = (
            Sxx * self.Kxx +
            Sxy * self.Kxy +
            Sxz * self.Kxz +
            Syy * self.Kyy +
            Syz * self.Kyz +
            Szz * self.Kzz
        )


class LinearSurfaceHua(MyElement):

    def __init__(self, mymesh=None):
        super().__init__(mymesh)
        self.FlagIsElectrode = True
        self.Area = None
        self.ZContact = 1.0
        self.Sigma = 1.0
        self.Rho = 1.0

    # ========================================================
    # 1. Coordenadas dos nos fisicos
    # ========================================================
    def GetPhysicalCoordinates(self):
        if self.Topology is None:
            raise ValueError("LinearSurfaceHua: Topology not defined.")
        if len(self.Topology) != 4:
            raise ValueError("LinearSurfaceHua: esperado 3 nos fisicos " "e 1 no virtual.")
        if self.Coordinates is None:
            raise ValueError("LinearSurfaceHua: Coordinates not defined.")
        physical_nodes = np.asarray(self.Topology[:-1])
        if not np.issubdtype(physical_nodes.dtype, np.integer):
            raise ValueError("LinearSurfaceHua: indices devem ser inteiros.")
        if len(np.unique(physical_nodes)) != 3:
            raise ValueError("LinearSurfaceHua: nos fisicos repetidos.")
        if np.any(physical_nodes < 0) or np.any(physical_nodes >= len(self.Coordinates)):
            raise ValueError("LinearSurfaceHua: indice de no invalido.")
        coordinates = np.asarray(self.Coordinates[physical_nodes, :3], dtype=float)
        if coordinates.shape != (3, 3):
            raise ValueError("LinearSurfaceHua: coordenadas invalidas.")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("LinearSurfaceHua: coordenadas nao finitas.")
        return coordinates

    # ========================================================
    # 2. Calculo da geometria
    # ========================================================

    def CalcGeometry(self):
        coordinates = self.GetPhysicalCoordinates()
        r_l = coordinates[0]
        r_m = coordinates[1]
        r_n = coordinates[2]
        a = r_m - r_l
        b = r_n - r_l
        self.Area = 0.5 * np.linalg.norm(np.cross(a, b))
        if not np.isfinite(self.Area) or self.Area <= 0:
            raise ValueError("LinearSurfaceHua: area invalida.")

    # ========================================================
    # 3. Calculo do centroide
    # ========================================================

    def CalcCentroid(self):
        coordinates = self.GetPhysicalCoordinates()
        self.Centroid = np.mean(coordinates, axis=0)

    # ========================================================
    # 4. Matriz de rigidez geometrica
    # ========================================================

    def CalcKgeo(self):
        self.CalcGeometry()
        mHua = np.array([
            [ 2.0,  1.0,  1.0, -4.0],
            [ 1.0,  2.0,  1.0, -4.0],
            [ 1.0,  1.0,  2.0, -4.0],
            [-4.0, -4.0, -4.0, 12.0]], dtype=float)
        self.KGeo = (self.Area / 12.0) * mHua
        self.CalcKHua()

    # ========================================================
    # 5. Definicao da impedancia de contato
    # ========================================================

    def SetZContact(self, zc):
        zc = float(zc)
        if not np.isfinite(zc) or zc <= 0:
            raise ValueError("LinearSurfaceHua: impedancia de ""contato deve ser positiva e finita.")
        self.ZContact = zc
        self.Rho = zc
        self.Sigma = 1.0 / zc
        if self.KGeo is not None:
            self.CalcKHua()

    # ========================================================
    # 6. Matriz de rigidez incluindo a impedancia
    # ========================================================

    def CalcKHua(self):
        if self.KGeo is None:
            raise ValueError("LinearSurfaceHua: KGeo not calculated.")
        self.KHua = self.KGeo / self.ZContact
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        