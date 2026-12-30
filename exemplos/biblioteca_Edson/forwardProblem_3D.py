# -*- coding: utf-8 -*-
"""
Created on Mon Dec 28 22:21:05 2026

@author: rodgr
"""


# -*- coding: utf-8 -*-

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from time import perf_counter



class forward_problem_3D:

    def __init__(
        self,
        mymesh,
        V_imposto=None,
        Pcorrente=None,
        SkipPattern=3,
        VirtualNode=True,
        I=1.0e-3,
        name=None,
        imageSave=False
    ):

        # =====================================================
        # 1. Validacao da malha
        # =====================================================
        if not hasattr(mymesh, "KGlobal"):
            raise TypeError("Parametro incorreto: mymesh.")
        if mymesh.dim != 3:
            raise ValueError("A malha deve ser tridimensional.")
        self.mymesh = mymesh
        self.NumberOfNodes = mymesh.NumberOfNodes
        self.NumberOfElectrodes = mymesh.NumberOfElectrodes
        # =====================================================
        # 2. Parametros do problema direto
        # =====================================================
        self.name = name
        self.imageSave = imageSave
        self.SkipPattern = SkipPattern
        self.VirtualNode = VirtualNode
        self.I = I

        # =====================================================
        # 3. Variaveis do problema direto
        # =====================================================
        self.KGlobal = None
        self.corrente = None
        self.vetor_corrente_cond_contorno = None
        self.Vmedido = None
        self.Vmedido_eletrodos = None
        self.Solver = None    
        self.FactorizationTime = None
        self.FactorizedMatrix = None       
        self.NumberOfFactorizations = 0
        
        # Resultados do problema direto
        self.V = None
        self.ResidualMatrix = None
        self.RelativeResidual = None
        self.IndividualResiduals = None
        self.SolutionTime = None
        # Potenciais eletricos
        self.V_nos = None
        self.V_FEM = None
        # =====================================================
        # 4. Potencial eletrico de referencia
        # =====================================================

        if V_imposto is None:
            V_imposto = [[self.mymesh.GndNode, 0.0]]
        self.V_imposto = V_imposto

        # =====================================================
        # 5. Matriz de correntes
        # =====================================================

        # O padrao Skip-3 sera implementado na etapa 12.2.

        #if Pcorrente is not None:
        #    self.corrente = np.array(Pcorrente, dtype=float, copy=True)     
        self.CurrentPatterns = None
        self.InjectionNodes = None
        self.ReturnNodes = None
        self.NumberOfPatterns = 0
        if Pcorrente is not None:
            self.corrente = np.array(Pcorrente, dtype=float, copy=True)
            if (self.corrente.ndim != 2
                or self.corrente.shape[0] != self.NumberOfNodes
                or self.corrente.shape[1] == 0):
                raise ValueError("Dimensao incorreta de Pcorrente.")
            if not np.all(np.isfinite(self.corrente)):
                raise ValueError("Pcorrente possui valores invalidos.")
            self.NumberOfPatterns = self.corrente.shape[1]
        else:
            self.BuildCurrentPatterns()


    # =========================================================
    # Construcao da matriz de correntes
    # =========================================================

    def BuildCurrentPatterns(self):

        # =====================================================
        # 1. Parametros da malha
        # =====================================================

        N = self.NumberOfNodes

        Nel = self.NumberOfElectrodes

        if Nel < 2:
            raise ValueError(
                "Sao necessarios pelo menos dois eletrodos."
            )

        if not self.VirtualNode:
            raise ValueError(
                "O modelo 3D utiliza nos virtuais."
            )

        # =====================================================
        # 2. Validacao do padrao Skip
        # =====================================================

        if (
            not isinstance(self.SkipPattern, (int, np.integer))
            or isinstance(self.SkipPattern, (bool, np.bool_))
        ):
            raise TypeError(
                "SkipPattern deve ser um numero inteiro."
            )

        if self.SkipPattern < 0 or self.SkipPattern > Nel - 2:
            raise ValueError(
                f"SkipPattern deve estar entre 0 e {Nel - 2}."
            )

        # =====================================================
        # 3. Validacao da corrente eletrica
        # =====================================================

        I = float(self.I)

        if not np.isfinite(I) or I <= 0.0:
            raise ValueError(
                "A corrente de injecao deve ser positiva e finita."
            )

        # =====================================================
        # 4. Identificacao dos nos virtuais
        # =====================================================

        if not hasattr(self.mymesh, "ElectrodeNodes"):
            raise ValueError(
                "Os nos virtuais ainda nao foram definidos."
            )

        ElectrodeNodes = np.asarray(
            self.mymesh.ElectrodeNodes
        )

        if ElectrodeNodes.shape != (Nel,):
            raise ValueError(
                "Numero incorreto de nos virtuais."
            )

        if not np.issubdtype(
            ElectrodeNodes.dtype,
            np.integer
        ):
            raise TypeError(
                "Os indices dos nos virtuais devem ser inteiros."
            )

        if np.unique(ElectrodeNodes).size != Nel:
            raise ValueError(
                "Existem nos virtuais duplicados."
            )

        if (
            np.any(ElectrodeNodes < 0)
            or np.any(ElectrodeNodes >= N)
        ):
            raise ValueError(
                "Indices invalidos dos nos virtuais."
            )

        # =====================================================
        # 5. Verificacao dos nos fisicos e virtuais
        # =====================================================

        Nfisicos = self.mymesh.NumberOfPhysicalNodes

        if N != Nfisicos + Nel:
            raise ValueError(
                "Numero total de nos incompativel."
            )

        expected_nodes = np.arange(
            Nfisicos,
            N,
            dtype=int
        )

        if not np.array_equal(
            ElectrodeNodes,
            expected_nodes
        ):
            raise ValueError(
                "Numeracao incorreta dos nos virtuais."
            )

        # =====================================================
        # 6. Verificacao dos grupos fisicos
        # =====================================================

        if not hasattr(self.mymesh, "ElectrodeTagToNode"):
            raise ValueError(
                "Associacao entre eletrodos e nos nao definida."
            )

        for k in range(Nel):

            tag = 5001 + k

            noh_esperado = ElectrodeNodes[k]

            noh_associado = (
                self.mymesh.ElectrodeTagToNode.get(tag)
            )

            if noh_associado != noh_esperado:
                raise ValueError(
                    f"Associacao incorreta para o eletrodo {k + 1}."
                )

        # =====================================================
        # 7. Verificacao do no de referencia
        # =====================================================

        if self.mymesh.GndNode in ElectrodeNodes:
            raise ValueError(
                "O no GND nao pode ser um no virtual."
            )

        # =====================================================
        # 8. Indices dos eletrodos de injecao e retorno
        # =====================================================

        injecao = np.arange(
            Nel,
            dtype=int
        )

        retorno = (
            injecao + self.SkipPattern + 1
        ) % Nel

        # =====================================================
        # 9. Identificacao dos nos globais
        # =====================================================

        InjectionNodes = ElectrodeNodes[injecao]

        ReturnNodes = ElectrodeNodes[retorno]

        # =====================================================
        # 10. Construcao da matriz de correntes
        # =====================================================

        corrente = np.zeros(
            (N, Nel),
            dtype=float
        )

        padroes = np.arange(
            Nel,
            dtype=int
        )

        corrente[InjectionNodes, padroes] = I

        corrente[ReturnNodes, padroes] = -I

        # =====================================================
        # 11. Verificacao da conservacao da corrente
        # =====================================================

        if not np.allclose(
            np.sum(corrente, axis=0),
            0.0,
            rtol=0.0,
            atol=1.0e-12 * I
        ):
            raise ValueError(
                "Os padroes nao conservam a corrente eletrica."
            )

        # =====================================================
        # 12. Armazenamento dos resultados
        # =====================================================

        self.corrente = corrente

        self.NumberOfPatterns = Nel

        # Numeracao dos eletrodos iniciando em 1.

        self.CurrentPatterns = np.column_stack(
            (injecao + 1, retorno + 1)
        )

        # Indices dos nos globais iniciando em 0.

        self.InjectionNodes = InjectionNodes

        self.ReturnNodes = ReturnNodes

        # =====================================================
        # 13. Invalidacao dos resultados anteriores
        # =====================================================

        self.KGlobal = None

        self.vetor_corrente_cond_contorno = None

        self.Vmedido = None

        self.Vmedido_eletrodos = None

        self.Solver = None

        return self.corrente


    # =========================================================
    # Aplicacao das condicoes de contorno
    # =========================================================

    def apply_boundary_conditions_sparse(self):

        # =====================================================
        # 1. Verificacao da matriz global
        # =====================================================

        if self.mymesh.KGlobal is None:
            raise ValueError(
                "A matriz global ainda nao foi montada."
            )

        if not sp.issparse(self.mymesh.KGlobal):
            raise TypeError(
                "A matriz global deve ser esparsa."
            )

        N = self.NumberOfNodes

        K_original = self.mymesh.KGlobal.tocsr()

        if K_original.shape != (N, N):
            raise ValueError(
                "Dimensao incorreta da matriz global."
            )

        if not np.all(np.isfinite(K_original.data)):
            raise ValueError(
                "A matriz global possui valores invalidos."
            )

        # =====================================================
        # 2. Verificacao da matriz de correntes
        # =====================================================

        if self.corrente is None:
            raise ValueError(
                "A matriz de correntes ainda nao foi definida."
            )

        corrente = np.asarray(
            self.corrente,
            dtype=float
        )

        if corrente.ndim != 2 or corrente.shape[0] != N:
            raise ValueError(
                "Dimensao incorreta da matriz de correntes."
            )

        if corrente.shape[1] == 0:
            raise ValueError(
                "Nenhum padrao de corrente foi definido."
            )

        if not np.all(np.isfinite(corrente)):
            raise ValueError(
                "A matriz de correntes possui valores invalidos."
            )

        # =====================================================
        # 3. Validacao dos potenciais impostos
        # =====================================================

        nos_impostos = []
        valores_impostos = []

        for noh, valor in self.V_imposto:

            if not isinstance(noh, (int, np.integer)):
                raise TypeError(
                    "O indice do no deve ser inteiro."
                )

            if noh < 0 or noh >= N:
                raise ValueError(
                    f"Indice de no invalido: {noh}"
                )

            valor = float(valor)

            if not np.isfinite(valor):
                raise ValueError(
                    "Potencial imposto invalido."
                )

            nos_impostos.append(int(noh))
            valores_impostos.append(valor)

        if len(nos_impostos) == 0:
            raise ValueError(
                "Nenhum potencial de referencia foi definido."
            )

        if len(set(nos_impostos)) != len(nos_impostos):
            raise ValueError(
                "Existem nos de referencia duplicados."
            )

        nos_impostos = np.asarray(
            nos_impostos,
            dtype=int
        )

        valores_impostos = np.asarray(
            valores_impostos,
            dtype=float
        )

        # =====================================================
        # 4. Copia da matriz de correntes
        # =====================================================

        RHS = corrente.copy()

        # =====================================================
        # 5. Correcao para potenciais impostos nao nulos
        # =====================================================

        correcao = (
            K_original[:, nos_impostos]
            @ valores_impostos
        )

        RHS -= correcao[:, None]

        # =====================================================
        # 6. Construcao da matriz diagonal de projecao
        # =====================================================

        mascara = np.ones(N, dtype=float)

        mascara[nos_impostos] = 0.0

        D = sp.diags(
            mascara,
            format="csr"
        )

        # =====================================================
        # 7. Eliminacao das linhas e colunas impostas
        # =====================================================

        K_modificada = D @ K_original @ D

        # =====================================================
        # 8. Insercao dos valores unitarios na diagonal
        # =====================================================

        diagonal_imposta = np.zeros(N, dtype=float)

        diagonal_imposta[nos_impostos] = 1.0

        K_modificada = K_modificada + sp.diags(diagonal_imposta, format="csr")

        # =====================================================
        # 9. Atualizacao do lado direito
        # =====================================================

        RHS[nos_impostos, :] = valores_impostos[:, None]

        # =====================================================
        # 10. Organizacao da matriz esparsa
        # =====================================================

        K_modificada = K_modificada.tocsr()

        K_modificada.sum_duplicates()
        K_modificada.eliminate_zeros()
        K_modificada.sort_indices()

        # =====================================================
        # 11. Armazenamento dos resultados
        # =====================================================

        self.KGlobal = K_modificada

        self.vetor_corrente_cond_contorno = RHS

        # Invalida uma eventual fatoracao anterior.

        self.Solver = None

        return self.KGlobal


    # =========================================================
    # Fatoracao esparsa da matriz de rigidez global
    # =========================================================

    def FactorizeKGlobal(self, force=False):

        # =====================================================
        # 1. Verificacao da existencia da matriz global
        # =====================================================

        if self.KGlobal is None:

            raise ValueError(
                "A matriz global condicionada ainda "
                "nao foi construida."
            )

        # =====================================================
        # 2. Verificacao do formato esparso
        # =====================================================

        if not sp.issparse(self.KGlobal):

            raise TypeError(
                "A matriz global deve estar "
                "no formato esparso."
            )

        # =====================================================
        # 3. Verificacao das dimensoes
        # =====================================================

        N = self.NumberOfNodes

        if self.KGlobal.shape != (N, N):

            raise ValueError(
                "Dimensao incorreta da matriz global."
            )

        # =====================================================
        # 4. Verificacao dos valores numericos
        # =====================================================

        if not np.all(
            np.isfinite(self.KGlobal.data)
        ):

            raise ValueError(
                "A matriz global possui NaN ou infinito."
            )

        # =====================================================
        # 5. Verificacao do no de referencia
        # =====================================================

        gnd = self.mymesh.GndNode

        if (
            not isinstance(gnd, (int, np.integer))
            or gnd < 0
            or gnd >= N
        ):

            raise ValueError(
                "Indice invalido do no GND."
            )

        # =====================================================
        # 6. Verificacao da condicao de referencia
        # =====================================================

        linha_gnd = (
            self.KGlobal.getrow(gnd).toarray().ravel()
        )

        coluna_gnd = (
            self.KGlobal.getcol(gnd).toarray().ravel()
        )

        referencia = np.zeros(N, dtype=float)

        referencia[gnd] = 1.0

        if not np.allclose(
            linha_gnd,
            referencia,
            rtol=0.0,
            atol=1.0e-12
        ):

            raise ValueError(
                "A linha GND nao foi modificada corretamente."
            )

        if not np.allclose(
            coluna_gnd,
            referencia,
            rtol=0.0,
            atol=1.0e-12
        ):

            raise ValueError(
                "A coluna GND nao foi modificada corretamente."
            )

        # =====================================================
        # 7. Reutilizacao da fatoracao existente
        # =====================================================

        if (
            not force
            and self.Solver is not None
            and self.FactorizedMatrix is self.KGlobal
        ):
        # Esse if evita realizar uma nova fatoração quando a matriz condicionada 
        # continua sendo o mesmo objeto e o operador de solução permanece válido.
            print(
                "Reutilizando a fatoracao existente."
            )

            return self.Solver

        # =====================================================
        # 8. Invalidacao da fatoracao anterior
        # =====================================================

        self.Solver = None

        self.FactorizedMatrix = None

        self.FactorizationTime = None

        # =====================================================
        # 9. Conversao CSR para CSC
        # =====================================================
        # O comando K_csc cria uma representação independente da matriz global no formato CSC.
        K_csc = self.KGlobal.astype(np.float64, copy=True).tocsc()
        # Os comandos seguintes consolidam componentes duplicados, eliminam zeros 
        # explicitamente armazenados e ordenam os índices.
        K_csc.sum_duplicates()
        K_csc.eliminate_zeros()
        K_csc.sort_indices()

        # =====================================================
        # 10. Fatoracao esparsa
        # =====================================================

        tempo_inicial = perf_counter()

        try:

            solver = factorized(K_csc)
            # solver não é uma matriz inversa. 
            # Trata-se de uma função que permite resolver um sistema linear.

        except RuntimeError as erro:

            raise RuntimeError(
                "Falha na fatoracao da matriz global. "
                "Verifique a singularidade, a conectividade "
                "da malha e a condicao de referencia."
            ) from erro

        tempo_final = perf_counter()

        # =====================================================
        # 11. Armazenamento dos resultados
        # =====================================================

        self.Solver = solver

        self.FactorizedMatrix = self.KGlobal

        self.FactorizationTime = (
            tempo_final - tempo_inicial
        )

        self.NumberOfFactorizations += 1

        # =====================================================
        # 12. Apresentacao dos resultados
        # =====================================================

        print("=" * 65)
        print("FATORACAO ESPARSA 3D")
        print("Dimensao da matriz:", K_csc.shape)
        print("Formato original:", self.KGlobal.format)
        print("Formato utilizado:", K_csc.format)
        print("Componentes nao nulos:", K_csc.nnz)
        print("Tempo de fatoracao (s):", self.FactorizationTime)
        print("Numero de fatoracoes:", self.NumberOfFactorizations)
        print("Fatoracao concluida com sucesso.")
        print("=" * 65)
        return self.Solver

    def Solve(self):

        """
        Resolve o problema direto anisotropico 3D
        para todos os padroes de injecao.

        A fatoracao esparsa da matriz de rigidez
        global condicionada e reutilizada para
        todos os vetores de corrente.

        Returns
        -------
        V : numpy.ndarray
            Matriz de potenciais eletricos.
        """

        from time import perf_counter

        # =====================================================
        # 1. Validacao da matriz global
        # =====================================================

        if self.KGlobal is None:

            raise ValueError(
                "A matriz global condicionada "
                "ainda nao foi construida."
            )

        # =====================================================
        # 2. Validacao da matriz de correntes
        # =====================================================

        if self.vetor_corrente_cond_contorno is None:

            raise ValueError(
                "A matriz de correntes condicionada "
                "ainda nao foi construida."
            )

        B = np.asarray(
            self.vetor_corrente_cond_contorno,
            dtype=float
        )

        expected_shape = (
            self.NumberOfNodes,
            self.NumberOfPatterns
        )

        if B.shape != expected_shape:

            raise ValueError(
                f"Dimensao incorreta da matriz de correntes. "
                f"Esperado: {expected_shape}. "
                f"Recebido: {B.shape}."
            )

        if not np.all(np.isfinite(B)):

            raise ValueError(
                "A matriz de correntes possui "
                "NaN ou infinito."
            )

        # =====================================================
        # 3. Fatoracao da matriz global
        # =====================================================

        self.FactorizeKGlobal()

        if self.Solver is None:

            raise RuntimeError(
                "O Solver nao foi inicializado."
            )

        # =====================================================
        # 4. Inicializacao da matriz de potenciais
        # =====================================================

        V = np.zeros(
            expected_shape,
            dtype=float
        )

        # =====================================================
        # 5. Inicializacao do contador de tempo
        # =====================================================

        t_inicio = perf_counter()

        # =====================================================
        # 6. Solucao dos padroes de injecao
        # =====================================================

        for p in range(self.NumberOfPatterns):

            V[:, p] = self.Solver(
                B[:, p]
            )

        tempo_solucao = (
            perf_counter() - t_inicio
        )

        # =====================================================
        # 7. Validacao dos potenciais calculados
        # =====================================================

        if not np.all(np.isfinite(V)):

            raise RuntimeError(
                "A solucao possui NaN ou infinito."
            )

        # =====================================================
        # 8. Calculo da matriz de residuos
        # =====================================================

        R = self.KGlobal @ V - B

        norma_B = np.linalg.norm(
            B,
            ord="fro"
        )

        norma_R = np.linalg.norm(
            R,
            ord="fro"
        )

        if norma_B > 0.0:

            residuo_relativo = (
                norma_R / norma_B
            )

        else:

            residuo_relativo = norma_R

        # =====================================================
        # 9. Residuos individuais
        # =====================================================

        normas_B = np.linalg.norm(
            B,
            axis=0
        )

        normas_R = np.linalg.norm(
            R,
            axis=0
        )

        residuos_individuais = np.divide(
            normas_R,
            normas_B,
            out=normas_R.copy(),
            where=normas_B > 0.0
        )

        # =====================================================
        # 10. Armazenamento dos resultados
        # =====================================================

        self.V = V

        self.ResidualMatrix = R

        self.RelativeResidual = residuo_relativo

        self.IndividualResiduals = (
            residuos_individuais
        )

        self.SolutionTime = tempo_solucao

        # =====================================================
        # 11. Apresentacao dos resultados
        # =====================================================

        print("=" * 65)

        print("SOLUCAO DO PROBLEMA DIRETO 3D")

        print(
            "Numero de nos:",
            self.NumberOfNodes
        )

        print(
            "Numero de padroes:",
            self.NumberOfPatterns
        )

        print(
            "Dimensao dos potenciais:",
            self.V.shape
        )

        print(
            "Numero de potenciais:",
            self.V.size
        )

        print(
            "Numero de fatoracoes:",
            self.NumberOfFactorizations
        )

        print(
            "Tempo de fatoracao (s):",
            self.FactorizationTime
        )

        print(
            "Tempo de solucao (s):",
            self.SolutionTime
        )

        print(
            "Tempo medio por padrao (s):",
            self.SolutionTime /
            self.NumberOfPatterns
        )

        print(
            "Potencial minimo (V):",
            np.min(self.V)
        )

        print(
            "Potencial maximo (V):",
            np.max(self.V)
        )

        print(
            "Residuo relativo global:",
            self.RelativeResidual
        )

        print(
            "Maior residuo individual:",
            np.max(self.IndividualResiduals)
        )

        print("=" * 65)

        return self.V


    def ExtractPotentials(self):

        """
        Extrai os potenciais eletricos dos nos fisicos
        e dos nos virtuais associados aos eletrodos.

        Returns
        -------
        V_nos : ndarray
            Potenciais eletricos dos nos fisicos.

        V_FEM : ndarray
            Potenciais eletricos dos eletrodos.
        """

        # =====================================================
        # 1. Verificacao da solucao
        # =====================================================

        if self.V is None:

            raise ValueError(
                "O problema direto ainda nao foi resolvido."
            )

        V = np.asarray(self.V, dtype=float)

        # =====================================================
        # 2. Informacoes da malha
        # =====================================================

        Nn = self.mymesh.NumberOfPhysicalNodes
        Nel = self.mymesh.NumberOfElectrodes
        Ntotal = self.mymesh.NumberOfNodes

        electrode_nodes = np.asarray(
            self.mymesh.ElectrodeNodes
        )

        # =====================================================
        # 3. Validacao das dimensoes
        # =====================================================

        if V.ndim != 2:

            raise ValueError(
                "A matriz de potenciais deve ser bidimensional."
            )

        if V.shape[0] != Ntotal:

            raise ValueError(
                "Numero incorreto de potenciais eletricos."
            )

        if V.shape[1] == 0:

            raise ValueError(
                "Nenhum padrao de injecao encontrado."
            )

        if not np.all(np.isfinite(V)):

            raise ValueError(
                "A matriz de potenciais possui NaN ou infinito."
            )

        if Ntotal != Nn + Nel:

            raise ValueError(
                "Numero total de nos inconsistente."
            )

        # =====================================================
        # 4. Validacao dos nos virtuais
        # =====================================================

        if electrode_nodes.shape != (Nel,):

            raise ValueError(
                "Dimensao incorreta dos nos virtuais."
            )

        if not np.issubdtype(
            electrode_nodes.dtype, np.integer
        ):

            raise ValueError(
                "Os indices dos nos virtuais devem ser inteiros."
            )

        expected_nodes = np.arange(Nn, Ntotal)

        if not np.array_equal(
            electrode_nodes, expected_nodes
        ):

            raise ValueError(
                "Numeracao incorreta dos nos virtuais."
            )

        # =====================================================
        # 5. Extracao dos potenciais fisicos
        # =====================================================

        self.V_nos = V[:Nn, :].copy()

        # =====================================================
        # 6. Extracao dos potenciais dos eletrodos
        # =====================================================

        self.V_FEM = V[electrode_nodes, :].copy()

        # =====================================================
        # 7. Apresentacao dos resultados
        # =====================================================

        print("=" * 65)
        print("EXTRACAO DOS POTENCIAIS ELETRICOS 3D")
        print("=" * 65)

        print("Dimensao de V:", V.shape)

        print(
            "Dimensao de V_nos:",
            self.V_nos.shape
        )

        print(
            "Dimensao de V_FEM:",
            self.V_FEM.shape
        )

        print(
            "Potencial fisico minimo (V):",
            np.min(self.V_nos)
        )

        print(
            "Potencial fisico maximo (V):",
            np.max(self.V_nos)
        )

        print(
            "Potencial dos eletrodos minimo (V):",
            np.min(self.V_FEM)
        )

        print(
            "Potencial dos eletrodos maximo (V):",
            np.max(self.V_FEM)
        )

        print("=" * 65)
        print("Extracao concluida com sucesso.")
        print("=" * 65)

        return self.V_nos, self.V_FEM
























