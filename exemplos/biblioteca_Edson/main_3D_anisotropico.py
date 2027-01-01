# -*- coding: utf-8 -*-
"""
Programa principal - Problema direto anisotropico 3D (MEF / TIE).

Etapas 12.4 e 12.5:
    leitura da malha, atribuicao de sigma e z, montagem esparsa,
    aplicacao da referencia GND, solucao dos padroes de corrente,
    validacao, extracao, armazenamento e visualizacao dos potenciais.

Usa as classes existentes em mesh.py, elements.py e forwardProblem_3D.py.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

import mesh
import forwardProblem_3D
from teste_solucao_direta_3D import ValidarSolucao3D


# ================================================================
# 1. CONFIGURACAO DO EXPERIMENTO
# ================================================================

PASTA = Path(__file__).resolve().parent
NOME_MALHA = PASTA / "cilindro_3D_16eletrodos.msh"

NUMERO_ELETRODOS = 16
SKIP_PATTERN = 3
CORRENTE = 1.0e-3       # A
Z_CONTATO = 1.0         # ohm.m^2 (valor adotado no teste)
TOL = 1.0e-10

# A: isotropico; B: anisotropico diagonal; C: anisotropico completo.
CASO = "C"

# Ordem: Sxx, Sxy, Sxz, Syy, Syz, Szz (S/m).
CASOS = {
    "A": ("isotropico", [3.0, 0.0, 0.0, 3.0, 0.0, 3.0]),
    "B": ("anisotropico_diagonal", [3.0, 0.0, 0.0, 2.0, 0.0, 1.0]),
    "C": ("anisotropico_completo", [3.0, 0.5, 0.4, 2.0, 0.3, 1.0]),
}

# O teste existente foi escrito para o cilindro original e Skip-3.
VALIDAR_SOLUCAO = True

PADRAO_VISUALIZACAO = 1    # Numeracao iniciando em 1.
MOSTRAR_GRAFICOS = True
MOSTRAR_3D = False         # True requer PyVista e suporte grafico.


# ================================================================
# 2. VISUALIZACAO DOS POTENCIAIS
# ================================================================

def PlotPotenciaisEletrodos(problema, padrao):
    """Mostra U dos 16 eletrodos e a matriz de potenciais dos eletrodos."""

    V_FEM = problema.V_FEM
    Nel, Np = V_FEM.shape

    if not 1 <= padrao <= Np:
        raise ValueError("Padrao de visualizacao invalido.")

    p = padrao - 1
    eletrodos = np.arange(1, Nel + 1)
    injecao, retorno = problema.CurrentPatterns[p]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(eletrodos, 1.0e3 * V_FEM[:, p], "o-", label="Potencial")
    ax.scatter(injecao, 1.0e3 * V_FEM[injecao - 1, p],
               color="tab:red", s=70, label="Injecao", zorder=3)
    ax.scatter(retorno, 1.0e3 * V_FEM[retorno - 1, p],
               color="tab:blue", s=70, label="Retorno", zorder=3)
    ax.set(xlabel="Eletrodo", ylabel="Potencial (mV)",
           title=f"Padrao {padrao}: E{injecao} -> E{retorno}",
           xticks=eletrodos)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(8, 7))
    valores = 1.0e3 * V_FEM
    limite = np.max(np.abs(valores))
    imagem = ax.imshow(valores, cmap="coolwarm",
                       vmin=-limite, vmax=limite, aspect="auto")
    fig.colorbar(imagem, ax=ax, label="Potencial (mV)")
    ax.set(xlabel="Padrao de injecao", ylabel="Eletrodo",
           title="Matriz de potenciais dos eletrodos",
           xticks=np.arange(Np), yticks=np.arange(Nel))
    ax.set_xticklabels(np.arange(1, Np + 1))
    ax.set_yticklabels(eletrodos)
    fig.tight_layout()
    plt.show()


def PlotPotencial3D(MinhaMalha, V_nos, padrao):
    """Visualiza o potencial fisico interpolado nos tetraedros."""

    try:
        import pyvista as pv
    except ImportError:
        print("PyVista nao instalado. Resultados numericos preservados.")
        return

    if not 1 <= padrao <= V_nos.shape[1]:
        raise ValueError("Padrao de visualizacao invalido.")

    Nn = MinhaMalha.NumberOfPhysicalNodes
    pontos = MinhaMalha.Coordinates[:Nn, :]
    tetra = np.asarray(MinhaMalha.msh_topology, dtype=np.int64)

    # Formato VTK: numero de vertices (4), seguido pelos indices.
    cells = np.column_stack(
        (np.full(tetra.shape[0], 4, dtype=np.int64), tetra)
    ).ravel()
    celltypes = np.full(tetra.shape[0], pv.CellType.TETRA,
                        dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells, celltypes, pontos)
    grid.point_data["Potencial (mV)"] = 1.0e3 * V_nos[:, padrao - 1]

    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars="Potencial (mV)",
                     cmap="coolwarm", show_edges=False)
    plotter.add_text(f"Potencial eletrico - Padrao {padrao}", font_size=12)
    plotter.add_axes()
    plotter.show()


# ================================================================
# 3. PROGRAMA PRINCIPAL
# ================================================================

def runForwardProblem3D():
    tempo_inicio = perf_counter()

    if CASO not in CASOS:
        raise ValueError("CASO deve ser A, B ou C.")

    if not NOME_MALHA.is_file():
        raise FileNotFoundError(
            f"Malha nao encontrada: {NOME_MALHA}. "
            "Verifique NOME_MALHA no inicio do programa."
        )

    if VALIDAR_SOLUCAO and (NUMERO_ELETRODOS != 16 or SKIP_PATTERN != 3):
        raise ValueError(
            "ValidarSolucao3D foi escrito para 16 eletrodos e Skip-3. "
            "Adapte o teste para outro padrao ou desative VALIDAR_SOLUCAO."
        )

    nome_caso, componentes = CASOS[CASO]
    Sxx, Sxy, Sxz, Syy, Syz, Szz = componentes
    tensor = np.array([
        [Sxx, Sxy, Sxz],
        [Sxy, Syy, Syz],
        [Sxz, Syz, Szz],
    ], dtype=float)

    print("=" * 65)
    print("PROBLEMA DIRETO ANISOTROPICO 3D")
    print("Caso:", CASO, "-", nome_caso)
    print("Tensor de condutividade (S/m):\n", tensor)
    print("Autovalores:", np.linalg.eigvalsh(tensor))
    print("Impedancia de contato (ohm.m^2):", Z_CONTATO)
    print("Corrente de injecao (A):", CORRENTE)
    print("SkipPattern:", SKIP_PATTERN)
    print("=" * 65)

    # ------------------------------------------------------------
    # 3.1. Leitura da malha e instanciacao dos elementos
    # ------------------------------------------------------------

    MinhaMalha = mesh.HuaElectrodes3DAnisotropic(
        NumberOfEletrodes=NUMERO_ELETRODOS,
        nome_msh=str(NOME_MALHA)
    )
    MinhaMalha.ReadMesh()

    Nt = MinhaMalha.NumberOfPhysicalElements
    Nn = MinhaMalha.NumberOfPhysicalNodes
    Nel = MinhaMalha.NumberOfElectrodes
    Ntotal = MinhaMalha.NumberOfNodes

    if VALIDAR_SOLUCAO and (Ntotal, Nel) != (6416, 16):
        raise ValueError(
            "O teste ValidarSolucao3D exige o cilindro original "
            "com 6400 nos fisicos e 16 virtuais. "
            "Para outra malha, adapte o teste ou desative VALIDAR_SOLUCAO."
        )

    # ------------------------------------------------------------
    # 3.2. Atribuicao dos tensores de condutividade
    # ------------------------------------------------------------
    # Por enquanto o meio e homogeneo: mesmo tensor nos Nt tetraedros.

    sigma_vec = np.tile(componentes, (Nt, 1))
    MinhaMalha.SetSigmaAnisotropicElementsHua3D(sigma_vec)

    # ------------------------------------------------------------
    # 3.3. Atribuicao das impedancias de contato
    # ------------------------------------------------------------

    z_vec = np.full(Nel, Z_CONTATO, dtype=float)
    MinhaMalha.SetZContactElectrodes3D(z_vec)

    # ------------------------------------------------------------
    # 3.4. Montagem esparsa da matriz global original
    # ------------------------------------------------------------

    K_global = MinhaMalha.CalcKGlobalSparse3D()
    print("K_global.shape:", K_global.shape)
    print("Formato:", K_global.format)
    print("Componentes nao nulos:", K_global.nnz)

    # ------------------------------------------------------------
    # 3.5. Construcao do problema direto e matriz de correntes
    # ------------------------------------------------------------

    problema = forwardProblem_3D.forward_problem_3D(
        MinhaMalha,
        V_imposto=[[MinhaMalha.GndNode, 0.0]],
        Pcorrente=None,
        SkipPattern=SKIP_PATTERN,
        VirtualNode=True,
        I=CORRENTE,
        name=f"Caso_{CASO}_{nome_caso}"
    )

    # ------------------------------------------------------------
    # 3.6. Condicao de referencia, fatoracao e solucao
    # ------------------------------------------------------------

    problema.apply_boundary_conditions_sparse()

    # Solve() ja realiza FactorizeKGlobal() e resolve todos os padroes.
    V = problema.Solve()

    if problema.NumberOfFactorizations != 1:
        raise RuntimeError("Era esperada uma unica fatoracao.")

    # ------------------------------------------------------------
    # 3.7. Validacao da solucao - Etapa 12.4
    # ------------------------------------------------------------

    if VALIDAR_SOLUCAO:
        testes_solucao = ValidarSolucao3D(
            problema,
            gnd_node=MinhaMalha.GndNode,
            tol=TOL
        )
        if not all(testes_solucao.values()):
            # Nao salva dados reprovados como resultados validados.
            raise RuntimeError(
                "Um ou mais testes da Etapa 12.4 falharam. "
                "Verifique o relatorio acima."
            )

    # Verifica o sistema ORIGINAL tambem, inclusive a linha do GND.
    # A referencia e apenas uma escolha de potencial, nao um sumidouro.
    R_original = K_global @ V - problema.corrente
    erro_original = (
        np.linalg.norm(R_original, ord="fro") /
        np.linalg.norm(problema.corrente, ord="fro")
    )
    print("Residuo relativo do sistema original:", erro_original)

    if not np.isfinite(erro_original) or erro_original > TOL:
        raise RuntimeError("Residuo do sistema original acima da tolerancia.")

    # ------------------------------------------------------------
    # 3.8. Extracao e validacao dos potenciais - Etapa 12.5
    # ------------------------------------------------------------

    V_nos, V_FEM = problema.ExtractPotentials()
    Np = problema.NumberOfPatterns

    testes_extracao = {
        "Dimensao de V": V.shape == (Ntotal, Np),
        "Dimensao de V_nos": V_nos.shape == (Nn, Np),
        "Dimensao de V_FEM": V_FEM.shape == (Nel, Np),
        "Valores finitos": np.isfinite(V).all(),
        "Potenciais fisicos corretos":
            np.array_equal(V_nos, V[:Nn, :]),
        "Potenciais dos eletrodos corretos":
            np.array_equal(V_FEM, V[MinhaMalha.ElectrodeNodes, :]),
        "Reconstrucao exata de V":
            np.array_equal(np.vstack((V_nos, V_FEM)), V),
        "Potencial GND nulo":
            np.allclose(V_nos[MinhaMalha.GndNode, :], 0.0,
                        atol=TOL, rtol=0.0),
        "Resultado da extracao independente de V":
            not np.shares_memory(V_nos, V)
            and not np.shares_memory(V_FEM, V),
    }

    print("=" * 65)
    print("VALIDACAO BASICA DA EXTRACAO - ETAPA 12.5")
    for nome, resultado in testes_extracao.items():
        print(f"{nome}: {resultado}")
    print("Testes aprovados:",
          sum(bool(r) for r in testes_extracao.values()),
          "/", len(testes_extracao))
    print("Validacao completa:", all(testes_extracao.values()))
    print("=" * 65)

    if not all(testes_extracao.values()):
        raise RuntimeError("Falha na validacao da extracao dos potenciais.")

    # ------------------------------------------------------------
    # 3.9. Armazenamento dos resultados (sempre em V)
    # ------------------------------------------------------------

    pasta_saida = PASTA / "resultados_3D" / f"Caso_{CASO}_{nome_caso}"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    np.save(pasta_saida / "V.npy", V)
    np.save(pasta_saida / "V_nos.npy", V_nos)
    np.save(pasta_saida / "V_FEM.npy", V_FEM)

    # Dados para reproduzir os resultados e visualizar posteriormente.
    np.savez(
        pasta_saida / "dados_simulacao.npz",
        sigma_vec=sigma_vec,
        tensor=tensor,
        z_vec=z_vec,
        corrente=problema.corrente,
        padroes=problema.CurrentPatterns,
        nos_eletrodos=MinhaMalha.ElectrodeNodes,
        coordenadas=MinhaMalha.Coordinates[:Nn, :],
        tetraedros=MinhaMalha.msh_topology,
        gnd=MinhaMalha.GndNode,
        skip=SKIP_PATTERN,
        amplitude_corrente=CORRENTE,
        residuo_relativo=problema.RelativeResidual,
        residuo_original=erro_original,
        validacao_12_4_executada=VALIDAR_SOLUCAO,
        unidade_potencial="V",
    )

    print("Resultados em:", pasta_saida)
    print("Tempo total de calculo e validacao (s):",
          perf_counter() - tempo_inicio)
    print("V.shape:", V.shape)
    print("V_nos.shape:", V_nos.shape)
    print("V_FEM.shape:", V_FEM.shape)

    # ------------------------------------------------------------
    # 3.10. Visualizacao - unidades convertidas apenas nos graficos
    # ------------------------------------------------------------

    if MOSTRAR_GRAFICOS:
        PlotPotenciaisEletrodos(problema, PADRAO_VISUALIZACAO)

    if MOSTRAR_3D:
        PlotPotencial3D(MinhaMalha, V_nos, PADRAO_VISUALIZACAO)

    return MinhaMalha, problema, V, V_nos, V_FEM


# ================================================================
# 4. EXECUCAO
# ================================================================

if __name__ == "__main__":
    MinhaMalha, problema, V, V_nos, V_FEM = runForwardProblem3D()
