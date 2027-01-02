# -*- coding: utf-8 -*-
"""Etapa 13.1.2 — Teste de leitura da malha e dos grupos físicos.

Copiar para biblioteca_Edson, ao lado de mesh.py e elements.py.
Executar com Python (NumPy e meshio instalados). A pasta malhasMSH é
localizada nos diretórios ancestrais ou indicada com --malhas CAMINHO.
Não altera os códigos, malhas ou arquivos de resultados do projeto.

Por padrão, falhas nas verificações essenciais interrompem o teste.
Problemas de centroide e isolamento entre malhas são relatados separadamente.
--estrito faz esses problemas também resultarem em código de saída 1.
"""
from pathlib import Path
from collections import Counter
from contextlib import redirect_stdout, nullcontext
import argparse
import io
import numpy as np
import meshio
import mesh

ELETRODOS = 16
ALTURA = 0.02
TAGS_ELETRODOS = set(range(5001, 5017))
CASOS = {
    "Hua_domain16e_base_v2D.msh": (639, 1164, {1000: 1164}),
    "Hua_cuba16eletrodos_3objetos_v4denso.msh":
        (1216, 2302, {1000: 2014, 1001: 96, 1002: 96, 1003: 96}),
}


def verificar(condicao, mensagem):
    if not condicao:
        raise AssertionError(mensagem)


def localizar_malhas(pasta):
    if pasta is not None:
        candidatos = [pasta.expanduser().resolve()]
    else:
        candidatos = [p / "malhasMSH"
                      for p in Path(__file__).resolve().parents]
    for candidato in candidatos:
        if all((candidato / nome).is_file() for nome in CASOS):
            return candidato
    raise FileNotFoundError(
        "Malhas nao encontradas. Informe --malhas CAMINHO_DA_PASTA."
    )


def testar_malha(caminho, esperado, detalhado=False):
    n_fis, n_tri, grupos_esperados = esperado

    # Leitura independente do método ReadMesh, para conferir o mapeamento.
    bruto = meshio.read(str(caminho))
    coord = bruto.points
    tri = bruto.cells_dict["triangle"]
    linhas = bruto.cells_dict["line"]
    vertices = bruto.cells_dict["vertex"]
    fisicos = bruto.cell_data_dict["gmsh:physical"]
    tags_tri = fisicos["triangle"]
    tags_linha = fisicos["line"]
    tags_ponto = fisicos["vertex"]

    verificar(coord.shape == (n_fis, 3), "Dimensao de Coordinates incorreta.")
    verificar(np.isfinite(coord).all(), "Coordenadas nao finitas.")
    verificar(np.allclose(coord[:, 2], 0.0), "Malha nao contida em z=0.")
    verificar(tri.shape == (n_tri, 3), "Numero de triangulos incorreto.")
    verificar(linhas.shape == (64, 2), "Numero de linhas Hua incorreto.")
    verificar(Counter(tags_tri.tolist()) == grupos_esperados,
              "Grupos fisicos triangulares incorretos.")
    verificar(set(tags_linha.tolist()) == TAGS_ELETRODOS,
              "Tags dos eletrodos incorretas.")
    verificar(all(n == 4 for n in Counter(tags_linha.tolist()).values()),
              "Cada eletrodo deve ter quatro segmentos neste caso.")
    verificar(vertices.shape == (1, 1) and tags_ponto.tolist() == [10000],
              "Esperado exatamente um vertice GND de tag 10000.")
    gnd = int(vertices[0, 0])
    verificar(np.allclose(coord[gnd], [0, 0, 0]),
              "GND nao localizado na origem.")
    verificar(np.all((tri >= 0) & (tri < n_fis)),
              "Indice triangular invalido.")
    verificar(np.all((linhas >= 0) & (linhas < n_fis)),
              "Indice de linha invalido.")
    verificar(len(np.unique(tri)) == n_fis, "Ha nos fisicos sem triangulos.")
    verificar(len(np.unique(np.sort(tri, axis=1), axis=0)) == n_tri,
              "Triangulos duplicados.")

    # Area pelo determinante 2D; orientacao positiva nestas malhas.
    p = coord[tri, :2]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area_assinada = 0.5 * (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
    area = np.abs(area_assinada)
    verificar(np.isfinite(area).all() and np.all(area > 0.0),
              "Triangulos degenerados ou areas nao finitas.")

    arestas = Counter(tuple(sorted((int(t[i]), int(t[j]))))
                      for t in tri for i, j in ((0, 1), (1, 2), (2, 0)))
    verificar(max(arestas.values()) <= 2, "Aresta nao-manifold.")
    arestas_hua = [tuple(sorted(map(int, l))) for l in linhas]
    verificar(len(set(arestas_hua)) == len(linhas), "Segmentos Hua duplicados.")
    verificar(all(arestas[e] == 1 for e in arestas_hua),
              "Segmento Hua fora da fronteira.")
    comprimentos = np.linalg.norm(coord[linhas[:, 1]] - coord[linhas[:, 0]], axis=1)
    verificar(np.all(comprimentos > 0), "Segmento Hua degenerado.")

    # Executa o leitor ORIGINAL e a atribuicao de condutividade.
    m = mesh.HuaElectrodes2DAnisotropic(
        ELETRODOS, nome_msh=str(caminho), altura2D=ALTURA
    )
    contexto = nullcontext() if detalhado else redirect_stdout(io.StringIO())
    with contexto:
        m.ReadMesh()
        # Tensores SPD artificiais apenas para verificar o mapeamento das tags.
        sigmas = {int(tag): [3.0 + 0.1*(int(tag)-1000), 0.2, 2.0]
                  for tag in grupos_esperados}
        m.SetSigmaAnisotropicElementsHua(sigmas)

    verificar(m.dim == 2 and m.element_type == "triangle", "Tipo incorreto.")
    verificar(m.NumberOfElectrodes == ELETRODOS, "Contagem de eletrodos incorreta.")
    verificar(m.NumberOfNodes == n_fis + ELETRODOS, "Contagem total de nos incorreta.")
    verificar(m.NumberOfElements == n_tri + len(linhas), "Contagem de elementos incorreta.")
    verificar(len(m.Elements) == m.NumberOfElements, "Lista Elements incorreta.")
    verificar(m.NumberOfPhysicalElements == n_tri, "Contagem de elementos fisicos incorreta.")
    verificar(m.GndNode == gnd, "GND incorreto.")
    np.testing.assert_array_equal(m.Coordinates, coord)
    np.testing.assert_array_equal(m.msh_topology, tri)
    np.testing.assert_array_equal(m.msh_physical_groups, tags_tri)
    np.testing.assert_array_equal(m.ElectrodeNodes, np.arange(n_fis, n_fis+ELETRODOS))
    np.testing.assert_array_equal(m.physical_elements_idx, np.arange(n_tri))
    np.testing.assert_allclose(m.sigma_vec, [sigmas[int(t)] for t in tags_tri])
    verificar(m.sigma_vec.shape == (n_tri, 3), "Dimensao de sigma_vec incorreta.")

    for i, elem in enumerate(m.Elements[:n_tri]):
        verificar(not elem.FlagIsElectrode and elem.ElementIndex == i
                  and elem.PhysicalEntity == tags_tri[i] and elem.mymesh is m,
                  f"Triangulo {i}: atributos incorretos.")
        np.testing.assert_array_equal(elem.Topology, tri[i])
        np.testing.assert_allclose(elem.Centroid, coord[tri[i]].mean(axis=0),
                                   atol=1e-12, rtol=0.0)

    erros_centroides = []
    for i, elem in enumerate(m.Elements[n_tri:]):
        tag = int(tags_linha[i])
        no_virtual = n_fis + tag - 5001
        verificar(elem.FlagIsElectrode and elem.ElementIndex == n_tri+i
                  and elem.PhysicalEntity == tag and elem.mymesh is m,
                  f"Linha {i}: atributos incorretos.")
        np.testing.assert_array_equal(
            elem.Topology, np.r_[linhas[i], no_virtual]
        )
        centro_correto = coord[linhas[i]].mean(axis=0)
        erros_centroides.append(np.linalg.norm(elem.Centroid - centro_correto))

    erro_max = max(erros_centroides)
    falhas_centroides = sum(e > 1e-12 for e in erros_centroides)
    print(f"\n{'='*65}\n{caminho.name}\n{'='*65}")
    print(f"Nos fisicos: {n_fis} | Nos virtuais: {ELETRODOS} | Total: {m.NumberOfNodes}")
    print(f"Triangulos: {n_tri} | Linhas Hua: {len(linhas)} | Elements: {m.NumberOfElements}")
    print(f"Grupos triangulares: {dict(sorted(Counter(tags_tri.tolist()).items()))}")
    print(f"Eletrodos: tags 5001 a 5016; 4 segmentos por eletrodo")
    print(f"GND: indice {gnd}, coordenada {coord[gnd]}")
    print(f"Indices virtuais: {m.ElectrodeNodes[0]} a {m.ElectrodeNodes[-1]}")
    print(f"Coordinates.shape: {m.Coordinates.shape}")
    print(f"msh_topology.shape: {m.msh_topology.shape}")
    print(f"sigma_vec.shape: {m.sigma_vec.shape} | Parametros: {3*n_tri}")
    print(f"Area min/max/total: {area.min():.8e} / {area.max():.8e} / {area.sum():.8e} m^2")
    print(f"Orientacao positiva/negativa: {(area_assinada>0).sum()} / {(area_assinada<0).sum()}")
    print(f"Comprimento minimo de segmento: {comprimentos.min():.8e} m")
    print(f"Segmentos Hua na fronteira: {len(linhas)}/{len(linhas)}")
    print("PASSOU: verificacoes essenciais de leitura, geometria, tags e mapeamento.")
    if falhas_centroides:
        print(f"ATENCAO: centroides Hua incorretos: {falhas_centroides}/{len(linhas)};"
              f" erro maximo = {erro_max:.8e} m.")
    else:
        print("PASSOU: centroides Hua.")
    return m, bool(falhas_centroides)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--malhas", type=Path, help="Pasta com as duas malhas .msh")
    parser.add_argument("--detalhado", action="store_true", help="Mostra prints do leitor")
    parser.add_argument("--estrito", action="store_true", help="Retorna 1 se houver avisos")
    args = parser.parse_args()
    pasta = localizar_malhas(args.malhas)
    print("VALIDACAO 13.1.2 - LEITURA DA MALHA E GRUPOS FISICOS")
    print(f"NumPy {np.__version__} | meshio {meshio.__version__}")
    print(f"Biblioteca testada: {Path(mesh.__file__).resolve()}")
    objetos = []
    avisos = 0
    for nome, esperado in CASOS.items():
        m, aviso = testar_malha(pasta/nome, esperado, args.detalhado)
        objetos.append(m)
        avisos += int(aviso)
    # Carregar a segunda malha nao deve alterar a geometria acessada pela primeira.
    # Verifica triangulo e linha Hua; a primeira malha permanece em memoria.
    primeira = objetos[0]
    problemas_isolamento = []
    for m in objetos:
        for rotulo, elem in (("triangulo", m.Elements[0]),
                             ("linha Hua", m.Elements[m.NumberOfPhysicalElements])):
            if not np.array_equal(elem.Coordinates, m.Coordinates):
                problemas_isolamento.append(f"{Path(m.MshFileName).name}: {rotulo}")
            if not np.isclose(elem.Altura2D, m.altura2D):
                problemas_isolamento.append(f"{Path(m.MshFileName).name}: altura {rotulo}")
    print("\n" + "="*65 + "\nTESTE COM DUAS MALHAS EM MEMORIA")
    if problemas_isolamento:
        avisos += 1
        for mensagem in problemas_isolamento:
            print("ATENCAO: dados geometricos de outra malha:", mensagem)
    else:
        print("PASSOU: isolamento da geometria de ambas as malhas.")
    # Teste da restricao de altura: mesma malha, espessura diferente.
    terceira = mesh.HuaElectrodes2DAnisotropic(
        ELETRODOS, nome_msh=primeira.MshFileName, altura2D=2*ALTURA
    )
    with redirect_stdout(io.StringIO()):
        terceira.ReadMesh()
    if not all(np.isclose(e.Altura2D, primeira.altura2D)
               for e in (primeira.Elements[0],
                         primeira.Elements[primeira.NumberOfPhysicalElements])):
        avisos += 1
        print("ATENCAO: altura de elementos da primeira malha alterada pela terceira.")
    else:
        print("PASSOU: isolamento da altura.")
    print(f"\nVerificacoes essenciais: APROVADAS | Avisos: {avisos}")
    if avisos:
        print("Validacao completa PENDENTE: revisar os avisos acima.")
    else:
        print("VALIDACAO COMPLETA APROVADA.")
    return int(args.estrito and avisos > 0)


if __name__ == "__main__":
    raise SystemExit(main())
