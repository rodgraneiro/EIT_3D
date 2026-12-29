import numpy as np
import elements

np.set_printoptions(precision=8, suppress=True)
tolerancia = 1e-12


def CalcKQuadratura(area, zc):
    # Coordenadas baricentricas: quadratura exata de grau 2.
    pontos = np.array([[2/3, 1/6, 1/6],
                       [1/6, 2/3, 1/6],
                       [1/6, 1/6, 2/3]])
    K = np.zeros((4, 4))
    for N in pontos:
        g = np.append(N, -1.0)
        K += (area / 3.0) * np.outer(g, g)
    return K / zc


def CriarElemento(coordinates):
    elem = elements.LinearSurfaceHua()
    elem.Coordinates = np.asarray(coordinates, dtype=float)
    # O indice virtual nao possui coordenadas fisicas.
    elem.Topology = np.array([0, 1, 2, 3], dtype=int)
    elem.CalcCentroid()
    elem.CalcKgeo()
    return elem


def TesteSurfaceHua(coordinates, nome, area_ref, centroide_ref):
    print('\n' + '=' * 65)
    print(nome)
    elem = CriarElemento(coordinates)
    KGeo_inicial = elem.KGeo.copy()
    print('Area:', elem.Area)
    print('Centroide:', elem.Centroid)
    print('KGeo:\n', elem.KGeo)
    resultados = []
    for zc in [0.1, 1.0, 10.0]:
        elem.SetZContact(zc)
        K = elem.KHua.copy()
        K_ref = CalcKQuadratura(area_ref, zc)
        erro = np.linalg.norm(K - K_ref, ord='fro')
        erro_rel = erro / np.linalg.norm(K_ref, ord='fro')
        autovalores = np.linalg.eigvalsh(K)
        escala = np.linalg.norm(K, ord=2)
        limiar = tolerancia * escala
        testes = {
            'Area': np.isclose(elem.Area, area_ref, rtol=tolerancia, atol=0),
            'Centroide': np.allclose(elem.Centroid, centroide_ref, rtol=0, atol=tolerancia),
            'KGeo por quadratura': np.allclose(elem.KGeo, CalcKQuadratura(area_ref, 1.0), rtol=tolerancia, atol=tolerancia),
            'KGeo inalterada': np.array_equal(elem.KGeo, KGeo_inicial),
            'KHua por quadratura': erro_rel <= tolerancia,
            'Fator de contato': np.isclose(elem.Sigma, 1.0/zc, rtol=tolerancia, atol=0),
            'Impedancia': np.isclose(elem.Rho, zc, rtol=tolerancia, atol=0),
            'Simetria': np.allclose(K, K.T, rtol=tolerancia, atol=limiar),
            'Soma das linhas nula': np.allclose(K @ np.ones(4), 0, rtol=0, atol=limiar),
            'Positiva semidefinida': np.all(autovalores >= -limiar),
            'Posto igual a tres': np.count_nonzero(autovalores > limiar) == 3,
            'Flag de eletrodo': bool(elem.FlagIsElectrode),
        }
        print('\n' + '-' * 65)
        print('Impedancia de contato:', zc)
        print('KHua:\n', K)
        print('Matriz por quadratura:\n', K_ref)
        print(f'Erro absoluto: {erro:.6e}')
        print(f'Erro relativo: {erro_rel:.6e}')
        print('Soma das linhas:', K.sum(axis=1))
        print('Autovalores:', autovalores)
        for criterio, aprovado in testes.items():
            print(f'{criterio}: {aprovado}')
        resultados.append(all(testes.values()))
        print('Aprovado:', resultados[-1])
    return all(resultados)


def TesteEntradasInvalidas():
    elem = CriarElemento([[0,0,0], [1,0,0], [0,1,0]])
    resultados = []
    print('\nTESTE DE ENTRADAS INVALIDAS')
    for zc in [0.0, -1.0, np.nan, np.inf]:
        try:
            elem.SetZContact(zc)
        except ValueError:
            aprovado = True
        else:
            aprovado = False
        resultados.append(aprovado)
        print(f'Impedancia {zc} rejeitada: {aprovado}')
    try:
        CriarElemento([[0,0,0], [1,0,0], [2,0,0]])
    except ValueError:
        aprovado = True
    else:
        aprovado = False
    resultados.append(aprovado)
    print('Triangulo degenerado rejeitado:', aprovado)
    return all(resultados)


if __name__ == '__main__':
    resultado_unitario = TesteSurfaceHua(
        [[0,0,0], [1,0,0], [0,1,0]],
        'TESTE 1 - TRIANGULO UNITARIO',
        0.5, [1/3, 1/3, 0])
    resultado_inclinado = TesteSurfaceHua(
        [[0,0,0], [1,0,1], [0,1,1]],
        'TESTE 2 - TRIANGULO INCLINADO',
        np.sqrt(3)/2, [1/3, 1/3, 2/3])
    resultado_invalidos = TesteEntradasInvalidas()
    print('\n' + '=' * 65)
    print('RESULTADO FINAL DA VALIDACAO')
    print('Triangulo unitario:', resultado_unitario)
    print('Triangulo inclinado:', resultado_inclinado)
    print('Entradas invalidas:', resultado_invalidos)
    print('Validacao completa:', all([resultado_unitario,
                                      resultado_inclinado,
                                      resultado_invalidos]))
