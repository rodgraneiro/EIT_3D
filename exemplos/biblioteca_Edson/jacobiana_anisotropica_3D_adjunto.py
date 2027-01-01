# -*- coding: utf-8 -*-
"""Etapa 12.9: Jacobiana anisotropica 3D das tensoes diferenciais passivas.
Executar ao lado dos exemplos da biblioteca Edson. Nao requer PyVista.
J em V/(S/m), ordem de linhas por padrao e par; colunas por elemento e
componente [Sxx, Sxy, Sxz, Syy, Syz, Szz]. Contatos constantes.
"""
from pathlib import Path
from time import perf_counter
import csv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, norm as sparse_norm
from numpy.lib.format import open_memmap
import matplotlib.pyplot as plt

from mesh import HuaElectrodes3DAnisotropic
from forwardProblem_3D import forward_problem_3D

PASTA = Path(__file__).resolve().parent
NOME_MALHA = PASTA / "cilindro_3D_16eletrodos.msh"
PASTA_RESULTADOS = PASTA / "resultados_3D" / "jacobiana_3D"
NE = 16
I = 1.0e-3
SKIP = 3
Z_CONTACT = 1.0  # ohm m²; fixo em todas as perturbacoes
SIGMA_C = np.array([3., .5, .4, 2., .3, 1.])
COMP = ("Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz")
DERIVADAS = ("Kxx", "Kxy", "Kxz", "Kyy", "Kyz", "Kzz")
BLOCO = 512  # tetraedros por bloco; ajustar para reduzir memoria RAM
PASSO_FD = 1e-3  # S/m, diferenca central
TOL_RES = 1e-10
TOL_IDENTIDADE = 1e-9
TOL_FD = 1e-3  # erro relativo maximo admissivel: 0.1%
VALIDAR_FD = True
VALIDAR_INTERIOR = True
MOSTRAR_GRAFICOS = True


def relativo(a, b):
    """Erro relativo ||a-b|| / ||b||."""
    d = np.linalg.norm(b)
    return np.linalg.norm(a-b)/d if d > 0 else (0. if np.all(a == b) else np.inf)


def residuo(K, X, R):
    return np.max(np.linalg.norm(K@X-R, axis=0)/np.linalg.norm(R, axis=0))


def tensores(s):
    """Converte (...,6) na matriz simetrica (...,3,3)."""
    s = np.asarray(s, float)
    return s[..., np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]


def selecionar_medidas(B, eletrodos):
    """L: 16 vetores de observacao; linhas: 192 pares passivos.
    Numeracao interna dos indices Python inicia em 0.
    """
    n = B.shape[0]
    e = np.asarray(eletrodos, int)
    if B.shape != (n, NE) or e.shape != (NE,) or len(np.unique(e)) != NE:
        raise ValueError("Dimensoes de injecao/eletrodos inesperadas.")
    Ie = B[e]
    esperado = np.zeros_like(Ie)
    p = np.arange(NE)
    esperado[p, p] = I
    esperado[(p+SKIP+1) % NE, p] = -I
    if not np.array_equal(Ie, esperado) or np.count_nonzero(B) != 2*NE:
        raise ValueError("A matriz de correntes nao corresponde ao Skip-3.")
    passivos = Ie == 0.
    pares = passivos & np.roll(passivos, -1, axis=0)
    if not (np.all(passivos.sum(axis=0) == 14) and np.all(pares.sum(axis=0) == 12)):
        raise ValueError("Selecao de pares passivos incorreta.")
    L = np.zeros((n, NE))
    L[e, p] = 1.
    L[np.roll(e, -1), p] = -1.
    pidx, ridx = np.nonzero(pares.T)  # padrao primeiro, par depois
    return L, pidx, ridx, passivos, pares


def observacoes(L, V, pidx, ridx):
    return (L.T @ V)[ridx, pidx]


def gradientes_malha(mesh):
    """Reutiliza B e Volume de LinearTetrahedronAnisotropic."""
    elementos = mesh.physical_elements_idx
    if list(elementos) != list(range(mesh.NumberOfPhysicalElements)):
        raise ValueError("Indices dos tetraedros nao consecutivos.")
    tet = np.asarray(mesh.msh_topology, int)
    elems = [mesh.Elements[i] for i in elementos]
    B = np.stack([e.B for e in elems])
    vol = np.array([e.Volume for e in elems])
    topo = np.stack([e.Topology for e in elems])
    if (tet.shape != (len(elems), 4) or not np.array_equal(tet, topo)
            or B.shape != (len(elems), 3, 4)
            or not np.isfinite(B).all() or not np.isfinite(vol).all()
            or np.any(vol <= 0)):
        raise ValueError("Geometria dos tetraedros inconsistente.")
    return tet, B, vol, elems


def montar_jacobiana(caminho, tet, G, vol, V, W, pidx, ridx):
    """Forma em blocos: -volume * grad(w)^T E_q grad(v).
    W = solucoes adjuntas, uma para cada par circular.
    Coluna 6*e+q, indice de elemento iniciando em zero.
    """
    m, nt = len(pidx), len(tet)
    J = open_memmap(caminho, mode="w+", dtype=np.float64,
                    shape=(m, 6*nt), fortran_order=True)
    normas = np.empty((nt, 6))
    soma_linhas2 = np.zeros(m)
    for ini in range(0, nt, BLOCO):
        fim = min(ini+BLOCO, nt)
        s = slice(ini, fim)
        # e,a,p -> elemento, componente do gradiente, padrao.
        gv = np.einsum("eak,ekp->eap", G[s], V[tet[s]], optimize=True)
        gw = np.einsum("eak,ekr->ear", G[s], W[tet[s]], optimize=True)
        v, w = gv[:, :, pidx], gw[:, :, ridx]
        f = -vol[s, None]
        j = np.empty((fim-ini, 6, m))
        j[:, 0, :] = f*w[:, 0]*v[:, 0]
        j[:, 1, :] = f*(w[:, 0]*v[:, 1]+w[:, 1]*v[:, 0])
        j[:, 2, :] = f*(w[:, 0]*v[:, 2]+w[:, 2]*v[:, 0])
        j[:, 3, :] = f*w[:, 1]*v[:, 1]
        j[:, 4, :] = f*(w[:, 1]*v[:, 2]+w[:, 2]*v[:, 1])
        j[:, 5, :] = f*w[:, 2]*v[:, 2]
        if not np.isfinite(j).all():
            raise ValueError("Jacobiana com coeficientes nao finitos.")
        J[:, 6*ini:6*fim] = j.transpose(2, 0, 1).reshape(m, -1)
        normas[s] = np.linalg.norm(j, axis=2)
        soma_linhas2 += np.sum(j*j, axis=(0, 1))
        if fim == nt or (ini//BLOCO) % 20 == 0:
            print(f"  Jacobiana: {fim}/{nt} tetraedros")
    J.flush()
    return J, normas, np.sqrt(soma_linhas2)


def produto_jacobiana(J, direcao):
    """Produto J*d sem copiar a matriz inteira para a RAM."""
    d = np.asarray(direcao, float).ravel()
    if len(d) != J.shape[1]:
        raise ValueError("Direcao de perturbacao com dimensao incorreta.")
    y = np.zeros(J.shape[0])
    for ini in range(0, len(d), 6*BLOCO):
        fim = min(ini+6*BLOCO, len(d))
        y += J[:, ini:fim] @ d[ini:fim]
    return y


def derivada_direta(K, solver, D, V, L, pidx, ridx):
    """Resolve K*dV = -D*V, usando a mesma fatoracao."""
    rhs = -(D@V)
    X = np.column_stack([solver(rhs[:, p]) for p in range(V.shape[1])])
    # Uma norma unica evita divisao por zero em padroes nao excitados.
    err = relativo(K@X, rhs)
    if not np.isfinite(X).all():
        raise ValueError("Derivada direta nao finita.")
    return observacoes(L, X, pidx, ridx), err


def assemble_local(local, topo, n, gnd):
    """Monta incrementos esparsos com projecao do GND (delta K_gnd=0)."""
    r = np.repeat(topo, 4, axis=1).ravel()
    c = np.tile(topo, (1, 4)).ravel()
    a = local.reshape(-1)
    ok = (r != gnd) & (c != gnd) & (a != 0)
    D = sp.coo_matrix((a[ok], (r[ok], c[ok])), shape=(n, n)).tocsr()
    D.sum_duplicates()
    D.eliminate_zeros()
    return D


def perturbacao_independente(tet, G, vol, sigma, direcao, h, n, gnd):
    """Remonta a CONTRIBUICAO VOLUMETRICA perturbada localmente.
    Usa K_e(sigma)=volume*B.T*Sigma*B, sem usar Kxx,...,Kzz nem J.
    Subtrai as matrizes locais originais e aplica a projecao do GND.
    O contato e a diagonal unitaria de referencia nao mudam.
    """
    idx = np.flatnonzero(np.any(direcao != 0., axis=1))
    if not len(idx):
        raise ValueError("Direcao de perturbacao nula.")
    S0 = tensores(sigma[idx])
    S1 = tensores(sigma[idx] + h*direcao[idx])
    if np.linalg.eigvalsh(S1).min() <= 0:
        raise ValueError("Perturbacao gera um tensor nao positivo definido.")
    b = G[idx]
    base = vol[idx, None, None]*(b.transpose(0, 2, 1)@S0@b)
    pert = vol[idx, None, None]*(b.transpose(0, 2, 1)@S1@b)
    return assemble_local(pert-base, tet[idx], n, gnd)


def diferencas_finitas(K, R, V, L, pidx, ridx, tet, G, vol, sigma,
                       direcao, h, gnd):
    """Diferenca central com resolucao independente nos dois pontos.
    Cada sinal exige nova fatoracao. Nao altera o objeto mesh original.
    """
    obs = []
    residuos = []
    for sinal in (+1., -1.):
        delta = perturbacao_independente(tet, G, vol, sigma, direcao,
                                          sinal*h, K.shape[0], gnd)
        Kp = (K+delta).tocsc()
        lu = splu(Kp)
        # 16 lados direitos reutilizam a mesma fatoracao.
        X = np.column_stack([lu.solve(R[:, p]) for p in range(R.shape[1])])
        rr = residuo(Kp, X, R)
        if not np.isfinite(X).all() or rr > TOL_RES:
            raise ValueError(f"Solucao perturbada invalida; residuo={rr:.3e}")
        residuos.append(rr)
        # Avalia a variacao antes da diferenca para clareza numerica.
        obs.append(observacoes(L, X-V, pidx, ridx))
        del lu, Kp, X
    return (obs[0]-obs[1])/(2*h), max(residuos)


def salvar_csv(path, linhas):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def figuras(pasta, normas, norm_linhas, pidx, fd):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(COMP, 1e3*np.linalg.norm(normas, axis=0))
    ax.set_ylabel("Norma de Frobenius (mV / (S/m))")
    ax.set_title("Sensibilidade por componente do tensor")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(pasta/"01_normas_componentes.png", dpi=180)

    fig2, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(np.arange(1, len(norm_linhas)+1), 1e3*norm_linhas, ".-")
    for p in range(1, NE):
        ax.axvline(np.count_nonzero(pidx < p)+.5, color="grey", alpha=.2)
    ax.set_xlabel("Indice da medida (12 por padrao)")
    ax.set_ylabel("Norma da linha (mV / (S/m))")
    ax.set_title("Sensibilidade das tensoes diferenciais")
    ax.grid(alpha=.3)
    fig2.tight_layout()
    fig2.savefig(pasta/"02_normas_linhas.png", dpi=180)

    if fd:
        fig3, ax = plt.subplots(figsize=(10, 5))
        y = np.maximum([x["erro_relativo"] for x in fd], 1e-18)
        ax.semilogy(np.arange(len(fd)), y, "o-", label="Erro relativo")
        ax.axhline(TOL_FD, ls="--", color="red", label="Tolerancia")
        ax.set_xticks(np.arange(len(fd)))
        ax.set_xticklabels([x["teste"] for x in fd], rotation=35, ha="right")
        ax.set_ylabel("Erro relativo (adimensional)")
        ax.set_title("Metodo adjunto versus diferencas finitas centrais")
        ax.grid(True, which="both", alpha=.3)
        ax.legend()
        fig3.tight_layout()
        fig3.savefig(pasta/"03_validacao_diferencas_finitas.png", dpi=180)
    if MOSTRAR_GRAFICOS:
        plt.show()
    plt.close("all")


def main():
    inicio = perf_counter()
    if not NOME_MALHA.is_file():
        raise FileNotFoundError(f"Malha nao encontrada: {NOME_MALHA}")
    if Z_CONTACT <= 0 or PASSO_FD <= 0 or BLOCO <= 0:
        raise ValueError("Contato, passo FD e bloco devem ser positivos.")
    base = PASTA_RESULTADOS / f"Caso_C_z{Z_CONTACT:g}"
    pasta = base
    run = 1
    # Preserva resultados anteriores, inclusive se a nova execucao falhar.
    while pasta.exists():
        run += 1
        pasta = base.with_name(f"{base.name}_run{run:02d}")
    pasta.mkdir(parents=True, exist_ok=False)
    print("="*72)
    print("ETAPA 12.9 - JACOBIANA ANISOTROPICA 3D PELO METODO ADJUNTO")
    print("="*72)

    mesh = HuaElectrodes3DAnisotropic(NumberOfEletrodes=NE, nome_msh=str(NOME_MALHA))
    mesh.ReadMesh()
    nt = mesh.NumberOfPhysicalElements
    sigma = np.tile(SIGMA_C, (nt, 1))
    mesh.SetSigmaAnisotropicElementsHua3D(sigma)
    mesh.SetZContactElectrodes3D(np.full(NE, Z_CONTACT))
    mesh.CalcKGlobalSparse3D()
    tet, G, vol, elems = gradientes_malha(mesh)
    xyz = np.asarray(mesh.Coordinates)[:mesh.NumberOfPhysicalNodes]
    centroides = xyz[tet].mean(axis=1)
    gnd = int(mesh.GndNode)
    eletrodos = np.asarray(mesh.ElectrodeNodes, int).ravel()
    prob = forward_problem_3D(mesh, V_imposto=[[gnd, 0.]],
                             SkipPattern=SKIP, VirtualNode=True,
                             I=I, name="Caso_C_Jacobiana", imageSave=False)
    prob.apply_boundary_conditions_sparse()
    V = prob.Solve()
    K = prob.KGlobal
    R = prob.vetor_corrente_cond_contorno
    L, pidx, ridx, passivos, pares = selecionar_medidas(prob.corrente, eletrodos)
    if np.any(L[gnd]) or np.any(R[gnd]):
        raise ValueError("No GND nao pode receber corrente nem medida.")
    if sparse_norm(K-K.T)/sparse_norm(K) > TOL_IDENTIDADE:
        raise ValueError("K nao simetrica; nao reutilizar o solver de K para K.T.")

    d0 = observacoes(L, V, pidx, ridx)
    U = V[eletrodos]
    d0_indep = (U-np.roll(U, -1, axis=0)).T[pares.T]
    print(f"Medidas diferenciais: {len(d0)} | RMS: {1e3*np.sqrt(np.mean(d0*d0)):.9f} mV")
    t = perf_counter()
    W = np.column_stack([prob.Solver(L[:, r]) for r in range(NE)])
    tempo_adjunto = perf_counter()-t
    err_adj = residuo(K.T, W, L)
    err_rec = relativo(L.T@V, W.T@R)
    tests = {
        "192 medidas, 16 vetores adjuntos": len(d0) == 192 and W.shape == (K.shape[0], 16),
        "medidas iguais a diferencas diretas dos eletrodos": relativo(d0, d0_indep) <= TOL_IDENTIDADE,
        "residuos diretos": residuo(K, V, R) <= TOL_RES,
        "residuos adjuntos": err_adj <= TOL_RES,
        "reciprocidade direta-adjunta": err_rec <= TOL_IDENTIDADE,
        "GND nulo nos diretos e adjuntos": np.max(np.abs(V[gnd])) <= 1e-12 and np.max(np.abs(W[gnd])) <= 1e-12,
        "soma dos adjuntos circulares nula": np.linalg.norm(W.sum(axis=1))/np.linalg.norm(W) <= TOL_IDENTIDADE,
        "uma fatoracao para os 32 problemas": prob.NumberOfFactorizations == 1,
    }
    print(f"Maior residuo adjunto: {err_adj:.3e}")
    print(f"Erro reciprocidade direta-adjunta: {err_rec:.3e}")

    # O mapeamento em disco evita carregar a matriz inteira na RAM.
    t = perf_counter()
    Jpath = pasta/"J_diferencias_passivas.npy"
    J, normas, norm_linhas = montar_jacobiana(Jpath, tet, G, vol, V, W, pidx, ridx)
    tempo_J = perf_counter()-t
    tests["dimensao J"] = J.shape == (192, 6*nt)
    tests["J finita e normas nao nulas"] = np.isfinite(normas).all() and np.isfinite(norm_linhas).all() and np.all(norm_linhas > 0) and np.all(np.linalg.norm(normas, axis=0) > 0)

    # Testa o elemento de maior sensibilidade agregada, com as seis componentes.
    e = int(np.argmax(np.linalg.norm(normas, axis=1)))
    print(f"Elemento de teste de maior sensibilidade: {e+1} (Python: {e})")
    print("Centroide (m):", centroides[e])
    print("Normas por componente (V/(S/m)):", normas[e])
    linhas_validacao = []
    max_local = 0.
    max_direto = 0.
    for q, nome in enumerate(DERIVADAS):
        Dloc = np.asarray(getattr(elems[e], nome))
        # Expressao com a derivada elementar ja existente em elements.py.
        M = -(W[tet[e]].T @ Dloc @ V[tet[e]])
        coluna = np.array(J[:, 6*e+q])
        erro_local = relativo(coluna, M[ridx, pidx])
        D = assemble_local(Dloc[None, :, :], tet[e:e+1], K.shape[0], gnd)
        direta, rr = derivada_direta(K, prob.Solver, D, V, L, pidx, ridx)
        erro_dir = relativo(coluna, direta)
        max_local = max(max_local, erro_local)
        max_direto = max(max_direto, erro_dir)
        tests[f"{COMP[q]}: matriz elementar"] = erro_local <= TOL_IDENTIDADE
        tests[f"{COMP[q]}: diferenciacao direta"] = erro_dir <= TOL_IDENTIDADE and rr <= TOL_RES
        print(f"{COMP[q]} | erro elementar={erro_local:.3e} | erro direto={erro_dir:.3e}")

    print("\nVALIDACAO INDEPENDENTE POR DIFERENCAS FINITAS")
    fd_inicio = perf_counter()
    nfat_fd = 0

    def validar_direcao(nome, d, h):
        nonlocal nfat_fd
        analitica = produto_jacobiana(J, d)
        t = perf_counter()
        fd, rr = diferencas_finitas(K, R, V, L, pidx, ridx, tet, G, vol,
                                   sigma, d, h, gnd)
        nfat_fd += 2
        # Referencia: derivada analitica, sem comparar com valor zero.
        err = relativo(fd, analitica)
        norma = np.linalg.norm(analitica)
        aprovado = np.isfinite(err) and norma > 0 and err <= TOL_FD
        tests[f"FD {nome}"] = aprovado
        resultado = dict(teste=nome, passo_S_m=h, erro_relativo=err,
                         norma_adjunto=norma, norma_FD=np.linalg.norm(fd),
                         erro_max_abs=np.max(np.abs(analitica-fd)),
                         residuo_max=rr, tempo_s=perf_counter()-t,
                         aprovado=bool(aprovado))
        linhas_validacao.append(resultado)
        np.savez_compressed(pasta/f"FD_{nome}.npz", adjunto=analitica,
                            diferencas_finitas=fd, direcao=d, passo=h)
        print(f"{nome}: h={h:g}, erro rel.={err:.6e}, passou={aprovado}, "
              f"tempo={resultado['tempo_s']:.2f}s", flush=True)
        return err

    if VALIDAR_FD:
        for q in range(6):
            d = np.zeros_like(sigma)
            d[e, q] = 1.
            validar_direcao(COMP[q], d, PASSO_FD)
        # Direcao simultanea de seis componentes em um tetraedro interior.
        if VALIDAR_INTERIOR:
            centro = np.average(centroides, weights=vol, axis=0)
            interno = int(np.argmin(np.linalg.norm(centroides-centro, axis=1)))
            d = np.zeros_like(sigma)
            d[interno] = np.array([.8, -.6, .4, -.5, .3, .7])
            print(f"Elemento interno: {interno+1}; centroide {centroides[interno]}")
            validar_direcao("Interior_6comp", d, PASSO_FD)
        # Direcao distribuida, todos os elementos e componentes.
        # Dois passos para investigar convergencia sem exigir ordem 2 onde
        # o arredondamento de ponto flutuante domina.
        x = centroides[:, 0]
        escala = max(np.ptp(x), 1e-12)
        pesos = 1.+.3*(x-x.mean())/escala
        d = pesos[:, None]*np.array([.8, -.6, .4, -.5, .3, .7])
        validar_direcao("Distribuida_h", d, PASSO_FD)
        validar_direcao("Distribuida_h2", d, PASSO_FD/2.)
        salvar_csv(pasta/"validacao_FD.csv", linhas_validacao)
    else:
        print("ATENCAO: validacao por diferencas finitas desativada.")

    aprovado = all(bool(x) for x in tests.values()) and VALIDAR_FD
    print("\n" + "="*72)
    print("RESUMO DA JACOBIANA")
    print("Forma:", J.shape)
    print("Tamanho dos dados (MB):", J.nbytes/1e6)
    print("Ordem das colunas: elemento primeiro, componente depois.")
    print("Normas de Frobenius das componentes (V/(S/m)):")
    for nome, norma in zip(COMP, np.linalg.norm(normas, axis=0)):
        print(f"  {nome}: {norma:.9e}")
    print("Maior erro contratacao elementar:", max_local)
    print("Maior erro diferenciacao direta:", max_direto)
    print("Tempo adjuntos (s):", tempo_adjunto)
    print("Tempo montagem J (s):", tempo_J)
    print("Fatoracoes base:", prob.NumberOfFactorizations)
    print("Fatoracoes adicionais FD:", nfat_fd)
    print("Tempo teste FD (s):", perf_counter()-fd_inicio)
    for nome, ok in tests.items():
        print(f"{nome}: {bool(ok)}")
    print(f"Testes aprovados: {sum(bool(v) for v in tests.values())} / {len(tests)}")
    if not aprovado or not VALIDAR_FD:
        print("VALIDACAO INCOMPLETA OU REPROVADA - nao usar em inversao.")

    # Metadados (indices Python 0-based) e tabelas (numeracao humana 1-based).
    np.savez_compressed(pasta/"metadados_J.npz", coordenadas=xyz, tetra=tet,
        sigma=sigma, componentes=np.array(COMP), z_contact=np.full(NE, Z_CONTACT),
        gnd=gnd, eletrodos=eletrodos, padroes=prob.CurrentPatterns,
        correntes=prob.corrente, L=L, pidx=pidx, ridx=ridx, passivos=passivos,
        pares=pares, d0=d0, centroides=centroides, volumes=vol,
        normas_elementos=normas, normas_linhas=norm_linhas, aprovado=aprovado,
        FD_executada=VALIDAR_FD, ordem_colunas="6*elemento+componente (base zero)",
        unidades_J="V/(S/m)")
    np.save(pasta/"V_direto.npy", V)
    np.save(pasta/"V_adjunto.npy", W)
    salvar_csv(pasta/"linhas_J.csv", [
        dict(linha=i+1, padrao=int(p)+1, injecao=int(prob.CurrentPatterns[p, 0]),
             retorno=int(prob.CurrentPatterns[p, 1]), eletrodo_positivo=int(r)+1,
             eletrodo_negativo=int((r+1)%NE)+1, tensao_V=d0[i],
             norma_linha=norm_linhas[i])
        for i, (p, r) in enumerate(zip(pidx, ridx))])
    salvar_csv(pasta/"testes.csv", [{"teste": k, "aprovado": bool(v)} for k,v in tests.items()])
    print("Tempo total antes dos graficos (s):", perf_counter()-inicio)
    print("Resultados em:", pasta)
    J.flush()
    figuras(pasta, normas, norm_linhas, pidx, linhas_validacao)


if __name__ == "__main__":
    main()
