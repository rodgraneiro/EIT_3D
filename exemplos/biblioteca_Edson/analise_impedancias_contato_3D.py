# -*- coding: utf-8 -*-
"""Etapa 12.8 - Influencia da impedancia especifica de contato (ohm m^2).

Mantem o Caso C e os 16 padroes Skip-3. Executar na pasta do exemplo
anterior, com mesh.py, elements.py e forwardProblem_3D.py importaveis.
Nao requer PyVista. Todos os potenciais armazenados em V; correntes em A.
"""
from pathlib import Path
from time import perf_counter
import csv
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, LinearOperator, norm as sparse_norm
import matplotlib.pyplot as plt

from mesh import HuaElectrodes3DAnisotropic
from forwardProblem_3D import forward_problem_3D


# ============================================================
# 1. Configuracao (mesma malha e parametros das etapas anteriores)
# ============================================================
PASTA = Path(__file__).resolve().parent
NOME_MALHA = PASTA / "cilindro_3D_16eletrodos.msh"
PASTA_RESULTADOS = PASTA / "resultados_3D" / "estudo_impedancias"
NE = 16
SKIP = 3
I = 1.0e-3
# Ordem: Sxx, Sxy, Sxz, Syy, Syz, Szz [S/m].
SIGMA_C = np.array([3.0, 0.5, 0.4, 2.0, 0.3, 1.0])
Z_VALORES = np.array([1.0, 1e-1, 1e-2, 1e-3, 1e-4])
PADRAO = 1  # numeracao iniciada em 1
ESTIMAR_CONDICIONAMENTO = True
MOSTRAR_GRAFICOS = True
TOL_RESIDUO = 1e-10
TOL_FISICA = 1e-8
TOL_MATRIZ = 1e-12


def erro_rel(a, b):
    """||a-b||_2 / ||b||_2 (Frobenius para matrizes)."""
    d = np.linalg.norm(b)
    return np.linalg.norm(a-b)/d if d > 0 else (0.0 if np.all(a == b) else np.inf)


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def geometria(mesh):
    """Pesos de integracao superficial e volumes dos tetraedros P1."""
    n = mesh.NumberOfPhysicalNodes
    xyz = np.asarray(mesh.Coordinates, float)[:n]
    tet = np.asarray(mesh.msh_topology, int)
    surf = np.asarray(mesh.electrodes_topology, int)
    tri = surf[:, :3]
    e_nodes = np.asarray(mesh.ElectrodeNodes, int).ravel()
    lookup = {node: j for j, node in enumerate(e_nodes)}
    eid = np.array([lookup[node] for node in surf[:, 3]], dtype=int)

    p = xyz[tri]
    a = 0.5*np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)
    q = xyz[tet]
    v = np.abs(np.einsum("ij,ij->i", q[:, 1]-q[:, 0],
                         np.cross(q[:, 2]-q[:, 0], q[:, 3]-q[:, 0])))/6.0
    if not (np.isfinite(a).all() and np.isfinite(v).all()
            and np.all(a > 0) and np.all(v > 0)):
        raise ValueError("Areas ou volumes invalidos.")
    # Integral de cada funcao de forma triangular = area / 3.
    W = sp.coo_matrix((np.repeat(a/3, 3), (np.repeat(eid, 3), tri.ravel())),
                      shape=(NE, n)).tocsr()
    A = np.asarray(W.sum(axis=1)).ravel()
    if np.any(A <= 0):
        raise ValueError("Eletrodo sem area.")
    return xyz, tet, v, W, A, e_nodes


def rms_volume(u, tet, vol):
    """RMS no volume, por padrao, integracao exata de u_h^2 (P1)."""
    u = np.asarray(u)
    if u.ndim == 1:
        u = u[:, None]
    f = u[tet, :]
    # Integral_T u_h^2 = |T|/20 * [(sum u_i)^2 + sum u_i^2].
    integ = np.sum(f, axis=1)**2 + np.sum(f*f, axis=1)
    return np.sqrt((vol @ integ)/(20.0*np.sum(vol)))


def mascaras(Ie):
    """Mesma selecao da Etapa 12.6: adjacencia circular e pares passivos."""
    passivos = Ie == 0.0
    pares = passivos & np.roll(passivos, -1, axis=0)
    if (passivos.shape != (NE, NE) or
            not np.all(passivos.sum(axis=0) == 14) or
            not np.all(pares.sum(axis=0) == 12)):
        raise ValueError("Padroes ou selecao de medidas inesperados.")
    return passivos, pares


def medidas(U, passivos, pares):
    diff = U - np.roll(U, -1, axis=0)
    # Vetores compactos ordenados por padrao e depois por eletrodo/par.
    return U.T[passivos.T], diff.T[pares.T], diff


def condicionamento(problema, gnd):
    """Estimativa de kappa_2 para o bloco livre SPD, sem nova fatoracao.

    O espectro da matriz original nao fixada tem modo nulo constante.
    A inversa do bloco livre usa o solver LU ja existente (GND = 0).
    """
    K = problema.KGlobal
    n = K.shape[0]
    livres = np.flatnonzero(np.arange(n) != gnd)
    Kf = K[livres, :][:, livres].tocsr()
    # Vetor inicial reproduzivel, nao ortogonal a modos simetricos.
    v0 = np.random.default_rng(1234).normal(size=len(livres))

    def aplicar_inversa(x):
        b = np.zeros(n)
        b[livres] = x
        return np.asarray(problema.Solver(b))[livres]

    inv = LinearOperator(Kf.shape, matvec=aplicar_inversa, dtype=np.float64)
    lm = eigsh(Kf, k=1, which="LA", tol=1e-7, maxiter=1000,
               v0=v0, return_eigenvectors=False)[0]
    li = eigsh(inv, k=1, which="LA", tol=1e-7, maxiter=1000,
               v0=v0, return_eigenvectors=False)[0]
    if not (np.isfinite(lm) and np.isfinite(li) and lm > 0 and li > 0):
        raise ValueError("Estimativas espectrais invalidas.")
    lmin = 1.0/li
    return lmin, lm, lm*li, max(lm, 1.0)/min(lmin, 1.0)


def salvar_csv(caminho, linhas):
    with caminho.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(linhas[0]))
        out.writeheader()
        out.writerows(linhas)


def graficos(resumo, detalhes, passivos, pares, pasta):
    z = np.array([r["z_ohm_m2"] for r in resumo])
    def s(chave):
        return np.array([r[chave] for r in resumo])
    figs = []

    def curva(ax, y, nome, **kw):
        ax.plot(z, y, marker="o", label=nome, **kw)

    def eixo_z(ax, ylabel):
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("Impedancia especifica de contato (ohm m²)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=.3)
        ax.legend()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    curva(ax, s("max_U_ativo_V"), "Max |U ativo|")
    curva(ax, s("max_queda_teorica_V"), "Max |z I/A|", linestyle="--")
    ax.set_yscale("log")
    eixo_z(ax, "Tensao (V)")
    ax.set_title("Potenciais dos eletrodos ativos e queda de contato")
    figs.append(("01_eletrodos_ativos", fig))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    curva(ax, s("RMS_passivos_mV"), "Potenciais passivos (224)")
    curva(ax, s("RMS_diferenciais_mV"), "Tensoes diferenciais (192)")
    curva(ax, s("RMS_volume_mV"), "Potenciais internos (RMS no volume)")
    eixo_z(ax, "RMS (mV)")
    ax.set_title("Potenciais nao dominados diretamente pela queda z I/A")
    figs.append(("02_RMS_potenciais", fig))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    curva(ax, s("rel_passivos_pct"), "Passivos")
    curva(ax, s("rel_diferenciais_pct"), "Diferenciais")
    curva(ax, s("rel_volume_pct"), "Campo interno (norma L²)")
    eixo_z(ax, "Diferenca relativa a Z1 (%)")
    ax.set_title("Variacao dos potenciais em relacao a z = 1 ohm m²")
    figs.append(("03_variacoes_relativas", fig))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    curva(ax, s("potencia_total_media_uW"), "Total")
    curva(ax, s("potencia_volume_media_uW"), "Volume")
    curva(ax, s("potencia_contato_media_uW"), "Contato")
    curva(ax, s("potencia_contato_limite_media_uW"), "Limite inferior do contato",
          linestyle="--")
    ax.set_yscale("log")
    eixo_z(ax, "Potencia media dos 16 padroes (µW)")
    ax.set_title("Particao da potencia dissipada")
    figs.append(("04_potencias", fig))

    if np.isfinite(s("kappa_livre")).any():
        fig, ax = plt.subplots(figsize=(8, 4.8))
        curva(ax, s("kappa_livre"), "Bloco livre (sem linha/coluna GND)")
        curva(ax, s("kappa_com_gnd"), "Sistema com GND fixado", linestyle="--")
        ax.set_yscale("log")
        eixo_z(ax, "Estimativa de kappa₂")
        ax.set_title("Condicionamento do sistema linear")
        figs.append(("05_condicionamento", fig))

    p = PADRAO - 1
    e = np.arange(1, NE+1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for d in detalhes:
        curva_u = np.where(passivos[:, p], d["U"][:, p]*1e3, np.nan)
        curva_d = np.where(pares[:, p], d["D"][:, p]*1e3, np.nan)
        label = f'z={d["z"]:g}'
        ax1.plot(e, curva_u, "o-", label=label)
        ax2.plot(e, curva_d, "o-", label=label)
    ax1.set_ylabel("U passivo (mV)")
    ax2.set_ylabel("U_i - U_(i+1) (mV)")
    ax2.set_xlabel("Eletrodo / eletrodo inicial do par (circular)")
    ax2.set_xticks(e)
    for ax in (ax1, ax2):
        ax.grid(True, alpha=.3)
        ax.legend(ncol=2)
    fig.suptitle(f"Perfil do padrao {PADRAO} (eletrodos ativos excluidos)")
    figs.append(("06_perfis_passivos", fig))

    for nome, fig in figs:
        fig.tight_layout()
        fig.savefig(pasta / (nome + ".png"), dpi=200)
    if MOSTRAR_GRAFICOS:
        plt.show()
    for _, fig in figs:
        plt.close(fig)


def main():
    print("="*72)
    print("ETAPA 12.8 - INFLUENCIA DAS IMPEDANCIAS DE CONTATO")
    print("="*72)
    zvals = np.asarray(Z_VALORES, float)
    if (len(zvals) < 2 or not np.isfinite(zvals).all() or
            np.any(zvals <= 0) or not np.all(np.diff(zvals) < 0) or zvals[0] != 1.0):
        raise ValueError("Usar z positivos, decrescentes, iniciando em 1.")
    if not 1 <= PADRAO <= NE:
        raise ValueError("PADRAO invalido.")
    if not NOME_MALHA.is_file():
        raise FileNotFoundError(f"Malha nao encontrada: {NOME_MALHA}")
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    mesh = HuaElectrodes3DAnisotropic(NumberOfEletrodes=NE, nome_msh=str(NOME_MALHA))
    mesh.ReadMesh()
    sigma = np.tile(SIGMA_C, (mesh.NumberOfPhysicalElements, 1))
    mesh.SetSigmaAnisotropicElementsHua3D(sigma)
    xyz, tet, vol, W, A, enodes = geometria(mesh)
    gnd = int(mesh.GndNode)
    print(f"Nos fisicos: {len(xyz)} | tetraedros: {len(tet)} | GND: {gnd}")
    print("Areas dos eletrodos (mm²):", np.round(A*1e6, 6))
    print("Tempo de leitura, geometria e configuracao (s):", perf_counter()-t0)

    resumo, detalhes, por_padrao = [], [], []
    Kvol0 = Kcont0 = B0 = ref = None
    falhas = 0

    for k, z in enumerate(zvals, 1):
        print("\n" + "-"*72)
        print(f"Z{k}: z = {z:g} ohm m² (todos os eletrodos)")
        zvec = np.full(NE, z)
        t = perf_counter()
        mesh.SetZContactElectrodes3D(zvec)
        K_original = mesh.CalcKGlobalSparse3D()
        t_mont = perf_counter()-t
        Kv, Kc = mesh.KGlobalVolume, mesh.KGlobalElectrodes
        if k == 1:
            Kvol0, Kcont0 = Kv, Kc
        reutilizada = Kv is Kvol0
        err_escala = sparse_norm(z*Kc-zvals[0]*Kcont0)/sparse_norm(zvals[0]*Kcont0)

        problema = forward_problem_3D(mesh, V_imposto=[[gnd, 0.0]],
                                     SkipPattern=SKIP, VirtualNode=True,
                                     I=I, name=f"Z{k}", imageSave=False)
        problema.apply_boundary_conditions_sparse()
        V = problema.Solve()
        u, U = problema.ExtractPotentials()
        B = np.asarray(problema.corrente)
        Ie = B[enodes, :]
        if k == 1:
            B0 = B.copy()
            passivos, pares = mascaras(Ie)
            print(f"Medidas: {passivos.sum()} passivas; {pares.sum()} diferenciais.")

        Up, Dp, D = medidas(U, passivos, pares)
        uvol = rms_volume(u, tet, vol)
        r = rms(uvol)
        phi_media = (W @ u)/A[:, None]
        queda = U-phi_media
        queda_teorica = z*Ie/A[:, None]
        I_calc = A[:, None]*queda/z
        err_corrente = erro_rel(I_calc, Ie)

        P = np.sum(B*V, axis=0)
        Pv = np.sum(V*(Kv @ V), axis=0)
        Pc = np.sum(V*(Kc @ V), axis=0)
        Pc_min = np.sum(z*Ie**2/A[:, None], axis=0)
        err_balanco = np.max(np.abs(P-Pv-Pc)/np.maximum(np.abs(P), 1e-30))
        M = B.T@V
        err_recip = erro_rel(M.T, M)
        residuos_orig = np.linalg.norm(K_original@V-B, axis=0)/np.linalg.norm(B, axis=0)
        res_max = float(np.max(problema.IndividualResiduals))

        lmin = lmax = kappa = kappa_gnd = np.nan
        t_cond = 0.0
        if ESTIMAR_CONDICIONAMENTO:
            t = perf_counter()
            try:
                lmin, lmax, kappa, kappa_gnd = condicionamento(problema, gnd)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                print("Condicionamento indisponivel:", exc)
            t_cond = perf_counter()-t

        tests = {
            "volume reutilizado": reutilizada,
            "K_contato proporcional a 1/z": err_escala <= TOL_MATRIZ,
            "mesmas correntes": np.array_equal(B, B0),
            "corrente conservada": np.allclose(B.sum(axis=0), 0, atol=1e-14, rtol=0),
            "GND nulo": np.all(np.abs(V[gnd]) <= 1e-12),
            "potenciais finitos": np.isfinite(V).all(),
            "residuo do sistema fixado": res_max <= TOL_RESIDUO,
            "residuo do sistema original": max(residuos_orig) <= TOL_RESIDUO,
            "reciprocidade": err_recip <= TOL_FISICA,
            "lei de contato integrada": err_corrente <= TOL_FISICA,
            "potencias finitas e positivas": np.isfinite([P, Pv, Pc]).all()
                and np.all(P > 0) and np.all(Pv >= 0) and np.all(Pc >= 0),
            "balanco de potencia": err_balanco <= TOL_FISICA,
            "limite inferior potencia de contato": np.all(Pc >= Pc_min*(1-TOL_FISICA)),
            "uma unica fatoracao": problema.NumberOfFactorizations == 1,
        }
        if k > 1:
            tests["potencia total nao cresce ao reduzir z"] = bool(
                np.all(P <= detalhes[-1]["P"]*(1+TOL_FISICA)))
        if k == 1:
            ref = dict(u=u.copy(), U=U.copy(), Up=Up.copy(), Dp=Dp.copy(), r=r)
        dvol = rms(rms_volume(u-ref["u"], tet, vol))
        r_up, r_dp = erro_rel(Up, ref["Up"]), erro_rel(Dp, ref["Dp"])
        row = dict(
            caso=f"Z{k}", z_ohm_m2=z, max_U_ativo_V=np.max(np.abs(U[~passivos])),
            max_U_passivo_mV=1e3*np.max(np.abs(Up)),
            max_queda_teorica_V=np.max(np.abs(queda_teorica)),
            max_queda_observada_V=np.max(np.abs(queda)),
            erro_corrente_contato_rel=err_corrente,
            RMS_nodal_mV=1e3*rms(u), RMS_volume_mV=1e3*r,
            RMS_passivos_mV=1e3*rms(Up), RMS_diferenciais_mV=1e3*rms(Dp),
            RMS_delta_nodal_mV=1e3*rms(u-ref["u"]), RMS_delta_volume_mV=1e3*dvol,
            RMS_delta_passivos_mV=1e3*rms(Up-ref["Up"]),
            RMS_delta_diferenciais_mV=1e3*rms(Dp-ref["Dp"]),
            max_delta_nodal_mV=1e3*np.max(np.abs(u-ref["u"])),
            max_delta_passivos_mV=1e3*np.max(np.abs(Up-ref["Up"])),
            max_delta_diferenciais_mV=1e3*np.max(np.abs(Dp-ref["Dp"])),
            rel_volume_pct=100*dvol/ref["r"],
            rel_passivos_pct=100*r_up, rel_diferenciais_pct=100*r_dp,
            potencia_total_media_uW=1e6*np.mean(P),
            potencia_volume_media_uW=1e6*np.mean(Pv),
            potencia_contato_media_uW=1e6*np.mean(Pc),
            potencia_contato_limite_media_uW=1e6*np.mean(Pc_min),
            fracao_contato_pct=100*np.sum(Pc)/np.sum(P),
            residuo_max=res_max, residuo_original_max=np.max(residuos_orig),
            erro_reciprocidade=err_recip, erro_escala_contato=err_escala,
            erro_balanco=err_balanco,
            lambda_min_livre=lmin, lambda_max_livre=lmax, kappa_livre=kappa,
            kappa_com_gnd=kappa_gnd, tempo_montagem_s=t_mont,
            tempo_fatoracao_s=problema.FactorizationTime,
            tempo_solucao_s=problema.SolutionTime, tempo_condicionamento_s=t_cond,
            testes_ok=sum(bool(ok) for ok in tests.values()), testes_total=len(tests),
        )
        resumo.append(row)
        detalhes.append(dict(z=z, U=U.copy(), D=D.copy(), P=P.copy()))
        for p in range(NE):
            por_padrao.append(dict(caso=f"Z{k}", z_ohm_m2=z, padrao=p+1,
                injecao=int(problema.CurrentPatterns[p, 0]),
                retorno=int(problema.CurrentPatterns[p, 1]),
                RMS_volume_mV=1e3*uvol[p], RMS_passivos_mV=1e3*rms(U[passivos[:, p], p]),
                RMS_diferenciais_mV=1e3*rms(D[pares[:, p], p]),
                potencia_total_uW=1e6*P[p], potencia_volume_uW=1e6*Pv[p],
                potencia_contato_uW=1e6*Pc[p], residuo=problema.IndividualResiduals[p]))

        for nome, ok in tests.items():
            print(f"{nome}: {bool(ok)}")
        falhas += len(tests)-row["testes_ok"]
        print(f"Testes: {row['testes_ok']} / {row['testes_total']}")
        print(f"Max |U ativo|: {row['max_U_ativo_V']:.9g} V")
        print(f"RMS passivos: {row['RMS_passivos_mV']:.6f} mV")
        print(f"RMS diferenciais: {row['RMS_diferenciais_mV']:.6f} mV")
        print(f"RMS volume: {row['RMS_volume_mV']:.6f} mV")
        print(f"Fracao de potencia no contato: {row['fracao_contato_pct']:.6f} %")
        print(f"Residuo maximo: {res_max:.3e} | kappa livre: {kappa:.3e}")

        pasta = PASTA_RESULTADOS / f"Z{k}_z{z:g}"
        pasta.mkdir(exist_ok=True)
        for nome, array in (("V", V), ("V_nos", u), ("V_FEM", U)):
            np.save(pasta / (nome+".npy"), array)
        np.savez_compressed(pasta / "dados_contato.npz",
            zvec=zvec, sigma=SIGMA_C, coords=xyz, tetra=tet, B=B, gnd=gnd,
            areas=A, eletrodos=enodes, padroes=problema.CurrentPatterns,
            mascara_passivos=passivos, mascara_pares=pares, U_passivos=Up,
            tensoes_diferenciais=Dp, phi_media=phi_media, queda=queda,
            queda_teorica=queda_teorica, corrente_reconstruida=I_calc,
            P_total=P, P_volume=Pv, P_contato=Pc, P_contato_min=Pc_min)
        salvar_csv(pasta / "testes.csv",
                   [{"teste": nome, "aprovado": bool(ok)} for nome, ok in tests.items()])
        # Libera a LU e as matrizes temporarias antes da proxima impedancia.
        del problema
        del K_original

    salvar_csv(PASTA_RESULTADOS / "resumo_impedancias.csv", resumo)
    salvar_csv(PASTA_RESULTADOS / "metricas_por_padrao.csv", por_padrao)
    print("\n" + "="*95)
    print("RESUMO - POTENCIAIS E CONDICIONAMENTO")
    print(f"{'Caso':<5}{'z (ohm m2)':>13}{'U ativo(V)':>13}{'U pas.RMS(mV)':>16}"
          f"{'dU RMS(mV)':>14}{'u vol.RMS(mV)':>16}{'kappa livre':>15}")
    for r in resumo:
        print(f"{r['caso']:<5}{r['z_ohm_m2']:13.4g}{r['max_U_ativo_V']:13.6g}"
              f"{r['RMS_passivos_mV']:16.6f}{r['RMS_diferenciais_mV']:14.6f}"
              f"{r['RMS_volume_mV']:16.6f}{r['kappa_livre']:15.5e}")
    print("\nDIFERENCAS RELATIVAS A Z1 (em %)")
    print(f"{'Caso':<5}{'Volume L2':>14}{'Passivos':>14}{'Diferenciais':>16}")
    for r in resumo:
        print(f"{r['caso']:<5}{r['rel_volume_pct']:14.6f}"
              f"{r['rel_passivos_pct']:14.6f}{r['rel_diferenciais_pct']:16.6f}")
    print("\nPOTENCIA MEDIA POR PADRAO (µW)")
    print(f"{'Caso':<5}{'Total':>14}{'Volume':>14}{'Contato':>14}{'Contato (%)':>15}")
    for r in resumo:
        print(f"{r['caso']:<5}{r['potencia_total_media_uW']:14.6f}"
              f"{r['potencia_volume_media_uW']:14.6f}{r['potencia_contato_media_uW']:14.6f}"
              f"{r['fracao_contato_pct']:15.6f}")
    total = sum(r["testes_total"] for r in resumo)
    print(f"\nTestes fisicos e numericos: {total-falhas} / {total}")
    if ESTIMAR_CONDICIONAMENTO:
        print("Estimativas de condicionamento disponiveis:",
              sum(np.isfinite(r["kappa_livre"]) for r in resumo), "/", len(resumo))
    print("Resultados em:", PASTA_RESULTADOS)
    if falhas:
        print("ATENCAO: ha testes reprovados. Investigue antes de interpretar os resultados.")
    graficos(resumo, detalhes, passivos, pares, PASTA_RESULTADOS)


if __name__ == "__main__":
    main()
