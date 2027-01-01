# -*- coding: utf-8 -*-
"""
Etapa 12.6 - Comparacao quantitativa dos potenciais eletricos 3D.

Le os resultados produzidos por main_3D_anisotropico.py.
Nao remonta a matriz de rigidez e nao resolve o problema direto.
Dependencias: numpy e matplotlib.
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


# ================================================================
# 1. CONFIGURACAO
# ================================================================

PASTA = Path(__file__).resolve().parent
PASTA_RESULTADOS = PASTA / "resultados_3D"
PASTA_SAIDA = PASTA_RESULTADOS / "comparacao_ABC"

CASOS = {
    "A": "Caso_A_isotropico",
    "B": "Caso_B_anisotropico_diagonal",
    "C": "Caso_C_anisotropico_completo",
}

# Ordem dos componentes: Sxx, Sxy, Sxz, Syy, Syz, Szz.
SIGMAS = {
    "A": [3.0, 0.0, 0.0, 3.0, 0.0, 3.0],
    "B": [3.0, 0.0, 0.0, 2.0, 0.0, 1.0],
    "C": [3.0, 0.5, 0.4, 2.0, 0.3, 1.0],
}

# Primeiro termo = referencia da norma relativa.
COMPARACOES = [("A", "B"), ("A", "C"), ("B", "C")]
PADRAO_VISUALIZACAO = 1  # Numeracao iniciando em 1.
MOSTRAR_GRAFICOS = True
SALVAR_GRAFICOS = True
TOL = 1.0e-10


# ================================================================
# 2. LEITURA E VALIDACAO
# ================================================================

def LerCaso(caso, pasta):
    """Le as tres matrizes de potenciais e os metadados do caso."""
    arquivos = ["V.npy", "V_nos.npy", "V_FEM.npy", "dados_simulacao.npz"]
    for nome in arquivos:
        if not (pasta / nome).is_file():
            raise FileNotFoundError(
                f"Caso {caso}: arquivo ausente: {pasta / nome}. "
                "Execute o programa principal para este caso."
            )

    dados = {
        nome: np.load(pasta / f"{nome}.npy", allow_pickle=False)
        for nome in ("V", "V_nos", "V_FEM")
    }
    with np.load(pasta / "dados_simulacao.npz", allow_pickle=False) as arq:
        for nome in arq.files:
            dados[nome] = arq[nome].copy()

    obrigatorios = (
        "sigma_vec", "tensor", "z_vec", "corrente", "padroes",
        "nos_eletrodos", "coordenadas", "tetraedros", "gnd", "skip",
        "amplitude_corrente", "unidade_potencial",
    )
    for nome in obrigatorios:
        if nome not in dados:
            raise ValueError(f"Caso {caso}: metadado ausente: {nome}.")

    V, Phi, U = dados["V"], dados["V_nos"], dados["V_FEM"]
    for nome, matriz in (("V", V), ("V_nos", Phi), ("V_FEM", U)):
        if matriz.ndim != 2 or not np.issubdtype(matriz.dtype, np.floating):
            raise ValueError(f"Caso {caso}: {nome} deve ser uma matriz real.")
        if not np.isfinite(matriz).all():
            raise ValueError(f"Caso {caso}: {nome} contem NaN ou infinito.")

    Nn, Np = Phi.shape
    Ne = U.shape[0]
    Nt = dados["tetraedros"].shape[0]
    B = dados["corrente"]
    padroes = dados["padroes"]
    nos_eletrodos = dados["nos_eletrodos"]
    z = dados["z_vec"]
    sigma = dados["sigma_vec"]
    gnd = dados["gnd"]
    skip = dados["skip"]
    I = dados["amplitude_corrente"]

    if Ne != 16 or Np != 16 or Nn == 0 or Nt == 0:
        raise ValueError(f"Caso {caso}: esperados 16 eletrodos e 16 padroes.")

    if U.shape != (Ne, Np) or V.shape != (Nn + Ne, Np):
        raise ValueError(f"Caso {caso}: dimensoes incompativeis de potenciais.")

    if not np.array_equal(nos_eletrodos, np.arange(Nn, Nn + Ne)):
        raise ValueError(f"Caso {caso}: indices dos nos virtuais incorretos.")
    if not np.array_equal(np.vstack((Phi, U)), V):
        raise ValueError(f"Caso {caso}: V nao corresponde a V_nos e V_FEM.")

    if gnd.ndim != 0 or not np.issubdtype(gnd.dtype, np.integer):
        raise ValueError(f"Caso {caso}: indice GND invalido.")
    if not 0 <= int(gnd) < Nn:
        raise ValueError(f"Caso {caso}: GND fora dos nos fisicos.")
    if not np.allclose(Phi[int(gnd), :], 0.0, atol=TOL, rtol=0.0):
        raise ValueError(f"Caso {caso}: potencial GND nao nulo.")
    if str(dados["unidade_potencial"].item()) != "V":
        raise ValueError(f"Caso {caso}: potenciais devem estar em volts.")

    if dados["coordenadas"].shape != (Nn, 3):
        raise ValueError(f"Caso {caso}: coordenadas incompativeis.")
    if not np.isfinite(dados["coordenadas"]).all():
        raise ValueError(f"Caso {caso}: coordenadas invalidas.")
    tetra = dados["tetraedros"]
    if (tetra.shape != (Nt, 4)
            or not np.issubdtype(tetra.dtype, np.integer)
            or np.any(tetra < 0) or np.any(tetra >= Nn)):
        raise ValueError(f"Caso {caso}: topologia tetraedrica invalida.")
    if z.shape != (Ne,) or not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError(f"Caso {caso}: impedancias invalidas.")
    if sigma.shape != (Nt, 6) or not np.isfinite(sigma).all():
        raise ValueError(f"Caso {caso}: sigma_vec invalido.")
    if not np.allclose(sigma, SIGMAS[caso], rtol=0.0, atol=1e-12):
        raise ValueError(f"Caso {caso}: sigma_vec nao corresponde ao caso esperado.")
    Sxx, Sxy, Sxz, Syy, Syz, Szz = SIGMAS[caso]
    tensor_ref = np.array([[Sxx, Sxy, Sxz], [Sxy, Syy, Syz], [Sxz, Syz, Szz]])
    if dados["tensor"].shape != (3, 3) or not np.allclose(
        dados["tensor"], tensor_ref, rtol=0.0, atol=1e-12
    ):
        raise ValueError(f"Caso {caso}: tensor armazenado incompativel.")
    if np.any(np.linalg.eigvalsh(tensor_ref) <= 0.0):
        raise ValueError(f"Caso {caso}: tensor nao positivo definido.")

    if skip.ndim != 0 or int(skip) != 3 or float(skip) != 3.0:
        raise ValueError(f"Caso {caso}: este experimento utiliza Skip-3.")
    if I.ndim != 0 or not np.isfinite(I) or float(I) <= 0:
        raise ValueError(f"Caso {caso}: amplitude de corrente invalida.")
    if (padroes.shape != (Np, 2)
            or not np.issubdtype(padroes.dtype, np.integer)
            or np.any(padroes < 1) or np.any(padroes > Ne)):
        raise ValueError(f"Caso {caso}: padroes de corrente invalidos.")
    padroes_ref = np.column_stack((np.arange(Ne) + 1, (np.arange(Ne) + 4) % Ne + 1))
    if not np.array_equal(padroes, padroes_ref):
        raise ValueError(f"Caso {caso}: numeracao dos padroes diferente da esperada.")
    if B.shape != V.shape or not np.isfinite(B).all():
        raise ValueError(f"Caso {caso}: matriz de correntes invalida.")
    B_ref = np.zeros_like(V)
    col = np.arange(Np)
    B_ref[Nn + padroes[:, 0] - 1, col] = float(I)
    B_ref[Nn + padroes[:, 1] - 1, col] = -float(I)
    if not np.array_equal(B, B_ref):
        raise ValueError(f"Caso {caso}: correntes incompativeis com os padroes.")

    # Opcional: metadados de validacao do programa principal.
    if "validacao_12_4_executada" in dados and not bool(
        dados["validacao_12_4_executada"].item()
    ):
        raise ValueError(f"Caso {caso}: validacao 12.4 nao executada.")
    for nome in ("residuo_relativo", "residuo_original"):
        if nome in dados and (
            not np.isfinite(dados[nome]).all()
            or float(dados[nome]) > TOL
        ):
            raise ValueError(f"Caso {caso}: {nome} acima da tolerancia.")

    print(f"Caso {caso}: V {V.shape} | V_nos {Phi.shape} | V_FEM {U.shape}")
    return dados


def ValidarCompatibilidade(casos):
    """Somente os tensores podem variar entre os tres experimentos."""
    chaves = (
        "coordenadas", "tetraedros", "nos_eletrodos", "gnd", "skip",
        "padroes", "corrente", "amplitude_corrente", "z_vec",
        "unidade_potencial",
    )
    for caso in ("B", "C"):
        for chave in chaves:
            if not np.array_equal(casos["A"][chave], casos[caso][chave]):
                raise ValueError(
                    f"Casos A e {caso}: metadado diferente ({chave}). "
                    "A comparacao exige a mesma malha, referencia, "
                    "correntes e impedancias."
                )
    print("Compatibilidade de malha, correntes, GND e impedancias: True")


# ================================================================
# 3. SELECAO DOS ELETRODOS PASSIVOS E TENSAO DIFERENCIAL
# ================================================================

def ConstruirMascaras(corrente_eletrodos):
    """Uma coluna por padrao, uma linha por eletrodo ou par adjacente."""
    passivos = (corrente_eletrodos == 0.0)

    # Par i -> i+1, incluindo o par E16 -> E1.
    # So mede quando ambos os eletrodos do par sao passivos.
    pares_passivos = passivos & np.roll(passivos, -1, axis=0)

    if not np.all(np.sum(passivos, axis=0) == 14):
        raise ValueError("Esperados 14 eletrodos passivos por padrao.")
    if not np.all(np.sum(pares_passivos, axis=0) == 12):
        raise ValueError("Esperados 12 pares adjacentes passivos por padrao.")

    return passivos, pares_passivos


def Compactar(matriz, mascara):
    """Mantem a ordem dos eletrodos e dos padroes; sem NaN."""
    return np.column_stack([
        matriz[mascara[:, p], p] for p in range(matriz.shape[1])
    ])


def PrepararMedidas(casos, passivos, pares_passivos):
    """Cria copias para analise, sem alterar V_FEM original."""
    for dados in casos.values():
        U = dados["V_FEM"]
        D = U - np.roll(U, -1, axis=0)
        dados["U_passivos"] = np.where(passivos, U, np.nan)
        dados["D_passivos"] = np.where(pares_passivos, D, np.nan)
        dados["U_compacto"] = Compactar(U, passivos)
        dados["D_compacto"] = Compactar(D, pares_passivos)

    ids = np.broadcast_to(
        np.arange(1, passivos.shape[0] + 1)[:, None], passivos.shape
    )
    eletrodos_passivos = Compactar(ids, passivos)
    inicio = Compactar(ids, pares_passivos)
    fim = inicio % passivos.shape[0] + 1
    pares_medicao = np.stack((inicio, fim), axis=-1)
    return eletrodos_passivos, pares_medicao


# ================================================================
# 4. METRICAS QUANTITATIVAS
# ================================================================

def CalcularMetricas(referencia, comparada):
    """Erro relativo de Frobenius e magnitude das diferencas em volts."""
    if (referencia.shape != comparada.shape
            or not np.isfinite(referencia).all()
            or not np.isfinite(comparada).all()):
        raise ValueError("Matrizes incompativeis para comparacao.")
    delta = comparada - referencia
    norma_ref = np.linalg.norm(referencia)
    norma_delta = np.linalg.norm(delta)
    relativo = norma_delta / norma_ref if norma_ref > 0.0 else np.nan
    return {
        "N": delta.size,
        "norma_ref_V": norma_ref,
        "norma_delta_V": norma_delta,
        "diferenca_relativa_pct": 100.0 * relativo,
        "RMS_mV": 1e3 * np.sqrt(np.mean(delta ** 2)),
        "max_abs_mV": 1e3 * np.max(np.abs(delta)),
    }


def AnalisarDiferencas(casos):
    conjuntos = {
        "V_global": "V",
        "V_nos": "V_nos",
        "V_FEM_completo": "V_FEM",
        "U_passivos": "U_compacto",
        "Diferencas_adjacentes_passivas": "D_compacto",
    }
    registros = []
    registros_padroes = []
    for ref, comp in COMPARACOES:
        print("\n" + "=" * 72)
        print(f"DIFERENCAS {comp} - {ref}  |  Referencia: Caso {ref}")
        print(f"{'Conjunto':33s} {'N':>8s} {'Rel. (%)':>12s} {'RMS (mV)':>12s} {'Max (mV)':>12s}")
        for nome, chave in conjuntos.items():
            A = casos[ref][chave]
            B = casos[comp][chave]
            m = CalcularMetricas(A, B)
            registros.append({"comparacao": f"{comp}-{ref}", "referencia": ref,
                              "conjunto": nome, **m})
            print(f"{nome:33s} {m['N']:8d} "
                  f"{m['diferenca_relativa_pct']:12.6f} "
                  f"{m['RMS_mV']:12.6f} {m['max_abs_mV']:12.6f}")
            for p in range(A.shape[1]):
                mp = CalcularMetricas(A[:, p:p+1], B[:, p:p+1])
                registros_padroes.append({
                    "comparacao": f"{comp}-{ref}", "referencia": ref,
                    "conjunto": nome, "padrao": p + 1, **mp,
                })
    return registros, registros_padroes


# ================================================================
# 5. VISUALIZACAO 2D DOS RESULTADOS (SEM PYVISTA)
# ================================================================

CORES = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}


def GraficoPerfil(casos, padroes, padrao):
    p = padrao - 1
    inj, ret = padroes[p]
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    x = np.arange(1, 17)
    for caso in CASOS:
        y = 1e3 * casos[caso]["U_passivos"][:, p]
        ax.plot(x, y, "o-", color=CORES[caso], label=f"Caso {caso}")
    for eletrodo, cor, nome in (
        (inj, "tab:red", "Injecao"), (ret, "tab:purple", "Retorno")
    ):
        ax.axvline(eletrodo, color=cor, ls=":", alpha=0.8, label=nome)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set(xlabel="Eletrodo", ylabel="Potencial (mV)",
           title=f"Potenciais passivos - Padrao {padrao} (E{inj} -> E{ret})",
           xticks=x)
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    return fig


def Mapas(matrizes, titulos, titulo_geral, ylabel, barra):
    """Mesma escala de cores simetrica nos tres paineis."""
    limite = max(float(np.nanmax(np.abs(m))) for m in matrizes)
    if limite == 0:
        limite = 1e-12
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#d0d0d0")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    for ax, m, titulo in zip(axs, matrizes, titulos):
        im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, aspect="equal",
                       vmin=-limite, vmax=limite, interpolation="nearest")
        ax.set(title=titulo, xlabel="Padrao de injecao", ylabel=ylabel,
               xticks=np.arange(16), yticks=np.arange(16))
        ax.set_xticklabels(np.arange(1, 17), fontsize=8)
        ax.set_yticklabels(np.arange(1, 17), fontsize=8)
    fig.colorbar(im, ax=axs, shrink=0.83, label=barra)
    fig.suptitle(titulo_geral + "\nCinza: eletrodo ou par excluido")
    return fig


def GraficoDiferencasPorPadrao(casos):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, chave, titulo in zip(
        axs,
        ("V_nos", "U_compacto", "D_compacto"),
        ("Nos fisicos", "Eletrodos passivos", "Tensoes diferenciais"),
    ):
        for ref, comp in COMPARACOES:
            A, B = casos[ref][chave], casos[comp][chave]
            y = 100.0 * np.divide(
                np.linalg.norm(B - A, axis=0), np.linalg.norm(A, axis=0),
                out=np.full(A.shape[1], np.nan),
                where=np.linalg.norm(A, axis=0) > 0,
            )
            ax.plot(np.arange(1, 17), y, "o-", label=f"{comp} - {ref}")
        ax.set(title=titulo, xlabel="Padrao de injecao",
               ylabel="Diferenca relativa (%)", xticks=np.arange(1, 17))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.3)
    axs[0].legend()
    fig.suptitle("Diferencas relativas por padrao de injecao")
    return fig


def GerarFiguras(casos, padroes, padrao):
    nomes = [f"Caso {c}" for c in CASOS]
    diferencas = [f"{c} - {r}" for r, c in COMPARACOES]
    return {
        "01_perfil_passivo": GraficoPerfil(casos, padroes, padrao),
        "02_mapas_passivos": Mapas(
            [1e3 * casos[c]["U_passivos"] for c in CASOS],
            nomes, "Potenciais dos eletrodos passivos", "Eletrodo", "Potencial (mV)"
        ),
        "03_diferencas_passivas": Mapas(
            [1e3 * (casos[c]["U_passivos"] - casos[r]["U_passivos"])
             for r, c in COMPARACOES],
            diferencas, "Diferencas entre potenciais passivos",
            "Eletrodo", "Diferenca (mV)"
        ),
        "04_diferencas_adjacentes": Mapas(
            [1e3 * casos[c]["D_passivos"] for c in CASOS],
            nomes, "Tensoes diferenciais U_i - U_(i+1)",
            "Par: eletrodo inicial i", "Tensao (mV)"
        ),
        "05_variacao_tensoes_adjacentes": Mapas(
            [1e3 * (casos[c]["D_passivos"] - casos[r]["D_passivos"])
             for r, c in COMPARACOES],
            diferencas, "Variacao das tensoes diferenciais entre casos",
            "Par: eletrodo inicial i", "Diferenca (mV)"
        ),
        "06_diferencas_por_padrao": GraficoDiferencasPorPadrao(casos),
    }


# ================================================================
# 6. ARMAZENAMENTO DOS RESULTADOS
# ================================================================

def SalvarCSV(caminho, registros):
    with caminho.open("w", newline="", encoding="utf-8-sig") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(registros[0]), delimiter=";")
        escritor.writeheader()
        escritor.writerows(registros)


def SalvarResultados(pasta, casos, passivos, pares_passivos,
                     eletrodos_passivos, pares_medicao, registros, registros_padroes):
    pasta.mkdir(parents=True, exist_ok=True)
    SalvarCSV(pasta / "metricas_globais.csv", registros)
    SalvarCSV(pasta / "metricas_por_padrao.csv", registros_padroes)
    dados = {
        "mascara_eletrodos_passivos": passivos,
        "mascara_pares_adjacentes": pares_passivos,
        "eletrodos_passivos": eletrodos_passivos,
        "pares_medicao": pares_medicao,
        "padroes_corrente": casos["A"]["padroes"],
        "unidade_potencial": "V",
    }
    for caso in CASOS:
        for chave in ("U_passivos", "D_passivos", "U_compacto", "D_compacto"):
            dados[f"{chave}_{caso}"] = casos[caso][chave]
    np.savez_compressed(pasta / "medidas_comparacao.npz", **dados)


# ================================================================
# 7. PROGRAMA PRINCIPAL
# ================================================================

def main():
    if not 1 <= PADRAO_VISUALIZACAO <= 16:
        raise ValueError("PADRAO_VISUALIZACAO deve estar entre 1 e 16.")

    print("=" * 72)
    print("ETAPA 12.6 - COMPARACAO QUANTITATIVA DOS POTENCIAIS 3D")
    print("=" * 72)

    casos = {c: LerCaso(c, PASTA_RESULTADOS / pasta)
             for c, pasta in CASOS.items()}
    ValidarCompatibilidade(casos)

    B_eletrodos = casos["A"]["corrente"][casos["A"]["nos_eletrodos"], :]
    passivos, pares_passivos = ConstruirMascaras(B_eletrodos)
    eletrodos_passivos, pares_medicao = PrepararMedidas(
        casos, passivos, pares_passivos
    )

    # Validacao basica da selecao, sem testar novamente o problema direto.
    testes = {
        "14 eletrodos passivos por padrao":
            bool(np.all(passivos.sum(axis=0) == 14)),
        "224 potenciais passivos":
            int(passivos.sum()) == 224,
        "12 pares adjacentes passivos por padrao":
            bool(np.all(pares_passivos.sum(axis=0) == 12)),
        "192 tensoes diferenciais":
            int(pares_passivos.sum()) == 192,
        "Eletrodos ativos excluidos":
            bool(np.all(B_eletrodos[passivos] == 0.0)),
        "Ambos os eletrodos dos pares sao passivos":
            bool(np.all(passivos[pares_passivos])
                 and np.all(np.roll(passivos, -1, axis=0)[pares_passivos])),
        "Dimensoes dos vetores compactos":
            all(d["U_compacto"].shape == (14, 16)
                and d["D_compacto"].shape == (12, 16) for d in casos.values()),
        "Valores compactos finitos":
            all(np.isfinite(d["U_compacto"]).all()
                and np.isfinite(d["D_compacto"]).all() for d in casos.values()),
        "Selecao preserva os potenciais originais":
            all(np.array_equal(np.vstack((d["V_nos"], d["V_FEM"])), d["V"])
                for d in casos.values()),
    }
    print("\nVALIDACAO DA SELECAO DAS MEDIDAS")
    for nome, resultado in testes.items():
        print(f"{nome}: {resultado}")
    print("Testes aprovados:", sum(bool(t) for t in testes.values()), "/", len(testes))
    if not all(testes.values()):
        raise RuntimeError("Falha na selecao das medidas.")

    print("\nPadrao 1 - eletrodos passivos:",
          eletrodos_passivos[:, 0])
    print("Padrao 1 - pares adjacentes passivos:")
    print(pares_medicao[:, 0, :])

    registros, registros_padroes = AnalisarDiferencas(casos)
    SalvarResultados(PASTA_SAIDA, casos, passivos, pares_passivos,
                     eletrodos_passivos, pares_medicao, registros, registros_padroes)

    if MOSTRAR_GRAFICOS or SALVAR_GRAFICOS:
        figuras = GerarFiguras(casos, casos["A"]["padroes"], PADRAO_VISUALIZACAO)
        if SALVAR_GRAFICOS:
            for nome, fig in figuras.items():
                fig.savefig(PASTA_SAIDA / f"{nome}.png", dpi=200, bbox_inches="tight")
        if MOSTRAR_GRAFICOS:
            plt.show()
        else:
            for fig in figuras.values():
                plt.close(fig)

    print("\n" + "=" * 72)
    print("Comparacao concluida.")
    print("Resultados em:", PASTA_SAIDA)
    print("=" * 72)
    return casos, registros, registros_padroes


if __name__ == "__main__":
    casos, metricas_globais, metricas_por_padrao = main()
