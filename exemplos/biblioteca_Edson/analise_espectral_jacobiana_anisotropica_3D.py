# -*- coding: utf-8 -*-
"""Etapa 12.11 - espectro da Jacobiana anisotropica 3D.
Le J e metadados da Etapa 12.9. Sem FEM, sem PyVista.
QR em blocos de J.T seguido de SVD do fator R.
Nao forma J.T@J nem usa J@J.T para calcular o posto.
"""
from pathlib import Path
from time import perf_counter
from math import gcd
import csv
import numpy as np
import matplotlib.pyplot as plt

PASTA = Path(__file__).resolve().parent
PASTA_J = PASTA / "resultados_3D" / "jacobiana_3D" / "Caso_C_z1"
PASTA_RESULTADOS = PASTA / "resultados_3D" / "espectral_J_3D"
COMP = ("Sxx", "Sxy", "Sxz", "Syy", "Syz", "Szz")
BLOCO_ELEMENTOS = 1024
RTOL_POSTO = 1e-10      # criterio de analise, nao nivel de ruido medido
TOL_VALIDACAO = 1e-10
RTOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12)
ANALISAR_FROBENIUS = True
ANALISAR_RELATIVA = True
# Parametrizacao adicional opcional: metrica de Frobenius ponderada por volume.
ANALISAR_FROBENIUS_VOLUME = True
N_MODOS_SALVAR = 6      # vetores singulares direitos dominantes da J original
ALPHAS_REL = (1e-2, 1e-3, 1e-4)  # exemplos, sem selecao otima de lambda
MOSTRAR_GRAFICOS = True


def csv_save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(tests, nome, ok):
    tests[nome] = bool(ok)
    print(f"{nome}: {bool(ok)}")
    if not ok:
        raise ValueError(f"Validacao reprovada: {nome}")


def posto_inteiro(A):
    """Posto exato sobre os racionais, por eliminacao inteira.
    Operacoes de linha sem divisao inexata; gcd controla o crescimento.
    """
    a = [[int(v) for v in row] for row in np.asarray(A)]
    m, n = np.shape(A)
    rank = 0
    for c in range(n):
        p = next((i for i in range(rank, m) if a[i][c]), None)
        if p is None:
            continue
        a[rank], a[p] = a[p], a[rank]
        pivot = a[rank][c]
        for i in range(rank+1, m):
            b = a[i][c]
            if not b:
                continue
            g = gcd(abs(pivot), abs(b))
            k, l = pivot//g, b//g
            row = [k*a[i][j]-l*a[rank][j] for j in range(c+1, n)]
            div = 0
            for v in row:
                div = gcd(div, abs(v))
                if div == 1:
                    break
            if div > 1:
                row = [v//div for v in row]
            a[i][c] = 0
            a[i][c+1:] = row
        rank += 1
        if rank == m:
            break
    return rank


def protocolo(padroes, pidx, ridx):
    """Mapa M de respostas simetricas de eletrodos para as medidas.
    Referencia algebrica E16 (nao muda o GND fisico da simulacao).
    Redes reciprocas em correntes balanceadas: H=H.T de ordem 15.
    Componentes de H organizadas pelo triangulo superior.
    """
    ne = len(padroes)
    p = np.arange(ne)
    I = np.zeros((ne, ne), dtype=int)
    I[padroes[:, 0]-1, p] = 1
    I[padroes[:, 1]-1, p] = -1
    L = np.eye(ne, dtype=int) - np.roll(np.eye(ne, dtype=int), 1, axis=0)
    # Parametros independentes H_ij. Despreza a coordenada de E16.
    i, j = np.triu_indices(ne-1)
    b = I[:ne-1, pidx].T
    l = L[:ne-1, ridx].T
    M = l[:, i]*b[:, j]
    c = i != j
    M[:, c] += l[:, j[c]]*b[:, i[c]]
    return M, I, L


def tsqr(J, escala, bloco_col, progresso=False):
    """Retorna R em J_escalada.T=Q@R com Q^T Q=I (Q nao armazenada).
    Cada bloco tem apenas m x bloco_col coeficientes.
    """
    m, n = J.shape
    escala = np.asarray(escala, dtype=float)
    if escala.shape != (n,) or not np.isfinite(escala).all() or np.any(escala <= 0):
        raise ValueError("Escala parametrica invalida.")
    R = np.empty((0, m), dtype=float)
    frob2 = 0.
    for a in range(0, n, bloco_col):
        b = min(a+bloco_col, n)
        bloco = np.array(J[:, a:b], dtype=float, copy=True, order="F")
        if not np.isfinite(bloco).all():
            raise ValueError("J contem valores nao finitos.")
        bloco *= escala[None, a:b]
        frob2 += np.sum(bloco*bloco)
        # QR da pilha R_anterior e novas linhas de J_escalada.T
        pilha = np.vstack((R, bloco.T))
        R = np.linalg.qr(pilha, mode="r")
        if progresso and (b == n or (a//bloco_col) % 10 == 0):
            print(f"  QR: {b}/{n} parametros", flush=True)
    return R, np.sqrt(frob2)


def espectro_R(R):
    """SVD de R; V_R sao os vetores singulares esquerdos de J."""
    P, s, Vt = np.linalg.svd(R, full_matrices=False)
    U = Vt.T
    erro = np.linalg.norm(R-(P*s)@Vt)/max(np.linalg.norm(R), 1e-300)
    ortho = np.linalg.norm(U.T@U-np.eye(U.shape[1]), ord="fro")
    return s, U, erro, ortho


def testes_unitarios():
    tests = {}
    print("\nTESTES UNITARIOS")
    rng = np.random.default_rng(1211)
    q1 = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    q2 = np.linalg.qr(rng.normal(size=(53, 12)))[0]
    alvo = np.r_[np.geomspace(1., 1e-10, 8), np.zeros(4)]
    A = (q1*alvo)@q2.T
    R, f = tsqr(A, np.ones(A.shape[1]), 7)
    s, U, err, orth = espectro_R(R)
    ref = np.linalg.svd(A, compute_uv=False)
    check(tests, "QR em blocos vs SVD direta", np.allclose(s, ref, rtol=1e-10, atol=1e-14))
    check(tests, "posto conhecido 8", np.count_nonzero(s > 1e-12*s[0]) == 8)
    check(tests, "preservacao da norma de Frobenius", np.isclose(f, np.linalg.norm(s), rtol=1e-12))
    check(tests, "reconstrucao R e ortogonalidade", err < 1e-12 and orth < 1e-12)
    scales = rng.uniform(.2, 2., size=A.shape[1])
    R2, _ = tsqr(A, scales, 15)
    check(tests, "QR em blocos com escala de colunas", np.allclose(
        np.linalg.svd(R2, compute_uv=False), np.linalg.svd(A*scales, compute_uv=False),
        rtol=1e-10, atol=1e-14))
    check(tests, "posto inteiro conhecido", posto_inteiro([[2,4,6],[1,2,3],[0,1,2]]) == 2)
    p = np.arange(16)
    pas = np.ones((16, 16), bool)
    pas[p, p] = False
    pas[(p+4)%16, p] = False
    pp, rr = np.nonzero((pas & np.roll(pas,-1,axis=0)).T)
    M, I, L = protocolo(np.column_stack((p+1, (p+4)%16+1)), pp, rr)
    check(tests, "posto estrutural Skip-3/passivos = 98", M.shape == (192, 120) and posto_inteiro(M) == 98)
    # Verifica a identidade M*h para uma H simetrica conhecida.
    A15 = rng.normal(size=(15,15))
    H = (A15+A15.T)/2
    check(tests, "mapa estrutural reproduz respostas reciprocas",
          np.allclose(M@H[np.triu_indices(15)], (L[:15].T@H@I[:15])[rr, pp]))
    print(f"Testes unitarios: {len(tests)}/{len(tests)}")
    return tests


def carregar(tests):
    with np.load(PASTA_J/"metadados_J.npz", allow_pickle=False) as f:
        m = {k:f[k] for k in f.files}
    J = np.load(PASTA_J/"J_diferencias_passivas.npy", mmap_mode="r", allow_pickle=False)
    sig = np.asarray(m["sigma"], dtype=float)
    vol = np.asarray(m["volumes"], dtype=float)
    n_elem = len(vol)
    e = np.asarray(m["eletrodos"], dtype=int).ravel()
    p = np.asarray(m["pidx"], dtype=int)
    r = np.asarray(m["ridx"], dtype=int)
    pad = np.asarray(m["padroes"], dtype=int)
    check(tests, "Jacobiana da Etapa 12.9 validada por FD", bool(m["aprovado"]) and bool(m["FD_executada"]))
    check(tests, "dimensoes e ordem dos parametros", J.shape == (192,6*n_elem) and
          sig.shape == (n_elem,6) and tuple(m["componentes"]) == COMP and
          str(m["ordem_colunas"]) == "6*elemento+componente (base zero)" and
          str(m["unidades_J"]) == "V/(S/m)")
    check(tests, "volumes e condutividades finitos", np.isfinite(sig).all() and np.isfinite(vol).all()
          and np.all(vol > 0))
    ne = len(e)
    k = np.arange(ne)
    check(tests, "padroes Skip-3 conforme referencia", ne == 16 and
          np.array_equal(pad, np.column_stack((k+1,(k+4)%ne+1))))
    M, I, L = protocolo(pad, p, r)
    Ie = m["correntes"][e, :]
    amp = np.max(np.abs(Ie))
    check(tests, "matriz de correntes e pares circulares", amp > 0 and
          np.allclose(Ie, amp*I, atol=1e-14, rtol=1e-12) and
          np.count_nonzero(m["correntes"]) == 2*ne and
          np.array_equal(m["L"][e,:], L) and np.count_nonzero(m["L"]) == 2*ne)
    pas = I == 0
    pares = pas & np.roll(pas,-1,axis=0)
    pp, rr = np.nonzero(pares.T)
    check(tests, "192 medidas passivas na ordem original", np.array_equal(pp,p) and np.array_equal(rr,r)
          and np.array_equal(pares, m["pares"]) and np.array_equal(pas, m["passivos"]))
    check(tests, "metadados normas das colunas", m["normas_elementos"].shape == (n_elem,6) and
          np.isfinite(m["normas_elementos"]).all() and np.linalg.norm(m["normas_elementos"]) > 0)
    return m,J,sig,vol,M,I


def analise(nome, unidade, J, escala, Ustruct, rank_struct, tests):
    print("\n" + "-"*72)
    print(f"PARAMETRIZACAO: {nome} | unidade singular: {unidade}")
    t = perf_counter()
    R, f = tsqr(J, escala, 6*BLOCO_ELEMENTOS, progresso=True)
    s, U, err_svd, ortho_U = espectro_R(R)
    # Norma da componente fora do subespaco permitido pela reciproca.
    fuga = np.linalg.norm(R@Ustruct[:,rank_struct:])/f
    # Calcula tambem o espectro projetado, sem impor posto a J original.
    sp = np.linalg.svd(R@Ustruct[:,:rank_struct], compute_uv=False)
    err_proj = np.linalg.norm(s[:rank_struct]-sp)/s[0]
    srel = s/s[0]
    rtol_maquina = np.finfo(float).eps*max(J.shape)
    r = int(np.count_nonzero(srel > RTOL_POSTO))
    rmaq = int(np.count_nonzero(srel > rtol_maquina))
    check(tests, nome+": norma preservada", np.isclose(f,np.linalg.norm(s),rtol=TOL_VALIDACAO,atol=0))
    check(tests, nome+": SVD de R", err_svd < TOL_VALIDACAO and ortho_U < TOL_VALIDACAO)
    check(tests, nome+": consistencia estrutural", fuga <= TOL_VALIDACAO and
          err_proj <= TOL_VALIDACAO and 0 < r <= rank_struct)
    energia = np.cumsum(s*s)/np.sum(s*s)
    # Nao interpreta a cauda de arredondamento como modos fisicos observaveis.
    cond = s[0]/s[r-1] if r > 0 else np.inf
    linha = dict(parametrizacao=nome, unidade=unidade, s_max=s[0],
                 s_ultimo_aceito=s[r-1] if r else np.nan,
                 posto_rtol=r, rtol=RTOL_POSTO, posto_regra_maquina=rmaq,
                 rtol_maquina=rtol_maquina,
                 nulidade_parametros=J.shape[1]-r, nulidade_medidas=J.shape[0]-r,
                 kappa_retido=cond, norma_F=f, fuga_estrutural=fuga,
                 erro_espectro_projetado=err_proj,
                 modos_90_F=int(np.searchsorted(energia,.9)+1),
                 modos_99_F=int(np.searchsorted(energia,.99)+1),
                 modos_999_F=int(np.searchsorted(energia,.999)+1),
                 tempo_s=perf_counter()-t)
    print(f"s1={s[0]:.9e}; s{r}={linha['s_ultimo_aceito']:.9e}")
    print(f"Posto (rtol={RTOL_POSTO:g}): {r}; regra maquina: {rmaq}")
    print(f"Nulidade parametros: {J.shape[1]-r} | Nulidade medidas: {J.shape[0]-r}")
    print(f"Condicionamento restrito aos modos retidos: {cond:.9e}")
    print(f"Fuga do subespaco reciproco: {fuga:.3e}")
    print(f"Erro espectro projetado: {err_proj:.3e}")
    print(f"Modos p/ 90%, 99%, 99.9% da norma F ao quadrado: {linha['modos_90_F']}, {linha['modos_99_F']}, {linha['modos_999_F']}")
    print(f"Tempo (s): {linha['tempo_s']:.3f}")
    return dict(nome=nome, unidade=unidade, R=R, s=s, U=U, s_proj=sp,
                srel=srel, energia=energia, escala=escala, resumo=linha)


def modos_direitos(J, resultado, pasta, tests):
    n = J.shape[1]
    k = min(N_MODOS_SALVAR, resultado["resumo"]["posto_rtol"])
    if k <= 0:
        return None
    U = resultado["U"][:,:k]
    s = resultado["s"][:k]
    V = np.empty((n,k),dtype=float)
    verif = np.zeros_like(U)
    for a in range(0,n,6*BLOCO_ELEMENTOS):
        b=min(a+6*BLOCO_ELEMENTOS,n)
        B=np.asarray(J[:,a:b])
        V[a:b]=(B.T@U)/s[None,:]
        verif += B@V[a:b]
    err = np.linalg.norm(verif-U*s)/np.linalg.norm(U*s)
    orth = np.linalg.norm(V.T@V-np.eye(k),ord="fro")
    check(tests,"modos direitos dominantes: J V = U s",err < TOL_VALIDACAO)
    check(tests,"modos direitos dominantes ortonormais",orth < TOL_VALIDACAO)
    np.save(pasta/"modos_direitos_J_original.npy",V)
    frac=(V.reshape(n//6,6,k)**2).sum(axis=0).T
    frac/=frac.sum(axis=1)[:,None]
    csv_save(pasta/"modos_por_componente.csv",[
        dict(modo=i+1,valor_singular=s[i],**{q:frac[i,j] for j,q in enumerate(COMP)})
        for i in range(k)])
    print("Erros modos direitos: identidade",err,"| ortogonalidade",orth)
    return frac


def graficos(resultados, r_struct, frac, pasta):
    def salvar(fig,nome):
        fig.tight_layout()
        fig.savefig(pasta/nome,dpi=180)
        if not MOSTRAR_GRAFICOS:
            plt.close(fig)
    m=len(resultados[0]["s"])
    i=np.arange(1,m+1)
    fig,ax=plt.subplots(figsize=(9,5))
    for res in resultados:
        y=np.where(res["srel"]>0,res["srel"],np.nan)
        ax.semilogy(i,y,".-",label=res["nome"])
    ax.axvline(r_struct+.5,color="k",ls=":",label=f"Limite estrutural {r_struct}")
    ax.axhline(RTOL_POSTO,color="red",ls="--",label="Tolerancia relativa")
    ax.set(xlabel="Indice do valor singular",ylabel="s_i / s_1",
           title="Espectros relativos das parametrizacoes")
    ax.grid(True,which="both",alpha=.3); ax.legend()
    salvar(fig,"01_espectros_relativos.png")

    fig,ax=plt.subplots(figsize=(9,5))
    for res in resultados:
        y=res["srel"][:r_struct]
        ax.semilogy(i[:r_struct],np.where(y>0,y,np.nan),".-",label=res["nome"])
    ax.axhline(RTOL_POSTO,color="red",ls="--",label="Tolerancia relativa")
    ax.set(xlabel="Indice do valor singular",ylabel="s_i / s_1",
           title=f"Primeiros {r_struct} modos permitidos pelo protocolo")
    ax.grid(True,which="both",alpha=.3); ax.legend()
    salvar(fig,"02_espectros_modos_estruturais.png")

    fig,ax=plt.subplots(figsize=(9,5))
    for res in resultados:
        ranks=[np.count_nonzero(res["srel"]>t) for t in RTOLS]
        ax.semilogx(RTOLS,ranks,"o-",label=res["nome"])
    ax.axhline(r_struct,color="k",ls=":",label="Limite estrutural")
    ax.invert_xaxis(); ax.set(xlabel="Tolerancia relativa",ylabel="Posto numerico",
        title="Dependencia do posto em relacao a tolerancia")
    ax.grid(True,which="both",alpha=.3); ax.legend()
    salvar(fig,"03_posto_por_tolerancia.png")

    fig,ax=plt.subplots(figsize=(9,5))
    for res in resultados:
        ax.plot(i[:r_struct],100*res["energia"][:r_struct],".-",label=res["nome"])
    for y in (90,99,99.9):
        ax.axhline(y,ls=":",color="grey",alpha=.5)
    ax.set(xlabel="Quantidade de modos",ylabel="Fracao acumulada de ||J||F² (%)",
           title="Concentracao espectral da norma de Frobenius")
    ax.set_ylim(0,101); ax.grid(alpha=.3); ax.legend()
    salvar(fig,"04_energia_espectral.png")

    res=resultados[0]
    r=res["resumo"]["posto_rtol"]
    x=res["srel"][:r]
    fig,ax=plt.subplots(figsize=(9,5))
    for a in ALPHAS_REL:
        f=x*x/(x*x+a*a)
        ax.plot(np.arange(1,r+1),f,".-",label=f"alpha/s1 = {a:g}")
    ax.set(xlabel="Indice do modo retido",ylabel="Fator de filtro",
           title="Tikhonov de ordem zero - exemplos na J original")
    ax.set_ylim(-.03,1.03); ax.grid(alpha=.3); ax.legend()
    salvar(fig,"05_filtros_tikhonov.png")
    if frac is not None:
        fig,ax=plt.subplots(figsize=(8,4.6))
        im=ax.imshow(100*frac,aspect="auto",cmap="viridis",vmin=0,vmax=100)
        ax.set_xticks(range(6),COMP); ax.set_yticks(range(len(frac)),np.arange(1,len(frac)+1))
        ax.set(xlabel="Componente",ylabel="Modo singular direito",title="Participacao das componentes nos modos dominantes")
        fig.colorbar(im,ax=ax,label="Fracao da norma quadratica do modo (%)")
        for r,c in np.ndindex(frac.shape):
            v=100*frac[r,c]
            ax.text(c,r,f"{v:.1f}",ha="center",va="center",fontsize=9,
                    color="black" if v>60 else "white")
        salvar(fig,"06_componentes_modos.png")
    if MOSTRAR_GRAFICOS:
        plt.show()
    plt.close("all")


def main():
    t0=perf_counter()
    if BLOCO_ELEMENTOS<=0 or not 0<RTOL_POSTO<1 or N_MODOS_SALVAR<0:
        raise ValueError("Configuracao numerica invalida.")
    print("="*72)
    print("ETAPA 12.11 - ANALISE ESPECTRAL DA JACOBIANA ANISOTROPICA 3D")
    print("="*72)
    tests=testes_unitarios()
    print("\nVALIDACAO DOS ARQUIVOS")
    meta,J,sig,vol,M,I=carregar(tests)
    nt=len(vol); n=J.shape[1]
    rank_struct=posto_inteiro(M)
    Ustruct,ss,_=np.linalg.svd(M.astype(float),full_matrices=True)
    rank_M_num=int(np.count_nonzero(ss>ss[0]*1e-12))
    check(tests,"posto exato e numerico do mapa estrutural",rank_struct==rank_M_num==98)
    print("\nLIMITE ESTRUTURAL (RECIPROCIDADE E PROTOCOLO)")
    print("Posto exato correntes:",posto_inteiro(I))
    print("Mapa M:",M.shape,"| posto exato:",rank_struct)
    print("J:",J.shape,"| nulidade minima:",n-rank_struct,"| nulidade esquerda minima:",J.shape[0]-rank_struct)

    base=PASTA_RESULTADOS/PASTA_J.name
    pasta=base; run=1
    while pasta.exists():
        run+=1; pasta=base.with_name(f"{base.name}_run{run:02d}")
    pasta.mkdir(parents=True,exist_ok=False)
    # D_F: a norma Frobenius de um tensor simetrico conta off-diagonais duas vezes.
    ds=np.array([1.,1/np.sqrt(2),1/np.sqrt(2),1.,1/np.sqrt(2),1.])
    variantes=[("Original","V/(S/m)",np.ones(n))]
    if ANALISAR_FROBENIUS:
        variantes.append(("Frobenius","V/(S/m)",np.tile(ds,nt)))
    if ANALISAR_RELATIVA:
        # Perturbacoes relativas ao modulo de cada parametro no ponto base.
        # Quando uma componente for zero, exigir escala externa em vez de
        # criar coluna nula ou escolher um piso arbitrario silenciosamente.
        if np.any(sig==0):
            raise ValueError("Escala relativa indefinida para parametro nulo. Defina ANALISAR_RELATIVA=False.")
        variantes.append(("Relativa","V",np.abs(sig).ravel()))
    if ANALISAR_FROBENIUS_VOLUME:
        variantes.append(("Frobenius_volume","V/(S/m)",(np.sqrt(vol.mean()/vol)[:,None]*ds).ravel()))
    resultados=[]
    for nome,un,esc in variantes:
        res=analise(nome,un,J,esc,Ustruct,rank_struct,tests)
        # A norma F deve concordar com as normas das colunas armazenadas,
        # apos aplicar a mesma escala de parametrizacao.
        fmeta=np.linalg.norm(meta["normas_elementos"].ravel()*esc)
        check(tests,nome+": norma F reproduzida via metadados",np.isclose(
              res["resumo"]["norma_F"],fmeta,rtol=TOL_VALIDACAO,atol=0))
        resultados.append(res)
        np.savez_compressed(pasta/f"espectro_{nome}.npz",
           s=res["s"],U_esquerda=res["U"],R=res["R"],s_projetado=res["s_proj"],
           escala_colunas=esc,energia=res["energia"],rtol=RTOL_POSTO,
           posto=res["resumo"]["posto_rtol"],unidade=un,posto_estrutural=rank_struct)
    np.savez_compressed(pasta/"mapa_estrutural.npz", M=M,I=I,U_permitido=Ustruct[:,:rank_struct],
                       U_nulo_esquerdo=Ustruct[:,rank_struct:], valores_singulares_M=ss,
                       posto_exato=rank_struct,pidx=meta["pidx"],ridx=meta["ridx"])

    linhas=[]; postos=[]
    print("\nPOSTOS PARA DIFERENTES TOLERANCIAS RELATIVAS")
    print(f"{'rtol':>12}"+"".join(f"{r['nome']:>20}" for r in resultados))
    for tol in RTOLS:
        vals=[int(np.count_nonzero(r["srel"]>tol)) for r in resultados]
        postos.append(dict(rtol=tol,**{r["nome"]:v for r,v in zip(resultados,vals)}))
        print(f"{tol:12.1e}"+"".join(f"{v:20d}" for v in vals))
    for r in resultados:
        for i in range(len(r["s"])):
            linhas.append(dict(parametrizacao=r["nome"],unidade=r["unidade"],indice=i+1,
                  valor_singular=r["s"][i],valor_relativo=r["srel"][i],energia_acumulada=r["energia"][i],
                  retido=bool(r["srel"][i]>RTOL_POSTO),dentro_limite_estrutural=i<rank_struct))
    csv_save(pasta/"espectros.csv",linhas)
    csv_save(pasta/"postos_por_tolerancia.csv",postos)
    csv_save(pasta/"resumo_espectral.csv",[r["resumo"] for r in resultados])
    frac=modos_direitos(J,resultados[0],pasta,tests)
    res=resultados[0]; s=res["s"][:res["resumo"]["posto_rtol"]]
    filt=[]
    print("\nTIKHONOV ILUSTRATIVO - J ORIGINAL")
    for a in ALPHAS_REL:
        alpha=a*res["s"][0]
        f=s*s/(s*s+alpha*alpha)
        gain=s/(s*s+alpha*alpha)
        linha=dict(alpha_rel=a,alpha=alpha,graus_liberdade_efetivos=np.sum(f),
                  ganho_max_ruido=np.max(gain),unidade_alpha=res["unidade"])
        filt.append(linha)
        print(f"alpha/s1={a:g}: alpha={alpha:.6e}; soma filtros={np.sum(f):.6f}; ganho max={gain.max():.6e}")
    csv_save(pasta/"tikhonov_exemplos.csv",filt)
    csv_save(pasta/"testes.csv",[dict(teste=k,aprovado=v) for k,v in tests.items()])
    print("\nRESUMO FINAL")
    for rr in resultados:
        print(rr["nome"], "| posto:",rr["resumo"]["posto_rtol"],"| kappa retido:",rr["resumo"]["kappa_retido"])
    print(f"Testes aprovados: {sum(tests.values())}/{len(tests)}")
    print("Tempo antes dos graficos (s):",perf_counter()-t0)
    print("Nenhuma nova fatoracao FEM. Resultados em:",pasta)
    graficos(resultados,rank_struct,frac,pasta)


if __name__=="__main__":
    main()
