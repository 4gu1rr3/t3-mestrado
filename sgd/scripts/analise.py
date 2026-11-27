#!/usr/bin/env python3
"""Analise dos experimentos do T4 (D-PSGD gossip, MPI puro x hibrido).

Le os resultados gravados pelo scripts/experimentos.sbatch e gera, em
resultados/analise/:

  resumo.txt      respostas as perguntas do docs/problema.md (tambem no terminal)
  escala.csv      por configuracao e numero de nos: tempo ate o alvo (media e
                  desvio), rodadas, epocas, speedups e eficiencia
  fases.csv       tempo por rodada de cada fase (ms), media dos processos
  balanceamento.csv  maior / media do tempo de cada fase entre os processos
  razao_kb.csv    troca / calculo local por rodada, variando b e k (calibra)
  *.pdf / *.png   graficos

Entradas (em <resultados>/):
  escala_serial/  tempos.csv (escala + serial) e perfil.csv (so MPI)
  curvas/         log slurm-*.out com o --debug (acc e div a cada verificacao)
  calibra/        tempos.csv (grade b x k, formato antigo do CSV)

Casamento tempos x perfil: cada execucao MPI anexa uma linha ao tempos.csv e
P linhas (ranks 0..P-1) ao perfil.csv; a k-esima execucao do perfil (contada
pelos rank == 0) e a k-esima linha MPI do tempos.csv. O script confere versao,
P e T de cada par e para se nao baterem.

Speedups (README, "Medicoes"), todos contra a media da serial:
  total     tempo_total: o tempo real ate o alvo
  treino    t_local + t_troca: sem a avaliacao, que cresce com o -v
  rodada    tempo por rodada: mesmo trabalho em todas as versoes (b e k fixos)
O total e o produto do speedup por rodada pela razao de rodadas
(rodadas da serial / rodadas da configuracao): a parte de desempenho e a parte
do algoritmo (o gossip com mais copias precisa de mais rodadas).

Uso (pandas e matplotlib num venv):
  python3 -m venv .venv && .venv/bin/pip install pandas matplotlib
  .venv/bin/python scripts/analise.py [resultados]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUCLEOS_POR_NO = 8
NOS = [1, 2, 3, 4]

# Configuracoes da escala, na ordem dos graficos e tabelas
CONFIGS = ["hib8", "hib16", "mpi8n", "mpi16n"]
NOME = {"hib8": "híbrido N×8", "hib16": "híbrido N×16 (HT)",
        "mpi8n": "MPI 8/nó", "mpi16n": "MPI 16/nó (HT)", "serial": "serial"}

# Cores: uma por configuracao, fixas em todos os graficos (paleta categorica
# validada: azul, laranja, verde-agua, amarelo); HT tracejado; serial em cinza
COR = {"hib8": "#2a78d6", "hib16": "#eb6834", "mpi8n": "#1baf7a", "mpi16n": "#eda100"}
COR_SERIAL = "#8c8c86"
ESTILO = {"hib8": "-", "hib16": "--", "mpi8n": "-", "mpi16n": "--"}
MARCA = {"hib8": "o", "hib16": "s", "mpi8n": "^", "mpi16n": "D"}

# Fases por rodada (pilha), na ordem da rodada
FASES = [("t_local_med", "fase 1: treino"), ("t_avalia_med", "fase 1: avaliação"),
         ("t_verifica_med", "fase 2: Allreduce"), ("t_troca_med", "fase 3: troca")]
COR_FASE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

TINTA = "#52514e"   # texto secundario e eixos

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": TINTA, "axes.labelcolor": TINTA,
    "xtick.color": TINTA, "ytick.color": TINTA,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})


# ---------------------------------------------------------------- leitura

def config_de(r):
    """Nome da configuracao pelo P, T e nos da linha do CSV."""
    if r.versao == "serial":
        return "serial"
    if r.versao == "hibrido":
        return f"hib{r.threads}"
    return "mpi8n" if r.processos == 8 * r.nos else "mpi16n"


def le_escala(dir_res):
    d = dir_res / "escala_serial"
    if not (d / "tempos.csv").exists():
        sys.exit(f"falta {d}/tempos.csv")
    t = pd.read_csv(d / "tempos.csv")
    t["config"] = t.apply(config_de, axis=1)
    t["treino"] = t["t_local_med"] + t["t_troca_med"]

    # Perfil: so as execucoes MPI, na mesma ordem do tempos.csv
    p = pd.read_csv(d / "perfil.csv")
    p["exec"] = (p["rank"] == 0).cumsum() - 1
    mpi = t[t["versao"] != "serial"].reset_index()
    cab = p[p["rank"] == 0][["versao", "processos", "threads"]].reset_index(drop=True)
    if len(cab) != len(mpi) or not cab.equals(mpi[["versao", "processos", "threads"]]):
        sys.exit(f"perfil e tempos nao batem em {d}/")
    p["linha"] = p["exec"].map(mpi["index"])
    p["config"] = p["linha"].map(t["config"])
    p["nos"] = p["linha"].map(t["nos"])
    return t, p


def le_curvas(dir_res):
    """Trajetoria do --debug: (nome, k, estratificado) -> DataFrame epoca, acc, div."""
    logs = sorted((dir_res / "curvas").glob("slurm-*.out"))
    if not logs:
        return {}
    curvas, atual = {}, None
    for linha in logs[0].read_text().splitlines():
        if linha.startswith(">>"):
            m = re.search(r"(sgd_serial|mpi32|mpi64|hib8|hib16)", linha)
            k = re.search(r"-k (\d+)", linha)
            nome = "serial" if m.group(1) == "sgd_serial" else m.group(1)
            atual = (nome, int(k.group(1)) if k else 1, "--estratificar" in linha)
            curvas[atual] = []
        elif linha.startswith("rodada") and atual:
            c = linha.split()
            div = float(c[9]) if len(c) > 9 else 0.0
            curvas[atual].append((float(c[3]), float(c[5]), div))
    return {k: pd.DataFrame(v, columns=["epoca", "acc", "div"]) for k, v in curvas.items()}


def le_calibra(dir_res):
    arq = dir_res / "calibra" / "tempos.csv"
    if not arq.exists():
        return None
    c = pd.read_csv(arq)
    # As 3 primeiras sao as do lr; o resto e a grade b x k
    return c.iloc[3:].reset_index(drop=True)


# ---------------------------------------------------------------- tabelas

def resume_escala(t):
    ser = t[t["config"] == "serial"]
    base = {"total": ser["tempo_total"].mean(), "treino": ser["treino"].mean(),
            "rodada": (ser["tempo_total"] / ser["rodadas"]).mean(),
            "rodadas": ser["rodadas"].mean(), "epocas": ser["epocas"].mean(),
            "desvio": ser["tempo_total"].std(), "reps": len(ser),
            "acc_teste": ser["acc_teste"].mean()}

    par = t[t["config"] != "serial"].copy()
    par["ms_rodada"] = 1000 * par["tempo_total"] / par["rodadas"]
    res = (par.groupby(["config", "nos"])
           .agg(P=("processos", "first"), T=("threads", "first"),
                reps=("tempo_total", "count"), tempo=("tempo_total", "mean"),
                desvio=("tempo_total", "std"), treino=("treino", "mean"),
                rodadas=("rodadas", "mean"), epocas=("epocas", "mean"),
                ms_rodada=("ms_rodada", "mean"), convergiu=("convergiu", "mean"),
                acc_teste=("acc_teste", "mean"), div=("divergencia", "mean"))
           .reset_index())
    res["nucleos"] = NUCLEOS_POR_NO * res["nos"]
    res["sp_total"] = base["total"] / res["tempo"]
    res["sp_treino"] = base["treino"] / res["treino"]
    res["sp_rodada"] = 1000 * base["rodada"] / res["ms_rodada"]
    res["razao_rodadas"] = base["rodadas"] / res["rodadas"]
    res["eficiencia"] = res["sp_total"] / res["nucleos"]
    res["ef_rodada"] = res["sp_rodada"] / res["nucleos"]
    res["config"] = pd.Categorical(res["config"], CONFIGS, ordered=True)
    return res.sort_values(["config", "nos"]).reset_index(drop=True), base


def resume_fases(t):
    par = t[t["config"] != "serial"].copy()
    for col, _ in FASES:
        par[col] = 1000 * par[col] / par["rodadas"]
    f = par.groupby(["config", "nos"])[[c for c, _ in FASES]].mean().reset_index()
    f["config"] = pd.Categorical(f["config"], CONFIGS, ordered=True)
    f = f.sort_values(["config", "nos"]).reset_index(drop=True)
    ser = t[t["config"] == "serial"]
    s = {c: 1000 * (ser[c] / ser["rodadas"]).mean() for c, _ in FASES}
    return f, s


def resume_balanceamento(p):
    """Por execucao, maior / media de cada fase entre os processos (1 = igual)."""
    cols = ["t_local", "t_avalia", "t_verifica", "t_troca"]
    por_exec = p.groupby("exec").agg(
        config=("config", "first"), nos=("nos", "first"),
        **{f"{c}_max": (c, "max") for c in cols},
        **{f"{c}_med": (c, "mean") for c in cols})
    for c in cols:
        por_exec[c] = por_exec[f"{c}_max"] / por_exec[f"{c}_med"]
    b = por_exec.groupby(["config", "nos"])[cols].mean().reset_index()
    b["config"] = pd.Categorical(b["config"], CONFIGS, ordered=True)
    return b.sort_values(["config", "nos"]).reset_index(drop=True)


def resume_razao_kb(cal):
    """Troca / calculo local por rodada, so MPI (no hibrido da calibra a
    avaliacao ainda era serial e esta dentro do t_verifica)."""
    if cal is None:
        return None
    m = cal[cal["versao"] == "mpi"].copy()
    m["ms_local"] = 1000 * m["t_local_med"] / m["rodadas"]
    m["ms_troca"] = 1000 * m["t_troca_med"] / m["rodadas"]
    m["troca_sobre_local"] = m["ms_troca"] / m["ms_local"]
    return m[["processos", "b", "k", "ms_local", "ms_troca", "troca_sobre_local"]]


# ---------------------------------------------------------------- graficos

def legenda_fora(ax, **kw):
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), **kw)


def grafico_tempo(res, base, saida):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for c in CONFIGS:
        r = res[res["config"] == c]
        ax.errorbar(r["nos"], r["tempo"], yerr=r["desvio"], color=COR[c],
                    ls=ESTILO[c], marker=MARCA[c], capsize=2, label=NOME[c])
    ax.axhline(base["total"], color=COR_SERIAL, ls=":", lw=1.5,
               label=f"serial ({base['total']:.1f} s)".replace(".", ","))
    ax.set_yscale("log")
    ax.set_yticks([3, 5, 10, 20, 40, 70])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(NOS)
    ax.set_xlabel("nós (8 núcleos físicos cada)")
    ax.set_ylabel("tempo até o alvo (s, log)")
    ax.set_title("Tempo até acc ≥ 0,80 e div ≤ 0,02 (média de 5 execuções)", loc="left")
    legenda_fora(ax)
    salva(fig, saida, "tempo_alvo")


def grafico_speedup(res, saida):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    nuc = np.array(NOS) * NUCLEOS_POR_NO
    for ax, col, titulo in [(axs[0], "sp_total", "Speedup até o alvo (total)"),
                            (axs[1], "sp_rodada", "Speedup por rodada (mesmo trabalho)")]:
        ax.plot(nuc, nuc, color=COR_SERIAL, ls=":", lw=1.5, label="ideal")
        for c in CONFIGS:
            r = res[res["config"] == c]
            ax.plot(r["nucleos"], r[col], color=COR[c], ls=ESTILO[c],
                    marker=MARCA[c], label=NOME[c])
        ax.set_xticks(nuc)
        ax.set_xlabel("núcleos físicos")
        ax.set_title(titulo, loc="left")
    axs[0].set_ylabel("speedup sobre a serial")
    legenda_fora(axs[1])
    salva(fig, saida, "speedup")


def grafico_epocas(res, base, saida):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot([1], [base["epocas"]], color=COR_SERIAL, marker="*", ms=10, ls="none",
            label="serial")
    # Mesmo P, mesmas rodadas: o hibrido com 8 e 16 threads e uma serie so
    nomes = {"hib8": "híbrido (8 ou 16 threads)", "mpi8n": NOME["mpi8n"],
             "mpi16n": NOME["mpi16n"]}
    for c, nome in nomes.items():
        r = res[res["config"] == c]
        ax.plot(r["P"], r["epocas"], color=COR[c], ls=ESTILO[c], marker=MARCA[c],
                label=nome)
    ax.set_xscale("log", base=2)
    ps = [1, 2, 3, 4, 8, 16, 24, 32, 48, 64]
    ax.set_xticks(ps)
    ax.set_xticklabels([str(x) for x in ps])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("P (cópias do modelo no anel, log)")
    ax.set_ylabel("épocas até o alvo")
    ax.set_title("Épocas até o alvo crescem com o número de cópias", loc="left")
    legenda_fora(ax)
    salva(fig, saida, "epocas")


def grafico_fases(fas, s_fases, saida):
    cols = [c for c, _ in FASES]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 9]})

    # Serial numa escala propria (rodada ~20x mais longa)
    baixo = 0.0
    for i, (c, nome) in enumerate(FASES):
        axs[0].bar([0], [s_fases[c]], bottom=baixo, color=COR_FASE[i], width=0.6,
                   edgecolor="white", linewidth=0.8)
        baixo += s_fases[c]
    axs[0].set_xticks([0])
    axs[0].set_xticklabels(["serial"])
    axs[0].set_ylabel("ms por rodada")

    # Paralelas: um grupo de 4 barras (N = 1 a 4) por configuracao
    ax = axs[1]
    pos, rot = [], []
    for g, c in enumerate(CONFIGS):
        r = fas[fas["config"] == c]
        x = g * (len(NOS) + 1) + np.arange(len(r))
        baixo = np.zeros(len(r))
        for i, (col, nome) in enumerate(FASES):
            ax.bar(x, r[col], bottom=baixo, color=COR_FASE[i], width=0.8,
                   edgecolor="white", linewidth=0.8, label=nome if g == 0 else None)
            baixo += r[col].to_numpy()
        pos += list(x)
        rot += [str(n) for n in r["nos"]]
        ax.text(x.mean(), -0.16, NOME[c], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=TINTA)
    ax.set_xticks(pos)
    ax.set_xticklabels(rot, fontsize=7.5)
    ax.set_title("Tempo por rodada por fase, com N = 1 a 4 nós (b = 576, k = 2, v = 10)",
                 loc="left")
    for a in axs:
        a.grid(axis="x", visible=False)
    legenda_fora(ax)
    salva(fig, saida, "fases")


def grafico_curvas(curvas, saida):
    if not curvas:
        return
    escolha = [(("serial", 1, False), "serial", COR_SERIAL, ":"),
               (("hib8", 2, False), "híbrido 4×8", COR["hib8"], "-"),
               (("mpi32", 2, False), "MPI 32", COR["mpi8n"], "-"),
               (("mpi64", 2, False), "MPI 64", COR["mpi16n"], "--")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for chave, nome, cor, ls in escolha:
        if chave not in curvas:
            continue
        d = curvas[chave]
        axs[0].plot(d["epoca"], d["acc"].rolling(3, center=True, min_periods=1).mean(),
                    color=cor, ls=ls, lw=1.5, label=nome)
        if chave[0] != "serial":
            axs[1].plot(d["epoca"], d["div"], color=cor, ls=ls, lw=1.2, label=nome)
    axs[0].axhline(0.80, color=TINTA, lw=0.8)
    axs[0].text(19.8, 0.802, "alvo 0,80", ha="right", va="bottom", fontsize=7, color=TINTA)
    axs[0].set_ylim(0.65, 0.88)
    axs[0].set_title("Acurácia das cópias (validação)", loc="left")
    axs[1].axhline(0.02, color=TINTA, lw=0.8)
    axs[1].text(19.8, 0.0205, "eps 0,02", ha="right", va="bottom", fontsize=7, color=TINTA)
    axs[1].set_ylim(0, 0.03)
    axs[1].set_title("Divergência máxima entre as cópias", loc="left")
    for ax in axs:
        ax.set_xlabel("época")
    fig.subplots_adjust(wspace=0.3)
    legenda_fora(axs[1], handles=axs[0].get_legend_handles_labels()[0])
    salva(fig, saida, "curvas")


def salva(fig, saida, nome):
    for ext in ("pdf", "png"):
        fig.savefig(saida / f"{nome}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- texto

def escreve_resumo(saida, res, base, fas, s_fases, bal, razao, curvas):
    linhas = []
    w = linhas.append

    def r_de(c, n):
        return res[(res["config"] == c) & (res["nos"] == n)].iloc[0]

    w("=== Base: serial ===")
    w(f"{base['reps']} execuções: {base['total']:.2f} ± {base['desvio']:.2f} s até o alvo, "
      f"{base['rodadas']:.0f} rodadas ({base['epocas']:.2f} épocas), "
      f"{1000 * base['rodada']:.0f} ms por rodada; treino {base['treino']:.1f} s; "
      f"acc teste {base['acc_teste']:.3f}")

    w("")
    w("=== Tempo até o alvo e speedups (média das repetições) ===")
    w(f"{'config':20}{'N':>2}{'P':>4}{'T':>3} {'tempo (s)':>13} {'épocas':>7} "
      f"{'Sp tot':>7} {'Ef':>5} {'Sp trein':>8} {'Sp rod':>7} {'Ef rod':>6} "
      f"{'x rodadas':>9} {'conv':>5}")
    for _, r in res.iterrows():
        w(f"{NOME[r.config]:20}{r.nos:>2}{r.P:>4}{r['T']:>3} "
          f"{r.tempo:7.2f} ± {r.desvio:4.2f} {r.epocas:7.2f} {r.sp_total:7.1f} "
          f"{r.eficiencia:5.2f} {r.sp_treino:8.1f} {r.sp_rodada:7.1f} {r.ef_rodada:6.2f} "
          f"{r.razao_rodadas:9.2f} {r.convergiu:5.0%}")
    w("  Sp tot = Sp rod × x rodadas (rodadas da serial / rodadas da configuração)")

    w("")
    w("=== 1. Quem chega antes ao alvo (4 nós, 32 núcleos físicos) ===")
    quatro = res[res["nos"] == 4].sort_values("tempo")
    for _, r in quatro.iterrows():
        w(f"  {NOME[r.config]:20} {r.tempo:6.2f} s  speedup {r.sp_total:5.1f}  "
          f"({r.epocas:.2f} épocas)")
    melhor = quatro.iloc[0]
    for _, r in quatro.iloc[1:].iterrows():
        w(f"  {NOME[melhor.config]} é {r.tempo / melhor.tempo:.1f}× mais rápido que "
          f"{NOME[r.config]}")

    w("")
    w("=== 2. Tempo por fase (ms por rodada, média dos processos) ===")
    w(f"{'config':20}{'N':>2} " + "".join(f"{nome:>20}" for _, nome in FASES)
      + f"{'total':>8}")
    w(f"{'serial':20}{1:>2} " + "".join(f"{s_fases[c]:20.1f}" for c, _ in FASES)
      + f"{sum(s_fases.values()):8.1f}")
    for _, r in fas.iterrows():
        tot = sum(r[c] for c, _ in FASES)
        w(f"{NOME[r.config]:20}{r.nos:>2} " + "".join(f"{r[c]:20.1f}" for c, _ in FASES)
          + f"{tot:8.1f}")
    w("  Desequilíbrio (maior / média entre processos; 1,00 = igual):")
    for _, r in bal[bal["nos"] == 4].iterrows():
        w(f"    {NOME[r.config]:20} local {r.t_local:.2f}  avalia {r.t_avalia:.2f}  "
          f"troca {r.t_troca:.2f}")

    w("")
    w("=== 3. Rodadas até o alvo e tamanho do anel ===")
    w(f"  serial: {base['rodadas']:.0f} rodadas ({base['epocas']:.2f} épocas)")
    for c in CONFIGS:
        r = res[res["config"] == c]
        w(f"  {NOME[c]:20} " + ", ".join(f"P={p}: {e:.2f}" for p, e in zip(r.P, r.epocas))
          + " épocas")
    if curvas:
        w("  Platô da divergência (curvas, k = 2, média das épocas 5 a 20):")
        for chave, nome in [(("hib8", 2, False), "híbrido 4×8 (P = 4)"),
                            (("mpi32", 2, False), "MPI 32"), (("mpi64", 2, False), "MPI 64")]:
            if chave in curvas:
                d = curvas[chave]
                w(f"    {nome:20} {d[d['epoca'] >= 5]['div'].mean():.4f}")
        for chave, nome in [(("mpi32", 1, False), "MPI 32 k=1"), (("mpi64", 1, False), "MPI 64 k=1")]:
            com = (chave[0], chave[1], True)
            if chave in curvas and com in curvas:
                a = curvas[chave][curvas[chave]["epoca"] >= 5]
                b = curvas[com][curvas[com]["epoca"] >= 5]
                w(f"    --estratificar, {nome}: div {a['div'].mean():.4f} -> "
                  f"{b['div'].mean():.4f}, acc {a['acc'].mean():.3f} -> {b['acc'].mean():.3f}")

    w("")
    w("=== 4. Ganho do HT (mesmos nós) ===")
    for n in NOS:
        h8, h16 = r_de("hib8", n), r_de("hib16", n)
        m8, m16 = r_de("mpi8n", n), r_de("mpi16n", n)
        w(f"  N={n}: híbrido 8→16 threads {h8.tempo / h16.tempo:5.2f}× "
          f"(por rodada {h8.ms_rodada / h16.ms_rodada:4.2f}×); "
          f"MPI 8→16 por nó {m8.tempo / m16.tempo:5.2f}× "
          f"(por rodada {m8.ms_rodada / m16.ms_rodada:4.2f}×, épocas "
          f"{m8.epocas:.1f}→{m16.epocas:.1f})")

    if razao is not None:
        w("")
        w("=== 5. Efeito de b e k na razão troca / cálculo (calibra, MPI, nós 07-10) ===")
        w("  (calibra: critério antigo; aqui só o tempo por rodada, que não depende dele)")
        tab = razao.pivot_table(index=["processos", "b"], columns="k",
                                values="troca_sobre_local")
        w("  troca / treino local por rodada; colunas: k")
        w("    " + tab.round(2).to_string().replace("\n", "\n    "))

    w("")
    w("=== 6. Troca global × gossip ===")
    w("  Não medido na escala (ESC_TROCA=gossip).")

    texto = "\n".join(linhas)
    (saida / "resumo.txt").write_text(texto + "\n")
    print(texto)


# ---------------------------------------------------------------- main

def main():
    dir_res = Path(sys.argv[1] if len(sys.argv) > 1 else "resultados")
    saida = dir_res / "analise"
    saida.mkdir(parents=True, exist_ok=True)

    t, p = le_escala(dir_res)
    curvas = le_curvas(dir_res)
    cal = le_calibra(dir_res)

    res, base = resume_escala(t)
    fas, s_fases = resume_fases(t)
    bal = resume_balanceamento(p)
    razao = resume_razao_kb(cal)

    res.to_csv(saida / "escala.csv", index=False, float_format="%.4f")
    fas.to_csv(saida / "fases.csv", index=False, float_format="%.3f")
    bal.to_csv(saida / "balanceamento.csv", index=False, float_format="%.3f")
    if razao is not None:
        razao.to_csv(saida / "razao_kb.csv", index=False, float_format="%.3f")

    grafico_tempo(res, base, saida)
    grafico_speedup(res, saida)
    grafico_epocas(res, base, saida)
    grafico_fases(fas, s_fases, saida)
    grafico_curvas(curvas, saida)

    escreve_resumo(saida, res, base, fas, s_fases, bal, razao, curvas)


if __name__ == "__main__":
    main()
