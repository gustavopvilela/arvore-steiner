import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from scipy.stats import t as student

from steiner import INSTANCIAS
from tema import BORDA, CINZA, COR, LARGURA, LINHA, MARCA, METODOS, ROTULO, VIRGULA, estilo, salvar, suave


def familia(nome):
    return "PACE" if nome.startswith("instance") else f"Família {nome[0].upper()}"


def curto(nome):
    return nome.replace("instance", "inst")


def num(v, casas):
    return f"{v:.{casas}f}".replace(".", ",")


def p_texto(p):
    return "< 0,001" if p < 0.001 else "= " + num(p, 3)


def alcas_marcas(extra=()):
    return [Line2D([], [], ls="", marker=MARCA[m], mfc=COR[m], mec=COR[m], ms=5, label=ROTULO[m])
            for m in METODOS] + list(extra)


def alcas_caixas():
    return [Patch(facecolor=suave(COR[m]), edgecolor=COR[m], lw=1.2, label=ROTULO[m]) for m in METODOS]


def valores(dados, m, nome, campo):
    return np.array([e[campo] for e in dados[m]["execucoes"] if e["instancia"] == nome], float)


def eixo_y(ax, rotulo):
    ax.set_ylabel(rotulo)
    ax.yaxis.set_major_formatter(VIRGULA)


def eixo_x_instancias(ax, nomes, rotulo="Instância"):
    ax.set_xticks(range(len(nomes)), [curto(n) for n in nomes], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(nomes) - 0.4)
    ax.set_xlabel(rotulo)
    ax.grid(False, axis="x")


def caixas(dados, campo):
    """Boxplot por instância e método; pontos só para outliers (critério de 1,5 × IQR)."""
    def desenhar(ax, nomes):
        df = pd.DataFrame([{"instancia": e["instancia"], "metodo": m, "valor": e[campo]}
                           for m in METODOS for e in dados[m]["execucoes"] if e["instancia"] in nomes])
        for m in METODOS:  # um método por vez para que bordas, mediana e hastes tenham a cor do método
            sns.boxplot(data=df[df["metodo"] == m], x="instancia", y="valor", hue="metodo", order=list(nomes),
                        hue_order=list(METODOS), palette=COR, dodge=True, saturation=0.8, width=0.55,
                        linewidth=1.2, linecolor=COR[m], fliersize=4,
                        flierprops=dict(marker="o", markerfacecolor="none", markeredgewidth=0.9),
                        legend=False, ax=ax)
        for caixa in ax.patches:  # preenchimento suave, borda na cor cheia
            caixa.set_facecolor(suave(caixa.get_facecolor()))
    return desenhar


def intervalos(dados):
    def desenhar(ax, nomes):
        for d, m in ((-0.15, "sa"), (0.15, "ag")):
            medias, erros = [], []
            for n in nomes:
                v = valores(dados, m, n, "gap")
                medias.append(v.mean())
                erros.append(student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
            ax.errorbar(np.arange(len(nomes)) + d, medias, yerr=erros, fmt=MARCA[m], color=COR[m], mfc=COR[m],
                        mec=COR[m], ms=4, elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3)
    return desenhar


def separar_familias(ax, nomes):
    """Linha pontilhada entre as famílias e o nome de cada família em cima."""
    fams = [familia(n) for n in nomes]
    cortes = [i for i in range(1, len(fams)) if fams[i] != fams[i - 1]]
    for c in cortes:
        ax.axvline(c - 0.5, color=BORDA, lw=0.7, ls=":")
    topo = blended_transform_factory(ax.transData, ax.transAxes)
    for a, b in zip([0] + cortes, cortes + [len(fams)]):
        ax.text((a + b - 1) / 2, 1.02, fams[a], transform=topo, ha="center", va="bottom", fontsize=10,
                color="#333333")


def fig_todas(instancias, desenhar, rotulo_y, titulo, arquivo, alcas):
    """Todas as instâncias no mesmo eixo, com uma linha pontilhada entre as famílias."""
    fig, ax = plt.subplots(figsize=(LARGURA, 3.0), layout="constrained")
    desenhar(ax, instancias)
    eixo_x_instancias(ax, instancias)
    eixo_y(ax, rotulo_y)
    separar_familias(ax, instancias)
    ax.set_title(titulo, loc="left", pad=20)
    fig.legend(handles=alcas, loc="outside lower center", ncol=4)
    salvar(fig, arquivo)


def fig_familias(instancias, desenhar, rotulo_y, titulo, arquivo, alcas):
    """Um painel por família, cada um com a própria escala."""
    fams = list(dict.fromkeys(familia(n) for n in instancias))
    larguras = [max(sum(familia(n) == f for n in instancias), 3) for f in fams]
    fig, eixos = plt.subplots(1, len(fams), figsize=(LARGURA, 3.0), width_ratios=larguras, layout="constrained")
    for i, (ax, f) in enumerate(zip(np.atleast_1d(eixos), fams)):
        nomes = [n for n in instancias if familia(n) == f]
        desenhar(ax, nomes)
        eixo_x_instancias(ax, nomes, rotulo=None)
        eixo_y(ax, rotulo_y if i == 0 else None)
        ax.set_title(f"({chr(97 + i)}) {f}", fontsize=10.5)
        baixo, cima = ax.get_ylim()
        ax.set_ylim(min(baixo, -0.04 * cima), cima)  # o zero aparece em todos os painéis
    fig.suptitle(titulo, x=0.01, ha="left")
    fig.supxlabel("Instância", fontsize=10.5)
    # legenda na linha do título, no canto direito (embaixo fica o rótulo do eixo x)
    fig.legend(handles=alcas, loc="upper right", bbox_to_anchor=(1, 1), ncol=4)
    salvar(fig, arquivo)


def curvas_gap(dados, m, nome, grade):
    """Gap da melhor solução já encontrada em cada instante da grade, uma linha por semente."""
    curvas = []
    for e in dados[m]["execucoes"]:
        if e["instancia"] != nome:
            continue
        h = np.array(e["historico"], float)
        idx = np.searchsorted(h[:, 0], grade, side="right") - 1
        curva = np.where(idx >= 0, h[np.maximum(idx, 0), 1], np.nan)
        curvas.append(100 * (curva - e["otimo"]) / e["otimo"])
    return np.array(curvas)


def convergencia(dados, nome, arquivo):
    limite = max(dados[m]["tempo_limite"] for m in METODOS)
    # a curva começa quando todas as sementes já têm uma solução; antes disso a mediana usaria só parte delas
    inicio = max(e["historico"][0][0] for m in METODOS for e in dados[m]["execucoes"] if e["instancia"] == nome)
    grade = np.geomspace(max(inicio, 1e-4), limite, 400)
    fig, ax = plt.subplots(figsize=(LARGURA * 0.75, 2.9), layout="constrained")
    for m in METODOS:
        c = curvas_gap(dados, m, nome, grade)
        with warnings.catch_warnings():  # antes da primeira avaliação a coluna é toda NaN
            warnings.simplefilter("ignore")
            q1, med, q3 = np.nanpercentile(c, [25, 50, 75], axis=0)
        ax.fill_between(grade, q1, q3, color=COR[m], alpha=0.18, lw=0, step="post")
        ax.step(grade, med, where="post", color=COR[m], ls=LINHA[m])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_xlim(grade[0], limite)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Tempo (s, escala log)")
    eixo_y(ax, "Gap da melhor solução (%)")
    otimo = next(e["otimo"] for e in dados["sa"]["execucoes"] if e["instancia"] == nome)
    ax.set_title(f"Convergência em {curto(nome)} (ótimo = {otimo})", loc="left")
    alca = [Line2D([], [], color=COR[m], ls=LINHA[m], label=f"{ROTULO[m]}, mediana") for m in METODOS]
    alca.append(Patch(facecolor=CINZA, alpha=0.3, lw=0, label="1º–3º quartil"))
    fig.legend(handles=alca, loc="outside lower center", ncol=3)
    salvar(fig, arquivo)


def ecdf_alvos(dados, instancias, arquivo, alvos=(0, 1, 2, 5)):
    """ECDF do tempo até atingir um alvo de qualidade (gráfico tempo-até-alvo), juntando todas as execuções."""
    limite = max(dados[m]["tempo_limite"] for m in METODOS)
    fig, eixos = plt.subplots(2, 2, figsize=(LARGURA, 4.6), sharex=True, sharey=True, layout="constrained")
    for i, (ax, alvo) in enumerate(zip(eixos.flat, alvos)):
        for m in METODOS:
            tempos, total = [], 0
            for e in dados[m]["execucoes"]:
                if e["instancia"] not in instancias:
                    continue
                total += 1
                meta = e["otimo"] * (1 + alvo / 100)
                t = next((t for t, f in e["historico"] if f <= meta), None)
                if t is not None:
                    tempos.append(t)
            tempos = np.sort(tempos)
            x = np.concatenate([[1e-3], tempos, [limite]])
            y = np.concatenate([[0], np.arange(1, len(tempos) + 1), [len(tempos)]]) / total
            ax.step(x, y, where="post", color=COR[m], ls=LINHA[m])
        ax.set_xscale("log")
        ax.set_xlim(1e-3, limite)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(VIRGULA)
        ax.yaxis.set_major_formatter(VIRGULA)
        ax.set_title(f"({chr(97 + i)}) " + ("Alvo: ótimo" if alvo == 0 else f"Alvo: gap ≤ {alvo}%"),
                     loc="left", fontsize=10.5)
    fig.suptitle("Tempo até atingir o alvo de qualidade", x=0.01, ha="left")
    fig.supylabel("Execuções que atingiram o alvo (fração)", fontsize=10.5)
    fig.supxlabel("Tempo (s, escala log)", fontsize=10.5)
    fig.legend(handles=[Line2D([], [], color=COR[m], ls=LINHA[m], label=ROTULO[m]) for m in METODOS],
               loc="upper right", bbox_to_anchor=(1, 1), ncol=2)
    salvar(fig, arquivo)


def perfil(dados, instancias, arquivo):
    """Perfil de desempenho de Dolan e Moré (2002) sobre o custo médio de cada instância."""
    custos = {m: np.array([valores(dados, m, n, "custo").mean() for n in instancias]) for m in METODOS}
    melhor = np.minimum(*custos.values())
    razoes = {m: custos[m] / melhor for m in METODOS}
    fim = max(r.max() for r in razoes.values()) * 1.002
    fig, ax = plt.subplots(figsize=(LARGURA * 0.75, 2.9), layout="constrained")
    for m in METODOS:
        r = np.sort(razoes[m])
        x = np.concatenate([[1], r, [fim]])
        y = np.concatenate([[0], np.arange(1, len(r) + 1), [len(r)]]) / len(r)
        ax.step(x, y, where="post", color=COR[m], ls=LINHA[m], label=ROTULO[m])
    ax.set_xlim(1 - 0.01 * (fim - 1), fim)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel("τ = custo médio ÷ menor custo médio (razão)")
    ax.set_ylabel("Instâncias (fração)")
    ax.set_title("Perfil de desempenho", loc="left")
    ax.legend(loc="lower right")
    salvar(fig, arquivo)


def wilcoxon(teste, arquivo):
    """Diferença de gap em cada semente (o que o teste compara), com o p-valor de cada instância ao lado."""
    linhas = teste["por_instancia"]
    n = len(linhas)
    fig, (ax, tab) = plt.subplots(1, 2, figsize=(LARGURA, 0.21 * n + 1.6), sharey=True, width_ratios=[3, 1.35],
                                  layout="constrained")
    rng = np.random.default_rng(1)
    preenchimento = {"SA melhor": COR["sa"], "AG melhor": COR["ag"], "sem diferença": "white"}
    lo = hi = 0
    for i, p in enumerate(linhas):
        d = np.array(p["gaps_sa"]) - np.array(p["gaps_ag"])
        lo, hi = min(lo, d.min()), max(hi, d.max())
        ax.scatter(d, i + rng.uniform(-0.15, 0.15, len(d)), s=7, color=CINZA, alpha=0.7, lw=0, zorder=2)
        ax.scatter(np.median(d), i, s=26, marker="D", facecolor=preenchimento[p["teste"]["conclusao"]],
                   edgecolor="black", lw=0.6, zorder=3)
        t = p["teste"]
        peso = "bold" if t["significativo"] else "normal"
        tab.text(0.0, i, p_texto(t["p_valor"]).lstrip("= "), va="center", ha="left", fontsize=9, fontweight=peso)
        tab.text(0.42, i, t["conclusao"], va="center", ha="left", fontsize=9, fontweight=peso)
    # espaço dos dois lados do zero para as setas, mesmo quando um método ganha em tudo
    larg = (hi - lo) or 1
    esq, dir_ = min(lo - 0.06 * larg, -0.3 * larg), max(hi + 0.06 * larg, 0.3 * larg)
    ax.axvline(0, color="black", lw=0.7, zorder=1)
    fams = [familia(p["instancia"]) for p in linhas]
    for i in range(1, n):
        if fams[i] != fams[i - 1]:
            ax.axhline(i - 0.5, color=BORDA, lw=0.7, ls=":")
            tab.axhline(i - 0.5, color=BORDA, lw=0.7, ls=":")
    ax.set_xlim(esq, dir_)
    ax.set_ylim(n - 0.5, -1.4)
    fundo = dict(facecolor="white", edgecolor="none", pad=1)  # o texto fica por cima da linha do zero
    ax.text(esq + 0.02 * (dir_ - esq), -0.95, "← SA melhor", ha="left", va="center", color=BORDA, fontsize=9,
            bbox=fundo)
    ax.text(dir_ - 0.02 * (dir_ - esq), -0.95, "AG melhor →", ha="right", va="center", color=BORDA, fontsize=9,
            bbox=fundo)
    ax.set_yticks(range(n), [curto(p["instancia"]) for p in linhas])
    ax.set_ylabel("Instância")
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel("Diferença de gap, SA − AG (pontos percentuais)")
    g = teste["geral"]["teste"]
    ax.set_title(f"Teste de Wilcoxon (geral: p {p_texto(g['p_valor'])}, {g['conclusao']})", loc="left")
    tab.set_xlim(0, 1)
    tab.text(0.0, -0.95, "p-valor", va="center", fontsize=9, fontweight="bold")
    tab.text(0.42, -0.95, "resultado", va="center", fontsize=9, fontweight="bold")
    tab.axis("off")
    alca = [Line2D([], [], ls="", marker="o", mfc=CINZA, mec="none", alpha=0.7, ms=3.5, label="uma semente")]
    alca += [Line2D([], [], ls="", marker="D", mfc=c, mec="black", mew=0.6, ms=5, label=f"mediana, {r}")
             for r, c in preenchimento.items()]
    fig.legend(handles=alca, loc="outside lower center", ncol=4, handlelength=0.8)
    salvar(fig, arquivo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gráficos a partir dos arquivos JSON de resultados")
    ap.add_argument("--pasta", default="resultados")
    a = ap.parse_args()
    pasta = Path(a.pasta)
    saida = pasta / "graficos"

    dados = {m: json.loads((pasta / f"{m}.json").read_text()) for m in METODOS}
    instancias = [i for i in INSTANCIAS if any(e["instancia"] == i for e in dados["sa"]["execucoes"])]
    with estilo():
        figuras = (
            ("gap_boxplot", caixas(dados, "gap"), "Gap (%)", "Gap por instância", alcas_caixas()),
            ("gap_intervalo_confianca", intervalos(dados), "Gap médio (%)", "Gap médio por instância, com IC de 95%",
             alcas_marcas()),
        )
        for nome, desenhar, rotulo, titulo, alcas in figuras:
            fig_todas(instancias, desenhar, rotulo, titulo, saida / nome, alcas)
            fig_familias(instancias, desenhar, rotulo, titulo, saida / f"{nome}_familias", alcas)
        fig_todas(instancias, caixas(dados, "t_melhor"), "Tempo (s)", "Tempo até a melhor solução",
                  saida / "tempo_ate_melhor", alcas_caixas())
        fig_todas(instancias, caixas(dados, "t_total"), "Tempo (s)", "Tempo total de execução",
                  saida / "tempo_total", alcas_caixas())
        ecdf_alvos(dados, instancias, saida / "tempo_ate_alvo")
        perfil(dados, instancias, saida / "perfil_desempenho")
        for nome in instancias:
            convergencia(dados, nome, saida / "convergencia" / nome)
        if (pasta / "wilcoxon.json").exists():
            wilcoxon(json.loads((pasta / "wilcoxon.json").read_text(encoding="utf-8")), saida / "wilcoxon")
    print(f"gráficos em {saida}")
