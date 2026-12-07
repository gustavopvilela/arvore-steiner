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
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, SymmetricalLogLocator
from matplotlib.transforms import blended_transform_factory
from scipy.stats import t as student

from steiner import INSTANCIAS
from tema import BORDA, CINZA, COR, LARGURA, LINHA, MARCA, METODOS, ROTULO, VIRGULA, estilo, salvar, suave

ESCALAS = ("linear", "log")
LIMIAR = 1  # na escala log simétrica, o trecho de −1 a 1 é linear (o gap pode ser zero)


def familia(nome):
    return "PACE" if nome.startswith("instance") else f"Família {nome[0].upper()}"


def curto(nome):
    return nome.replace("instance", "inst")


def num(v, casas):
    return f"{v:.{casas}f}".replace(".", ",")


def p_texto(p):
    return "< 0,001" if p < 0.001 else "= " + num(p, 3)


def com_escala(rotulo, escala, simetrica=False, negativos=False):
    """Rótulo do eixo com a escala usada, para o leitor não confundir as duas versões."""
    if escala == "linear":
        return rotulo
    if not simetrica:
        return f"{rotulo}, escala log"
    trecho = f"linear entre −{LIMIAR} e {LIMIAR}" if negativos else f"linear de 0 a {LIMIAR}"
    return f"{rotulo}, escala log ({trecho})"


# marcas principais da escala log simétrica: 0, 1, 2, 5, 10, 20, 50, ... (e os negativos)
MARCAS_SIMETRICAS = sorted({s * b * 10 ** k for s in (-1, 1) for b in (1, 2, 5) for k in range(4)} | {0})


def aplicar_escala(ax, eixo, escala, simetrica=False):
    """Escala do eixo; a log simétrica é usada quando os dados têm zero (ou valores negativos)."""
    a = ax.yaxis if eixo == "y" else ax.xaxis
    if escala == "log":
        definir = ax.set_yscale if eixo == "y" else ax.set_xscale
        if simetrica:
            definir("symlog", linthresh=LIMIAR, linscale=0.5)
            a.set_major_locator(FixedLocator(MARCAS_SIMETRICAS))
            a.set_minor_locator(SymmetricalLogLocator(linthresh=LIMIAR, base=10, subs=np.arange(2, 10)))
        else:
            definir("log")
            lo, hi = sorted(ax.get_ylim() if eixo == "y" else ax.get_xlim())
            if hi / lo < 10:  # menos de uma década: a escala log só mostraria um rótulo
                a.set_major_locator(MaxNLocator(5))
                a.set_minor_locator(NullLocator())
    a.set_major_formatter(VIRGULA)


def alcas_marcas(extra=()):
    return [Line2D([], [], ls="", marker=MARCA[m], mfc=COR[m], mec=COR[m], ms=5, label=ROTULO[m])
            for m in METODOS] + list(extra)


def alcas_caixas():
    return [Patch(facecolor=suave(COR[m]), edgecolor=COR[m], lw=1.1, label=ROTULO[m]) for m in METODOS]


def valores(dados, m, nome, campo):
    return np.array([e[campo] for e in dados[m]["execucoes"] if e["instancia"] == nome], float)


def eixo_x_instancias(ax, nomes, rotulo="Instância"):
    ax.set_xticks(range(len(nomes)), [curto(n) for n in nomes], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(nomes) - 0.4)
    ax.set_xlabel(rotulo)


def caixas(dados, campo):
    """Boxplot por instância e método; pontos só para outliers (critério de 1,5 × IQR)."""
    def desenhar(ax, nomes):
        df = pd.DataFrame([{"instancia": e["instancia"], "metodo": m, "valor": e[campo]}
                           for m in METODOS for e in dados[m]["execucoes"] if e["instancia"] in nomes])
        for m in METODOS:  # um método por vez para que bordas, mediana e hastes tenham a cor do método
            sns.boxplot(data=df[df["metodo"] == m], x="instancia", y="valor", hue="metodo", order=list(nomes),
                        hue_order=list(METODOS), palette=COR, dodge=True, gap=0.25, saturation=0.8, width=0.7,
                        linewidth=1.0, linecolor=COR[m], fliersize=3.5,
                        flierprops=dict(marker="o", markerfacecolor="none", markeredgewidth=0.8),
                        legend=False, ax=ax)
        for caixa in ax.patches:  # preenchimento suave, borda na cor cheia
            caixa.set_facecolor(suave(caixa.get_facecolor()))
    return desenhar


def intervalos(dados):
    def desenhar(ax, nomes):
        for d, m in ((-0.17, "sa"), (0.17, "ag")):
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
        ax.text((a + b - 1) / 2, 1.03, fams[a], transform=topo, ha="center", va="bottom", fontsize=9,
                color="#333333")


def zero_visivel(ax, escala):
    """Mostra o zero com uma pequena folga embaixo (sem cortar barras de erro abaixo dele)."""
    baixo, cima = ax.get_ylim()
    if escala == "linear":
        ax.set_ylim(min(baixo, -0.04 * cima), cima)
    else:
        ax.set_ylim(min(ax.dataLim.y0 * 1.1, -0.15), cima)


def fig_todas(instancias, desenhar, rotulo_y, titulo, arquivo, alcas, escala, simetrica=False):
    """Todas as instâncias no mesmo eixo, com uma linha pontilhada entre as famílias."""
    fig, ax = plt.subplots(figsize=(LARGURA, 3.9), layout="constrained")
    desenhar(ax, instancias)
    eixo_x_instancias(ax, instancias)
    aplicar_escala(ax, "y", escala, simetrica)
    if simetrica:
        zero_visivel(ax, escala)
    ax.set_ylabel(com_escala(rotulo_y, escala, simetrica))
    separar_familias(ax, instancias)
    ax.set_title(titulo, loc="left", pad=26)
    fig.legend(handles=alcas, loc="outside lower center", ncol=4)
    salvar(fig, arquivo)


def fig_familias(instancias, desenhar, rotulo_y, titulo, arquivo, alcas, escala, simetrica=False):
    """Um painel por família, cada um com a própria escala, em linhas de duas famílias."""
    fams = list(dict.fromkeys(familia(n) for n in instancias))
    linhas = [fams[i:i + 2] for i in range(0, len(fams), 2)]
    fig = plt.figure(figsize=(LARGURA, 3.1 * len(linhas) + 0.5), layout="constrained")
    fig.get_layout_engine().set(hspace=0.12)
    subfigs = np.atleast_1d(fig.subfigures(len(linhas), 1))
    k = 0
    for sf, linha in zip(subfigs, linhas):
        larguras = [max(sum(familia(n) == f for n in instancias), 3) for f in linha]
        eixos = np.atleast_1d(sf.subplots(1, len(linha), width_ratios=larguras))
        for j, (ax, f) in enumerate(zip(eixos, linha)):
            nomes = [n for n in instancias if familia(n) == f]
            desenhar(ax, nomes)
            eixo_x_instancias(ax, nomes, rotulo="Instância")
            aplicar_escala(ax, "y", escala, simetrica)
            zero_visivel(ax, escala)  # o zero aparece em todos os painéis
            ax.set_ylabel(com_escala(rotulo_y, escala, simetrica) if j == 0 else None)
            ax.set_title(f"({chr(97 + k)}) {f}", loc="left")
            k += 1
    fig.suptitle(titulo, x=0.01, ha="left")
    fig.legend(handles=alcas, loc="outside lower center", ncol=4)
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


def convergencia(dados, nome, arquivo, escala):
    limite = max(dados[m]["tempo_limite"] for m in METODOS)
    # a curva começa quando todas as sementes já têm uma solução; antes disso a mediana usaria só parte delas
    inicio = max(e["historico"][0][0] for m in METODOS for e in dados[m]["execucoes"] if e["instancia"] == nome)
    if escala == "log":
        grade = np.geomspace(max(inicio, 1e-4), limite, 600)
    else:
        grade = np.linspace(inicio, limite, 1200)
    fig, ax = plt.subplots(figsize=(LARGURA * 0.8, 3.4), layout="constrained")
    for m in METODOS:
        c = curvas_gap(dados, m, nome, grade)
        with warnings.catch_warnings():  # antes da primeira avaliação a coluna é toda NaN
            warnings.simplefilter("ignore")
            q1, med, q3 = np.nanpercentile(c, [25, 50, 75], axis=0)
        ax.fill_between(grade, q1, q3, color=COR[m], alpha=0.18, lw=0, step="post")
        ax.step(grade, med, where="post", color=COR[m], ls=LINHA[m])
    ax.set_xlim(grade[0] if escala == "log" else 0, limite)
    aplicar_escala(ax, "x", escala)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel(com_escala("Tempo (s)", escala))
    ax.set_ylabel("Gap da melhor solução (%)")
    otimo = next(e["otimo"] for e in dados["sa"]["execucoes"] if e["instancia"] == nome)
    ax.set_title(f"Convergência em {curto(nome)} (ótimo = {otimo})", loc="left")
    alca = [Line2D([], [], color=COR[m], ls=LINHA[m], label=f"{ROTULO[m]}, mediana") for m in METODOS]
    alca.append(Patch(facecolor=CINZA, alpha=0.3, lw=0, label="1º–3º quartil"))
    fig.legend(handles=alca, loc="outside lower center", ncol=3)
    salvar(fig, arquivo)


def ecdf_alvos(dados, instancias, arquivo, escala, alvos=(0, 1, 2, 5)):
    """ECDF do tempo até atingir um alvo de qualidade (gráfico tempo-até-alvo), juntando todas as execuções."""
    limite = max(dados[m]["tempo_limite"] for m in METODOS)
    comeco = 1e-3 if escala == "log" else 0
    fig, eixos = plt.subplots(2, 2, figsize=(LARGURA, 5.6), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(hspace=0.08, wspace=0.08)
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
            x = np.concatenate([[comeco], tempos, [limite]])
            y = np.concatenate([[0], np.arange(1, len(tempos) + 1), [len(tempos)]]) / total
            ax.step(x, y, where="post", color=COR[m], ls=LINHA[m])
        ax.set_xlim(comeco, limite)
        ax.set_ylim(0, 1.02)
        aplicar_escala(ax, "x", escala)
        ax.yaxis.set_major_formatter(VIRGULA)
        ax.set_title(f"({chr(97 + i)}) " + ("Alvo: ótimo" if alvo == 0 else f"Alvo: gap ≤ {alvo}%"), loc="left")
    fig.suptitle("Tempo até atingir o alvo de qualidade", x=0.01, ha="left")
    fig.supylabel("Execuções que atingiram o alvo (fração)", fontsize=9.5)
    fig.supxlabel(com_escala("Tempo (s)", escala), fontsize=9.5)
    fig.legend(handles=[Line2D([], [], color=COR[m], ls=LINHA[m], label=ROTULO[m]) for m in METODOS],
               loc="outside upper right", ncol=2)
    salvar(fig, arquivo)


def perfil(dados, instancias, arquivo, escala):
    """Perfil de desempenho de Dolan e Moré (2002) sobre o custo médio de cada instância."""
    custos = {m: np.array([valores(dados, m, n, "custo").mean() for n in instancias]) for m in METODOS}
    melhor = np.minimum(*custos.values())
    razoes = {m: custos[m] / melhor for m in METODOS}
    fim = max(r.max() for r in razoes.values()) * 1.002
    fig, ax = plt.subplots(figsize=(LARGURA * 0.8, 3.4), layout="constrained")
    for m in METODOS:
        r = np.sort(razoes[m])
        x = np.concatenate([[1], r, [fim]])
        y = np.concatenate([[0], np.arange(1, len(r) + 1), [len(r)]]) / len(r)
        ax.step(x, y, where="post", color=COR[m], ls=LINHA[m], label=ROTULO[m])
    ax.set_xlim(1 - 0.01 * (fim - 1) if escala == "linear" else 1, fim)
    ax.set_ylim(0, 1.02)
    aplicar_escala(ax, "x", escala)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel(com_escala("τ = custo médio ÷ menor custo médio (razão)", escala))
    ax.set_ylabel("Instâncias (fração)")
    ax.set_title("Perfil de desempenho", loc="left")
    ax.legend(loc="lower right")
    salvar(fig, arquivo)


def wilcoxon(teste, arquivo, escala):
    """Diferença de gap em cada semente (o que o teste compara), com o p-valor de cada instância ao lado."""
    linhas = teste["por_instancia"]
    n = len(linhas)
    fig, (ax, tab) = plt.subplots(1, 2, figsize=(LARGURA, 0.3 * n + 1.9), sharey=True, width_ratios=[3, 1.4],
                                  layout="constrained")
    fig.get_layout_engine().set(wspace=0.04)
    rng = np.random.default_rng(1)
    preenchimento = {"SA melhor": COR["sa"], "AG melhor": COR["ag"], "sem diferença": "white"}
    lo = hi = 0
    for i, p in enumerate(linhas):
        d = np.array(p["gaps_sa"]) - np.array(p["gaps_ag"])
        lo, hi = min(lo, d.min()), max(hi, d.max())
        ax.scatter(d, i + rng.uniform(-0.17, 0.17, len(d)), s=7, color=CINZA, alpha=0.7, lw=0, zorder=2)
        ax.scatter(np.median(d), i, s=28, marker="D", facecolor=preenchimento[p["teste"]["conclusao"]],
                   edgecolor="black", lw=0.6, zorder=3)
        t = p["teste"]
        peso = "bold" if t["significativo"] else "normal"
        tab.text(0.04, i, p_texto(t["p_valor"]).lstrip("= "), va="center", ha="left", fontsize=8.5, fontweight=peso)
        tab.text(0.46, i, t["conclusao"], va="center", ha="left", fontsize=8.5, fontweight=peso)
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
    ax.set_ylim(n - 0.5, -1.6)
    aplicar_escala(ax, "x", escala, simetrica=True)
    fundo = dict(facecolor="white", edgecolor="none", pad=1)  # o texto fica por cima da linha do zero
    lado = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.02, -1.05, "← SA melhor", transform=lado, ha="left", va="center", color=BORDA, fontsize=8.5,
            bbox=fundo)
    ax.text(0.98, -1.05, "AG melhor →", transform=lado, ha="right", va="center", color=BORDA, fontsize=8.5,
            bbox=fundo)
    ax.set_yticks(range(n), [curto(p["instancia"]) for p in linhas])
    ax.set_ylabel("Instância")
    ax.set_xlabel(com_escala("Diferença de gap, SA − AG (pontos percentuais)", escala, simetrica=True,
                             negativos=True))
    g = teste["geral"]["teste"]
    ax.set_title(f"Teste de Wilcoxon (geral: p {p_texto(g['p_valor'])}, {g['conclusao']})", loc="left")
    tab.set_xlim(0, 1)
    tab.text(0.04, -1.05, "p-valor", va="center", fontsize=8.5, fontweight="bold")
    tab.text(0.46, -1.05, "resultado", va="center", fontsize=8.5, fontweight="bold")
    tab.axis("off")
    alca = [Line2D([], [], ls="", marker="o", mfc=CINZA, mec="none", alpha=0.7, ms=3.5, label="uma semente")]
    alca += [Line2D([], [], ls="", marker="D", mfc=c, mec="black", mew=0.6, ms=5, label=f"mediana, {r}")
             for r, c in preenchimento.items()]
    fig.legend(handles=alca, loc="outside lower center", ncol=2, handlelength=0.8)
    salvar(fig, arquivo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gráficos a partir dos arquivos JSON de resultados")
    ap.add_argument("--pasta", default="resultados")
    a = ap.parse_args()
    pasta = Path(a.pasta)
    saida = pasta / "graficos"

    dados = {m: json.loads((pasta / f"{m}.json").read_text()) for m in METODOS}
    instancias = [i for i in INSTANCIAS if any(e["instancia"] == i for e in dados["sa"]["execucoes"])]
    teste = None
    if (pasta / "wilcoxon.json").exists():
        teste = json.loads((pasta / "wilcoxon.json").read_text(encoding="utf-8"))
    with estilo():
        for esc in ESCALAS:
            # gap pode ser zero: na versão log usa-se a escala log simétrica
            figuras = (
                ("gap_boxplot", caixas(dados, "gap"), "Gap (%)", "Gap por instância", alcas_caixas()),
                ("gap_intervalo_confianca", intervalos(dados), "Gap médio (%)",
                 "Gap médio por instância, com IC de 95%", alcas_marcas()),
            )
            for nome, desenhar, rotulo, titulo, alcas in figuras:
                fig_todas(instancias, desenhar, rotulo, titulo, saida / f"{nome}_{esc}", alcas, esc, simetrica=True)
                fig_familias(instancias, desenhar, rotulo, titulo, saida / f"{nome}_familias_{esc}", alcas, esc,
                             simetrica=True)
            fig_todas(instancias, caixas(dados, "t_melhor"), "Tempo (s)", "Tempo até a melhor solução",
                      saida / f"tempo_ate_melhor_{esc}", alcas_caixas(), esc)
            fig_todas(instancias, caixas(dados, "t_total"), "Tempo (s)", "Tempo total de execução",
                      saida / f"tempo_total_{esc}", alcas_caixas(), esc)
            ecdf_alvos(dados, instancias, saida / f"tempo_ate_alvo_{esc}", esc)
            perfil(dados, instancias, saida / f"perfil_desempenho_{esc}", esc)
            for nome in instancias:
                convergencia(dados, nome, saida / "convergencia" / f"{nome}_{esc}", esc)
            if teste is not None:
                wilcoxon(teste, saida / f"wilcoxon_{esc}", esc)
    print(f"gráficos em {saida}")
