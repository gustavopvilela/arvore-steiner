import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from graficos import num
from steiner import achar, ler
from tema import BORDA, COR, LARGURA, ROTULO, estilo, salvar


def pesos(ax, g, pos):
    """Peso de cada aresta logo acima dela, paralelo à aresta, sem ser cortado pela linha."""
    for u, v, w in g.edges(data="weight"):
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if ang > 90:
            ang -= 180
        elif ang <= -90:
            ang += 180
        r = math.radians(ang)
        ax.annotate(str(w), ((x1 + x2) / 2, (y1 + y2) / 2), xytext=(-3.8 * math.sin(r), 3.8 * math.cos(r)),
                    textcoords="offset points", rotation=ang, rotation_mode="anchor", ha="center",
                    va="center", fontsize=6, color="#333333", zorder=4,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])


def desenhar(tarefa):
    e, terminais, arquivo = tarefa
    g = nx.Graph()
    g.add_weighted_edges_from(e["arvore"])
    # todas as arestas com o mesmo comprimento no desenho; o peso vai escrito nelas
    pos = nx.kamada_kawai_layout(g, weight=None) if len(g) <= 400 else nx.spring_layout(g, weight=None, seed=1)
    term = [v for v in g if v in terminais]
    steiner = [v for v in g if v not in terminais]
    pequeno = len(g) <= 60
    cor = COR[e["metodo"]]

    with estilo():
        fig, ax = plt.subplots(figsize=(LARGURA * 0.8, LARGURA * 0.8), layout="constrained")
        nx.draw_networkx_edges(g, pos, ax=ax, edge_color=BORDA, width=0.9 if pequeno else 0.6)
        nx.draw_networkx_nodes(g, pos, nodelist=steiner, ax=ax, node_size=30 if pequeno else 8,
                               node_color="white", edgecolors="black", linewidths=0.7 if pequeno else 0.4)
        nx.draw_networkx_nodes(g, pos, nodelist=term, ax=ax, node_size=48 if pequeno else 14, node_shape="s",
                               node_color=cor, edgecolors="black", linewidths=0.7 if pequeno else 0.4)
        ax.set_aspect("equal")
        if pequeno:
            pesos(ax, g, pos)
        gap = "" if e["gap"] is None else f", gap = {num(e['gap'], 2)}%"
        ax.set_title(f"{e['instancia']}: {ROTULO[e['metodo']]}, semente {e['semente']}", loc="center", pad=16)
        ax.text(0.5, 1.0, f"custo = {e['custo']} (ótimo = {e['otimo']}{gap})", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10, color="#333333")
        ax.axis("off")
        fig.legend(handles=[
            Line2D([], [], ls="", marker="s", mfc=cor, mec="black", mew=0.7, ms=6, label=f"terminal ({len(term)})"),
            Line2D([], [], ls="", marker="o", mfc="white", mec="black", mew=0.7, ms=5.5,
                   label=f"vértice de Steiner ({len(steiner)})"),
            Line2D([], [], color=BORDA, lw=0.9, label=f"aresta ({g.number_of_edges()})"),
        ], loc="outside lower center", ncol=3, frameon=False)
        salvar(fig, arquivo, formatos=("png",))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Uma imagem PNG (300 dpi) da árvore de cada execução")
    ap.add_argument("--pasta", default="resultados")
    ap.add_argument("--processos", type=int, default=4)
    a = ap.parse_args()
    pasta = Path(a.pasta)

    terminais, tarefas = {}, []
    for m in ("sa", "ag"):
        arq = pasta / f"{m}.json"
        if not arq.exists():
            continue
        saida = pasta / "arvores" / m
        saida.mkdir(parents=True, exist_ok=True)
        for e in json.loads(arq.read_text())["execucoes"]:
            if e["instancia"] not in terminais:
                terminais[e["instancia"]] = set(ler(achar(e["instancia"]))[1])
            tarefas.append((e, terminais[e["instancia"]], saida / f"{e['instancia']}_s{e['semente']:02d}.png"))

    with Pool(a.processos) as pool:
        for i, _ in enumerate(pool.imap_unordered(desenhar, tarefas), 1):
            print(f"\r{i}/{len(tarefas)}", end="", flush=True)
    print(f"\nimagens em {pasta / 'arvores'}")
