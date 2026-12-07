"""Estilo visual único dos gráficos do projeto (usado por graficos.py e arvores.py)."""
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter

# Cores fixas por método (paleta Okabe-Ito, segura para daltonismo): a mesma categoria tem a mesma cor em
# todos os gráficos. Os dois métodos também diferem no marcador e no tipo de linha (leitura sem cor).
METODOS = ("sa", "ag")
COR = {"sa": "#0072B2", "ag": "#D55E00"}
MARCA = {"sa": "o", "ag": "s"}
LINHA = {"sa": "-", "ag": "--"}
ROTULO = {"sa": "SA", "ag": "AG"}
CINZA, BORDA = "#8C8C8C", "#555555"  # elementos neutros (pontos individuais, separadores)
PALETA = [COR[m] for m in METODOS] + ["#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]

LARGURA = 6.3  # polegadas (= \textwidth de 16 cm do relatório)
ALFA_CAIXA = 0.30  # preenchimento suave das caixas

# Base: estilo de publicação da skill scientific-visualization (fonte sem serifa, só eixos esquerdo e
# inferior, ticks para fora, sem grade). Tamanhos de fonte para figuras na largura total do texto.
ESTILO = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlepad": 8,
    "axes.labelpad": 6,
    "figure.titlesize": 11,
    "figure.titleweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.title_fontsize": 8.5,
    "legend.frameon": False,
    "legend.columnspacing": 2.0,
    "legend.handletextpad": 0.6,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "axes.linewidth": 0.6,
    "xtick.bottom": True,
    "ytick.left": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.color": "black",
    "ytick.color": "black",
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.5,
    # folga entre painéis e entre os elementos da figura (layout constrained)
    "figure.constrained_layout.h_pad": 0.06,
    "figure.constrained_layout.w_pad": 0.06,
    "figure.constrained_layout.hspace": 0.06,
    "figure.constrained_layout.wspace": 0.06,
    # exportação
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}

# número com vírgula decimal e sinal de menos tipográfico
VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


@contextmanager
def estilo():
    """Aplica o tema (seaborn ticks/paper + ajustes acima) dentro do bloco `with`."""
    with matplotlib.rc_context():
        sns.set_theme(style="ticks", context="paper", palette=PALETA, rc=ESTILO)
        yield


def suave(cor, alfa=ALFA_CAIXA):
    return to_rgba(cor, alfa)


def salvar(fig, arquivo, formatos=("pdf", "png")):
    """PDF (vetorial, para o LaTeX) e PNG de 300 dpi, fundo branco, recorte justo."""
    arquivo = Path(arquivo)
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        if ax.axison:
            sns.despine(ax=ax)
    for ext in formatos:
        fig.savefig(arquivo.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
