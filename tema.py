"""Estilo visual único dos gráficos do projeto (usado por graficos.py e arvores.py)."""
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter

# Cores fixas por método: a mesma categoria tem a mesma cor em todos os gráficos.
# Os dois métodos também diferem no marcador e no tipo de linha (leitura sem cor / daltonismo).
METODOS = ("sa", "ag")
COR = {"sa": "#2B5C8F", "ag": "#C0392B"}
MARCA = {"sa": "o", "ag": "s"}
LINHA = {"sa": "-", "ag": "--"}
ROTULO = {"sa": "SA", "ag": "AG"}
CINZA, BORDA = "#7F7F7F", "#555555"  # elementos neutros (pontos individuais, separadores)
PALETA = [COR[m] for m in METODOS] + ["#2E8B57", "#7D3C98", "#D4AC0D", "#16A085"]

LARGURA = 6.3  # polegadas (= \textwidth de 16 cm do relatório)
ALFA_CAIXA = 0.30  # preenchimento suave das caixas

ESTILO = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.titlesize": 12,
    "figure.titleweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "legend.title_fontsize": 9.5,
    "legend.frameon": False,
    # grade: só linhas horizontais, discretas
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.color": "#808080",
    "axes.axisbelow": True,
    # eixos: só esquerda e baixo, com contorno bem definido
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.bottom": True,
    "ytick.left": True,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "lines.linewidth": 1.4,
    # exportação
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}

# número com vírgula decimal e sinal de menos tipográfico
VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


@contextmanager
def estilo():
    """Aplica o tema (seaborn whitegrid/paper + ajustes acima) dentro do bloco `with`."""
    with matplotlib.rc_context():
        sns.set_theme(style="whitegrid", context="paper", palette=PALETA, rc=ESTILO)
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
