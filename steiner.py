from pathlib import Path

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

PASTA = Path(__file__).parent / "instancias"
INSTANCIAS = ["b10", "b13", "b16", "b18",
              "c03", "c04", "c09", "c13", "c14", "c16", "c18", "c19",
              "d06", "d08", "d13", "d14", "d18", "d19",
              "instance039", "instance044"]


def ler(caminho):
    arestas, terminais = {}, []
    with open(caminho) as f:
        for linha in f:
            p = linha.split()
            if not p:
                continue
            if p[0] == "E":
                u, v, w = int(p[1]), int(p[2]), int(p[3])
                e = (min(u, v), max(u, v))
                arestas[e] = min(w, arestas.get(e, w))
            elif p[0] == "T":
                terminais.append(int(p[1]))
    return arestas, terminais


def otimos():
    tabela = {}
    for arq in ("otimos_steinlib.txt", "PACE/otimos_pace.txt"):
        for linha in open(PASTA / arq):
            p = linha.split()
            if p and p[-1].isdigit():
                tabela[p[0]] = int(p[-1])
    return tabela


def achar(nome):
    if Path(nome).exists():
        return Path(nome)
    return next(PASTA.glob(f"*/{nome}.*"))


def prim(d):
    """Árvore geradora mínima de uma matriz de distâncias completa; devolve o pai de cada vértice."""
    n = len(d)
    custo = d[0].copy()
    pai = np.zeros(n, int)
    fora = np.ones(n, bool)
    fora[0] = False
    custo[0] = np.inf
    for _ in range(n - 1):
        v = custo.argmin()
        fora[v] = False
        custo[v] = np.inf
        melhor = fora & (d[v] < custo)
        custo[melhor] = d[v, melhor]
        pai[melhor] = v
    return pai


class Instancia:
    def __init__(self, nome):
        caminho = achar(nome)
        self.nome = caminho.stem
        self.otimo = otimos().get(self.nome)
        self.arestas, terminais = ler(caminho)

        viz = {}
        for u, v in self.arestas:
            viz.setdefault(u, set()).add(v)
            viz.setdefault(v, set()).add(u)
        term = set(terminais)
        folhas = [v for v in viz if len(viz[v]) == 1 and v not in term]
        while folhas:
            v = folhas.pop()
            for u in viz.pop(v):
                viz[u].discard(v)
                if len(viz[u]) == 1 and u not in term:
                    folhas.append(u)

        # terminais ficam nos índices 0..k-1 e o bit j de x é o vértice k + j
        self.orig = np.array(terminais + sorted(set(viz) - term))
        self.k = len(terminais)
        self.r = len(self.orig) - self.k
        novo = {v: i for i, v in enumerate(self.orig)}
        u, v, w = zip(*((novo[a], novo[b], w) for (a, b), w in self.arestas.items()
                        if a in novo and b in novo))
        n = len(self.orig)
        grafo = csr_array((w, (u, v)), shape=(n, n))
        self.dist, self.pred = shortest_path(grafo, directed=False, return_predecessors=True)
        self.avaliacoes = 0

    def avaliar(self, x):
        """DNH sobre os terminais e os vértices marcados em x. Devolve x normalizado, custo e arestas."""
        self.avaliacoes += 1
        vert = np.concatenate((np.arange(self.k), self.k + np.flatnonzero(x)))
        pai = prim(self.dist[np.ix_(vert, vert)])

        g2 = set()
        for a, b in zip(vert[pai[1:]].tolist(), vert[1:].tolist()):
            while b != a:
                p = self.pred[a, b]
                g2.add((p, b) if p < b else (b, p))
                b = p
        u, v = np.array(list(g2)).T
        n = len(self.orig)
        t2 = minimum_spanning_tree(csr_array((self.dist[u, v], (u, v)), shape=(n, n))).tocoo()

        viz = {}
        for a, b in zip(t2.row.tolist(), t2.col.tolist()):
            viz.setdefault(a, set()).add(b)
            viz.setdefault(b, set()).add(a)
        folhas = [v for v in viz if len(viz[v]) == 1 and v >= self.k]
        while folhas:
            v = folhas.pop()
            for a in viz.pop(v):
                viz[a].discard(v)
                if len(viz[a]) == 1 and a >= self.k:
                    folhas.append(a)

        arestas = [(a, b) for a in viz for b in viz[a] if a < b]
        custo = int(sum(self.dist[a, b] for a, b in arestas))
        x = np.zeros(self.r, bool)
        x[[v - self.k for v in viz if v >= self.k]] = True
        return x, custo, arestas

    def originais(self, arestas):
        return [tuple(sorted((int(self.orig[a]), int(self.orig[b])))) for a, b in arestas]

    def validar(self, arestas):
        """Confere a árvore no grafo original e devolve o custo."""
        arestas = self.originais(arestas)
        assert all(e in self.arestas for e in arestas), "aresta inexistente"
        viz = {}
        for a, b in arestas:
            viz.setdefault(a, []).append(b)
            viz.setdefault(b, []).append(a)
        assert len(arestas) == len(viz) - 1, "número de arestas de uma árvore"
        raiz = int(self.orig[0])
        vistos, pilha = {raiz}, [raiz]
        while pilha:
            for b in viz[pilha.pop()]:
                if b not in vistos:
                    vistos.add(b)
                    pilha.append(b)
        assert len(vistos) == len(viz), "desconexa"
        assert all(int(t) in vistos for t in self.orig[:self.k]), "falta terminal"
        return sum(self.arestas[e] for e in arestas)

    def gap(self, custo):
        return 100 * (custo - self.otimo) / self.otimo if self.otimo else None
