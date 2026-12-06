import argparse
import math
import time

import numpy as np

from steiner import Instancia

AMOSTRA_T0 = 50


def vizinho(x, rng):
    y = x.copy()
    j = rng.integers(len(y))
    y[j] = not y[j]
    return y


def sa(inst, rng, tempo, alpha=0.9, c=1.0, p0=0.9, pf=0.001, pini=0.5):
    inicio = time.perf_counter()
    x, fx, arv = inst.avaliar(rng.random(inst.r) < pini)
    melhor = (x, fx, arv, time.perf_counter() - inicio)
    historico = [(melhor[3], fx)]

    pioras = [d for d in (inst.avaliar(vizinho(x, rng))[1] - fx for _ in range(AMOSTRA_T0)) if d > 0]
    t0 = -np.mean(pioras or [1]) / math.log(p0)
    tmin = -1 / math.log(pf)
    L = math.ceil(c * inst.r)

    T = t0
    while True:
        for _ in range(L):
            if time.perf_counter() - inicio >= tempo:
                return melhor, historico
            y, fy, arv = inst.avaliar(vizinho(x, rng))
            delta = fy - fx
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                x, fx = y, fy
                if fx < melhor[1]:
                    melhor = (x, fx, arv, time.perf_counter() - inicio)
                    historico.append((melhor[3], fx))
        T *= alpha
        if T < tmin:
            T = t0
            x, fx = melhor[0], melhor[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Simulated Annealing para a árvore de Steiner")
    ap.add_argument("instancia", help="nome (ex.: b10) ou caminho do arquivo")
    ap.add_argument("--semente", type=int, default=1)
    ap.add_argument("--tempo", type=float, default=60)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--p0", type=float, default=0.9)
    ap.add_argument("--pf", type=float, default=0.001)
    ap.add_argument("--pini", type=float, default=0.5)
    a = ap.parse_args()

    inst = Instancia(a.instancia)
    rng = np.random.default_rng(a.semente)
    (_, custo, arv, t), _ = sa(inst, rng, a.tempo, a.alpha, a.c, a.p0, a.pf, a.pini)
    assert inst.validar(arv) == custo
    gap = inst.gap(custo)
    print(f"{inst.nome} semente={a.semente} custo={custo} otimo={inst.otimo} "
          f"gap={'-' if gap is None else f'{gap:.2f}'} t_melhor={t:.2f}")
