import argparse
import time

import numpy as np

from steiner import Instancia


def ag(inst, rng, tempo, M=40, t=2, pcruz=1.0, pmut=0.005, pini=0.5):
    inicio = time.perf_counter()
    melhor = None
    historico = []

    def avaliar(x):
        nonlocal melhor
        x, f, arv = inst.avaliar(x)
        if melhor is None or f < melhor[1]:
            melhor = (x, f, arv, time.perf_counter() - inicio)
            historico.append((melhor[3], f))
        return x, f

    def torneio(P):
        return min((P[i] for i in rng.integers(len(P), size=t)), key=lambda ind: ind[1])[0]

    P = [avaliar(rng.random(inst.r) < pini) for _ in range(M)]
    while True:
        Q = []
        while len(Q) < M:
            if time.perf_counter() - inicio >= tempo:
                return melhor, historico
            a, b = torneio(P), torneio(P)
            c = np.where(rng.random(inst.r) < 0.5, a, b) if rng.random() < pcruz else a.copy()
            c ^= rng.random(inst.r) < pmut
            Q.append(avaliar(c))
        P = sorted(P + Q, key=lambda ind: ind[1])[:M]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Algoritmo genético para a árvore de Steiner")
    ap.add_argument("instancia", help="nome (ex.: b10) ou caminho do arquivo")
    ap.add_argument("--semente", type=int, default=1)
    ap.add_argument("--tempo", type=float, default=60)
    ap.add_argument("--M", type=int, default=40)
    ap.add_argument("--t", type=int, default=2)
    ap.add_argument("--pcruz", type=float, default=1.0)
    ap.add_argument("--pmut", type=float, default=0.005)
    ap.add_argument("--pini", type=float, default=0.5)
    a = ap.parse_args()

    inst = Instancia(a.instancia)
    rng = np.random.default_rng(a.semente)
    (_, custo, arv, t), _ = ag(inst, rng, a.tempo, a.M, a.t, a.pcruz, a.pmut, a.pini)
    assert inst.validar(arv) == custo
    gap = inst.gap(custo)
    print(f"{inst.nome} semente={a.semente} custo={custo} otimo={inst.otimo} "
          f"gap={'-' if gap is None else f'{gap:.2f}'} t_melhor={t:.2f}")
