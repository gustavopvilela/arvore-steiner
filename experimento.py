import argparse
import json
import os
import platform
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy

from ag import ag
from sa import sa
from steiner import INSTANCIAS, Instancia

METODOS = {"sa": (sa, dict(alpha=0.9, c=1.0, p0=0.9, pf=0.001, pini=0.5)),
           "ag": (ag, dict(M=40, t=2, pcruz=1.0, pmut=0.005, pini=0.5))}


def parametros(metodo):
    """Melhor configuração do irace, se a calibração já foi feita; senão, os valores de partida."""
    padrao = METODOS[metodo][1]
    arq = Path("calibracao") / f"{metodo}-elites.txt"
    if not arq.exists():
        return padrao, "valores de partida"
    nomes, valores = (linha.split() for linha in arq.read_text().splitlines()[:2])
    return {n: type(padrao[n])(float(v)) for n, v in zip(nomes, valores)}, "irace"


def executar(tarefa):
    metodo, nome, semente, tempo, params = tarefa
    t = time.perf_counter()
    inst = Instancia(nome)
    t_pre = time.perf_counter() - t
    (x, custo, arv, t_melhor), historico = METODOS[metodo][0](
        inst, np.random.default_rng(semente), tempo, **params)
    t_total = time.perf_counter() - t
    assert inst.validar(arv) == custo
    return {
        "metodo": metodo,
        "instancia": inst.nome,
        "semente": semente,
        "custo": custo,
        "otimo": inst.otimo,
        "gap": inst.gap(custo),
        "atingiu_otimo": custo == inst.otimo,
        "t_melhor": t_melhor,
        "avaliacoes": inst.avaliacoes,
        "t_preprocessamento": t_pre,
        "t_total": t_total,
        "n": len({v for e in inst.arestas for v in e}),
        "m": len(inst.arestas),
        "k": inst.k,
        "r": inst.r,
        "vertices_steiner": int(x.sum()),
        "historico": [[t, int(f)] for t, f in historico],
        "arvore": [[a, b, inst.arestas[(a, b)]] for a, b in inst.originais(arv)],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Executa SA e AG nas instâncias de teste e salva em JSON")
    ap.add_argument("--metodos", nargs="+", default=["sa", "ag"])
    ap.add_argument("--instancias", nargs="+", default=INSTANCIAS)
    ap.add_argument("--sementes", type=int, default=10)
    ap.add_argument("--tempo", type=float, default=60)
    ap.add_argument("--processos", type=int, default=1)
    ap.add_argument("--saida", default="resultados")
    a = ap.parse_args()

    saida = Path(a.saida)
    saida.mkdir(exist_ok=True)
    dados, tarefas = {}, []
    for metodo in a.metodos:
        arq = saida / f"{metodo}.json"
        params, origem = parametros(metodo)
        dados[metodo] = json.loads(arq.read_text()) if arq.exists() else {
            "metodo": metodo,
            "parametros": params,
            "origem_parametros": origem,
            "tempo_limite": a.tempo,
            "processos_simultaneos": a.processos,
            "inicio": datetime.now().isoformat(timespec="seconds"),
            "maquina": {"sistema": platform.platform(), "processador": platform.processor(),
                        "nucleos_logicos": os.cpu_count(), "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__},
            "execucoes": [],
        }
        feitas = {(e["instancia"], e["semente"]) for e in dados[metodo]["execucoes"]}
        p = dados[metodo]["parametros"]
        tempo = dados[metodo]["tempo_limite"]
        tarefas += [(metodo, nome, s, tempo, p) for nome in a.instancias
                    for s in range(1, a.sementes + 1) if (nome, s) not in feitas]

    # cada execução é gravada assim que termina, então uma interrupção não perde o que já rodou
    with Pool(a.processos) as pool:
        for i, r in enumerate(pool.imap_unordered(executar, tarefas), 1):
            dados[r["metodo"]]["execucoes"].append(r)
            (saida / f"{r['metodo']}.json").write_text(json.dumps(dados[r["metodo"]], indent=1))
            print(f"[{i}/{len(tarefas)}] {r['metodo']} {r['instancia']} semente={r['semente']} "
                  f"custo={r['custo']} gap={r['gap']:.2f}", flush=True)
