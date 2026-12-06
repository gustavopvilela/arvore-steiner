import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

from steiner import INSTANCIAS

ALFA = 0.05


def resumo(v):
    return {"media": float(np.mean(v)), "desvio_padrao": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "mediana": float(np.median(v)), "minimo": float(np.min(v)), "maximo": float(np.max(v))}


def teste(a, b):
    """Wilcoxon pareado bilateral de a contra b (diferença d = a - b; custo menor é melhor)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]
    r = {"n_pares": len(d), "diferencas": d.tolist(), "vitorias_sa": int((d < 0).sum()),
         "vitorias_ag": int((d > 0).sum()), "empates": int((d == 0).sum()),
         "mediana_diferenca": float(np.median(d))}
    if len(nz) == 0:
        return r | {"estatistica": None, "p_valor": 1.0, "calculo_p": "todas as diferenças são zero",
                    "efeito_rank_biserial": 0.0, "significativo": False, "conclusao": "sem diferença"}

    postos = rankdata(np.abs(nz))
    w_mais, w_menos = postos[nz > 0].sum(), postos[nz < 0].sum()
    res = wilcoxon(a, b)
    exato = len(np.unique(np.abs(nz))) == len(nz) and len(nz) == len(d)
    if exato and len(d) <= 50:
        calculo = "exato"
    elif len(d) <= 13:
        calculo = "permutação exaustiva (há empates ou zeros)"
    else:
        calculo = "aproximação normal"
    sig = bool(res.pvalue < ALFA)
    return r | {
        "soma_postos_positivos": float(w_mais),
        "soma_postos_negativos": float(w_menos),
        "estatistica": float(res.statistic),
        "p_valor": float(res.pvalue),
        "calculo_p": calculo,
        "efeito_rank_biserial": float((w_mais - w_menos) / (w_mais + w_menos)),
        "significativo": sig,
        "conclusao": ("AG melhor" if w_mais > w_menos else "SA melhor") if sig else "sem diferença",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Teste de Wilcoxon pareado entre SA e AG")
    ap.add_argument("--pasta", default="resultados")
    a = ap.parse_args()
    pasta = Path(a.pasta)

    sa, ag = (json.loads((pasta / f"{m}.json").read_text()) for m in ("sa", "ag"))
    por_chave = {m["metodo"]: {(e["instancia"], e["semente"]): e for e in m["execucoes"]} for m in (sa, ag)}
    instancias = [i for i in INSTANCIAS if any(e["instancia"] == i for e in sa["execucoes"])]

    por_instancia, medias_sa, medias_ag = [], [], []
    for nome in instancias:
        sementes = sorted(s for (i, s) in por_chave["sa"] if i == nome and (i, s) in por_chave["ag"])
        if not sementes:
            continue
        x = [por_chave["sa"][(nome, s)] for s in sementes]
        y = [por_chave["ag"][(nome, s)] for s in sementes]
        custo_sa, custo_ag = [e["custo"] for e in x], [e["custo"] for e in y]
        gap_sa, gap_ag = [e["gap"] for e in x], [e["gap"] for e in y]
        medias_sa.append(np.mean(gap_sa))
        medias_ag.append(np.mean(gap_ag))
        por_instancia.append({
            "instancia": nome,
            "otimo": x[0]["otimo"],
            "sementes": sementes,
            "custos_sa": custo_sa, "custos_ag": custo_ag,
            "gaps_sa": gap_sa, "gaps_ag": gap_ag,
            "custo_sa": resumo(custo_sa), "custo_ag": resumo(custo_ag),
            "gap_sa": resumo(gap_sa), "gap_ag": resumo(gap_ag),
            "otimos_sa": sum(e["atingiu_otimo"] for e in x),
            "otimos_ag": sum(e["atingiu_otimo"] for e in y),
            "t_melhor_sa": resumo([e["t_melhor"] for e in x]),
            "t_melhor_ag": resumo([e["t_melhor"] for e in y]),
            "teste": teste(custo_sa, custo_ag),
        })

    resultado = {
        "descricao": "Wilcoxon pareado bilateral, SA contra AG; pares = mesma instância e mesma semente; "
                     "diferença = custo SA - custo AG (negativa favorece o SA)",
        "alfa": ALFA,
        "tempo_limite": {"sa": sa["tempo_limite"], "ag": ag["tempo_limite"]},
        "parametros": {"sa": sa["parametros"], "ag": ag["parametros"]},
        "por_instancia": por_instancia,
        "geral": {
            "descricao": "pares = gap médio de cada método em cada instância",
            "instancias": [p["instancia"] for p in por_instancia],
            "gap_medio_sa": [float(v) for v in medias_sa],
            "gap_medio_ag": [float(v) for v in medias_ag],
            "teste": teste(medias_sa, medias_ag),
        },
        "contagem": {c: sum(p["teste"]["conclusao"] == c for p in por_instancia)
                     for c in ("SA melhor", "AG melhor", "sem diferença")},
    }
    (pasta / "wilcoxon.json").write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    for p in por_instancia:
        t = p["teste"]
        print(f"{p['instancia']:12} gap SA={p['gap_sa']['media']:6.2f}  AG={p['gap_ag']['media']:6.2f}  "
              f"p={t['p_valor']:.4f}  {t['conclusao']}")
    g = resultado["geral"]["teste"]
    print(f"geral: p={g['p_valor']:.4f} {g['conclusao']}  {resultado['contagem']}")
