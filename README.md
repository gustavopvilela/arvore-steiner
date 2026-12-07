# Trabalho 3 de Problemas Clássicos da Computação: Problema da Árvore de Steiner

Compara dois métodos para o problema da árvore de Steiner em grafos: Simulated Annealing (SA) e Algoritmo Genético (AG).

As instâncias vêm da SteinLib (famílias B, C e D) e do PACE, na pasta `instancias/`.

## Instalação

Python 3.13:

```
pip install -r requirements.txt
```

Para a calibração também é preciso o R com o pacote `irace`.

## Uso

Rodar um método em uma instância:

```
python sa.py b10 --tempo 60 --semente 1
python ag.py b10 --tempo 60 --semente 1
```

Rodar o experimento completo e gerar a análise:

```
python experimento.py --sementes 30 --processos 4
python wilcoxon.py
python graficos.py
python arvores.py
```

Calibrar os parâmetros com o irace (precisa de um `.venv` na pasta do projeto):

```
Rscript calibrar.R sa
Rscript calibrar.R ag
```

A calibração e o experimento também podem ser rodados pelo GitHub Actions, na aba Actions, em "Calibração e experimento".

## Arquivos

- `steiner.py`: leitura das instâncias e avaliação das soluções
- `sa.py` e `ag.py`: os dois métodos
- `calibrar.R`: calibração dos parâmetros com o irace
- `experimento.py`: roda os métodos em todas as instâncias de teste
- `wilcoxon.py`: teste de Wilcoxon entre SA e AG
- `graficos.py` e `arvores.py`: gráficos e desenhos das árvores
- `calibracao/` e `resultados/`: saídas da calibração e do experimento
