#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)
Disciplina: Estratégias Computacionais para Tomada de Decisão — Avaliação 2
Professor : Prof. Dr. Pedro Henrique Gonzalez Silva
Grupo 2   : Beatriz Mazzini Marques | Lincon Agrizzi Cangussu |
            Marcus Vinícius Mariath Machado Nogueira

ALGORITMO 1: GRASP — Greedy Randomized Adaptive Search Procedure
             (Procedimento de Busca Gulosa, Aleatorizada e Adaptativa)
================================================================================
Fluxo didático do algoritmo neste arquivo:
  ETAPA 1 -> Leitura da instância ATSP (matriz assimétrica do TSPLIB 95)
  ETAPA 2 -> Pré-processamento de vizinhos mais próximos (listas de candidatos)
  ETAPA 3 -> Fase 1 do GRASP: Construção Gulosa Aleatorizada com RCL
  ETAPA 4 -> Fase 2 do GRASP: Busca Local Direcionada (Or-opt + Swap + 3-opt)
  ETAPA 5 -> Loop multi-start GRASP e experimento estatístico (30 seeds)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Valores ótimos oficiais (Tabela 2, p. 13 do Documentation.pdf - TSPLIB 95)
OTIMOS_TSPLIB = {
    "br17": 39, "ft53": 6905, "ft70": 38673, "ftv33": 1286, "ftv35": 1473,
    "ftv38": 1530, "ftv44": 1613, "ftv47": 1776, "ftv55": 1608, "ftv64": 1839,
    "ftv70": 1950, "ftv170": 2755, "kro124p": 36230, "p43": 5620,
    "rbg323": 1326, "rbg358": 1163, "rbg403": 2465, "rbg443": 2720, "ry48p": 14422,
}


# ==============================================================================
# ETAPA 1 — LEITURA DA INSTÂNCIA ATSP (FORMATO FULL_MATRIX DO TSPLIB 95)
# ==============================================================================

def ler_instancia_atsp(caminho: str | Path) -> tuple[str, int, list[list[int]]]:
    """Lê um arquivo .atsp (ou .atsp.gz) e retorna (nome, n, matriz_custos)."""
    p = Path(caminho)
    texto = gzip.open(p, "rt", encoding="utf-8").read() if p.suffix == ".gz" else p.read_text(encoding="utf-8")

    nome, n = p.stem.replace(".atsp", ""), 0
    lendo_pesos, valores = False, []
    for linha in texto.splitlines():
        linha = linha.strip()
        if not linha or linha == "EOF":
            continue
        if linha.startswith("NAME"):
            nome = linha.split(":", 1)[1].strip()
        elif linha.startswith("DIMENSION"):
            n = int(linha.split(":", 1)[1].strip())
        elif linha.startswith("EDGE_WEIGHT_SECTION"):
            lendo_pesos = True
        elif lendo_pesos:
            valores.extend(int(x) for x in linha.split())

    matriz = [valores[i * n : (i + 1) * n] for i in range(n)]
    return nome, n, matriz


def custo_ciclo(rota: list[int], D: list[list[int]]) -> int:
    """Calcula o custo total do ciclo direcionado rota[0] -> ... -> rota[-1] -> rota[0]."""
    return sum(D[rota[i]][rota[i + 1]] for i in range(len(rota) - 1)) + D[rota[-1]][rota[0]]


# ==============================================================================
# ETAPA 2 — PRÉ-PROCESSAMENTO: LISTAS DE CANDIDATOS DIRECIONADOS
# ==============================================================================

def preparar_candidatos(D: list[list[int]]) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """
    Para cada cidade u, pré-ordena os vizinhos de saída e entrada por menor custo.
    Isso torna a construção RCL e a busca local rápidas mesmo para n = 443.
    """
    n = len(D)
    L = min(n - 1, 22)
    ordem_out = [sorted((v for v in range(n) if v != u), key=lambda v, r=D[u]: r[v]) for u in range(n)]
    cand_in = [sorted((u for u in range(n) if u != v), key=lambda u: D[u][v])[:L] for v in range(n)]
    cand_out = [viz[:L] for viz in ordem_out]
    return ordem_out, cand_out, cand_in


# ==============================================================================
# ETAPA 3 — FASE 1 DO GRASP: CONSTRUÇÃO GULOSA ALEATORIZADA COM RCL
# ==============================================================================

def construcao_rcl(
    D: list[list[int]], ordem_out: list[list[int]], alfa: float, rng: random.Random
) -> list[int]:
    """
    Constrói uma solução inicial passo a passo usando Lista Restrita de Candidatos (RCL):
      - alfa = 0 -> puramente guloso (Vizinho Mais Próximo)
      - alfa = 1 -> totalmente aleatório dentro do pool de candidatos
      - limiar   = c_min + alfa * (c_max - c_min)
    """
    n = len(D)
    atual = rng.randrange(n)  # cidade inicial aleatória para diversificar cada iteração
    rota = [atual]
    visitado = [False] * n
    visitado[atual] = True
    pool_max = max(2, min(10, n // 4 + 2))

    for _ in range(n - 1):
        # Coleta os melhores vizinhos ainda não visitados (evita arcos proibidos gigantes)
        row = D[atual]
        pool = []
        for v in ordem_out[atual]:
            if not visitado[v]:
                pool.append((v, row[v]))
                if len(pool) >= pool_max:
                    break

        c_min, c_max = pool[0][1], pool[-1][1]
        if c_max > c_min * 50 + 10000:  # filtra arcos artificiais (ex.: 9999999 / 10^8)
            pool = [p for p in pool if p[1] <= c_min * 50 + 10000] or pool
            c_max = pool[-1][1]

        # Monta a RCL (Lista Restrita de Candidatos) e sorteia o próximo nó
        limiar = c_min + alfa * (c_max - c_min)
        rcl = [v for v, c in pool if c <= limiar + 1e-9]
        if alfa > 0 and len(rcl) == 1 and len(pool) > 1:
            rcl = [v for v, _ in pool[: max(2, int(1 + alfa * len(pool)))]]

        proximo = rng.choice(rcl)
        rota.append(proximo)
        visitado[proximo] = True
        atual = proximo

    return rota


# ==============================================================================
# ETAPA 4 — FASE 2 DO GRASP: BUSCA LOCAL DIRECIONADA (SEM INVERSÃO DE ARCOS)
# ==============================================================================

def _or_opt(rota: list[int], D: list[list[int]], cand_out: list[list[int]], cand_in: list[list[int]], k: int) -> tuple[list[int], bool]:
    """
    Move uma cadeia contínua de tamanho k (k=1 ou k=2) para outra posição SEM inverter:
      Antes : a -> [b..c] -> d   e   u -> v
      Depois: a -> d             e   u -> [b..c] -> v
    """
    n = len(rota)
    pos = [0] * n
    for idx, cidade in enumerate(rota):
        pos[cidade] = idx
    usar_cand = n > 80
    melhorou_geral = False

    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n):
            a, b = rota[i - 1], rota[i]
            c, d = rota[(i + k - 1) % n], rota[(i + k) % n]
            ganho_rem = D[a][d] - D[a][b] - D[c][d]
            row_c = D[c]

            if usar_cand:
                alvos = {pos[u] for u in cand_in[b]}
                for v in cand_out[c]:
                    alvos.add((pos[v] - 1) % n)
            else:
                alvos = range(n)  # type: ignore[assignment]

            prev_i = (i - 1) % n
            melhor_delta, melhor_j = 0, -1
            for j in alvos:
                if (j - i) % n < k or j == prev_i:
                    continue
                u = rota[j]
                v = rota[j + 1] if j + 1 < n else rota[0]
                delta = ganho_rem + D[u][b] + row_c[v] - D[u][v]
                if delta < melhor_delta:
                    melhor_delta, melhor_j = delta, j

            if melhor_j != -1:
                cadeia = [rota[(i + t) % n] for t in range(k)]
                alvo = rota[melhor_j]
                em_cadeia = set(cadeia)
                restante = [x for x in rota if x not in em_cadeia]
                idx_alvo = restante.index(alvo)
                rota = restante[: idx_alvo + 1] + cadeia + restante[idx_alvo + 1 :]
                for idx, cidade in enumerate(rota):
                    pos[cidade] = idx
                melhorou = True
                melhorou_geral = True
                break

    return rota, melhorou_geral


def _swap(rota: list[int], D: list[list[int]], cand_out: list[list[int]]) -> tuple[list[int], bool]:
    """Troca a posição de dois nós (i e j) avaliando o ganho exato em O(1)."""
    n = len(rota)
    pos = [0] * n
    for idx, cidade in enumerate(rota):
        pos[cidade] = idx
    usar_cand = n > 80
    melhorou_geral = False

    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n):
            px, x = rota[i - 1], rota[i]
            nx = rota[i + 1] if i + 1 < n else rota[0]
            alvos = {pos[c] for c in cand_out[px] if pos[c] > i} if usar_cand else range(i + 1, n)
            for j in alvos:
                py, y = rota[j - 1], rota[j]
                ny = rota[j + 1] if j + 1 < n else rota[0]
                if j == i + 1:
                    delta = (D[px][y] + D[y][x] + D[x][ny]) - (D[px][x] + D[x][y] + D[y][ny])
                elif i == 0 and j == n - 1:
                    delta = (D[py][x] + D[x][y] + D[y][nx]) - (D[py][y] + D[y][x] + D[x][nx])
                else:
                    delta = (
                        D[px][y] + D[y][nx] + D[py][x] + D[x][ny]
                        - (D[px][x] + D[x][nx] + D[py][y] + D[y][ny])
                    )
                if delta < 0:
                    rota[i], rota[j] = y, x
                    pos[y], pos[x] = i, j
                    melhorou = True
                    melhorou_geral = True
                    break
            if melhorou:
                break

    return rota, melhorou_geral


def _3opt_direcionado(rota: list[int], D: list[list[int]], cand_out: list[list[int]]) -> tuple[list[int], bool]:
    """
    3-opt direcionado (troca dois segmentos preservando 100% da orientação dos arcos):
      Corta : (a,b), (c,d), (e,f)
      Liga  : (a,d), (e,b), (c,f)
    """
    n = len(rota)
    pos = [0] * n
    for idx, cidade in enumerate(rota):
        pos[cidade] = idx
    L3 = min(n - 1, 12 if n <= 200 else 8)
    melhorou_geral = False

    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n):
            a = rota[i]
            b = rota[i + 1] if i + 1 < n else rota[0]
            dab, row_a = D[a][b], D[a]
            for d in cand_out[a][:L3]:
                j = (pos[d] - 1) % n
                if j == i or j == (i + 1) % n:
                    continue
                c = rota[j]
                dad, dcd, row_c = row_a[d], D[c][d], D[c]
                dist_ij = (j - i) % n
                for f in cand_out[c][:L3]:
                    k = (pos[f] - 1) % n
                    if (k - i) % n <= dist_ij or k == i or k == j:
                        continue
                    e = rota[k]
                    if (dad + D[e][b] + row_c[f]) < (dab + dcd + D[e][f]):
                        p, q, r = sorted((i, j, k))
                        rota = rota[: p + 1] + rota[q + 1 : r + 1] + rota[p + 1 : q + 1] + rota[r + 1 :]
                        for idx, cidade in enumerate(rota):
                            pos[cidade] = idx
                        melhorou = True
                        melhorou_geral = True
                        break
                if melhorou:
                    break
            if melhorou:
                break

    return rota, melhorou_geral


def busca_local(
    rota: list[int], D: list[list[int]], cand_out: list[list[int]], cand_in: list[list[int]]
) -> tuple[list[int], int]:
    """Refina a solução construída alternando Or-opt(1), Or-opt(2), Swap e 3-opt direcionado."""
    while True:
        rota, melhorou = _or_opt(rota, D, cand_out, cand_in, k=1)
        if melhorou:
            continue
        rota, melhorou = _or_opt(rota, D, cand_out, cand_in, k=2)
        if melhorou:
            continue
        rota, melhorou = _swap(rota, D, cand_out)
        if melhorou:
            continue
        rota, melhorou = _3opt_direcionado(rota, D, cand_out)
        if not melhorou:
            break
    return rota, custo_ciclo(rota, D)


# ==============================================================================
# ETAPA 5 — LOOP PRINCIPAL DO GRASP E EXPERIMENTO COM 30 SEEDS
# ==============================================================================

def executar_grasp(
    nome: str,
    D: list[list[int]],
    seed: int = 1,
    max_iter: int | None = None,
    alfa: float = 0.25,
    candidatos: tuple[list[list[int]], list[list[int]], list[list[int]]] | None = None,
) -> tuple[int, list[int], float]:
    """Executa o GRASP para uma instância ATSP e retorna (melhor_custo, melhor_rota, tempo_s)."""
    t0 = time.perf_counter()
    n = len(D)
    ordem_out, cand_out, cand_in = candidatos or preparar_candidatos(D)
    n_iter = max_iter if max_iter is not None else (45 if n <= 80 else (25 if n <= 200 else 15))
    otimo = OTIMOS_TSPLIB.get(nome)

    rng = random.Random(seed)
    melhor_custo, melhor_rota = math.inf, []

    for it in range(1, n_iter + 1):
        # 1) Fase Construtiva (gulosa aleatorizada com RCL)
        alfa_it = alfa if it % 3 != 0 else rng.uniform(0.05, min(0.45, alfa + 0.15))
        solucao = construcao_rcl(D, ordem_out, alfa_it, rng)

        # 2) Fase de Busca Local (otimização até ótimo local direcionado)
        solucao, custo = busca_local(solucao, D, cand_out, cand_in)

        # 3) Atualização da melhor solução global
        if custo < melhor_custo:
            melhor_custo, melhor_rota = custo, solucao
            if otimo is not None and melhor_custo <= otimo:
                break

    return int(melhor_custo), [v + 1 for v in melhor_rota], time.perf_counter() - t0


# --- Infraestrutura enxuta para rodar 30 seeds em lote e gerar tabela/CSV ---

_CACHE: dict[str, tuple[str, int, list[list[int]], tuple[list[list[int]], list[list[int]], list[list[int]]]]] = {}


def _executar_tarefa(args: tuple[str, int, int | None, float]) -> tuple[str, int, int, float]:
    caminho, seed, max_iter, alfa = args
    if caminho not in _CACHE:
        nome, n, D = ler_instancia_atsp(caminho)
        _CACHE[caminho] = (nome, n, D, preparar_candidatos(D))
    nome, n, D, cands = _CACHE[caminho]
    custo, _, tempo = executar_grasp(nome, D, seed=seed, max_iter=max_iter, alfa=alfa, candidatos=cands)
    return nome, n, custo, tempo


def rodar_experimento(pasta: Path, num_seeds: int, max_iter: int | None, alfa: float, workers: int, csv_saida: Path | None) -> None:
    arquivos = sorted(p for p in pasta.iterdir() if p.name.endswith((".atsp", ".atsp.gz")))
    # Ordena das maiores instâncias para as menores (melhor balanceamento paralelo)
    arquivos_ord = sorted(arquivos, key=lambda p: -ler_instancia_atsp(p)[1])
    tarefas = [(str(p), s, max_iter, alfa) for p in arquivos_ord for s in range(1, num_seeds + 1)]

    t_inicio = time.perf_counter()
    print(f"Executando GRASP: {len(arquivos)} instâncias x {num_seeds} seeds (alfa={alfa}, workers={workers})...", flush=True)

    brutos = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, res in enumerate(pool.map(_executar_tarefa, tarefas), 1):
                brutos.append(res)
                if idx % num_seeds == 0 or idx == len(tarefas):
                    print(f"  Progresso GRASP: {idx}/{len(tarefas)} execuções...", flush=True)
    else:
        for idx, tarefa in enumerate(tarefas, 1):
            brutos.append(_executar_tarefa(tarefa))
            if idx % num_seeds == 0 or idx == len(tarefas):
                print(f"  Progresso GRASP: {idx}/{len(tarefas)} execuções...", flush=True)

    agrupado: dict[str, list[tuple[int, int, float]]] = {}
    for nome, n, custo, tempo in brutos:
        agrupado.setdefault(nome, []).append((n, custo, tempo))

    linhas = []
    for nome, regs in agrupado.items():
        n = regs[0][0]
        custos = [r[1] for r in regs]
        tempos = [r[2] for r in regs]
        otimo = OTIMOS_TSPLIB.get(nome)
        melhor = min(custos)
        media = statistics.mean(custos)
        desvio = statistics.stdev(custos) if len(custos) > 1 else 0.0
        t_med = statistics.mean(tempos)
        t_dp = statistics.stdev(tempos) if len(tempos) > 1 else 0.0
        linhas.append({
            "metodo": "GRASP", "instancia": nome, "dimensao": n, "otimo": otimo or 0,
            "melhor": melhor, "media": media, "desvio": desvio,
            "gap_melhor": ((melhor - otimo) / otimo * 100.0) if otimo else 0.0,
            "gap_medio": ((media - otimo) / otimo * 100.0) if otimo else 0.0,
            "tempo_medio": t_med, "tempo_desvio": t_dp,
        })

    linhas.sort(key=lambda r: (r["dimensao"], r["instancia"]))
    print("=" * 116)
    print(f"{'Instância':10s} | {'n':>3s} | {'Ótimo':>6s} | {'Melhor':>6s} | {'Média':>9s} | {'DesvPad':>8s} | {'Gap(%)':>7s} | {'GapMed(%)':>9s} | {'TempoMed(s)':>11s} | {'TempoDP(s)':>10s}")
    print("-" * 116)
    for r in linhas:
        print(
            f"{r['instancia']:10s} | {r['dimensao']:3d} | {r['otimo']:6d} | {r['melhor']:6d} | "
            f"{r['media']:9.2f} | {r['desvio']:8.2f} | {r['gap_melhor']:7.2f} | {r['gap_medio']:9.2f} | "
            f"{r['tempo_medio']:11.4f} | {r['tempo_desvio']:10.4f}"
        )
    print("-" * 116)
    print(
        f"{'MÉDIA GERAL':10s} | {'':>3s} | {'':>6s} | {'':>6s} | {'':>9s} | {'':>8s} | "
        f"{statistics.mean(r['gap_melhor'] for r in linhas):7.2f} | "
        f"{statistics.mean(r['gap_medio'] for r in linhas):9.2f} | "
        f"{statistics.mean(r['tempo_medio'] for r in linhas):11.4f} |"
    )
    print(f"{'=' * 116}\nTempo total: {time.perf_counter() - t_inicio:.2f} s")

    if csv_saida:
        with csv_saida.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
            writer.writeheader()
            writer.writerows(linhas)
        print(f"CSV salvo em: {csv_saida}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GRASP para instâncias ATSP (TSPLIB 95).")
    parser.add_argument("arquivo", nargs="?", help="Arquivo .atsp individual para execução rápida.")
    parser.add_argument("--pasta", type=Path, help="Pasta com arquivos .atsp para experimento completo.")
    parser.add_argument("--seeds", type=int, default=30, help="Número de seeds por instância (padrão: 30).")
    parser.add_argument("--iter", type=int, default=None, help="Iterações GRASP por seed (padrão: automático).")
    parser.add_argument("--alfa", type=float, default=0.25, help="Parâmetro alfa da RCL em [0,1] (padrão: 0.25).")
    parser.add_argument("--seed", type=int, default=1, help="Seed única no modo arquivo individual.")
    parser.add_argument("--workers", type=int, default=1, help="Processos paralelos no modo --pasta.")
    parser.add_argument("--csv", type=Path, default=None, help="Caminho do CSV de saída.")
    args = parser.parse_args()

    if args.pasta:
        rodar_experimento(args.pasta, args.seeds, args.iter, args.alfa, args.workers, args.csv)
    elif args.arquivo:
        nome, n, D = ler_instancia_atsp(args.arquivo)
        custo, rota, tempo = executar_grasp(nome, D, seed=args.seed, max_iter=args.iter, alfa=args.alfa)
        otimo = OTIMOS_TSPLIB.get(nome)
        gap = f" | Ótimo={otimo} (Gap={(custo - otimo) / otimo * 100:.2f}%)" if otimo else ""
        print(f"[GRASP] {nome} (n={n}, seed={args.seed}): Custo={custo}{gap} | Tempo={tempo:.4f}s")
    else:
        print("Exemplo individual : python grasp.py instancias_atsp/p43.atsp --seed 1")
        print("Exemplo 30 seeds   : python grasp.py --pasta instancias_atsp --seeds 30 --workers 6 --csv resultados_grasp.csv")


if __name__ == "__main__":
    main()
