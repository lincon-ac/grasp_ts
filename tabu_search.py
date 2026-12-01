#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)
Disciplina: Estratégias Computacionais para Tomada de Decisão — Avaliação 2
Professor : Prof. Dr. Pedro Henrique Gonzalez Silva
Grupo 2   : Beatriz Mazzini Marques | Lincon Agrizzi Cangussu |
            Marcus Vinícius Mariath Machado Nogueira

ALGORITMO 2: TS — Tabu Search (Busca Tabu)
================================================================================
Fluxo didático do algoritmo neste arquivo:
  ETAPA 1 -> Leitura da instância ATSP (matriz assimétrica do TSPLIB 95)
  ETAPA 2 -> Pré-processamento de vizinhos mais próximos e solução inicial
  ETAPA 3 -> Perturbação direcionada (Double-Bridge) para diversificação
  ETAPA 4 -> Loop principal da Busca Tabu:
             (a) Vizinhanças direcionadas (Or-opt + Swap + 3-opt direcionado)
             (b) Memória de curto prazo (Lista Tabu de arcos com tenure dinâmico)
             (c) Critério de Aspiração (aceita tabu se bater o melhor global)
             (d) Memória de longo prazo / Diversificação após estagnação
  ETAPA 5 -> Experimento estatístico com 30 seeds e exportação em CSV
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
# ETAPA 2 — LISTAS DE CANDIDATOS E SOLUÇÃO INICIAL (VIZINHO MAIS PRÓXIMO)
# ==============================================================================

def preparar_candidatos(D: list[list[int]]) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Pré-ordena vizinhos de saída e entrada por menor custo para acelerar a vizinhança."""
    n = len(D)
    L = min(n - 1, 20 if n <= 120 else 15)
    ordem_out = [sorted((v for v in range(n) if v != u), key=lambda v, r=D[u]: r[v]) for u in range(n)]
    cand_in = [sorted((u for u in range(n) if u != v), key=lambda u: D[u][v])[:L] for v in range(n)]
    cand_out = [viz[:L] for viz in ordem_out]
    return ordem_out, cand_out, cand_in


def solucao_inicial_gulosa(D: list[list[int]], ordem_out: list[list[int]], rng: random.Random) -> list[int]:
    """Vizinho Mais Próximo direcionado com nó inicial sorteado pela seed e desempate aleatório."""
    n = len(D)
    atual = rng.randrange(n)
    rota = [atual]
    visitado = [False] * n
    visitado[atual] = True

    for _ in range(n - 1):
        row = D[atual]
        melhor_c, empatados = None, []
        for v in ordem_out[atual]:
            if not visitado[v]:
                if melhor_c is None or row[v] == melhor_c:
                    melhor_c = row[v]
                    empatados.append(v)
                else:
                    break
        proximo = empatados[0] if len(empatados) == 1 else rng.choice(empatados)
        rota.append(proximo)
        visitado[proximo] = True
        atual = proximo

    return rota


# ==============================================================================
# ETAPA 3 — DIVERSIFICAÇÃO: DOUBLE-BRIDGE DIRECIONADO (SEM INVERTER ARCOS)
# ==============================================================================

def perturbar_double_bridge(rota: list[int], rng: random.Random) -> list[int]:
    """Divide o ciclo em 4 segmentos [A][B][C][D] e os permuta preservando a direção dos arcos."""
    n = len(rota)
    if n < 8:
        nova = rota[:]
        i, j = rng.sample(range(n), 2)
        nova[i], nova[j] = nova[j], nova[i]
        return nova
    p1, p2, p3 = sorted(rng.sample(range(1, n), 3))
    A, B, C, D_seg = rota[:p1], rota[p1:p2], rota[p2:p3], rota[p3:]
    return (A + D_seg + C + B) if rng.random() < 0.5 else (A + C + B + D_seg)


# ==============================================================================
# ETAPA 4 — LOOP PRINCIPAL DA BUSCA TABU (TABU SEARCH)
# ==============================================================================

def executar_busca_tabu(
    nome: str,
    D: list[list[int]],
    seed: int = 1,
    max_iter: int | None = None,
    tenure: int | None = None,
    candidatos: tuple[list[list[int]], list[list[int]], list[list[int]]] | None = None,
) -> tuple[int, list[int], float]:
    """
    Executa a Busca Tabu (TS) para uma instância ATSP:
      - Memória de curto prazo: Lista Tabu de arcos direcionados removidos.
      - Critério de aspiração : aceita movimento tabu se superar o melhor global.
      - Diversificação        : Double-Bridge direcionado após estagnação.
    """
    t0 = time.perf_counter()
    n = len(D)
    ordem_out, cand_out, cand_in = candidatos or preparar_candidatos(D)
    usar_cand = n > 60
    L3 = min(n - 1, 10 if n <= 120 else 7)

    # Calibração enxuta de iterações, tenure dinâmico e limite de estagnação
    n_iter = max_iter if max_iter is not None else (320 if n <= 80 else (260 if n <= 200 else 180))
    base_t = tenure if tenure is not None else max(7, min(26, int(n * 0.25) + 5))
    t_min, t_max = max(5, int(base_t * 0.75)), max(8, int(base_t * 1.25))
    limite_estagnacao = max(35, n_iter // 5)
    otimo = OTIMOS_TSPLIB.get(nome)

    rng = random.Random(seed)
    atual = solucao_inicial_gulosa(D, ordem_out, rng)
    custo_atual = custo_ciclo(atual, D)
    melhor_global, melhor_custo = atual[:], custo_atual

    # Lista Tabu: mapeia arco direcionado (u, v) -> iteração de expiração
    lista_tabu: dict[tuple[int, int], int] = {}
    sem_melhora = 0

    for it in range(1, n_iter + 1):
        if otimo is not None and melhor_custo <= otimo:
            break

        pos = {cidade: idx for idx, cidade in enumerate(atual)}
        melhor_delta = math.inf
        melhor_mov: tuple[str, tuple[int, ...], tuple[tuple[int, int], ...]] | None = None

        # --- (A) Vizinhança 1: Or-opt(1) — realocação de 1 nó sem inversão ---
        for i in range(n):
            a, b, d = atual[i - 1], atual[i], atual[(i + 1) % n]
            ganho_rem = D[a][d] - D[a][b] - D[b][d]
            alvos = (
                {pos[u] for u in cand_in[b]} | {(pos[v] - 1) % n for v in cand_out[b]}
                if usar_cand else range(n)
            )
            for j in alvos:
                if j == i or j == (i - 1) % n:
                    continue
                u, v = atual[j], atual[(j + 1) % n]
                delta = ganho_rem + D[u][b] + D[b][v] - D[u][v]
                if delta >= melhor_delta:
                    continue
                # Checa Lista Tabu + Critério de Aspiração
                eh_tabu = (lista_tabu.get((a, d), 0) >= it or lista_tabu.get((u, b), 0) >= it or lista_tabu.get((b, v), 0) >= it)
                if eh_tabu and (custo_atual + delta >= melhor_custo):
                    continue
                melhor_delta = delta
                melhor_mov = ("or1", (i, j), ((a, b), (b, d), (u, v)))

        # --- (B) Vizinhança 2: Swap — troca de posição entre 2 nós ---
        for i in range(n):
            px, x, nx = atual[i - 1], atual[i], atual[(i + 1) % n]
            alvos = {pos[c] for c in cand_out[px] if pos[c] > i} if usar_cand else range(i + 1, n)
            for j in alvos:
                py, y, ny = atual[j - 1], atual[j], atual[(j + 1) % n]
                if j == i + 1:
                    delta = (D[px][y] + D[y][x] + D[x][ny]) - (D[px][x] + D[x][y] + D[y][ny])
                    novos, remov = ((px, y), (y, x), (x, ny)), ((px, x), (x, y), (y, ny))
                elif i == 0 and j == n - 1:
                    delta = (D[py][x] + D[x][y] + D[y][nx]) - (D[py][y] + D[y][x] + D[x][nx])
                    novos, remov = ((py, x), (x, y), (y, nx)), ((py, y), (y, x), (x, nx))
                else:
                    delta = (D[px][y] + D[y][nx] + D[py][x] + D[x][ny]) - (D[px][x] + D[x][nx] + D[py][y] + D[y][ny])
                    novos, remov = ((px, y), (y, nx), (py, x), (x, ny)), ((px, x), (x, nx), (py, y), (y, ny))
                if delta >= melhor_delta:
                    continue
                eh_tabu = any(lista_tabu.get(arc, 0) >= it for arc in novos)
                if eh_tabu and (custo_atual + delta >= melhor_custo):
                    continue
                melhor_delta = delta
                melhor_mov = ("swap", (i, j), remov)

        # --- (C) Vizinhança 3: 3-opt Direcionado (intensificação se não houve ganho) ---
        if melhor_delta >= 0:
            for i in range(n):
                a, b = atual[i], atual[(i + 1) % n]
                for d in cand_out[a][:L3]:
                    j = (pos[d] - 1) % n
                    if j == i or j == (i + 1) % n:
                        continue
                    c = atual[j]
                    dist_ij = (j - i) % n
                    for f in cand_out[c][:L3]:
                        k = (pos[f] - 1) % n
                        if (k - i) % n <= dist_ij or k in (i, j):
                            continue
                        e = atual[k]
                        delta = (D[a][d] + D[e][b] + D[c][f]) - (D[a][b] + D[c][d] + D[e][f])
                        if delta >= melhor_delta:
                            continue
                        eh_tabu = (lista_tabu.get((a, d), 0) >= it or lista_tabu.get((e, b), 0) >= it or lista_tabu.get((c, f), 0) >= it)
                        if eh_tabu and (custo_atual + delta >= melhor_custo):
                            continue
                        melhor_delta = delta
                        melhor_mov = ("3opt", (i, j, k), ((a, b), (c, d), (e, f)))

        # --- (D) Aplica o melhor movimento admissível (mesmo se delta > 0!) ---
        if melhor_mov is None:
            atual = perturbar_double_bridge(melhor_global, rng)
            custo_atual = custo_ciclo(atual, D)
            lista_tabu.clear()
            sem_melhora = 0
            continue

        tipo, params, arcos_removidos = melhor_mov
        if tipo == "or1":
            i_sel, j_sel = params
            no, alvo = atual[i_sel], atual[j_sel]
            atual.pop(i_sel)
            atual.insert(atual.index(alvo) + 1, no)
        elif tipo == "swap":
            i_sel, j_sel = params
            atual[i_sel], atual[j_sel] = atual[j_sel], atual[i_sel]
        else:  # 3opt direcionado
            p, q, r = sorted(params)
            atual = atual[: p + 1] + atual[q + 1 : r + 1] + atual[p + 1 : q + 1] + atual[r + 1 :]

        custo_atual += int(melhor_delta)

        # Atualiza Lista Tabu com tenure dinâmico (proíbe reintroduzir arcos recém-removidos)
        expira = it + rng.randint(t_min, t_max)
        for arco in arcos_removidos:
            lista_tabu[arco] = expira

        # Atualiza melhor global ou dispara Diversificação após estagnação
        if custo_atual < melhor_custo:
            melhor_custo, melhor_global = custo_atual, atual[:]
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= limite_estagnacao:
                atual = perturbar_double_bridge(melhor_global, rng)
                custo_atual = custo_ciclo(atual, D)
                lista_tabu.clear()
                sem_melhora = 0

    return custo_ciclo(melhor_global, D), [v + 1 for v in melhor_global], time.perf_counter() - t0


# ==============================================================================
# ETAPA 5 — EXPERIMENTO COM 30 SEEDS E EXPORTAÇÃO EM TABELA / CSV
# ==============================================================================

_CACHE: dict[str, tuple[str, int, list[list[int]], tuple[list[list[int]], list[list[int]], list[list[int]]]]] = {}


def _executar_tarefa(args: tuple[str, int, int | None, int | None]) -> tuple[str, int, int, float]:
    caminho, seed, max_iter, tenure = args
    if caminho not in _CACHE:
        nome, n, D = ler_instancia_atsp(caminho)
        _CACHE[caminho] = (nome, n, D, preparar_candidatos(D))
    nome, n, D, cands = _CACHE[caminho]
    custo, _, tempo = executar_busca_tabu(nome, D, seed=seed, max_iter=max_iter, tenure=tenure, candidatos=cands)
    return nome, n, custo, tempo


def rodar_experimento(pasta: Path, num_seeds: int, max_iter: int | None, tenure: int | None, workers: int, csv_saida: Path | None) -> None:
    arquivos = sorted(p for p in pasta.iterdir() if p.name.endswith((".atsp", ".atsp.gz")))
    arquivos_ord = sorted(arquivos, key=lambda p: -ler_instancia_atsp(p)[1])
    tarefas = [(str(p), s, max_iter, tenure) for p in arquivos_ord for s in range(1, num_seeds + 1)]

    t_inicio = time.perf_counter()
    print(f"Executando Busca Tabu (TS): {len(arquivos)} instâncias x {num_seeds} seeds (workers={workers})...", flush=True)

    brutos = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, res in enumerate(pool.map(_executar_tarefa, tarefas), 1):
                brutos.append(res)
                if idx % num_seeds == 0 or idx == len(tarefas):
                    print(f"  Progresso TS: {idx}/{len(tarefas)} execuções...", flush=True)
    else:
        for idx, tarefa in enumerate(tarefas, 1):
            brutos.append(_executar_tarefa(tarefa))
            if idx % num_seeds == 0 or idx == len(tarefas):
                print(f"  Progresso TS: {idx}/{len(tarefas)} execuções...", flush=True)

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
            "metodo": "TS", "instancia": nome, "dimensao": n, "otimo": otimo or 0,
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
    parser = argparse.ArgumentParser(description="Busca Tabu (TS) para instâncias ATSP (TSPLIB 95).")
    parser.add_argument("arquivo", nargs="?", help="Arquivo .atsp individual para execução rápida.")
    parser.add_argument("--pasta", type=Path, help="Pasta com arquivos .atsp para experimento completo.")
    parser.add_argument("--seeds", type=int, default=30, help="Número de seeds por instância (padrão: 30).")
    parser.add_argument("--iter", type=int, default=None, help="Iterações TS por seed (padrão: automático).")
    parser.add_argument("--tenure", type=int, default=None, help="Tenure base da lista tabu (padrão: automático).")
    parser.add_argument("--seed", type=int, default=1, help="Seed única no modo arquivo individual.")
    parser.add_argument("--workers", type=int, default=1, help="Processos paralelos no modo --pasta.")
    parser.add_argument("--csv", type=Path, default=None, help="Caminho do CSV de saída.")
    args = parser.parse_args()

    if args.pasta:
        rodar_experimento(args.pasta, args.seeds, args.iter, args.tenure, args.workers, args.csv)
    elif args.arquivo:
        nome, n, D = ler_instancia_atsp(args.arquivo)
        custo, rota, tempo = executar_busca_tabu(nome, D, seed=args.seed, max_iter=args.iter, tenure=args.tenure)
        otimo = OTIMOS_TSPLIB.get(nome)
        gap = f" | Ótimo={otimo} (Gap={(custo - otimo) / otimo * 100:.2f}%)" if otimo else ""
        print(f"[TS] {nome} (n={n}, seed={args.seed}): Custo={custo}{gap} | Tempo={tempo:.4f}s")
    else:
        print("Exemplo individual : python tabu_search.py instancias_atsp/ft70.atsp --seed 1")
        print("Exemplo 30 seeds   : python tabu_search.py --pasta instancias_atsp --seeds 30 --workers 6 --csv resultados_ts.csv")


if __name__ == "__main__":
    main()
