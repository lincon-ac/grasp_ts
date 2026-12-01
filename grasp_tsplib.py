#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PPGES – Programa de Pós-Graduação em Energia e Sociedade (UCFI/RJ)
Disciplina: Estratégias Computacionais para Tomada de Decisão — Avaliação 2
Professor : Pedro Henrique Gonzalez Silva
Grupo 2   : Beatriz Mazzini Marques
            Lincon Agrizzi Cangussu
            Marcus Vinícius Mariath Machado Nogueira

Meta-heurística 1: GRASP (Greedy Randomized Adaptive Search Procedure)
================================================================================

Implementação completa e otimizada em Python para resolução das instâncias
ATSP da biblioteca TSPLIB 95 (Gerhard Reinelt, Universität Heidelberg), bem
como leitura completa do formato TSPLIB 95 (Documentation.pdf).

Características da estratégia GRASP para ATSP:
  1. Pré-processamento de listas de candidatos direcionados (vizinhos de saída
     e de entrada mais próximos) para avaliação O(1) de deltas assimétricos.
  2. Fase Construtiva Gulosa Aleatorizada Adaptativa (RCL):
     - Alterna construção por Vizinho Mais Próximo com RCL (baseada em rank e
       valor filtrado contra arcos artificiais/proibidos) e Inserção Aleatória
       Mais Barata com RCL, garantindo alta qualidade e diversidade mesmo em
       matrizes com valores extremos (ex.: 9999999 / 100000000) ou muitos
       empates de custo zero (ex.: rbg323..rbg443).
  3. Fase de Busca Local (VND direcionado preservador de orientação):
     - Or-opt(1), Or-opt(2), Or-opt(3): realocação de cadeias de 1, 2 e 3 nós
       sem inversão de direção (avaliação de delta em O(1)).
     - Swap: troca de pares de nós com avaliação exata de delta em O(1).
     - Directed 3-opt (troca de 2 segmentos preservando a orientação de todos
       os arcos), acelerado por listas de candidatos.
  4. Suporte nativo a experimento em lote com 30 seeds (1..30) sobre toda uma
     pasta de instâncias `.atsp`, exportando estatísticas completas (melhor,
     média, desvio padrão, tempo médio, desvio padrão do tempo, gap e gap médio)
     em tabela e arquivo CSV.

Uso via linha de comando:
  python grasp_tsplib.py --pasta instancias_atsp --seeds 30 --csv resultados_grasp.csv
  python grasp_tsplib.py instancias_atsp/br17.atsp --iter 40 --alfa 0.25 --seed 1
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Valores ótimos oficiais da Tabela 2 (Seção 3.3, p. 13 do Documentation.pdf)
OTIMOS_ATSP_TSPLIB95: Dict[str, int] = {
    "br17": 39,
    "ft53": 6905,
    "ft70": 38673,
    "ftv33": 1286,
    "ftv35": 1473,
    "ftv38": 1530,
    "ftv44": 1613,
    "ftv47": 1776,
    "ftv55": 1608,
    "ftv64": 1839,
    "ftv70": 1950,
    "ftv90": 1579,
    "ftv100": 1788,
    "ftv110": 1958,
    "ftv120": 2166,
    "ftv130": 2307,
    "ftv140": 2420,
    "ftv150": 2611,
    "ftv160": 2683,
    "ftv170": 2755,
    "kro124": 36230,
    "kro124p": 36230,
    "p43": 5620,
    "rbg323": 1326,
    "rbg358": 1163,
    "rbg403": 2465,
    "rbg443": 2720,
    "ry48p": 14422,
}


# ==============================================================================
# 1. LEITOR TSPLIB 95 E ESTRUTURA DE INSTÂNCIA (Seções 1 e 2 do Documentation.pdf)
# ==============================================================================

def nint(valor: float) -> int:
    return int(valor + 0.5) if valor >= 0.0 else -int(-valor + 0.5)


@dataclass
class InstanciaTSPLIB:
    nome: str
    tipo: str
    comentario: str
    dimensao: int
    matriz: List[List[int]]
    capacidade: Optional[int] = None
    demandas: Dict[int, int] = field(default_factory=dict)
    depositos: List[int] = field(default_factory=list)
    arestas_fixas: Set[Tuple[int, int]] = field(default_factory=set)


def _construir_matriz_explicita(
    dim: int, formato: str, valores: List[int]
) -> List[List[int]]:
    if formato == "FULL_MATRIX" and len(valores) == dim * dim + 1 and valores[0] == dim:
        valores = valores[1:]

    matriz = [[0] * dim for _ in range(dim)]
    idx = 0
    if formato == "FULL_MATRIX":
        for i in range(dim):
            linha = matriz[i]
            for j in range(dim):
                linha[j] = valores[idx]
                idx += 1
    elif formato == "UPPER_ROW":
        for i in range(dim):
            for j in range(i + 1, dim):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "LOWER_ROW":
        for i in range(dim):
            for j in range(i):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "UPPER_DIAG_ROW":
        for i in range(dim):
            for j in range(i, dim):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "LOWER_DIAG_ROW":
        for i in range(dim):
            for j in range(i + 1):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "UPPER_COL":
        for j in range(dim):
            for i in range(j):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "LOWER_COL":
        for j in range(dim):
            for i in range(j + 1, dim):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "UPPER_DIAG_COL":
        for j in range(dim):
            for i in range(j + 1):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    elif formato == "LOWER_DIAG_COL":
        for j in range(dim):
            for i in range(j, dim):
                matriz[i][j] = matriz[j][i] = valores[idx]
                idx += 1
    else:
        raise ValueError(f"EDGE_WEIGHT_FORMAT não suportado: {formato}")
    return matriz


def carregar_tsplib_texto(conteudo: str) -> InstanciaTSPLIB:
    cabecalho: Dict[str, str] = {}
    secoes: Dict[str, List[str]] = {}
    secao_atual: Optional[str] = None
    chaves_secao = {
        "NODE_COORD_SECTION",
        "DEPOT_SECTION",
        "DEMAND_SECTION",
        "EDGE_DATA_SECTION",
        "FIXED_EDGES_SECTION",
        "DISPLAY_DATA_SECTION",
        "TOUR_SECTION",
        "EDGE_WEIGHT_SECTION",
    }

    for linha_bruta in conteudo.splitlines():
        linha = linha_bruta.strip()
        if not linha:
            continue
        chave_limpa = linha.split(":")[0].strip().upper()
        if chave_limpa == "EOF":
            break
        if chave_limpa in chaves_secao:
            secao_atual = chave_limpa
            secoes.setdefault(secao_atual, [])
            continue
        if secao_atual is None:
            if ":" in linha:
                k, v = linha.split(":", 1)
                cabecalho[k.strip().upper()] = v.strip()
        else:
            secoes[secao_atual].append(linha)

    nome = cabecalho.get("NAME", "SEM_NOME").strip()
    tipo = cabecalho.get("TYPE", "ATSP").strip().upper()
    comentario = cabecalho.get("COMMENT", "").strip()
    dim = int(cabecalho["DIMENSION"])
    edge_weight_type = cabecalho.get("EDGE_WEIGHT_TYPE", "EXPLICIT").strip().upper()
    edge_weight_format = cabecalho.get("EDGE_WEIGHT_FORMAT", "FULL_MATRIX").strip().upper()

    if edge_weight_type == "EXPLICIT":
        tokens: List[int] = []
        for linha in secoes.get("EDGE_WEIGHT_SECTION", []):
            tokens.extend(int(t) for t in linha.split())
        matriz = _construir_matriz_explicita(dim, edge_weight_format, tokens)
    else:
        coords: Dict[int, Tuple[float, ...]] = {}
        for linha in secoes.get("NODE_COORD_SECTION", []):
            partes = linha.split()
            coords[int(partes[0]) - 1] = tuple(float(x) for x in partes[1:])
        matriz = [[0] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                if i != j:
                    xd = coords[i][0] - coords[j][0]
                    yd = coords[i][1] - coords[j][1]
                    matriz[i][j] = nint(math.hypot(xd, yd))

    return InstanciaTSPLIB(
        nome=nome,
        tipo=tipo,
        comentario=comentario,
        dimensao=dim,
        matriz=matriz,
    )


def carregar_tsplib_arquivo(caminho: str | Path) -> InstanciaTSPLIB:
    p = Path(caminho)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            texto = f.read()
    else:
        texto = p.read_text(encoding="utf-8", errors="replace")
    return carregar_tsplib_texto(texto)


# ==============================================================================
# 2. PRÉ-PROCESSAMENTO E AVALIAÇÃO PARA ATSP
# ==============================================================================

@dataclass
class ContextoATSP:
    n: int
    D: List[List[int]]
    ordem_out: List[List[int]]   # todos os vizinhos ordenados por custo de saída
    cand_out: List[List[int]]    # top-L vizinhos de saída
    cand_in: List[List[int]]     # top-L vizinhos de entrada
    cand_3opt: List[List[int]]   # top-L3 vizinhos de saída para 3-opt direcionado


def preparar_contexto_atsp(inst: InstanciaTSPLIB) -> ContextoATSP:
    n = inst.dimensao
    D = inst.matriz
    L = min(n - 1, 25)
    L3 = min(n - 1, 14 if n <= 200 else 10)

    ordem_out: List[List[int]] = []
    cand_out: List[List[int]] = []
    cand_3opt: List[List[int]] = []
    for u in range(n):
        viz = [v for v in range(n) if v != u]
        viz.sort(key=lambda v, row=D[u]: row[v])
        ordem_out.append(viz)
        cand_out.append(viz[:L])
        cand_3opt.append(viz[:L3])

    cand_in: List[List[int]] = []
    for v in range(n):
        viz = [u for u in range(n) if u != v]
        viz.sort(key=lambda u: D[u][v])
        cand_in.append(viz[:L])

    return ContextoATSP(
        n=n,
        D=D,
        ordem_out=ordem_out,
        cand_out=cand_out,
        cand_in=cand_in,
        cand_3opt=cand_3opt,
    )


def custo_tour_atsp(tour: Sequence[int], D: List[List[int]]) -> int:
    n = len(tour)
    total = 0
    for i in range(n - 1):
        total += D[tour[i]][tour[i + 1]]
    total += D[tour[-1]][tour[0]]
    return total


# ==============================================================================
# 3. FASE CONSTRUTIVA GRASP (RCL) PARA ATSP
# ==============================================================================

def _construcao_nn_rcl(ctx: ContextoATSP, alfa: float, rng: random.Random) -> List[int]:
    """
    Vizinho Mais Próximo Guloso Aleatorizado com Lista Restrita de Candidatos (RCL).
    Usa a ordenação pré-computada `ordem_out` para evitar poluição por arcos
    artificiais (ex.: 9999999 / 100000000) e lidar com empates (ex.: rbg*).
    """
    n = ctx.n
    D = ctx.D
    ordem_out = ctx.ordem_out

    inicio = rng.randrange(n)
    tour = [inicio]
    visitado = [False] * n
    visitado[inicio] = True
    atual = inicio

    # Tamanho máximo do pool de candidatos considerado para construir a RCL
    pool_max = max(2, min(12, n // 4 + 2))

    for restante in range(n - 1, 0, -1):
        row = D[atual]
        pool: List[Tuple[int, int]] = []
        alvo_pool = min(pool_max, restante)
        for v in ordem_out[atual]:
            if not visitado[v]:
                pool.append((v, row[v]))
                if len(pool) >= alvo_pool:
                    break

        c_min = pool[0][1]
        c_max = pool[-1][1]
        # Se houver arco artificial gigante no pool, restringe a candidatos finitos
        if c_max > c_min * 50 + 10000:
            pool_val = [p for p in pool if p[1] <= c_min * 50 + 10000]
            if pool_val:
                pool = pool_val
                c_max = pool[-1][1]

        limiar = c_min + alfa * (c_max - c_min)
        rcl = [v for v, c in pool if c <= limiar + 1e-9]
        # Garante pelo menos 2 opções quando alfa > 0 e há empate/pool pequeno
        if alfa > 0.0 and len(rcl) == 1 and len(pool) > 1:
            k_card = max(1, min(len(pool), int(1 + alfa * (len(pool) - 1))))
            rcl = [v for v, _ in pool[:k_card]]

        proximo = rng.choice(rcl)
        tour.append(proximo)
        visitado[proximo] = True
        atual = proximo

    return tour


def _construcao_insercao_rcl(ctx: ContextoATSP, alfa: float, rng: random.Random) -> List[int]:
    """
    Inserção Mais Barata Aleatorizada (RCL) para ATSP:
    insere os nós em ordem aleatória nas melhores posições viáveis (RCL),
    capturando a estrutura global de ciclos assimétricos.
    """
    n = ctx.n
    D = ctx.D
    nos = list(range(n))
    rng.shuffle(nos)

    # Inicia subtour com o nó inicial e um bom sucessor via RCL
    u0 = nos[0]
    cand0 = ctx.cand_out[u0][: max(2, min(6, n - 1))]
    v0 = rng.choice(cand0)
    tour = [u0, v0]
    restantes = [x for x in nos[1:] if x != v0]

    for w in restantes:
        m = len(tour)
        row_w = D[w]
        # Mantém apenas os 4 melhores pontos de inserção em O(m) sem ordenar a lista inteira
        top4: List[Tuple[int, int]] = []  # (delta, pos)
        for i in range(m):
            u = tour[i]
            v = tour[i + 1] if i + 1 < m else tour[0]
            delta = D[u][w] + row_w[v] - D[u][v]
            if len(top4) < 4:
                top4.append((delta, i + 1))
                top4.sort()
            elif delta < top4[3][0]:
                top4[3] = (delta, i + 1)
                top4.sort()

        c_min, melhor_pos = top4[0]
        c_max = top4[-1][0]
        if c_max > c_min * 50 + 10000:
            pos_ins = melhor_pos
        else:
            limiar = c_min + alfa * (c_max - c_min)
            rcl = [pos for d, pos in top4 if d <= limiar + 1e-9]
            pos_ins = rng.choice(rcl)

        tour.insert(pos_ins, w)

    return tour


# ==============================================================================
# 4. FASE DE BUSCA LOCAL DIRECIONADA (VND) PARA ATSP
# ==============================================================================

def _busca_local_or_opt(
    tour: List[int], ctx: ContextoATSP, k: int
) -> Tuple[List[int], bool]:
    """
    Or-opt(k) direcionado (realocação de cadeia contínua de tamanho k sem inversão).
    Avaliação exata de delta em O(1), acelerada por listas de candidatos para n > 80.
    """
    n = ctx.n
    D = ctx.D
    cand_in = ctx.cand_in
    cand_out = ctx.cand_out
    usar_cand = n > 80

    melhorou_geral = False
    pos = [0] * n
    for idx, city in enumerate(tour):
        pos[city] = idx

    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n):
            # Extrai índices dos extremos da cadeia de tamanho k a partir de i
            a = tour[i - 1]
            b = tour[i]
            idx_c = (i + k - 1) % n
            idx_d = (i + k) % n
            c = tour[idx_c]
            d = tour[idx_d]

            ganho_rem = D[a][d] - D[a][b] - D[c][d]
            row_c = D[c]

            if usar_cand:
                alvos: Set[int] = set()
                for u in cand_in[b]:
                    alvos.add(pos[u])
                for v in cand_out[c]:
                    alvos.add((pos[v] - 1) % n)
                iter_j = alvos
            else:
                iter_j = range(n)  # type: ignore[assignment]

            # Verifica se j não cai dentro da própria cadeia [i-1 .. i+k-1]
            melhor_delta = 0
            melhor_j = -1
            for j in iter_j:
                dist = (j - i) % n
                if dist < k or j == (i - 1) % n:
                    continue
                u = tour[j]
                v = tour[j + 1] if j + 1 < n else tour[0]
                delta = ganho_rem + D[u][b] + row_c[v] - D[u][v]
                if delta < melhor_delta:
                    melhor_delta = delta
                    melhor_j = j

            if melhor_j != -1:
                # Reconstrói tour movendo a cadeia [i .. i+k-1] para logo após melhor_j
                cadeia = [tour[(i + t) % n] for t in range(k)]
                alvo_no = tour[melhor_j]
                em_cadeia = set(cadeia)
                restante = [x for x in tour if x not in em_cadeia]
                pos_alvo = restante.index(alvo_no)
                tour = restante[: pos_alvo + 1] + cadeia + restante[pos_alvo + 1 :]
                for idx, city in enumerate(tour):
                    pos[city] = idx
                melhorou = True
                melhorou_geral = True
                break

    return tour, melhorou_geral


def _busca_local_swap(tour: List[int], ctx: ContextoATSP) -> Tuple[List[int], bool]:
    """Troca de 2 nós (Swap) com avaliação exata de delta em O(1) para ATSP."""
    n = ctx.n
    D = ctx.D
    cand_out = ctx.cand_out
    usar_cand = n > 80

    melhorou_geral = False
    pos = [0] * n
    for idx, city in enumerate(tour):
        pos[city] = idx

    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n):
            x = tour[i]
            px = tour[i - 1]
            nx = tour[i + 1] if i + 1 < n else tour[0]

            if usar_cand:
                alvos: Set[int] = set()
                for cand in cand_out[px]:
                    j_c = pos[cand]
                    if j_c > i:
                        alvos.add(j_c)
                iter_j = alvos
            else:
                iter_j = range(i + 1, n)  # type: ignore[assignment]

            for j in iter_j:
                if j == i:
                    continue
                y = tour[j]
                py = tour[j - 1]
                ny = tour[j + 1] if j + 1 < n else tour[0]

                if j == (i + 1) % n:
                    # Adjacentes: px -> x -> y -> ny  ==>  px -> y -> x -> ny
                    delta = (D[px][y] + D[y][x] + D[x][ny]) - (D[px][x] + D[x][y] + D[y][ny])
                elif i == 0 and j == n - 1:
                    # Adjacentes pelo fechamento: py -> y -> x -> nx ==> py -> x -> y -> nx
                    delta = (D[py][x] + D[x][y] + D[y][nx]) - (D[py][y] + D[y][x] + D[x][nx])
                else:
                    delta = (
                        D[px][y] + D[y][nx] + D[py][x] + D[x][ny]
                        - (D[px][x] + D[x][nx] + D[py][y] + D[y][ny])
                    )

                if delta < 0:
                    tour[i], tour[j] = y, x
                    pos[y], pos[x] = i, j
                    melhorou = True
                    melhorou_geral = True
                    break
            if melhorou:
                break

    return tour, melhorou_geral


def _busca_local_3opt_direcionado(
    tour: List[int], ctx: ContextoATSP
) -> Tuple[List[int], bool]:
    """
    3-opt direcionado (troca de 2 segmentos preservando 100% da orientação dos arcos),
    acelerado pela lista de candidatos `cand_3opt` em O(n * L3^2).
    """
    n = ctx.n
    D = ctx.D
    cand_3opt = ctx.cand_3opt
    melhorou_geral = False

    pos = [0] * n
    for idx, city in enumerate(tour):
        pos[city] = idx

    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n):
            a = tour[i]
            b = tour[i + 1] if i + 1 < n else tour[0]
            dab = D[a][b]
            row_a = D[a]

            for d in cand_3opt[a]:
                j = (pos[d] - 1) % n
                if j == i or j == (i + 1) % n:
                    continue
                c = tour[j]
                dad = row_a[d]
                dcd = D[c][d]
                dist_ij = (j - i) % n
                row_c = D[c]

                for f in cand_3opt[c]:
                    k = (pos[f] - 1) % n
                    dist_ik = (k - i) % n
                    if dist_ik <= dist_ij or k == i or k == j:
                        continue
                    e = tour[k]
                    delta = (dad + D[e][b] + row_c[f]) - (dab + dcd + D[e][f])
                    if delta < 0:
                        p, q, r = sorted((i, j, k))
                        tour = (
                            tour[: p + 1]
                            + tour[q + 1 : r + 1]
                            + tour[p + 1 : q + 1]
                            + tour[r + 1 :]
                        )
                        for idx, city in enumerate(tour):
                            pos[city] = idx
                        melhorou = True
                        melhorou_geral = True
                        break
                if melhorou:
                    break
            if melhorou:
                break

    return tour, melhorou_geral


def busca_local_vnd_atsp(tour: List[int], ctx: ContextoATSP) -> Tuple[List[int], int]:
    """
    Variable Neighborhood Descent (VND) para ATSP dentro do GRASP:
      N1: Or-opt(1) -> N2: Or-opt(2) -> N3: Swap -> N4: Or-opt(3) -> N5: Directed 3-opt.
    """
    melhorou = True
    while melhorou:
        melhorou = False
        tour, m1 = _busca_local_or_opt(tour, ctx, 1)
        if m1:
            melhorou = True
            continue
        tour, m2 = _busca_local_or_opt(tour, ctx, 2)
        if m2:
            melhorou = True
            continue
        tour, ms = _busca_local_swap(tour, ctx)
        if ms:
            melhorou = True
            continue
        tour, m3 = _busca_local_or_opt(tour, ctx, 3)
        if m3:
            melhorou = True
            continue
        tour, m3opt = _busca_local_3opt_direcionado(tour, ctx)
        if m3opt:
            melhorou = True

    return tour, custo_tour_atsp(tour, ctx.D)


# ==============================================================================
# 5. RESOLVEDOR GRASP PRINCIPAL
# ==============================================================================

@dataclass
class ResultadoGRASP:
    instancia: str
    dimensao: int
    seed: int
    custo: int
    solucao: List[int]
    iteracoes: int
    melhor_iteracao: int
    tempo_segundos: float


def resolver_grasp_atsp(
    inst: InstanciaTSPLIB,
    max_iter: Optional[int] = None,
    alfa: float = 0.25,
    seed: int = 1,
    ctx: Optional[ContextoATSP] = None,
) -> ResultadoGRASP:
    """
    Executa o algoritmo GRASP para uma instância ATSP com uma dada semente (`seed`).
    """
    t0 = time.perf_counter()
    if ctx is None:
        ctx = preparar_contexto_atsp(inst)

    n = ctx.n
    # Número de iterações multi-start equilibrado conforme o porte da instância
    if max_iter is None:
        if n <= 80:
            n_iter = 50
        elif n <= 200:
            n_iter = 30
        else:
            n_iter = 15
    else:
        n_iter = max_iter

    rng = random.Random(seed)
    melhor_tour: List[int] = []
    melhor_custo = math.inf
    melhor_it = 0
    otimo_conhecido = OTIMOS_ATSP_TSPLIB95.get(inst.nome)

    for it in range(1, n_iter + 1):
        # GRASP Reativo leve: varia alfa em torno do valor base para diversificar RCL
        alfa_it = alfa if it % 3 != 0 else rng.uniform(0.05, min(0.45, alfa + 0.15))

        # Alterna construtiva NN-RCL e Inserção Mais Barata RCL
        if it % 2 == 1:
            sol_inicial = _construcao_nn_rcl(ctx, alfa_it, rng)
        else:
            sol_inicial = _construcao_insercao_rcl(ctx, alfa_it, rng)

        sol_local, custo_local = busca_local_vnd_atsp(sol_inicial, ctx)

        if custo_local < melhor_custo:
            melhor_custo = custo_local
            melhor_tour = sol_local
            melhor_it = it
            if otimo_conhecido is not None and melhor_custo <= otimo_conhecido:
                break

    tempo = time.perf_counter() - t0
    return ResultadoGRASP(
        instancia=inst.nome,
        dimensao=n,
        seed=seed,
        custo=int(melhor_custo),
        solucao=[v + 1 for v in melhor_tour],
        iteracoes=it,
        melhor_iteracao=melhor_it,
        tempo_segundos=tempo,
    )


# ==============================================================================
# 6. EXPERIMENTO EM LOTE (30 SEEDS POR INSTÂNCIA) E EXPORTAÇÃO DE TABELA/CSV
# ==============================================================================

_CACHE_INST_GRASP: Dict[str, Tuple[InstanciaTSPLIB, ContextoATSP]] = {}


def _worker_seed_grasp(
    args: Tuple[str, int, Optional[int], float]
) -> Tuple[str, int, int, int, float]:
    """Executa uma única (instância, seed) no worker, reutilizando o contexto em cache."""
    caminho_str, seed, max_iter, alfa = args
    par = _CACHE_INST_GRASP.get(caminho_str)
    if par is None:
        inst = carregar_tsplib_arquivo(caminho_str)
        ctx = preparar_contexto_atsp(inst)
        par = (inst, ctx)
        _CACHE_INST_GRASP[caminho_str] = par
    inst, ctx = par
    res = resolver_grasp_atsp(inst, max_iter=max_iter, alfa=alfa, seed=seed, ctx=ctx)
    return (inst.nome, inst.dimensao, seed, res.custo, res.tempo_segundos)


def _agregar_estatisticas_grasp(
    brutos: List[Tuple[str, int, int, int, float]]
) -> List[Dict[str, object]]:
    por_inst: Dict[str, List[Tuple[int, int, int, float]]] = {}
    for nome, dim, seed, custo, tempo in brutos:
        por_inst.setdefault(nome, []).append((dim, seed, custo, tempo))

    linhas: List[Dict[str, object]] = []
    for nome, regs in por_inst.items():
        regs.sort(key=lambda x: x[1])
        dim = regs[0][0]
        custos = [r[2] for r in regs]
        tempos = [r[3] for r in regs]
        otimo = OTIMOS_ATSP_TSPLIB95.get(nome)
        melhor = min(custos)
        media = statistics.mean(custos)
        desvio = statistics.stdev(custos) if len(custos) > 1 else 0.0
        tempo_medio = statistics.mean(tempos)
        tempo_desvio = statistics.stdev(tempos) if len(tempos) > 1 else 0.0
        gap_melhor = ((melhor - otimo) / otimo * 100.0) if otimo else 0.0
        gap_medio = ((media - otimo) / otimo * 100.0) if otimo else 0.0
        linhas.append(
            {
                "metodo": "GRASP",
                "instancia": nome,
                "dimensao": dim,
                "otimo": otimo,
                "melhor": melhor,
                "media": media,
                "desvio": desvio,
                "gap_melhor": gap_melhor,
                "gap_medio": gap_medio,
                "tempo_medio": tempo_medio,
                "tempo_desvio": tempo_desvio,
            }
        )
    linhas.sort(key=lambda r: (int(r["dimensao"]), str(r["instancia"])))
    return linhas


def imprimir_tabela_resultados(linhas: List[Dict[str, object]]) -> None:
    print("=" * 118)
    print(
        f"{'Instância':10s} | {'n':>3s} | {'Ótimo':>6s} | {'Melhor':>6s} | "
        f"{'Média':>9s} | {'DesvPad':>8s} | {'Gap(%)':>7s} | {'GapMed(%)':>9s} | "
        f"{'TempoMed(s)':>11s} | {'TempoDP(s)':>10s}"
    )
    print("-" * 118)
    for r in linhas:
        print(
            f"{str(r['instancia']):10s} | {int(r['dimensao']):3d} | {int(r['otimo'] or 0):6d} | "
            f"{int(r['melhor']):6d} | {float(r['media']):9.2f} | {float(r['desvio']):8.2f} | "
            f"{float(r['gap_melhor']):7.2f} | {float(r['gap_medio']):9.2f} | "
            f"{float(r['tempo_medio']):11.4f} | {float(r['tempo_desvio']):10.4f}"
        )
    print("-" * 118)
    media_gap_melhor = statistics.mean(float(r["gap_melhor"]) for r in linhas)
    media_gap_medio = statistics.mean(float(r["gap_medio"]) for r in linhas)
    media_tempo = statistics.mean(float(r["tempo_medio"]) for r in linhas)
    print(
        f"{'MÉDIA GERAL':10s} | {'':>3s} | {'':>6s} | {'':>6s} | "
        f"{'':>9s} | {'':>8s} | {media_gap_melhor:7.2f} | {media_gap_medio:9.2f} | "
        f"{media_tempo:11.4f} | {'':>10s}"
    )
    print("=" * 118)


def salvar_csv(linhas: List[Dict[str, object]], caminho_csv: Path) -> None:
    campos = [
        "metodo",
        "instancia",
        "dimensao",
        "otimo",
        "melhor",
        "media",
        "desvio",
        "gap_melhor",
        "gap_medio",
        "tempo_medio",
        "tempo_desvio",
    ]
    with caminho_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        for r in linhas:
            writer.writerow({k: r[k] for k in campos})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolvedor GRASP para instâncias ATSP (TSPLIB 95) com suporte a 30 seeds."
    )
    parser.add_argument("arquivo", nargs="?", help="Caminho de uma instância .atsp única.")
    parser.add_argument("--pasta", type=str, default=None, help="Pasta com arquivos .atsp para rodar em lote.")
    parser.add_argument("--seeds", type=int, default=30, help="Número de seeds por instância (padrão: 30).")
    parser.add_argument("--iter", type=int, default=None, help="Iterações GRASP por seed (padrão: automático por n).")
    parser.add_argument("--alfa", type=float, default=0.25, help="Parâmetro alfa da RCL (padrão: 0.25).")
    parser.add_argument("--seed", type=int, default=1, help="Seed única quando rodar um arquivo individual.")
    parser.add_argument("--workers", type=int, default=1, help="Processos paralelos no modo --pasta (padrão: 1).")
    parser.add_argument("--csv", type=str, default=None, help="Arquivo CSV de saída para os resultados.")
    args = parser.parse_args()

    if args.pasta:
        pasta = Path(args.pasta)
        arquivos = sorted(
            [p for p in pasta.iterdir() if p.name.endswith(".atsp") or p.name.endswith(".atsp.gz")],
            key=lambda p: p.name.lower(),
        )
        if not arquivos:
            raise SystemExit(f"Nenhum arquivo .atsp encontrado em: {pasta}")

        print(
            f"Executando GRASP em {len(arquivos)} instâncias x {args.seeds} seeds "
            f"(alfa={args.alfa}, workers={args.workers})...",
            flush=True,
        )
        t_total = time.perf_counter()
        # Ordena maiores primeiro (LPT) para balancear melhor o pool de processos
        arquivos_info = sorted(
            [(p, carregar_tsplib_arquivo(p).dimensao) for p in arquivos],
            key=lambda x: -x[1],
        )
        tarefas = [
            (str(p), seed, args.iter, args.alfa)
            for p, _ in arquivos_info
            for seed in range(1, args.seeds + 1)
        ]

        brutos: List[Tuple[str, int, int, int, float]] = []
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for idx_done, item in enumerate(ex.map(_worker_seed_grasp, tarefas), start=1):
                    brutos.append(item)
                    if idx_done % args.seeds == 0 or idx_done == len(tarefas):
                        print(f"  Progresso GRASP: {idx_done}/{len(tarefas)} execuções concluídas...", flush=True)
        else:
            for idx_done, tarefa in enumerate(tarefas, start=1):
                brutos.append(_worker_seed_grasp(tarefa))
                if idx_done % args.seeds == 0 or idx_done == len(tarefas):
                    print(f"  Progresso GRASP: {idx_done}/{len(tarefas)} execuções concluídas...", flush=True)

        resultados = _agregar_estatisticas_grasp(brutos)
        imprimir_tabela_resultados(resultados)
        print(f"Tempo total do experimento GRASP: {time.perf_counter() - t_total:.2f} s")

        if args.csv:
            salvar_csv(resultados, Path(args.csv))
            print(f"Resultados salvos em: {args.csv}")
    elif args.arquivo:
        inst = carregar_tsplib_arquivo(args.arquivo)
        res = resolver_grasp_atsp(inst, max_iter=args.iter, alfa=args.alfa, seed=args.seed)
        otimo = OTIMOS_ATSP_TSPLIB95.get(inst.nome)
        gap = f" | Ótimo={otimo} (Gap={100*(res.custo-otimo)/otimo:.2f}%)" if otimo else ""
        print(
            f"[GRASP] {res.instancia} (n={res.dimensao}, seed={res.seed}): "
            f"Custo={res.custo}{gap} | Tempo={res.tempo_segundos:.4f}s | Iter={res.iteracoes}"
        )
    else:
        pasta_padrao = Path("instancias_atsp")
        if pasta_padrao.exists():
            print("Use: python grasp_tsplib.py --pasta instancias_atsp --seeds 30 --csv resultados_grasp.csv")
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
