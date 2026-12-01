#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)
Disciplina: Estratégias Computacionais para Tomada de Decisão — Avaliação 2
Professor : Pedro Henrique Gonzalez Silva
Grupo 2   : Beatriz Mazzini Marques
            Lincon Agrizzi Cangussu
            Marcus Vinícius Mariath Machado Nogueira

Meta-heurística 2: Busca Tabu / Tabu Search (TS)
================================================================================

Implementação completa e otimizada em Python para resolução das instâncias
ATSP da biblioteca TSPLIB 95 (Gerhard Reinelt, Universität Heidelberg), bem
como leitura completa do formato TSPLIB 95 (Documentation.pdf).

Características da estratégia Busca Tabu (TS) para ATSP:
  1. Solução Inicial dependente da semente (seed):
     - Vizinho Mais Próximo direcionado com cidade inicial sorteada pela seed
       e desempate aleatório entre arcos de custo igual (essencial em matrizes
       como rbg323..rbg443 com múltiplos arcos de custo zero).
  2. Exploração de Vizinhança Direcionada com Delta O(1) e Listas de Candidatos:
     - Or-opt(1): realocação de 1 nó sem inversão de direção;
     - Or-opt(2): realocação de cadeia de 2 nós sem inversão de direção;
     - Swap: troca de 2 nós preservando orientação dos demais arcos;
     - Directed 3-opt: troca de 2 segmentos preservando 100% da orientação.
  3. Memória de Curto Prazo (Lista Tabu com Robust Tabu Tenure):
     - Armazena arcos direcionados recém-removidos (e nós movidos) com tempo
       de permanência dinâmico no intervalo [t_min, t_max], impedindo ciclos.
     - Em cada iteração, escolhe o melhor vizinho admissível (mesmo se piorar
       temporariamente a solução atual), escapando de ótimos locais.
  4. Critério de Aspiração:
     - Permite aceitar um movimento tabu se ele produzir uma solução com custo
       estritamente menor que a melhor solução global encontrada até o momento.
  5. Diversificação (Memória de Longo Prazo):
     - Após um número limite de iterações sem melhora global, executa uma
       perturbação Double-Bridge Direcionada (que preserva a orientação dos 4
       segmentos), limpa a lista tabu e retoma a trajetória de busca.
  6. Suporte nativo a experimento em lote com 30 seeds (1..30) sobre toda uma
     pasta de instâncias `.atsp`, exportando estatísticas completas em tabela
     e arquivo CSV.

Uso via linha de comando:
  python tabu_search_tsplib.py --pasta instancias_atsp --seeds 30 --csv resultados_ts.csv
  python tabu_search_tsplib.py instancias_atsp/br17.atsp --iter 250 --seed 1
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
# 2. PRÉ-PROCESSAMENTO, SOLUÇÃO INICIAL E PERTURBAÇÃO PARA ATSP
# ==============================================================================

@dataclass
class ContextoATSP:
    n: int
    D: List[List[int]]
    ordem_out: List[List[int]]
    cand_out: List[List[int]]
    cand_in: List[List[int]]
    cand_3opt: List[List[int]]


def preparar_contexto_atsp(inst: InstanciaTSPLIB) -> ContextoATSP:
    n = inst.dimensao
    D = inst.matriz
    L = min(n - 1, 22 if n <= 120 else 16)
    L3 = min(n - 1, 10 if n <= 120 else 7)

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


def _solucao_inicial_ts_atsp(ctx: ContextoATSP, rng: random.Random) -> List[int]:
    """
    Vizinho Mais Próximo direcionado com cidade inicial sorteada pela seed
    e desempate aleatório entre arcos empatados no custo mínimo.
    """
    n = ctx.n
    D = ctx.D
    ordem_out = ctx.ordem_out

    inicio = rng.randrange(n)
    tour = [inicio]
    visitado = [False] * n
    visitado[inicio] = True
    atual = inicio

    for _ in range(n - 1):
        row = D[atual]
        melhor_c = None
        empatados: List[int] = []
        for v in ordem_out[atual]:
            if not visitado[v]:
                c = row[v]
                if melhor_c is None:
                    melhor_c = c
                    empatados.append(v)
                elif c == melhor_c:
                    empatados.append(v)
                else:
                    break
        proximo = empatados[0] if len(empatados) == 1 else rng.choice(empatados)
        tour.append(proximo)
        visitado[proximo] = True
        atual = proximo

    return tour


def _perturbar_double_bridge_direcionado(
    tour: List[int], rng: random.Random
) -> List[int]:
    """
    Perturbação Double-Bridge direcionada (preserva a orientação dos 4 segmentos!):
      [A][B][C][D]  ==>  [A][D][C][B]  ou  [A][C][B][D]
    Ideal para diversificação em ATSP sem destruir sequências direcionadas válidas.
    """
    n = len(tour)
    if n < 8:
        nova = tour[:]
        i, j = rng.sample(range(n), 2)
        nova[i], nova[j] = nova[j], nova[i]
        return nova

    p1, p2, p3 = sorted(rng.sample(range(1, n), 3))
    segA = tour[:p1]
    segB = tour[p1:p2]
    segC = tour[p2:p3]
    segD = tour[p3:]
    if rng.random() < 0.5:
        return segA + segD + segC + segB
    return segA + segC + segB + segD


# ==============================================================================
# 3. BUSCA TABU (TABU SEARCH) PRINCIPAL PARA ATSP
# ==============================================================================

@dataclass
class ResultadoTS:
    instancia: str
    dimensao: int
    seed: int
    custo: int
    solucao: List[int]
    iteracoes: int
    melhor_iteracao: int
    aspiracoes: int
    diversificacoes: int
    tempo_segundos: float


def resolver_ts_atsp(
    inst: InstanciaTSPLIB,
    max_iter: Optional[int] = None,
    tenure: Optional[int] = None,
    seed: int = 1,
    ctx: Optional[ContextoATSP] = None,
) -> ResultadoTS:
    """
    Executa a Busca Tabu (TS) para uma instância ATSP com uma dada semente (`seed`).

    Em cada iteração:
      - Avalia movimentos Or-opt(1), Or-opt(2), Swap e 3-opt direcionado
        sobre listas de candidatos em O(1) por movimento.
      - Seleciona o melhor movimento admissível (não-tabu, ou tabu aprovado
        pelo Critério de Aspiração por melhorar o ótimo global).
      - Registra os arcos removidos na Lista Tabu por `tenure` dinâmico.
      - Aplica diversificação por Double-Bridge direcionado se estagnar.
    """
    t0 = time.perf_counter()
    if ctx is None:
        ctx = preparar_contexto_atsp(inst)

    n = ctx.n
    D = ctx.D
    cand_out = ctx.cand_out
    cand_in = ctx.cand_in
    cand_3opt = ctx.cand_3opt
    usar_cand = n > 60

    if max_iter is None:
        if n <= 80:
            n_iter = 350
        elif n <= 200:
            n_iter = 280
        else:
            n_iter = 180
    else:
        n_iter = max_iter

    # Robust Tabu Tenure dinâmico [t_min, t_max]
    if tenure is not None:
        t_min = max(2, tenure - 2)
        t_max = tenure + 2
    else:
        base = max(7, min(28, int(n * 0.25) + 5))
        t_min = max(5, int(base * 0.75))
        t_max = max(t_min + 2, int(base * 1.25))

    limite_estagnacao = max(35, n_iter // 5)

    rng = random.Random(seed)
    atual = _solucao_inicial_ts_atsp(ctx, rng)
    custo_atual = custo_tour_atsp(atual, D)

    melhor_global = atual[:]
    melhor_custo = custo_atual
    melhor_it = 0
    otimo_conhecido = OTIMOS_ATSP_TSPLIB95.get(inst.nome)

    # Lista Tabu de arcos direcionados: tabu_arco[(u, v)] = iteração até quando reintroduzir (u, v) é tabu
    tabu_arco: Dict[Tuple[int, int], int] = {}
    aspiracoes = 0
    diversificacoes = 0
    sem_melhora = 0

    pos = [0] * n
    for idx, city in enumerate(atual):
        pos[city] = idx

    it_exec = 0
    for it in range(1, n_iter + 1):
        it_exec = it
        if otimo_conhecido is not None and melhor_custo <= otimo_conhecido:
            break

        melhor_delta = math.inf
        melhor_tipo = ""
        melhor_params: Tuple[int, ...] = ()
        melhor_arcos_removidos: Tuple[Tuple[int, int], ...] = ()
        usou_aspiracao = False

        # ----------------------------------------------------------------------
        # 1) Vizinhança Or-opt(1): realoca 1 nó (posição i -> após posição j)
        # ----------------------------------------------------------------------
        for i in range(n):
            a = atual[i - 1]
            b = atual[i]
            d = atual[i + 1] if i + 1 < n else atual[0]
            ganho_rem = D[a][d] - D[a][b] - D[b][d]
            row_b = D[b]

            if usar_cand:
                alvos_j: Set[int] = set()
                for u in cand_in[b]:
                    alvos_j.add(pos[u])
                for v in cand_out[b]:
                    alvos_j.add((pos[v] - 1) % n)
                iter_j = alvos_j
            else:
                iter_j = range(n)  # type: ignore[assignment]

            prev_i = (i - 1) % n
            for j in iter_j:
                if j == i or j == prev_i:
                    continue
                u = atual[j]
                v = atual[j + 1] if j + 1 < n else atual[0]
                delta = ganho_rem + D[u][b] + row_b[v] - D[u][v]
                if delta >= melhor_delta:
                    continue

                # Movimento é tabu se reintroduz algum arco direcionado proibido
                eh_tabu = (
                    tabu_arco.get((a, d), 0) >= it
                    or tabu_arco.get((u, b), 0) >= it
                    or tabu_arco.get((b, v), 0) >= it
                )
                aspira = eh_tabu and (custo_atual + delta < melhor_custo)
                if eh_tabu and not aspira:
                    continue

                melhor_delta = delta
                melhor_tipo = "or1"
                melhor_params = (i, j)
                melhor_arcos_removidos = ((a, b), (b, d), (u, v))
                usou_aspiracao = aspira

        # ----------------------------------------------------------------------
        # 2) Vizinhança Or-opt(2): realoca cadeia de 2 nós [b, c] após posição j
        # ----------------------------------------------------------------------
        for i in range(n):
            a = atual[i - 1]
            b = atual[i]
            idx_c = i + 1 if i + 1 < n else 0
            idx_d = idx_c + 1 if idx_c + 1 < n else 0
            c = atual[idx_c]
            d = atual[idx_d]
            ganho_rem = D[a][d] - D[a][b] - D[c][d]
            row_c = D[c]

            alvos_j2: Set[int] = set()
            for u in cand_in[b]:
                alvos_j2.add(pos[u])
            for v in cand_out[c]:
                alvos_j2.add((pos[v] - 1) % n)

            prev_i = (i - 1) % n
            for j in alvos_j2:
                if j == i or j == idx_c or j == prev_i:
                    continue
                u = atual[j]
                v = atual[j + 1] if j + 1 < n else atual[0]
                delta = ganho_rem + D[u][b] + row_c[v] - D[u][v]
                if delta >= melhor_delta:
                    continue

                eh_tabu = (
                    tabu_arco.get((a, d), 0) >= it
                    or tabu_arco.get((u, b), 0) >= it
                    or tabu_arco.get((c, v), 0) >= it
                )
                aspira = eh_tabu and (custo_atual + delta < melhor_custo)
                if eh_tabu and not aspira:
                    continue

                melhor_delta = delta
                melhor_tipo = "or2"
                melhor_params = (i, j)
                melhor_arcos_removidos = ((a, b), (c, d), (u, v))
                usou_aspiracao = aspira

        # ----------------------------------------------------------------------
        # 3) Vizinhança Swap: troca 2 nós (posições i e j)
        # ----------------------------------------------------------------------
        for i in range(n):
            x = atual[i]
            px = atual[i - 1]
            nx = atual[i + 1] if i + 1 < n else atual[0]

            if usar_cand:
                alvos_s: Set[int] = set()
                for cand in cand_out[px]:
                    jc = pos[cand]
                    if jc > i:
                        alvos_s.add(jc)
                iter_js = alvos_s
            else:
                iter_js = range(i + 1, n)  # type: ignore[assignment]

            for j in iter_js:
                if j == i:
                    continue
                y = atual[j]
                py = atual[j - 1]
                ny = atual[j + 1] if j + 1 < n else atual[0]

                if j == i + 1:
                    delta = (D[px][y] + D[y][x] + D[x][ny]) - (D[px][x] + D[x][y] + D[y][ny])
                    novos = ((px, y), (y, x), (x, ny))
                    remov = ((px, x), (x, y), (y, ny))
                elif i == 0 and j == n - 1:
                    delta = (D[py][x] + D[x][y] + D[y][nx]) - (D[py][y] + D[y][x] + D[x][nx])
                    novos = ((py, x), (x, y), (y, nx))
                    remov = ((py, y), (y, x), (x, nx))
                else:
                    delta = (
                        D[px][y] + D[y][nx] + D[py][x] + D[x][ny]
                        - (D[px][x] + D[x][nx] + D[py][y] + D[y][ny])
                    )
                    novos = ((px, y), (y, nx), (py, x), (x, ny))
                    remov = ((px, x), (x, nx), (py, y), (y, ny))

                if delta >= melhor_delta:
                    continue

                eh_tabu = any(tabu_arco.get(arc, 0) >= it for arc in novos)
                aspira = eh_tabu and (custo_atual + delta < melhor_custo)
                if eh_tabu and not aspira:
                    continue

                melhor_delta = delta
                melhor_tipo = "swap"
                melhor_params = (i, j)
                melhor_arcos_removidos = remov
                usou_aspiracao = aspira

        # ----------------------------------------------------------------------
        # 4) Vizinhança Directed 3-opt (troca de 2 segmentos sem inversão)
        #    Avaliada quando Or-opt/Swap não encontram melhora estrita (intensificação)
        # ----------------------------------------------------------------------
        if melhor_delta >= 0:
            for i in range(n):
                a = atual[i]
                b = atual[i + 1] if i + 1 < n else atual[0]
                dab = D[a][b]
                row_a = D[a]

                for d in cand_3opt[a]:
                    j = (pos[d] - 1) % n
                    if j == i or j == (i + 1) % n:
                        continue
                    c = atual[j]
                    dad = row_a[d]
                    dcd = D[c][d]
                    dist_ij = (j - i) % n
                    row_c = D[c]

                    for f in cand_3opt[c]:
                        k = (pos[f] - 1) % n
                        dist_ik = (k - i) % n
                        if dist_ik <= dist_ij or k == i or k == j:
                            continue
                        e = atual[k]
                        delta = (dad + D[e][b] + row_c[f]) - (dab + dcd + D[e][f])
                        if delta >= melhor_delta:
                            continue

                        eh_tabu = (
                            tabu_arco.get((a, d), 0) >= it
                            or tabu_arco.get((e, b), 0) >= it
                            or tabu_arco.get((c, f), 0) >= it
                        )
                        aspira = eh_tabu and (custo_atual + delta < melhor_custo)
                        if eh_tabu and not aspira:
                            continue

                        melhor_delta = delta
                        melhor_tipo = "3opt"
                        melhor_params = (i, j, k)
                        melhor_arcos_removidos = ((a, b), (c, d), (e, f))
                        usou_aspiracao = aspira

        # Caso nenhum movimento admissível esteja disponível, diversifica
        if not melhor_tipo:
            atual = _perturbar_double_bridge_direcionado(melhor_global, rng)
            custo_atual = custo_tour_atsp(atual, D)
            for idx, city in enumerate(atual):
                pos[city] = idx
            tabu_arco.clear()
            diversificacoes += 1
            sem_melhora = 0
            continue

        # Aplica o melhor movimento admissível selecionado
        if melhor_tipo == "or1":
            i_sel, j_sel = melhor_params
            no = atual[i_sel]
            alvo = atual[j_sel]
            atual.pop(i_sel)
            pos_alvo = atual.index(alvo)
            atual.insert(pos_alvo + 1, no)
        elif melhor_tipo == "or2":
            i_sel, j_sel = melhor_params
            c1 = atual[i_sel]
            c2 = atual[(i_sel + 1) % n]
            alvo = atual[j_sel]
            rest = [x for x in atual if x != c1 and x != c2]
            pos_alvo = rest.index(alvo)
            atual = rest[: pos_alvo + 1] + [c1, c2] + rest[pos_alvo + 1 :]
        elif melhor_tipo == "swap":
            i_sel, j_sel = melhor_params
            atual[i_sel], atual[j_sel] = atual[j_sel], atual[i_sel]
        elif melhor_tipo == "3opt":
            p, q, r = sorted(melhor_params)
            atual = (
                atual[: p + 1]
                + atual[q + 1 : r + 1]
                + atual[p + 1 : q + 1]
                + atual[r + 1 :]
            )

        custo_atual += int(melhor_delta)
        for idx, city in enumerate(atual):
            pos[city] = idx

        # Atualiza a Lista Tabu com tenure dinâmico (Robust Tabu Search)
        expira = it + rng.randint(t_min, t_max)
        for arc in melhor_arcos_removidos:
            tabu_arco[arc] = expira

        if usou_aspiracao:
            aspiracoes += 1

        if custo_atual < melhor_custo:
            melhor_custo = custo_atual
            melhor_global = atual[:]
            melhor_it = it
            sem_melhora = 0
            if otimo_conhecido is not None and melhor_custo <= otimo_conhecido:
                break
        else:
            sem_melhora += 1
            if sem_melhora >= limite_estagnacao:
                atual = _perturbar_double_bridge_direcionado(melhor_global, rng)
                custo_atual = custo_tour_atsp(atual, D)
                for idx, city in enumerate(atual):
                    pos[city] = idx
                tabu_arco.clear()
                diversificacoes += 1
                sem_melhora = 0

    # Verificação final de consistência exata do custo
    melhor_custo = custo_tour_atsp(melhor_global, D)
    tempo = time.perf_counter() - t0
    return ResultadoTS(
        instancia=inst.nome,
        dimensao=n,
        seed=seed,
        custo=int(melhor_custo),
        solucao=[v + 1 for v in melhor_global],
        iteracoes=it_exec,
        melhor_iteracao=melhor_it,
        aspiracoes=aspiracoes,
        diversificacoes=diversificacoes,
        tempo_segundos=tempo,
    )


# ==============================================================================
# 4. EXPERIMENTO EM LOTE (30 SEEDS POR INSTÂNCIA) E EXPORTAÇÃO DE TABELA/CSV
# ==============================================================================

_CACHE_INST_TS: Dict[str, Tuple[InstanciaTSPLIB, ContextoATSP]] = {}


def _worker_seed_ts(
    args: Tuple[str, int, Optional[int], Optional[int]]
) -> Tuple[str, int, int, int, float]:
    """Executa uma única (instância, seed) no worker, reutilizando o contexto em cache."""
    caminho_str, seed, max_iter, tenure = args
    par = _CACHE_INST_TS.get(caminho_str)
    if par is None:
        inst = carregar_tsplib_arquivo(caminho_str)
        ctx = preparar_contexto_atsp(inst)
        par = (inst, ctx)
        _CACHE_INST_TS[caminho_str] = par
    inst, ctx = par
    res = resolver_ts_atsp(inst, max_iter=max_iter, tenure=tenure, seed=seed, ctx=ctx)
    return (inst.nome, inst.dimensao, seed, res.custo, res.tempo_segundos)


def _agregar_estatisticas_ts(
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
                "metodo": "TS",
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
        description="Resolvedor Busca Tabu (TS) para instâncias ATSP (TSPLIB 95) com suporte a 30 seeds."
    )
    parser.add_argument("arquivo", nargs="?", help="Caminho de uma instância .atsp única.")
    parser.add_argument("--pasta", type=str, default=None, help="Pasta com arquivos .atsp para rodar em lote.")
    parser.add_argument("--seeds", type=int, default=30, help="Número de seeds por instância (padrão: 30).")
    parser.add_argument("--iter", type=int, default=None, help="Iterações TS por seed (padrão: automático por n).")
    parser.add_argument("--tenure", type=int, default=None, help="Tenure base da lista tabu (padrão: automático).")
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
            f"Executando Busca Tabu (TS) em {len(arquivos)} instâncias x {args.seeds} seeds "
            f"(workers={args.workers})...",
            flush=True,
        )
        t_total = time.perf_counter()
        arquivos_info = sorted(
            [(p, carregar_tsplib_arquivo(p).dimensao) for p in arquivos],
            key=lambda x: -x[1],
        )
        tarefas = [
            (str(p), seed, args.iter, args.tenure)
            for p, _ in arquivos_info
            for seed in range(1, args.seeds + 1)
        ]

        brutos: List[Tuple[str, int, int, int, float]] = []
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for idx_done, item in enumerate(ex.map(_worker_seed_ts, tarefas), start=1):
                    brutos.append(item)
                    if idx_done % args.seeds == 0 or idx_done == len(tarefas):
                        print(f"  Progresso TS: {idx_done}/{len(tarefas)} execuções concluídas...", flush=True)
        else:
            for idx_done, tarefa in enumerate(tarefas, start=1):
                brutos.append(_worker_seed_ts(tarefa))
                if idx_done % args.seeds == 0 or idx_done == len(tarefas):
                    print(f"  Progresso TS: {idx_done}/{len(tarefas)} execuções concluídas...", flush=True)

        resultados = _agregar_estatisticas_ts(brutos)
        imprimir_tabela_resultados(resultados)
        print(f"Tempo total do experimento TS: {time.perf_counter() - t_total:.2f} s")

        if args.csv:
            salvar_csv(resultados, Path(args.csv))
            print(f"Resultados salvos em: {args.csv}")
    elif args.arquivo:
        inst = carregar_tsplib_arquivo(args.arquivo)
        res = resolver_ts_atsp(inst, max_iter=args.iter, tenure=args.tenure, seed=args.seed)
        otimo = OTIMOS_ATSP_TSPLIB95.get(inst.nome)
        gap = f" | Ótimo={otimo} (Gap={100*(res.custo-otimo)/otimo:.2f}%)" if otimo else ""
        print(
            f"[TS] {res.instancia} (n={res.dimensao}, seed={res.seed}): "
            f"Custo={res.custo}{gap} | Tempo={res.tempo_segundos:.4f}s | "
            f"Iter={res.iteracoes} | Asp={res.aspiracoes} | Div={res.diversificacoes}"
        )
    else:
        pasta_padrao = Path("instancias_atsp")
        if pasta_padrao.exists():
            print("Use: python tabu_search_tsplib.py --pasta instancias_atsp --seeds 30 --csv resultados_ts.csv")
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
