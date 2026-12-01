<p align="center">
  <img src="assets/logo-ufcirj.png" alt="Logo UFCI/RJ" height="92" />
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logo-ppges.png" alt="Logo PPGES - Programa de Pós-Graduação em Energia e Sociedade" height="92" />
</p>

<h1 align="center">Resolução do Problema do Caixeiro Viajante Assimétrico (ATSP) com GRASP e Busca Tabu (TS)</h1>

<p align="center">
  <strong>PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)</strong><br />
  <em>Disciplina: Estratégias Computacionais para Tomada de Decisão — Avaliação 2 (Grupo 2)</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-004A7C?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Benchmark-TSPLIB%2095%20(ATSP)-00796B?style=flat-square" alt="TSPLIB 95 ATSP" />
  <img src="https://img.shields.io/badge/Meta--heurísticas-GRASP%20%26%20Busca%20Tabu-009688?style=flat-square" alt="GRASP e Busca Tabu" />
  <img src="https://img.shields.io/badge/Experimentos-19%20Instâncias%20×%2030%20Seeds-1B5E20?style=flat-square" alt="19 Instâncias x 30 Seeds" />
</p>

---

### Identificação Institucional

| Campo | Informação |
| :--- | :--- |
| **Instituição** | Universidade Federal de Ciência e Inovação do Rio de Janeiro (**UFCI/RJ**) |
| **Programa de Mestrado** | **PPGES** – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ) |
| **Disciplina** | Estratégias Computacionais para Tomada de Decisão |
| **Avaliação** | Avaliação 2 — Grupo 2 (**GRASP** e **Busca Tabu / TS**) |
| **Professor Responsável** | Prof. Dr. Pedro Henrique Gonzalez Silva |
| **Discentes (Grupo 2)** | Beatriz Mazzini Marques • Lincon Agrizzi Cangussu • Marcus Vinícius Mariath Machado Nogueira |

<p align="center">
  <a href="#1-resumo-e-objetivo">Resumo</a> •
  <a href="#2-fundamentação-teórica-do-problema-atsp">Fundamentação</a> •
  <a href="#3-metodologia-e-estratégias-de-resolução">GRASP & TS</a> •
  <a href="#4-protocolo-experimental-e-métricas-avaliadas">Protocolo</a> •
  <a href="#5-resultados-experimentais-30-seeds-por-instância">Resultados</a> •
  <a href="#6-análise-comparativa-crítica">Análise</a> •
  <a href="#8-como-executar-o-código-guia-prático">Como Executar</a> •
  <a href="#9-referências">Referências</a>
</p>

---

## 1. Resumo e Objetivo

Este repositório apresenta a implementação, fundamentação teórica e avaliação experimental comparativa de duas meta-heurísticas clássicas de otimização combinatória — **GRASP** (*Greedy Randomized Adaptive Search Procedure*) e **Busca Tabu** (*Tabu Search* — **TS**) — aplicadas ao **Problema do Caixeiro Viajante Assimétrico** (*Asymmetric Traveling Salesman Problem* — **ATSP**).

Os experimentos foram conduzidos sobre **todas as 19 instâncias oficiais** contidas no pacote `ALL_atsp.tar` da biblioteca **TSPLIB 95** (Gerhard Reinelt, Universität Heidelberg), respeitando integralmente o formato de entrada e os valores ótimos de referência documentados em `Documentation.pdf` (Seção 3.3, Tabela 2). Conforme o protocolo experimental exigido, cada algoritmo foi executado **30 vezes independentes (30 sementes aleatórias: `seed = 1, 2, ..., 30`)** por instância, totalizando **1.140 execuções** (570 para GRASP e 570 para TS).

---

## 2. Fundamentação Teórica do Problema (ATSP)

Seja um grafo direcionado completo $G = (V, A)$, onde $V = \{1, 2, \dots, n\}$ representa o conjunto de $n$ cidades (vértices) e $A = \{(i, j) \mid i, j \in V,\; i \neq j\}$ o conjunto de arcos direcionados com custos inteiros não negativos $c_{ij} \in \mathbb{Z}_{\ge 0}$, em que, em geral, $c_{ij} \neq c_{ji}$ (assimetria).

O objetivo do **ATSP** é encontrar um ciclo hamiltoniano direcionado de custo total mínimo que visite cada vértice exatamente uma vez e retorne à origem. Na formulação clássica de Programação Linear Inteira (Miller–Tucker–Zemlin / Dantzig–Fulkerson–Johnson):

$$\min \; Z = \sum_{i=1}^{n} \sum_{\substack{j=1 \\ j \neq i}}^{n} c_{ij}\, x_{ij}$$

sujeito a:

$$\sum_{\substack{j=1 \\ j \neq i}}^{n} x_{ij} = 1, \quad \forall i \in V \qquad \text{(exatamente um arco de saída por nó)}$$

$$\sum_{\substack{i=1 \\ i \neq j}}^{n} x_{ij} = 1, \quad \forall j \in V \qquad \text{(exatamente um arco de entrada por nó)}$$

$$\sum_{i \in S} \sum_{j \in S} x_{ij} \le |S| - 1, \quad \forall S \subsetneq V,\; 2 \le |S| \le n - 1 \qquad \text{(eliminação de subciclos)}$$

$$x_{ij} \in \{0, 1\}, \quad \forall (i, j) \in A$$

Como o ATSP pertence à classe **NP-Difícil**, o número de ciclos direcionados possíveis cresce como $(n-1)!$, tornando abordagens exatas computacionalmente custosas em instâncias de médio e grande porte e motivando o emprego de **meta-heurísticas** para apoio computacional à tomada de decisão.

### Particularidades Estruturais das Instâncias ATSP da TSPLIB 95

Todas as 19 instâncias de `ALL_atsp.tar` utilizam `TYPE: ATSP`, `EDGE_WEIGHT_TYPE: EXPLICIT` e `EDGE_WEIGHT_FORMAT: FULL_MATRIX` (`Documentation.pdf`, Seções 1.1.7 e 3.3). Na inspeção das matrizes de custo, destacam-se três desafios algorítmicos relevantes que orientaram o projeto das nossas heurísticas:

1. **Inviabilidade de movimentos que invertem subcaminhos (`2-opt` clássico):** no TSP simétrico, inverter um trecho do ciclo altera apenas 2 arestas; no ATSP, a inversão altera a orientação de **todos os arcos internos** do segmento invertido, frequentemente degradando drasticamente a solução.
2. **Arcos artificiais / proibidos de magnitude extrema:** instâncias como `ftv33`–`ftv170`, `ft53`, `ft70`, `kro124p`, `ry48p` e `br17` apresentam entradas de penalização elevada (`9999`, `9999999` ou `100000000`), exigindo cuidado no cálculo do limiar da Lista Restrita de Candidatos (RCL).
3. **Alta degenerescência (muitos empates de custo zero):** as instâncias industriais de guindaste empilhador (*stacker crane*, `rbg323`, `rbg358`, `rbg403` e `rbg443`, com até 443 nós) possuem custos inteiros concentrados em $[0, 33]$, demandando desempate aleatorizado e estruturas de vizinhança eficientes com listas de candidatos.

---

## 3. Metodologia e Estratégias de Resolução

Cada estratégia foi implementada em um arquivo Python independente e autocontido, utilizando exclusivamente a biblioteca padrão do Python (`Python 3.10+`), sem necessidade de dependências externas:

- **`grasp_tsplib.py`** — Estratégia **GRASP**
- **`tabu_search_tsplib.py`** — Estratégia **Busca Tabu (TS)**

### Operadores Direcionados e Pré-processamento Comum

Para explorar eficientemente matrizes assimétricas de até $n = 443$ cidades, ambas as implementações pré-computam listas de candidatos direcionados — os $L$ vizinhos de saída mais baratos (`cand_out`) e os $L$ vizinhos de entrada mais baratos (`cand_in`) de cada vértice — e operam sobre movimentos **preservadores de orientação** com avaliação incremental de custo ($\Delta$) em tempo **$O(1)$**:

| Operador | Descrição | Arcos alterados | Complexidade do $\Delta$ |
| :--- | :--- | :---: | :---: |
| **`Or-opt(1)`** | Realoca 1 nó para outra posição do ciclo sem inverter nenhum trecho | 3 arcos | $O(1)$ |
| **`Or-opt(2)` / `Or-opt(3)`** | Realoca uma cadeia contígua de 2 ou 3 nós mantendo sua orientação | 3 arcos | $O(1)$ |
| **`Swap`** | Troca a posição de dois nós no ciclo | 3 ou 4 arcos | $O(1)$ |
| **`3-opt` Direcionado** | Corta 3 arcos $(a,b),(c,d),(e,f)$ e reconecta $(a,d),(e,b),(c,f)$, permutando dois segmentos **sem inversão** | 3 arcos | $O(1)$ |

---

### 3.1 Estratégia 1 — GRASP (`grasp_tsplib.py`)

O **GRASP** (*Greedy Randomized Adaptive Search Procedure*, Feo & Resende, 1995) é uma meta-heurística *multi-start* que intercala, a cada iteração, uma **fase construtiva gulosa aleatorizada adaptativa** e uma **fase de busca local**:

```text
Algoritmo GRASP_ATSP(instância, max_iter, alfa, seed):
  melhor_global ← ∅ ; melhor_custo ← +∞
  Para it = 1 até max_iter faça:
    1. Define alfa_it (variação reativa leve em torno de alfa)
    2. Fase Construtiva (alternando entre iterações ímpares e pares):
         - Ímpares: Vizinho Mais Próximo com RCL (NN-RCL)
         - Pares  : Inserção Aleatória Mais Barata com RCL
    3. Fase de Busca Local (VND Direcionado):
         Aplica sequencialmente Or-opt(1) → Or-opt(2) → Swap → Or-opt(3) → 3-opt Direcionado
         até atingir um ótimo local simultâneo nas 5 vizinhanças.
    4. Se custo(solução) < melhor_custo então:
         melhor_global ← solução ; melhor_custo ← custo(solução)
  Retorne melhor_global, melhor_custo
```

**Destaques da implementação:**
- **Construção da RCL protegida contra arcos artificiais:** sobre o conjunto dos melhores candidatos não visitados, valores extremos/proibidos (ex.: `10^8`) são filtrados antes de aplicar o limiar clássico $\text{limiar} = c_{\min} + \alpha \cdot (c_{\max} - c_{\min})$, evitando que a RCL degenere em seleção puramente aleatória.
- **Alternância construtiva:** combinar *Vizinho Mais Próximo RCL* (foco local na saída) com *Inserção Aleatória Mais Barata RCL* (visão estrutural do ciclo parcial) amplia a diversidade de bacias de atração entregues ao VND.
- **Calibração utilizada nos experimentos:** $\alpha = 0{,}25$; `max_iter = 50` ($n \le 80$), `30` ($80 < n \le 200$) e `15` ($n > 200$).

---

### 3.2 Estratégia 2 — Busca Tabu / TS (`tabu_search_tsplib.py`)

A **Busca Tabu** (*Tabu Search*, Glover, 1989; Taillard, 1991) é uma meta-heurística de trajetória que escapa de ótimos locais permitindo movimentos de piora controlada e empregando **estruturas de memória adaptativa** para evitar ciclos e diversificar a exploração:

```text
Algoritmo BuscaTabu_ATSP(instância, max_iter, tenure, seed):
  atual ← VizinhoMaisProximo_Seed(instância, seed)
  melhor_global ← atual ; lista_tabu ← ∅ ; sem_melhora ← 0
  Para it = 1 até max_iter faça:
    1. Explora vizinhanças direcionadas: Or-opt(1), Or-opt(2), Swap
       (e 3-opt Direcionado para intensificação quando não há melhora estrita).
    2. Seleciona o MELHOR movimento admissível (mesmo com delta > 0):
         - Movimento é tabu se reintroduz arco direcionado (u,v) ainda ativo na lista_tabu.
         - Critério de Aspiração: aceita movimento tabu se custo_atual + delta < melhor_custo.
    3. Aplica o movimento e insere os arcos removidos na lista_tabu com
       Robust Tabu Tenure aleatório no intervalo [t_min, t_max].
    4. Se custo_atual < melhor_custo então:
         melhor_global ← atual ; melhor_custo ← custo_atual ; sem_melhora ← 0
       Senão:
         sem_melhora ← sem_melhora + 1
         Se sem_melhora ≥ limite_estagnacao então (Diversificação):
           atual ← DoubleBridgeDirecionado(melhor_global)
           lista_tabu ← ∅ ; sem_melhora ← 0
  Retorne melhor_global, melhor_custo
```

**Destaques da implementação:**
- **Solução inicial dependente da semente (`seed`):** sorteia o nó de partida e realiza desempate aleatório entre arcos de mesmo custo mínimo, garantindo trajetórias estatisticamente independentes nas 30 execuções.
- **Memória de Curto Prazo (*Robust Tabu Tenure*):** armazena os **arcos direcionados removidos** na tabela tabu por um horizonte dinâmico sorteado em $[0{,}75\,\bar{t},\; 1{,}25\,\bar{t}]$, reduzindo drasticamente a chance de ciclagem.
- **Critério de Aspiração:** sobrescreve o status tabu sempre que um movimento conduz a um novo recorde global.
- **Memória de Longo Prazo / Diversificação:** após `limite_estagnacao` iterações sem melhora global, executa um **Double-Bridge Direcionado** (`[A][B][C][D]` $\to$ `[A][D][C][B]` ou `[A][C][B][D]`), que perturba a estrutura global preservando 100% da orientação interna dos quatro segmentos.
- **Calibração utilizada nos experimentos:** `max_iter = 350` ($n \le 80$), `280` ($80 < n \le 200$) e `180` ($n > 200$); *tenure* base automático $\bar{t} = \text{clip}(\lfloor 0{,}25n \rfloor + 5,\; 7,\; 28)$.

---

## 4. Protocolo Experimental e Métricas Avaliadas

- **Conjunto de teste:** todas as **19 instâncias** de `ALL_atsp.tar` (de $n = 17$ até $n = 443$ cidades).
- **Replicações:** **30 execuções independentes** (`seed = 1, 2, ..., 30`) por método e por instância.
- **Ambiente de execução:** Python 3.12 (Windows, CPU 12 threads, `--workers 6` com medição individual de tempo por execução via `time.perf_counter()`).
- **Fórmulas das métricas reportadas:**
  - **Melhor:** $f_{\min} = \min_{s \in \{1..30\}} f_s$
  - **Média:** $\bar{f} = \frac{1}{30} \sum_{s=1}^{30} f_s$
  - **Desvio Padrão (amostral):** $\sigma_f = \sqrt{\frac{1}{29} \sum_{s=1}^{30} (f_s - \bar{f})^2}$ (analogamente para $\bar{t}$ e $\sigma_t$ do tempo)
  - **Gap da Melhor Solução (%):**
    $$\text{Gap (\%)} = \frac{f_{\min} - f^*}{f^*} \times 100$$
  - **Gap Médio (%):**
    $$\text{Gap Médio (\%)} = \frac{\bar{f} - f^*}{f^*} \times 100$$
    onde $f^*$ é o valor ótimo comprovado da Tabela 2 de `Documentation.pdf`.

---

## 5. Resultados Experimentais (30 Seeds por Instância)

Os dados brutos consolidados também estão disponíveis em formato tabular CSV na raiz do repositório:
- `resultados_grasp.csv`
- `resultados_ts.csv`
- `resultados_comparativo_grasp_ts.csv`

### Tabela 1 — Resultados do Método GRASP (30 seeds por instância)

| Instância | $n$ | Ótimo ($f^*$) | Melhor | Média | Desv. Padrão | Gap (%) | Gap Médio (%) | Tempo Médio (s) | Desv. Tempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 17 | 39 | **39** | 39,00 | 0,00 | **0,00** | 0,00 | 0,0024 | 0,0008 |
| `ftv33` | 34 | 1286 | **1286** | 1289,77 | 10,79 | **0,00** | 0,29 | 0,2420 | 0,1803 |
| `ftv35` | 36 | 1473 | **1473** | 1482,90 | 7,06 | **0,00** | 0,67 | 0,5889 | 0,1148 |
| `ftv38` | 39 | 1530 | **1530** | 1538,93 | 9,61 | **0,00** | 0,58 | 0,7098 | 0,1580 |
| `p43` | 43 | 5620 | **5620** | 5620,80 | 0,48 | **0,00** | 0,01 | 0,9449 | 0,3554 |
| `ftv44` | 45 | 1613 | **1613** | 1636,70 | 16,26 | **0,00** | 1,47 | 1,0733 | 0,1956 |
| `ftv47` | 48 | 1776 | **1776** | 1779,43 | 3,73 | **0,00** | 0,19 | 1,0912 | 0,4474 |
| `ry48p` | 48 | 14422 | **14422** | 14562,90 | 71,12 | **0,00** | 0,98 | 1,4504 | 0,3239 |
| `ft53` | 53 | 6905 | 6915 | 6981,23 | 39,71 | 0,14 | 1,10 | 2,9386 | 0,4170 |
| `ftv55` | 56 | 1608 | **1608** | 1631,53 | 14,90 | **0,00** | 1,46 | 2,0571 | 0,4561 |
| `ftv64` | 65 | 1839 | 1850 | 1866,50 | 11,02 | 0,60 | 1,50 | 3,0264 | 0,2497 |
| `ft70` | 70 | 38673 | 38721 | 38934,23 | 92,16 | 0,12 | 0,68 | 5,6273 | 0,1762 |
| `ftv70` | 71 | 1950 | 1968 | 1985,20 | 9,24 | 0,92 | 1,81 | 3,7991 | 0,1133 |
| `kro124p` | 100 | 36230 | 36456 | 37026,90 | 286,77 | 0,62 | 2,20 | 4,0959 | 0,2020 |
| `ftv170` | 171 | 2755 | 2831 | 2959,27 | 49,92 | 2,76 | 7,41 | 7,0652 | 0,3237 |
| `rbg323` | 323 | 1326 | 1333 | 1340,83 | 2,95 | 0,53 | 1,12 | 17,7262 | 0,8112 |
| `rbg358` | 358 | 1163 | 1173 | 1181,27 | 3,91 | 0,86 | 1,57 | 21,0088 | 0,6640 |
| `rbg403` | 403 | 2465 | 2466 | 2468,67 | 1,21 | 0,04 | 0,15 | 18,7104 | 0,8591 |
| `rbg443` | 443 | 2720 | **2720** | 2723,63 | 2,03 | **0,00** | 0,13 | 22,0676 | 2,6523 |
| **MÉDIA GERAL** | — | — | — | — | — | **0,35** | **1,23** | **6,0119** | — |

---

### Tabela 2 — Resultados do Método Busca Tabu / TS (30 seeds por instância)

| Instância | $n$ | Ótimo ($f^*$) | Melhor | Média | Desv. Padrão | Gap (%) | Gap Médio (%) | Tempo Médio (s) | Desv. Tempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 17 | 39 | **39** | 39,00 | 0,00 | **0,00** | 0,00 | 0,0007 | 0,0007 |
| `ftv33` | 34 | 1286 | **1286** | 1311,13 | 27,33 | **0,00** | 1,95 | 0,5215 | 0,2809 |
| `ftv35` | 36 | 1473 | **1473** | 1479,97 | 9,17 | **0,00** | 0,47 | 0,7038 | 0,2976 |
| `ftv38` | 39 | 1530 | **1530** | 1543,33 | 12,34 | **0,00** | 0,87 | 0,9422 | 0,2297 |
| `p43` | 43 | 5620 | 5621 | 5625,93 | 5,25 | 0,02 | 0,11 | 1,1946 | 0,1272 |
| `ftv44` | 45 | 1613 | **1613** | 1649,80 | 20,86 | **0,00** | 2,28 | 1,2063 | 0,1856 |
| `ftv47` | 48 | 1776 | **1776** | 1790,90 | 17,03 | **0,00** | 0,84 | 1,1374 | 0,3515 |
| `ry48p` | 48 | 14422 | **14422** | 14589,23 | 120,08 | **0,00** | 1,16 | 1,3861 | 0,3092 |
| `ft53` | 53 | 6905 | 6909 | 7043,47 | 117,07 | 0,06 | 2,01 | 1,7195 | 0,1506 |
| `ftv55` | 56 | 1608 | **1608** | 1647,13 | 26,72 | **0,00** | 2,43 | 1,8844 | 0,2275 |
| `ftv64` | 65 | 1839 | 1850 | 1875,63 | 20,41 | 0,60 | 1,99 | 1,8248 | 0,0913 |
| `ft70` | 70 | 38673 | **38673** | 38858,83 | 109,30 | **0,00** | 0,48 | 2,1873 | 0,2811 |
| `ftv70` | 71 | 1950 | 1959 | 2015,90 | 33,30 | 0,46 | 3,38 | 1,9803 | 0,0906 |
| `kro124p` | 100 | 36230 | 36787 | 37650,77 | 448,84 | 1,54 | 3,92 | 2,3615 | 0,4714 |
| `ftv170` | 171 | 2755 | 2872 | 2991,43 | 64,84 | 4,25 | 8,58 | 2,3751 | 0,0946 |
| `rbg323` | 323 | 1326 | 1347 | 1360,90 | 9,15 | 1,58 | 2,63 | 3,5784 | 0,1178 |
| `rbg358` | 358 | 1163 | 1184 | 1197,83 | 6,84 | 1,81 | 3,00 | 4,3170 | 0,1358 |
| `rbg403` | 403 | 2465 | 2468 | 2474,77 | 4,66 | 0,12 | 0,40 | 4,8367 | 0,3131 |
| `rbg443` | 443 | 2720 | 2725 | 2731,30 | 5,20 | 0,18 | 0,42 | 5,1511 | 0,1541 |
| **MÉDIA GERAL** | — | — | — | — | — | **0,56** | **1,94** | **2,0689** | — |

---

### Tabela 3 — Síntese Comparativa Direta (GRASP × Busca Tabu)

| Instância | Ótimo | Melhor GRASP (Gap) | Melhor TS (Gap) | Gap Médio GRASP | Gap Médio TS | Tempo GRASP (s) | Tempo TS (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 39 | 39 (0,00%) | 39 (0,00%) | **0,00%** | **0,00%** | 0,0024 | **0,0007** |
| `ftv33` | 1286 | 1286 (0,00%) | 1286 (0,00%) | **0,29%** | 1,95% | **0,2420** | 0,5215 |
| `ftv35` | 1473 | 1473 (0,00%) | 1473 (0,00%) | 0,67% | **0,47%** | **0,5889** | 0,7038 |
| `ftv38` | 1530 | 1530 (0,00%) | 1530 (0,00%) | **0,58%** | 0,87% | **0,7098** | 0,9422 |
| `p43` | 5620 | **5620 (0,00%)** | 5621 (0,02%) | **0,01%** | 0,11% | **0,9449** | 1,1946 |
| `ftv44` | 1613 | 1613 (0,00%) | 1613 (0,00%) | **1,47%** | 2,28% | **1,0733** | 1,2063 |
| `ftv47` | 1776 | 1776 (0,00%) | 1776 (0,00%) | **0,19%** | 0,84% | **1,0912** | 1,1374 |
| `ry48p` | 14422 | 14422 (0,00%) | 14422 (0,00%) | **0,98%** | 1,16% | 1,4504 | **1,3861** |
| `ft53` | 6905 | 6915 (0,14%) | **6909 (0,06%)** | **1,10%** | 2,01% | 2,9386 | **1,7195** |
| `ftv55` | 1608 | 1608 (0,00%) | 1608 (0,00%) | **1,46%** | 2,43% | 2,0571 | **1,8844** |
| `ftv64` | 1839 | 1850 (0,60%) | 1850 (0,60%) | **1,50%** | 1,99% | 3,0264 | **1,8248** |
| `ft70` | 38673 | 38721 (0,12%) | **38673 (0,00%)** | 0,68% | **0,48%** | 5,6273 | **2,1873** |
| `ftv70` | 1950 | 1968 (0,92%) | **1959 (0,46%)** | **1,81%** | 3,38% | 3,7991 | **1,9803** |
| `kro124p` | 36230 | **36456 (0,62%)** | 36787 (1,54%) | **2,20%** | 3,92% | 4,0959 | **2,3615** |
| `ftv170` | 2755 | **2831 (2,76%)** | 2872 (4,25%) | **7,41%** | 8,58% | 7,0652 | **2,3751** |
| `rbg323` | 1326 | **1333 (0,53%)** | 1347 (1,58%) | **1,12%** | 2,63% | 17,7262 | **3,5784** |
| `rbg358` | 1163 | **1173 (0,86%)** | 1184 (1,81%) | **1,57%** | 3,00% | 21,0088 | **4,3170** |
| `rbg403` | 2465 | **2466 (0,04%)** | 2468 (0,12%) | **0,15%** | 0,40% | 18,7104 | **4,8367** |
| `rbg443` | 2720 | **2720 (0,00%)** | 2725 (0,18%) | **0,13%** | 0,42% | 22,0676 | **5,1511** |
| **MÉDIA GERAL** | — | **Gap 0,35%** | **Gap 0,56%** | **1,23%** | **1,94%** | 6,0119 | **2,0689** |

---

## 6. Análise Comparativa Crítica

1. **Qualidade das Soluções e Proximidade do Ótimo:**
   - O **GRASP** alcançou **Gap médio do melhor de 0,35%** e **Gap médio geral de 1,23%** nas 30 seeds, atingindo o **ótimo global exato (0,00%) em 10 das 19 instâncias**, incluindo a maior instância da coleção (`rbg443`, $n = 443$, custo `2720`) e a notoriamente difícil `p43` (`5620`, com desvio padrão de apenas `0,48`).
   - A **Busca Tabu (TS)** obteve **Gap médio do melhor de 0,56%** e **Gap médio geral de 1,94%**, alcançando o **ótimo global exato em 9 das 19 instâncias** e **superando o GRASP** em instâncias fortemente assimétricas de médio porte como `ft70` (atingindo o ótimo exato `38673`, além de média inferior `38858,83` vs. `38934,23`), `ft53` (`6909` vs. `6915`), `ftv70` (`1959` vs. `1968`) e na média de `ftv35` (`1479,97` vs. `1482,90`).

2. **Estabilidade (Desvio Padrão):**
   - O **GRASP** exibiu desvios padrões consistentemente menores em quase todas as instâncias (ex.: `p43`: `0,48` vs. `5,25`; `rbg443`: `2,03` vs. `5,20`; `kro124p`: `286,77` vs. `448,84`), reflexo da natureza *multi-start* que reinicia a busca a partir de múltiplas soluções diversificadas por seed.
   - Na **Busca Tabu**, a maior dispersão decorre da dependência da trajetória única a partir da cidade inicial sorteada pela seed, compensada pela capacidade de atravessar vales de piora local (o que explica suas vitórias no melhor custo em `ft53`, `ft70` e `ftv70`).

3. **Compromisso Qualidade × Tempo Computacional (*Trade-off*):**
   - A **Busca Tabu** foi em média **2,9× mais rápida** que o GRASP (`2,07 s` contra `6,01 s` por execução), chegando a ser **4,3× mais rápida** nas grandes instâncias `rbg323`–`rbg443` (`~4–5 s` contra `~18–22 s`), mantendo gaps inferiores a **0,20%** em `rbg403` e `rbg443`.
   - Em cenários de tomada de decisão com orçamento de tempo restrito (tempo real ou grande volume de cenários), a **Busca Tabu** mostra excelente eficiência; quando a prioridade é máxima qualidade média e baixa variabilidade, o **GRASP com VND direcionado** apresenta vantagem estatística clara.

4. **Instância mais desafiadora (`ftv170`):**
   - Ambas as estratégias registraram seus maiores gaps na instância `ftv170` ($n = 171$: GRASP `2,76%` melhor / `7,41%` médio; TS `4,25%` melhor / `8,58%` médio), devido à forte presença de arcos assimétricos de penalidade (`100000000`) combinada a múltiplos subciclos locais de baixo custo, onde técnicas híbridas (como *Path Relinking* no GRASP ou *Lin–Kernighan* direcionado) constituem extensões naturais para trabalhos futuros.

---

## 7. Estrutura do Repositório

```text
grasp_ts/
├── README.md                           # Documentação acadêmica completa e resultados
├── assets/                             # Identidade visual institucional (UFCI/RJ e PPGES)
│   ├── logo-ufcirj.png                 # Logo oficial da UFCI/RJ
│   └── logo-ppges.png                  # Logo oficial do PPGES
├── grasp_tsplib.py                     # Implementação completa da meta-heurística GRASP
├── tabu_search_tsplib.py               # Implementação completa da meta-heurística Busca Tabu (TS)
├── ALL_atsp.tar                        # Pacote original oficial de instâncias ATSP (TSPLIB 95)
├── Documentation.pdf                   # Documentação oficial da TSPLIB 95 (Gerhard Reinelt)
├── instancias_atsp/                    # 19 arquivos .atsp descompactados prontos para execução
│   ├── br17.atsp
│   ├── ft53.atsp
│   ├── ...
│   └── ry48p.atsp
├── resultados_grasp.csv                # Estatísticas das 30 seeds do GRASP por instância
├── resultados_ts.csv                   # Estatísticas das 30 seeds da Busca Tabu por instância
├── resultados_comparativo_grasp_ts.csv # Tabela comparativa unificada GRASP × TS
└── .gitignore
```

---

## 8. Como Executar o Código (Guia Prático)

### Pré-requisitos
- **Python 3.10 ou superior** (não é necessária a instalação de nenhuma biblioteca externa — apenas a biblioteca padrão do Python é utilizada).

### Passo 1 — Clonar o repositório
```bash
git clone https://github.com/lincon-ac/grasp_ts.git
cd grasp_ts
```

### Passo 2 — Executar o experimento completo (19 instâncias × 30 seeds)

Para reproduzir integralmente as tabelas do relatório (usando processamento paralelo com `--workers 6`; ajuste o número de *workers* conforme os núcleos da sua máquina ou use `--workers 1` para execução sequencial):

```bash
# Estratégia 1: GRASP (gera tabela no terminal + arquivo CSV)
python grasp_tsplib.py --pasta instancias_atsp --seeds 30 --workers 6 --csv resultados_grasp.csv

# Estratégia 2: Busca Tabu / TS (gera tabela no terminal + arquivo CSV)
python tabu_search_tsplib.py --pasta instancias_atsp --seeds 30 --workers 6 --csv resultados_ts.csv
```

### Passo 3 — Executar uma única instância (para demonstração rápida ou depuração)

```bash
# Exemplo com GRASP na instância p43 (seed 1, 50 iterações, alfa = 0.25)
python grasp_tsplib.py instancias_atsp/p43.atsp --iter 50 --alfa 0.25 --seed 1

# Exemplo com Busca Tabu na instância ft70 (seed 1, 350 iterações)
python tabu_search_tsplib.py instancias_atsp/ft70.atsp --iter 350 --seed 1
```

### Parâmetros de Linha de Comando Disponíveis

| Script | Parâmetro | Descrição | Padrão |
| :--- | :--- | :--- | :--- |
| Ambos | `arquivo` | Caminho de uma instância `.atsp` (ou `.atsp.gz`) única | Opcional |
| Ambos | `--pasta` | Pasta contendo arquivos `.atsp` para bateria em lote | — |
| Ambos | `--seeds` | Quantidade de sementes independentes (`1..seeds`) | `30` |
| Ambos | `--iter` | Número de iterações por execução | Automático por $n$ |
| Ambos | `--workers` | Número de processos paralelos no modo `--pasta` | `1` |
| Ambos | `--csv` | Caminho do arquivo CSV para salvar as métricas | Opcional |
| `grasp_tsplib.py` | `--alfa` | Parâmetro $\alpha \in [0, 1]$ de controle da RCL | `0.25` |
| `tabu_search_tsplib.py` | `--tenure` | Tempo base de permanência na Lista Tabu | Automático por $n$ |

---

## 9. Referências

- **REINELT, G.** *TSPLIB 95*. Institut für Angewandte Mathematik, Universität Heidelberg, 1995. Disponível em: <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/>.

---

<p align="center">
  <img src="assets/logo-ufcirj.png" alt="UFCI/RJ" height="42" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/logo-ppges.png" alt="PPGES" height="42" />
</p>
<p align="center">
  <sub><strong>PPGES – Programa de Pós-Graduação em Energia e Sociedade (UFCI/RJ)</strong><br />
  Estratégias Computacionais para Tomada de Decisão • Avaliação 2 • Grupo 2</sub>
</p>
