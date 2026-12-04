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
  <a href="#2-o-problema-atsp-e-as-instâncias">Problema (ATSP)</a> •
  <a href="#3-como-cada-estratégia-foi-implementada-guia-didático">Guia Didático</a> •
  <a href="#roteiro-simples-para-apresentação-5-passos">Roteiro de Apresentação</a> •
  <a href="#5-resultados-experimentais-30-seeds-por-instância">Resultados</a> •
  <a href="#6-análise-comparativa-crítica">Análise</a> •
  <a href="#8-como-executar-o-código">Como Executar</a> •
  <a href="#9-referências">Referências</a>
</p>

---

## 1. Resumo e Objetivo

Este trabalho implementa e compara duas meta-heurísticas clássicas para resolver o **Problema do Caixeiro Viajante Assimétrico (ATSP)** sobre **todas as 19 instâncias oficiais** da biblioteca **TSPLIB 95** (`ALL_atsp.tar`):

- **`grasp.py`** — **GRASP** (*Greedy Randomized Adaptive Search Procedure* — Procedimento de Busca Gulosa, Aleatorizada e Adaptativa).
- **`tabu_search.py`** — **TS** (*Tabu Search* — Busca Tabu).

Cada algoritmo foi separado em um arquivo Python independente, enxuto e organizado em **5 etapas numeradas (`ETAPA 1` a `ETAPA 5`)** para facilitar tanto a reprodução experimental (**30 seeds por instância = 1.140 execuções totais**) quanto a apresentação didática do código em sala.

---

## 2. O Problema (ATSP) e as Instâncias

No **ATSP**, dado um grafo direcionado completo $G = (V, A)$ com $n$ cidades e matriz de custos $D = [c_{ij}]$ assimétrica ($c_{ij} \neq c_{ji}$), busca-se o ciclo hamiltoniano direcionado de menor custo total:

$$\min \; Z = \sum_{i=1}^{n} \sum_{\substack{j=1 \\ j \neq i}}^{n} c_{ij}\, x_{ij}$$

sujeito a exatamente um arco de saída por cidade ($\sum_{j \neq i} x_{ij} = 1$), um arco de entrada por cidade ($\sum_{i \neq j} x_{ij} = 1$), eliminação de subciclos e $x_{ij} \in \{0, 1\}$.

### Por que o ATSP exige operadores específicos?

Todas as 19 instâncias de `ALL_atsp.tar` (de $n = 17$ em `br17` até $n = 443$ em `rbg443`) estão no formato `FULL_MATRIX` (`Documentation.pdf`, Seção 3.3). Três características orientaram o desenho dos códigos:

1. **Evitar inversão de subcaminhos:** no ATSP, o movimento `2-opt` tradicional inverte a direção de todos os arcos de um segmento, o que frequentemente destrói a solução. Por isso, ambos os algoritmos usam apenas movimentos **preservadores de orientação** com cálculo de variação de custo ($\Delta$) em **$O(1)$**:
   - **`Or-opt`:** realoca 1 ou 2 nós mantendo sua direção (`a -> [b..c] -> d` e `u -> v` $\Rightarrow$ `a -> d` e `u -> [b..c] -> v`);
   - **`Swap`:** troca a posição de 2 nós;
   - **`3-opt` Direcionado:** corta 3 arcos `(a,b), (c,d), (e,f)` e religa como `(a,d), (e,b), (c,f)`, trocando dois blocos sem inverter nenhum arco.
2. **Proteção contra arcos proibidos:** instâncias como `ftv*`, `ft*`, `kro124p` e `ry48p` contêm pesos artificiais muito altos (`9999999` / `10^8`); o código filtra esses valores antes de montar a RCL.
3. **Listas de candidatos (`cand_out` / `cand_in`):** pré-ordenar os vizinhos mais baratos de cada cidade torna a busca rápida mesmo para $n = 443$.

---

## 3. Como Cada Estratégia Foi Implementada (Guia Didático)

A tabela abaixo funciona como um **mapa direto para explicar os códigos na apresentação**:

| Etapa no Código | `grasp.py` (GRASP) | `tabu_search.py` (Busca Tabu / TS) |
| :--- | :--- | :--- |
| **ETAPA 1** | `ler_instancia_atsp` + `custo_ciclo` — lê a matriz $n \times n$ do arquivo `.atsp` | `ler_instancia_atsp` + `custo_ciclo` — lê a matriz $n \times n$ do arquivo `.atsp` |
| **ETAPA 2** | `preparar_candidatos` — pré-ordena vizinhos de saída e entrada | `preparar_candidatos` + `solucao_inicial_gulosa` — gera rota inicial dependente da `seed` |
| **ETAPA 3** | `construcao_rcl` — **Fase 1:** constrói rota gulosa aleatorizada com **RCL** ($\alpha$) | `perturbar_double_bridge` — diversificação em 4 segmentos sem inverter arcos |
| **ETAPA 4** | `busca_local` (`_or_opt`, `_swap`, `_3opt_direcionado`) — **Fase 2:** refina até ótimo local | `executar_busca_tabu` — vizinhanças + **Lista Tabu** + **Aspiração** + **Diversificação** |
| **ETAPA 5** | `executar_grasp` + `rodar_experimento` — laço *multi-start* e coleta das 30 seeds | `rodar_experimento` — coleta das 30 seeds, métricas estatísticas e CSV |

---

### 3.1 GRASP (`grasp.py`) — Ideia em 3 Passos

O **GRASP** é uma meta-heurística ***multi-start*** (várias partidas independentes dentro de cada execução). Em cada iteração:

1. **Construção Gulosa Aleatorizada (`construcao_rcl`):**
   - Parte de uma cidade sorteada e, a cada passo, avalia os melhores vizinhos não visitados (`c_min` a `c_max`).
   - Monta a **Lista Restrita de Candidatos (RCL)** com o parâmetro $\alpha \in [0, 1]$:
     $$\text{limiar} = c_{\min} + \alpha \cdot (c_{\max} - c_{\min}), \qquad \text{RCL} = \{v \mid c(v) \le \text{limiar}\}$$
   - Sorteia um nó da RCL ($\alpha = 0$ equivale ao Vizinho Mais Próximo puramente guloso; valores intermediários equilibram qualidade e diversidade).
2. **Busca Local Direcionada (`busca_local`):**
   - Aplica sequencialmente **`Or-opt(1)` $\to$ `Or-opt(2)` $\to$ `Swap` $\to$ `3-opt` Direcionado** até não existir movimento de melhora (ótimo local).
3. **Atualização Global (`executar_grasp`):**
   - Guarda a melhor rota encontrada ao longo de `max_iter` iterações (`45` para $n \le 80$, `25` para $80 < n \le 200$ e `15` para $n > 200$, com $\alpha = 0{,}25$).

---

### 3.2 Busca Tabu (`tabu_search.py`) — Ideia em 4 Pilares

Diferente do GRASP, a **Busca Tabu (TS)** parte de **uma solução inicial** (`solucao_inicial_gulosa`) e percorre uma **trajetória contínua** de `max_iter` iterações (`320` para $n \le 80$, `260` para $80 < n \le 200$ e `180` para $n > 200$) guiada por 4 mecanismos explícitos em `executar_busca_tabu`:

1. **Aceitação de piora controlada:** em cada iteração, explora `Or-opt(1)`, `Swap` (e `3-opt` direcionado quando não há ganho estrito) e escolhe o **melhor vizinho admissível**, mesmo que piore momentaneamente o custo ($\Delta > 0$) — é isso que permite sair de ótimos locais.
2. **Lista Tabu (Memória de Curto Prazo):** os arcos direcionados removidos no movimento aplicado ficam **proibidos de retornar** por `tenure` iterações (sorteado dinamicamente em $[0{,}75\,\bar{t},\; 1{,}25\,\bar{t}]$), impedindo a busca de voltar imediatamente ao estado anterior (ciclagem).
3. **Critério de Aspiração:** se um movimento estiver marcado como tabu, mas gerar um custo estritamente menor que o **melhor custo global já encontrado** (`custo_atual + delta < melhor_custo`), a restrição tabu é ignorada e o movimento é aceito.
4. **Diversificação (Memória de Longo Prazo):** se a busca ficar `limite_estagnacao` iterações sem melhorar o melhor global, aplica um **Double-Bridge Direcionado** (`perturbar_double_bridge`) a partir da melhor solução conhecida, limpa a lista tabu e explora uma nova região do espaço de busca.

---

### Roteiro Simples para Apresentação (5 passos)

Para apresentar o trabalho em sala de forma clara e objetiva (~8 a 10 minutos):

1. **Contextualizar o ATSP (1 min):** explicar que as distâncias são assimétricas ($c_{ij} \neq c_{ji}$), mostrar que todas as 19 instâncias vêm de `ALL_atsp.tar` (TSPLIB 95, até 443 cidades) e justificar por que movimentos que preservam a direção dos arcos (`Or-opt`, `Swap` e `3-opt` direcionado) substituem o `2-opt` clássico.
2. **Explicar o GRASP abrindo `grasp.py` (2 min):** mostrar o fluxo em 3 funções: `construcao_rcl` (parâmetro $\alpha$ e formação da RCL), `busca_local` (refinamento direcionado) e `executar_grasp` (laço *multi-start* que guarda o melhor global).
3. **Explicar a Busca Tabu abrindo `tabu_search.py` (2 min):** mostrar em `executar_busca_tabu` a diferença fundamental em relação ao GRASP (trajetória única com aceitação de piora $\Delta > 0$), apontando os 4 blocos comentados: vizinhanças, **Lista Tabu** de arcos (`tenure`), **Critério de Aspiração** e **Diversificação** (`perturbar_double_bridge`).
4. **Demonstração ao vivo no terminal (1 min):** executar os dois comandos rápidos da [Seção 8](#8-como-executar-o-código) (`p43.atsp` e `rbg443.atsp`), que rodam em menos de 4 segundos e exibem custo, ótimo e gap na hora.
5. **Comparar os resultados das 30 seeds e concluir (2 min):** usar a [Tabela 3](#tabela-3--síntese-comparativa-direta-grasp--busca-tabu) para destacar o *trade-off* encontrado — **GRASP** foi mais consistente (**Gap médio 1,51%** e menor desvio padrão), enquanto a **Busca Tabu** foi **3,6× mais rápida** (**1,35 s** vs. **4,84 s**) e obteve melhor solução em 5 instâncias, chegando a **0,04% do ótimo** na maior instância (`rbg443`).

---

## 4. Protocolo Experimental

- **Instâncias avaliadas:** todas as **19 instâncias** de `ALL_atsp.tar`.
- **Replicações:** **30 execuções independentes** (`seed = 1, 2, ..., 30`) por método e por instância (**1.140 execuções totais**).
- **Métricas coletadas por método e por instância:**
  - **Melhor:** $f_{\min} = \min_{s=1..30} f_s$
  - **Média ($\bar{f}$) e Desvio Padrão ($\sigma_f$):** média e desvio padrão amostral das 30 soluções
  - **Gap (%):** $\frac{f_{\min} - f^*}{f^*} \times 100$ (em relação ao ótimo oficial $f^*$ da Tabela 2 de `Documentation.pdf`)
  - **Gap Médio (%):** $\frac{\bar{f} - f^*}{f^*} \times 100$
  - **Tempo Médio (s) e Desvio Padrão do Tempo (s):** medidos individualmente por seed via `time.perf_counter()`

---

## 5. Resultados Experimentais (30 Seeds por Instância)

Os resultados completos também estão exportados em CSV na raiz do repositório (`resultados_grasp.csv`, `resultados_ts.csv` e `resultados_comparativo_grasp_ts.csv`).

### Tabela 1 — Resultados do GRASP (`grasp.py` — 30 seeds por instância)

| Instância | $n$ | Ótimo ($f^*$) | Melhor | Média | Desv. Padrão | Gap (%) | Gap Médio (%) | Tempo Médio (s) | Desv. Tempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 17 | 39 | **39** | 39,00 | 0,00 | **0,00** | 0,00 | 0,0021 | 0,0005 |
| `ftv33` | 34 | 1286 | **1286** | 1299,23 | 17,73 | **0,00** | 1,03 | 0,3430 | 0,1592 |
| `ftv35` | 36 | 1473 | **1473** | 1480,43 | 7,37 | **0,00** | 0,50 | 0,4938 | 0,1239 |
| `ftv38` | 39 | 1530 | **1530** | 1541,57 | 11,76 | **0,00** | 0,76 | 0,6036 | 0,1383 |
| `p43` | 43 | 5620 | **5620** | 5621,17 | 0,75 | **0,00** | 0,02 | 0,8583 | 0,1684 |
| `ftv44` | 45 | 1613 | 1623 | 1640,73 | 13,15 | 0,62 | 1,72 | 0,9480 | 0,0583 |
| `ftv47` | 48 | 1776 | **1776** | 1779,37 | 5,51 | **0,00** | 0,19 | 0,8187 | 0,4693 |
| `ry48p` | 48 | 14422 | **14422** | 14552,00 | 69,45 | **0,00** | 0,90 | 1,5807 | 0,1778 |
| `ft53` | 53 | 6905 | 6909 | 6993,07 | 43,11 | 0,06 | 1,28 | 2,2167 | 0,1010 |
| `ftv55` | 56 | 1608 | **1608** | 1628,87 | 15,00 | **0,00** | 1,30 | 1,5435 | 0,3425 |
| `ftv64` | 65 | 1839 | 1842 | 1863,57 | 9,34 | 0,16 | 1,34 | 2,3790 | 0,0908 |
| `ft70` | 70 | 38673 | 38741 | 38905,27 | 90,68 | 0,18 | 0,60 | 4,6186 | 0,2859 |
| `ftv70` | 71 | 1950 | 1963 | 1979,77 | 11,88 | 0,67 | 1,53 | 3,2401 | 0,1478 |
| `kro124p` | 100 | 36230 | 36433 | 37205,77 | 446,39 | 0,56 | 2,69 | 3,4008 | 0,1813 |
| `ftv170` | 171 | 2755 | 2906 | 3016,53 | 57,13 | 5,48 | 9,49 | 5,7641 | 0,3302 |
| `rbg323` | 323 | 1326 | 1347 | 1355,10 | 3,37 | 1,58 | 2,19 | 11,2392 | 0,3275 |
| `rbg358` | 358 | 1163 | 1188 | 1192,60 | 3,10 | 2,15 | 2,55 | 13,8147 | 0,6955 |
| `rbg403` | 403 | 2465 | 2468 | 2471,87 | 1,74 | 0,12 | 0,28 | 17,1824 | 0,7104 |
| `rbg443` | 443 | 2720 | 2723 | 2726,63 | 2,40 | 0,11 | 0,24 | 20,9623 | 1,2466 |
| **MÉDIA GERAL** | — | — | — | — | — | **0,62** | **1,51** | **4,8426** | — |

---

### Tabela 2 — Resultados da Busca Tabu (`tabu_search.py` — 30 seeds por instância)

| Instância | $n$ | Ótimo ($f^*$) | Melhor | Média | Desv. Padrão | Gap (%) | Gap Médio (%) | Tempo Médio (s) | Desv. Tempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 17 | 39 | **39** | 39,00 | 0,00 | **0,00** | 0,00 | 0,0009 | 0,0008 |
| `ftv33` | 34 | 1286 | **1286** | 1314,13 | 28,85 | **0,00** | 2,19 | 0,3573 | 0,1955 |
| `ftv35` | 36 | 1473 | **1473** | 1480,60 | 11,37 | **0,00** | 0,52 | 0,5254 | 0,1915 |
| `ftv38` | 39 | 1530 | 1532 | 1551,20 | 13,07 | 0,13 | 1,39 | 0,6870 | 0,0543 |
| `p43` | 43 | 5620 | **5620** | 5625,60 | 4,61 | **0,00** | 0,10 | 0,8993 | 0,1332 |
| `ftv44` | 45 | 1613 | **1613** | 1648,50 | 19,58 | **0,00** | 2,20 | 0,9166 | 0,1130 |
| `ftv47` | 48 | 1776 | **1776** | 1788,50 | 13,87 | **0,00** | 0,70 | 0,9099 | 0,2187 |
| `ry48p` | 48 | 14422 | 14429 | 14588,70 | 83,59 | 0,05 | 1,16 | 0,9603 | 0,0753 |
| `ft53` | 53 | 6905 | 6909 | 7087,20 | 135,25 | 0,06 | 2,64 | 1,1842 | 0,0742 |
| `ftv55` | 56 | 1608 | **1608** | 1644,67 | 30,68 | **0,00** | 2,28 | 1,3278 | 0,2009 |
| `ftv64` | 65 | 1839 | 1850 | 1888,80 | 25,74 | 0,60 | 2,71 | 1,1909 | 0,0856 |
| `ft70` | 70 | 38673 | 38719 | 38877,37 | 104,71 | 0,12 | 0,53 | 1,3778 | 0,1019 |
| `ftv70` | 71 | 1950 | 1957 | 2025,07 | 30,75 | 0,36 | 3,85 | 1,2677 | 0,0887 |
| `kro124p` | 100 | 36230 | 36560 | 37456,07 | 414,49 | 0,91 | 3,38 | 1,3316 | 0,1498 |
| `ftv170` | 171 | 2755 | 2885 | 3002,60 | 90,53 | 4,72 | 8,99 | 1,5064 | 0,0746 |
| `rbg323` | 323 | 1326 | 1360 | 1371,67 | 8,35 | 2,56 | 3,44 | 2,3680 | 0,1122 |
| `rbg358` | 358 | 1163 | 1196 | 1211,80 | 8,79 | 2,84 | 4,20 | 2,8038 | 0,2112 |
| `rbg403` | 403 | 2465 | 2471 | 2478,70 | 5,83 | 0,24 | 0,56 | 2,9695 | 0,1436 |
| `rbg443` | 443 | 2720 | 2721 | 2736,00 | 5,35 | 0,04 | 0,59 | 3,1526 | 0,1295 |
| **MÉDIA GERAL** | — | — | — | — | — | **0,66** | **2,18** | **1,3546** | — |

---

### Tabela 3 — Síntese Comparativa Direta (GRASP × Busca Tabu)

| Instância | Ótimo | Melhor GRASP (Gap) | Melhor TS (Gap) | Gap Médio GRASP | Gap Médio TS | Tempo GRASP (s) | Tempo TS (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `br17` | 39 | 39 (0,00%) | 39 (0,00%) | **0,00%** | **0,00%** | 0,0021 | **0,0009** |
| `ftv33` | 1286 | 1286 (0,00%) | 1286 (0,00%) | **1,03%** | 2,19% | **0,3430** | 0,3573 |
| `ftv35` | 1473 | 1473 (0,00%) | 1473 (0,00%) | **0,50%** | 0,52% | **0,4938** | 0,5254 |
| `ftv38` | 1530 | **1530 (0,00%)** | 1532 (0,13%) | **0,76%** | 1,39% | **0,6036** | 0,6870 |
| `p43` | 5620 | 5620 (0,00%) | 5620 (0,00%) | **0,02%** | 0,10% | **0,8583** | 0,8993 |
| `ftv44` | 1613 | 1623 (0,62%) | **1613 (0,00%)** | **1,72%** | 2,20% | 0,9480 | **0,9166** |
| `ftv47` | 1776 | 1776 (0,00%) | 1776 (0,00%) | **0,19%** | 0,70% | **0,8187** | 0,9099 |
| `ry48p` | 14422 | **14422 (0,00%)** | 14429 (0,05%) | **0,90%** | 1,16% | 1,5807 | **0,9603** |
| `ft53` | 6905 | 6909 (0,06%) | 6909 (0,06%) | **1,28%** | 2,64% | 2,2167 | **1,1842** |
| `ftv55` | 1608 | 1608 (0,00%) | 1608 (0,00%) | **1,30%** | 2,28% | 1,5435 | **1,3278** |
| `ftv64` | 1839 | **1842 (0,16%)** | 1850 (0,60%) | **1,34%** | 2,71% | 2,3790 | **1,1909** |
| `ft70` | 38673 | 38741 (0,18%) | **38719 (0,12%)** | 0,60% | **0,53%** | 4,6186 | **1,3778** |
| `ftv70` | 1950 | 1963 (0,67%) | **1957 (0,36%)** | **1,53%** | 3,85% | 3,2401 | **1,2677** |
| `kro124p` | 36230 | **36433 (0,56%)** | 36560 (0,91%) | **2,69%** | 3,38% | 3,4008 | **1,3316** |
| `ftv170` | 2755 | 2906 (5,48%) | **2885 (4,72%)** | 9,49% | **8,99%** | 5,7641 | **1,5064** |
| `rbg323` | 1326 | **1347 (1,58%)** | 1360 (2,56%) | **2,19%** | 3,44% | 11,2392 | **2,3680** |
| `rbg358` | 1163 | **1188 (2,15%)** | 1196 (2,84%) | **2,55%** | 4,20% | 13,8147 | **2,8038** |
| `rbg403` | 2465 | **2468 (0,12%)** | 2471 (0,24%) | **0,28%** | 0,56% | 17,1824 | **2,9695** |
| `rbg443` | 2720 | 2723 (0,11%) | **2721 (0,04%)** | **0,24%** | 0,59% | 20,9623 | **3,1526** |
| **MÉDIA GERAL** | — | **Gap 0,62%** | **Gap 0,66%** | **1,51%** | **2,18%** | 4,8426 | **1,3546** |

---

## 6. Análise Comparativa Crítica

<p align="center">
  <img src="assets/infografico-grasp-vs-ts.jpg" alt="Infográfico comparativo GRASP vs. Busca Tabu no ATSP" width="440" />
</p>

1. **Qualidade e Consistência (Estabilidade entre Seeds):**
   - O **GRASP** alcançou **Gap médio de 1,51%** (contra **2,18%** da Busca Tabu), **Gap médio do melhor de 0,62%** e **menor desvio padrão** em quase todas as instâncias (ex.: `p43`: `0,75` vs. `4,61`; `rbg443`: `2,40` vs. `5,35`). Isso decorre do caráter *multi-start*, que testa dezenas de bacias de atração distintas por seed.
2. **Velocidade e Capacidade de Escape de Ótimos Locais:**
   - A **Busca Tabu (TS)** foi em média **3,6× mais rápida** que o GRASP (**1,35 s** vs. **4,84 s** por execução), chegando a ser **6,6× mais rápida** na maior instância (`rbg443`: `3,15 s` vs. `20,96 s`).
   - Mesmo muito mais rápida, a Busca Tabu **superou o GRASP no melhor custo** em **5 instâncias desafiadoras**: `ftv44` (atingindo o ótimo exato `1613`), `ft70` (`38719`, com menor média também), `ftv70` (`1957`), `ftv170` (`2885`, menor melhor e menor média) e `rbg443` (`2721`, apenas 1 unidade acima do ótimo global `2720` — gap de `0,04%`).
3. **Conclusão para Tomada de Decisão:**
   - **GRASP** é preferível quando se prioriza **alta consistência média e baixa variabilidade** entre execuções.
   - **Busca Tabu (TS)** oferece excelente relação **qualidade × tempo**, sendo especialmente competitiva em problemas grandes ou cenários com restrição severa de tempo computacional.

---

## 7. Estrutura do Repositório

```text
grasp_ts/
├── README.md                           # Documentação acadêmica, roteiro didático e resultados
├── grasp.py                            # Estratégia 1: Algoritmo GRASP (sucinto e comentado)
├── tabu_search.py                      # Estratégia 2: Algoritmo Busca Tabu / TS (sucinto e comentado)
├── assets/                             # Identidade visual institucional e infográfico comparativo
│   ├── logo-ufcirj.png                 # Logo oficial da UFCI/RJ
│   ├── logo-ppges.png                  # Logo oficial do PPGES
│   └── infografico-grasp-vs-ts.jpg     # Síntese visual GRASP vs. Busca Tabu no ATSP
├── ALL_atsp.tar                        # Pacote original oficial de instâncias ATSP (TSPLIB 95)
├── Documentation.pdf                   # Documentação oficial da TSPLIB 95 (Gerhard Reinelt)
├── instancias_atsp/                    # 19 arquivos .atsp descompactados prontos para uso
├── resultados_grasp.csv                # Estatísticas das 30 seeds do GRASP por instância
├── resultados_ts.csv                   # Estatísticas das 30 seeds da Busca Tabu por instância
├── resultados_comparativo_grasp_ts.csv # Tabela comparativa unificada GRASP × TS
└── .gitignore
```

---

## 8. Como Executar o Código

### Pré-requisitos
- **Python 3.10 ou superior** (zero dependências externas — usa apenas a biblioteca padrão).

### 1) Clonar o repositório
```bash
git clone https://github.com/lincon-ac/grasp_ts.git
cd grasp_ts
```

### 2) Execução rápida de uma instância (ideal para demonstração ao vivo na apresentação)
```bash
# GRASP em p43 (seed 1)
python grasp.py instancias_atsp/p43.atsp --seed 1

# Busca Tabu em rbg443 (seed 1)
python tabu_search.py instancias_atsp/rbg443.atsp --seed 1
```

### 3) Reproduzir o experimento completo (19 instâncias × 30 seeds)
```bash
# Estratégia 1: GRASP
python grasp.py --pasta instancias_atsp --seeds 30 --workers 6 --csv resultados_grasp.csv

# Estratégia 2: Busca Tabu (TS)
python tabu_search.py --pasta instancias_atsp --seeds 30 --workers 6 --csv resultados_ts.csv
```

### Parâmetros Disponíveis

| Parâmetro | Arquivo | Descrição | Padrão |
| :--- | :--- | :--- | :--- |
| `arquivo` | Ambos | Caminho de um arquivo `.atsp` (ou `.atsp.gz`) individual | Opcional |
| `--pasta` | Ambos | Pasta com arquivos `.atsp` para bateria completa | — |
| `--seeds` | Ambos | Quantidade de seeds independentes (`1..seeds`) | `30` |
| `--iter` | Ambos | Número de iterações por execução | Automático por $n$ |
| `--workers` | Ambos | Processos paralelos no modo `--pasta` (`1` = sequencial) | `1` |
| `--csv` | Ambos | Caminho do arquivo CSV de saída | Opcional |
| `--alfa` | `grasp.py` | Parâmetro $\alpha \in [0, 1]$ da Lista Restrita de Candidatos (RCL) | `0.25` |
| `--tenure` | `tabu_search.py` | Tempo base de permanência na Lista Tabu | Automático por $n$ |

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
