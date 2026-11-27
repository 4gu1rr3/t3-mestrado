# Tarefas

Lista do que falta fazer. Marcar `[x]` ao concluir e registrar em
[timeline.md](timeline.md). A especificação de cada item está no
[README](../README.md).

## 0. Infraestrutura

- [x] README (especificação), `CLAUDE.md` e `docs/`.
- [x] Esqueleto de `src/`, `scripts/`, `Makefile` e `.gitignore`.
- [ ] Transcrever a rubrica do Moodle em `docs/enunciado.md`.
- [ ] Confirmar com o professor a leitura de "np 4, 8 e 16 threads".
- [x] Fashion-MNIST em `data/fashion-mnist/` (local), convertido dos arquivos
      oficiais da Zalando (`*-ubyte.gz`) para CSV com o rótulo no fim.
- [x] Dataset no Atlantica (`~/T4-PPGrad/data/fashion-mnist`, enviado com
      `rsync`; não havia cópia do T2 lá). `md5sum` igual ao local.
- [x] Conferir as classes da validação: as 10.000 últimas linhas têm de 955 a
      1.050 exemplos por classe (equilibradas).
- [x] Ambiente local com MPI (`mpicc` e `mpirun` já instalados).

## 1. Código comum

- [x] `sgd_base`: `ler_parametros` com todas as flags do README.
- [x] `sgd_base`: gerador aleatório (splitmix64), normal (Box-Muller), embaralhamento.
- [x] `sgd_base`: `bloco_inicio` / `bloco_tam` e escrita do `--csv`.
- [x] `sgd_base`: `Amostrador` (minibatches), `calcular_epocas` e
      `criterio_parada`, compartilhados pela serial e pelo gossip.
- [x] `dataset`: trazido do T2; leitura de `train.csv` e `test.csv` conferida.
- [x] `sgd_modelo`: criação, inicialização He com semente.
- [x] `sgd_modelo`: `passo_sgd` (forward, softmax, backprop, atualização), com
      OpenMP por neurônio.
- [x] `sgd_modelo`: `avaliar` (acertos e perda; perda somada em série).
- [x] `sgd_modelo`: `salvar_pesos` (`--saida`).
- [x] Teste numérico do gradiente (diferenças finitas) num modelo pequeno
      (`make teste`).
- [x] Conferir o `passo_sgd` compilado com `-fopenmp` e T > 1 (só dá para
      comparar bit a bit quando o `sgd_gossip` existir).

## 2. Versões

- [x] `sgd_serial.c`.
- [x] `sgd_gossip.c`:
  - [x] leitura na raiz e distribuição das fatias de treino e validação com
        `MPI_Send` / `MPI_Recv` (`TAG_DADOS`);
  - [x] fase 1;
  - [x] fase 2 (avaliação, `Allreduce` SUM e MAX, critério de parada);
  - [x] fase 3 gossip (P = 1, P = 2 e P ≥ 3) e cálculo da divergência;
  - [x] fase 3 `--troca global`;
  - [x] média global final e avaliação no teste;
  - [x] `MPI_Init_thread` com `MPI_THREAD_FUNNELED` no híbrido.
- [x] `sgd_tempos`: `MPI_Gather` dos tempos e `--perfil`.
- [x] Medir à parte o tempo dos `MPI_Allreduce` da fase 2 (`t_allreduce`,
      parte do `t_verifica`). O `Allreduce` da `--troca global` não foi
      separado: lá o `t_troca` já é quase só ele.

## 3. Validação

- [x] `scripts/validar.sh` com os casos do README.
- [x] Calibrar `--lr`, `--alvo` e `--eps` (a serial deve chegar ao alvo em poucas
      épocas; o gossip com P = 64 também, dentro de `--max-epocas`). Primeira
      sondagem da serial (alvo 0,85, b = 512): `lr` 0,05 → 15,6 épocas; 0,1 →
      8,9; 0,2 → 5,0. Padrão provisório agora é 0,1. A escolha final sai da
      etapa `calibra` no Atlantica (P = 64 com `lr` 0,05, 0,1 e 0,2, e a grade
      de `b` × `k`). **Feito:** `lr 0,1`, `alvo 0,80`, `eps 0,02`,
      `max_epocas 30` (README, "Como os padrões foram escolhidos").
- [x] Escolher um `(b, k)` único para a escalabilidade com a etapa `calibra`
      (pelo tempo até o alvo nas 4 configurações de 4 nós). `b` múltiplo de 192
      (P = 24 e 48); candidato natural `b = 576`. **Feito:** `b = 576`, `k = 2`
      (padrões do código).
- [x] Montar a etapa de escalabilidade: híbrido N × 8 e N × 16, MPI puro 8N e
      16N, com N = 1 a 4 nós. Etapa `escala` (`roda tipo@N`), coluna `nos` no
      CSV. Rodar com `scripts/submete.sh escala serial`.
- [x] **`--eps` com P grande:** no gossip a divergência não cai a zero; ela
      estabiliza (passos locais afastam as cópias, a troca aproxima). Com
      `lr 0.2` ficou em ~0,005 com P = 4 e oscilou em torno de 0,01 com P = 8.
      Num anel de 64 a mistura é bem mais lenta, então com `eps = 0,01` o P = 64
      pode nunca parar por convergência. Medir o patamar com P = 32 e 64 antes
      de fixar o `eps`. **Medido** (`curvas`): ~0,011 com P = 32, ~0,016 com
      P = 64; `eps = 0,02`.
- [x] **Fase 2 avalia as cópias antes da média** (global leva 7,3 épocas
      contra 4,9 da serial). Decidido: manter e explicar na análise; README
      corrigido.
- [x] Rever `-v`: na serial com `v = 10` e `b = 576`, a avaliação toma ~60% do
      tempo (300 de 508 ms por rodada no Atlantica) e pesa no speedup.
      **Decidido (a):** `v = 10` e a análise reporta speedup total e só do
      treino (`t_local + t_troca`).

## 4. Experimentos (Atlantica)

- [x] Etapa `teste` (job 46110): afinidade das threads ok (4×8 uma thread por
      núcleo físico); processos por nó conferidos no `perfil.csv` da `calibra`
      (8 ou 16 por nó no MPI, 1 por nó no híbrido).
- [x] Etapa `calibra` (job 46111, 52 min): resultados em `resultados/calibra/`.
- [x] `--estratificar`: fatias do treino com as classes repartidas igualmente
      (P = 1 continua idêntico à serial; casos novos no `validar.sh`).
- [x] Avaliação da validação levada para a fase 1 (computação local) e
      paralelizada por exemplo no híbrido; `t_avalia` separado do `t_verifica`.
- [x] Etapa `curvas` (job 46115): serial, MPI 32/64 com e sem `--estratificar`
      e híbrido 4×8/4×16, `b = 576`, `k` 1 e 2, 20 épocas com `--debug`. Usar as
      curvas de `acc` e `div` para escolher `alvo`/`eps` (e `max_epocas` 30) e
      medir o híbrido com o `avaliar` paralelo.
- [x] Decidir o critério de parada para P = 32/64: opção (i), `alvo 0,80`,
      `eps 0,02`, `max_epocas 30`, com `k = 2` (todas as configurações param
      antes de 10 épocas nas curvas). Híbrido com `avaliar` paralelo medido.
- [x] Etapa `escala` + `serial` (job 46118, 30 min, atlantica07–10): 85
      execuções, todas convergiram. Resultados em `resultados/escala_serial/`.
- [ ] Repetições com a mesma semente dão as mesmas rodadas (desvio só no
      tempo). Para a variação do algoritmo (épocas até o alvo com P = 2, 3, 4
      não monótonas), rodar a `escala` com algumas sementes (`--semente`).
- [ ] Etapa `comparacao`.
- [ ] Etapa `parametros`.
- [ ] Descobrir a rede entre os nós (Gigabit, 10G, InfiniBand).
      Medido: atlantica03–06 com comunicação ~4× mais lenta que atlantica07–10
      (mesmo cálculo). Experimentos fixados em `atlantica[07-10]` (`NOS`).

## 5. Análise e entrega

- [x] `scripts/analise.py`: speedup (total, treino e por rodada), tempo por
      fase, balanceamento, épocas até o alvo, HT, razão troca/cálculo por `b` e
      `k` (calibra) e curvas. Saída em `resultados/analise/` (resumo.txt, CSVs,
      5 gráficos em PDF e PNG).
- [ ] `relatorio/relatorio.tex` (modelo do T3): página de análise + código.
- [ ] PDF final.
