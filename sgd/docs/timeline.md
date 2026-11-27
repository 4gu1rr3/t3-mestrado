# Timeline

Registro do que já foi feito, do mais antigo para o mais recente. Ao concluir
algo de [tasks.md](tasks.md), adicionar uma entrada aqui com data e resumo.

## 2026-11-17

- **Repositório criado** (`Initial commit`): `.gitignore` padrão de C e `LICENSE`.
- **Enunciado** (TP4, fases paralelas com MPI e MPI + OpenMP) transcrito em
  `docs/enunciado.md`.
- **Decisão: tema de ML, sem usar o exemplo do professor.**
  - Descartados: K-means e KNN (só comunicação coletiva, sem troca entre
    vizinhos); Jacobi/Laplace e Game of Life (fora de ML).
- **Decisão: SGD descentralizado por gossip (D-PSGD, Lian et al. 2017).**
  - **Alternativa considerada:** SGD síncrono com ring-allreduce feito à mão. Dá
    pesos iguais aos da serial, mas a fase 3 vira uma soma exata e não "troca em
    busca de convergência", e a implementação tem mais índices para errar.
  - **Por que o gossip:** a fase 3 é literalmente a busca de consenso com os
    vizinhos; são dois `MPI_Sendrecv` e uma média; o volume enviado é o mesmo
    do ring-allreduce (~2× o modelo), com menos mensagens.
  - **Linha de base:** `--troca global` (`MPI_Allreduce` dos pesos) no mesmo código.
- **Decisão: Fashion-MNIST e MLP 784 → 256 → 10**, reaproveitando o leitor de
  CSV do T2 do mestrado.
- **Decisão: minibatch global `b` dividido entre os P processos**, para todas as
  configurações consumirem os mesmos exemplos por passo.
- **Decisão: OpenMP por neurônio, não por exemplo**, sem redução entre threads.
  Assim o híbrido dá os mesmos pesos que o MPI puro com o mesmo P.
- **Organização** igual à do T3 (`../T3-PPGrad`): README como especificação,
  `CLAUDE.md`, `docs/`, `scripts/submete.sh` + `experimentos.sbatch` por etapas.
- **Esqueleto** de `src/` (stubs que compilam), `Makefile` e `scripts/`.

## 2026-11-19

- **Código comum implementado** (`sgd_base`, `sgd_modelo`):
  - `ler_parametros` com todas as flags e validação dos valores;
  - Box-Muller (só o cosseno: cada normal consome sempre duas uniformes) e
    Fisher-Yates;
  - **`Amostrador`**, `calcular_epocas` e `criterio_parada` no `sgd_base`, para
    a serial e o gossip com P = 1 usarem exatamente a mesma lógica.
  - **Decisão: a sobra da fatia é descartada.** Quando não cabem mais `b/P`
    índices, a sobra fica de fora e a fatia é reembaralhada.
  - `passo_sgd` com OpenMP por neurônio: um laço paralelo para o forward da
    camada escondida e outro para todo o backprop de cada neurônio `j` (coluna
    `j` de `W2`, `delta_esc`, linha `j` de `W1` e `b1[j]`).
  - **Produto escalar com 8 acumuladores em ordem fixa.** Sem `-ffast-math`, o
    gcc não vetoriza uma soma de floats; os acumuladores independentes deixam
    vetorizar sem que o resultado dependa das threads.
- **Teste do gradiente** (`src/teste_gradiente.c`, `make teste`): diferenças
  finitas centrais em H = 6, com 4 exemplos. Maior erro de 1·10⁻⁵ nos 4.780
  pesos.
  - A primeira tentativa falhou num neurônio com z₁ = 0,0005, na quina da ReLU.
    O teste agora sorteia os dados de novo até todo |z₁| > 2h.
- **`sgd_serial` implementada.** Com os padrões (lr 0,05, b 512, alvo 0,85):
  1.521 rodadas, 15,6 épocas, 46 s, acurácia de 0,851 na validação e 0,844 no
  teste. Duas execuções dão pesos idênticos. A verificação a cada 10 rodadas
  toma 42% do tempo. Com lr 0,2: 5 épocas, 14 s.
- **Dataset local:** convertido dos arquivos oficiais da Zalando para CSV com o
  rótulo no fim. O `train.csv` tem 133 MB, como o do T2.
- `Makefile`: `-Wno-unknown-pragmas` (sem `-fopenmp` os pragmas são ignorados
  de propósito) e alvo `teste`.
- **Decisão: distribuição dos dados com `MPI_Send` / `MPI_Recv` em vez de
  `MPI_Scatterv`.** A raiz envia 4 mensagens a cada processo (pixels e rótulos
  do treino e da validação, `TAG_DADOS`) e copia a própria fatia.
  - O `Scatterv` deixaria o código mais curto. O grupo preferiu a comunicação
    ponto a ponto explícita.
  - Como a distribuição fica fora do `tempo_total`, a escolha não muda as
    medições.
- **Distribuição dos dados no `sgd_gossip`** (no próprio `main`): a raiz lê os
  CSVs e envia a cada processo as 4 mensagens `TAG_DADOS` (`uint8`); a própria
  fatia ela converte direto do dataset. Os outros recebem tudo e só depois
  convertem, para não segurar os envios aos seguintes. A raiz guarda o teste.
  - `alocar`: `malloc` que chama `MPI_Abort`, porque os outros processos
    estariam presos num `MPI_Recv` ou numa coletiva.
  - `t_distribui` vai até um `MPI_Barrier`, com todos os processos prontos.
  - Conferida com P = 1, 2, 3, 4, 5 e 7: a soma dos pixels e rótulos de todas
    as fatias, ponderada pela posição global, é igual em todos os P. Dataset
    ausente aborta todos os processos com a mensagem da raiz.
- **Fase 2 no `sgd_gossip`** (`verificar`): avaliação na fatia da validação,
  `MPI_Allreduce(SUM)` de `{acertos, soma_perda}` (numa mensagem, em `double`)
  e `MPI_Allreduce(MAX)` da divergência; parada pelo mesmo `criterio_parada` da
  serial, com `calcular_epocas(rodada + 1)`.
  - **Correção do esqueleto:** o `verificar` não recebia a rodada, então o
    `--max-epocas` nunca dispararia e um treino sem convergência não pararia.
  - A decisão depende só de valores exatos (soma de inteiros e máximo), então
    todos os processos saem do laço na mesma rodada.
  - O modelo agora é criado e iniciado no `main` (o `avaliar` precisa dele).
  - Conferida sem a fase 1 (modelo parado): acurácia inicial de 0,0856 e perda
    de 2,4991 iguais com P = 1, 2, 3, 4, 7 e no híbrido (P = 4, T = 2);
    `--alvo 0` para na rodada 0 com `convergiu = 1`; `--max-epocas 1` para em
    101 rodadas (1,03 época) com `convergiu = 0`.
- **Decisão: OpenMP só na fase 1** (`passo_sgd`). A avaliação da fase 2 voltou
  a ser serial (sem o vetor de perdas por exemplo; soma direta, na mesma
  ordem) e a média da fase 3 será serial.
  - Consequência para a análise: no híbrido, `t_verifica` e `t_troca` não
    ganham com as threads; cada um dos 4 processos avalia 2.500 exemplos com
    uma thread só.
  - Conferido: a serial com `--max-epocas 3` dá pesos idênticos (`cmp`) aos da
    versão anterior; `make teste` continua passando; o híbrido (P = 4, T = 2)
    dá a mesma acurácia inicial do MPI puro.
- **Fase 3 `--troca global`** (`trocar_global`): `MPI_Allreduce(SUM)` dos pesos
  (`MPI_IN_PLACE`) e divisão por P, em série. Depois dela as cópias são iguais,
  então a divergência fica 0 e não é calculada.
  - Conferida com P = 1, 2, 3, 4, 7 e 8, com pesos diferentes em cada processo:
    todas as cópias terminam idênticas (mesmo hash dos bits) e o maior erro em
    relação à média calculada em `double` é de 5·10⁻⁸ (arredondamento de `float`).
- **Fase 1 no `sgd_gossip`**: `trabalho_criar(b/P)`, `Amostrador` da fatia com
  semente `semente + 1 + rank` e `k` chamadas de `passo_sgd` por rodada. Aborta
  se `b/P` for maior que a fatia (o `Amostrador` exige).
  - **P = 1 × serial:** com `--lr 0.2`, os dois param em 491 rodadas (5,03
    épocas, acurácia 0,8520) e os pesos finais são idênticos (`cmp`).
  - **Híbrido × MPI puro, P = 4:** com T = 1, 2 e 4, os pesos dos 4 processos
    são idênticos aos do MPI puro depois de 1 época (sem a fase 3, cada processo
    treina sozinho; isso confere o OpenMP do `passo_sgd`).
- **Fase 3 gossip** (`trocar_gossip`): `MPI_Sendrecv` para a direita e depois
  para a esquerda (`TAG_PESOS`); P = 2 faz uma troca só e média de dois; P = 1
  não troca. Média e divergência (`‖w − média‖ / ‖média‖`, com o `w` de antes)
  no mesmo laço, em série. Buffers dos vizinhos alocados no `main`.
  - **Teste da troca** (pesos diferentes e conhecidos em cada processo, P = 2,
    3, 4, 5 e 8): todo peso sai exatamente igual a `(esq + meu + dir) / 3`, a
    divergência bate com a calculada à parte e a soma dos modelos se conserva
    (diferença na 9ª casa, arredondamento de `float`).
  - **Treino** (`--lr 0.2`, alvo 0,85, eps 0,01): P = 4 convergiu em 731
    rodadas (7,5 épocas), P = 8 em 871 (8,9 épocas); a serial leva 5,0.
  - **Invariantes com a troca ligada:** híbrido P = 4 com T = 1 e 2 dá pesos
    idênticos ao MPI puro; P = 1 continua idêntico à serial.
  - **Observação:** a divergência estabiliza em vez de cair (≈ 0,005 com P = 4,
    oscilando perto de 0,01 com P = 8). Ver a tarefa do `--eps` com P grande.
- **Final do `sgd_gossip`:** média global das cópias com o próprio
  `trocar_global` (fora do `tempo_total`), avaliação no teste na raiz,
  `--saida`, linha do `--csv` e resumo no lugar do print de "esqueleto". O
  `main` devolve erro se a gravação falhar.
  - **P = 1 × serial** com o binário real (`--saida` e `cmp`): pesos idênticos,
    491 rodadas, acurácia de teste 0,8453 nos dois.
  - **Híbrido T = 2 × MPI puro, P = 4:** modelo final idêntico.
  - **P = 4, `lr 0.2`:** gossip em 731 rodadas (7,5 épocas, teste 0,8516) e
    global em 711 (7,3 épocas, teste 0,8524). A global levar mais épocas que a
    serial (5,0) foi registrado em `tasks.md`.
- **Decisão: o critério de parada avalia as cópias, antes da média.** Com
  `--troca global`, P = 4 e `lr 0.2`, a global levou 7,3 épocas contra 4,9 da
  serial (média de 3 sementes), embora com `k = 1` seja o SGD síncrono. Causa:
  a fase 2 vem entre o passo local (com `b/P` exemplos, mais ruidoso) e a
  média, então avalia cópias piores que o modelo médio. Uma variante de teste
  que avaliava o modelo médio levou 5,1 épocas, confirmando.
  - **Alternativas descartadas:** avaliar o modelo médio só na global (um
    `Allreduce` extra por verificação, e os critérios de gossip e global
    deixariam de ser comparáveis) e trocar a ordem para 1, 3, 2 (foge do
    enunciado).
  - README corrigido: fase 2 ("o que é avaliado"), variante global e a tabela
    de validação (a divergência do gossip estabiliza em vez de cair a zero).
- **Checagem do `MPI_THREAD_FUNNELED`** no híbrido: aborta se o `MPI_Init_thread`
  conceder um nível menor. Com isso o `sgd_gossip.c` fica completo.
- **`sgd_tempos` implementado** (`juntar_tempos`): dois `MPI_Gather` na raiz,
  dos `TemposProcesso` (`MPI_BYTE`) e dos nomes dos nós
  (`MPI_Get_processor_name`); médias de `t_local`, `t_verifica` e `t_troca` no
  CSV e uma linha por processo no `--perfil` (cabeçalho se o arquivo for novo).
  - Conferido com MPI puro (P = 4, gossip) e híbrido (P = 3, T = 2, global): as
    médias do CSV batem com as do perfil, e a soma das três fases é igual ao
    `tempo_total` (5,230 × 5,231 s; 2,741 × 2,741 s), ou seja, nada do laço fica
    fora da medição.
  - Primeira leitura (local, P = 4, 2 épocas): a verificação (2,6 s) já passa
    do cálculo (2,2 s), reforçando a tarefa de rever o `-v`.

## 2026-11-20

- **`t_allreduce`:** tempo só dos dois `MPI_Allreduce` da fase 2, medido dentro
  do `verificar` e somado em `TemposProcesso`. É uma parte do `t_verifica` (que
  não mudou, então a soma das fases continua igual ao `tempo_total`). Coluna
  nova `t_allreduce_med` no CSV (depois de `t_verifica_med`; a serial grava 0)
  e `t_allreduce` no `--perfil`; README atualizado.
  - Inclui a espera pelo processo mais lento na avaliação, não só a
    comunicação: com fatias desiguais ou um núcleo disputado, aparece aqui.
  - Conferido localmente com P = 2, 4, 8 e híbrido (P = 4, T = 2): colunas
    alinhadas, `t_allreduce ≤ t_verifica` em todos os processos e soma das
    fases igual ao `tempo_total`. Com P = 8 no notebook (8 núcleos) o
    `t_allreduce` sobe para ~1 s em 2 épocas, efeito da disputa de núcleos;
    os números de desempenho só valem no Atlantica.
- **Decisão: escalabilidade de 1 a 4 nós** em vez de só os pontos de 4 nós:
  híbrido N × 8 e N × 16 (1 processo por nó), MPI puro 8N e 16N (com HT), para
  N = 1 a 4. Em cada N as versões usam o mesmo hardware. Consequência: `b` tem
  de ser múltiplo de 192 (P = 24 e 48); `b = 512` não serve.
- **Decisão: calibrar `b`, `k` e `lr` antes, no próprio Atlantica** (etapa
  `calibra`), escolhendo **um** `(b, k)` para toda a grade, e não o melhor de
  cada configuração (senão a curva misturaria o efeito dos nós com o do
  algoritmo). Uma repetição basta (rodadas até o alvo são determinísticas).
  - `experimentos.sbatch`: etapa `calibra` com P = 64 e `lr` ∈ {0,05; 0,1; 0,2}
    (`b = 576`), depois a grade `b` ∈ {384, 576, 768, 1152} × `k` ∈ {1, 2, 4, 8}
    nas 4 configurações de 4 nós, com `--max-epocas 20`; `(b, k)` no laço de
    fora, para um job cortado deixar combinações completas. Simulada com um
    `srun` falso: 67 execuções, todos os `b` divisíveis por P.
- **`lr` padrão 0,1** (era 0,05): metade do tempo de treino, sem o risco de
  divergência do 0,2 com P = 64. Provisório até a `calibra`.
- **`scripts/validar.sh` completo:** conta as falhas pela coluna `convergiu`
  (achada pelo nome) e usa `--bind-to none` no híbrido. Passa com 0 falhas em
  34 s; com um alvo inalcançável devolve código 1. Corrigido um `tee
  /dev/stderr` que, com a saída num arquivo, truncava o log e apagava os casos
  1 e 2. `validar.sh` e `submete.sh` ficaram executáveis.
- Projeto e dataset enviados ao Atlantica (`~/T4-PPGrad`); `md5sum` dos CSV
  igual ao local. O `rsync` do README tinha `--exclude 'sgd_*'`, que excluía
  também os fontes `src/sgd_*.c`; os excludes agora são ancorados na raiz.
  Compila sem warnings no Atlantica. Submetidos `teste` (job 46110) e
  `calibra` (job 46111, `afterok` do 46110).
- Etapas `teste` (53 s) e `calibra` (52 min) rodadas no Atlantica; dados em
  `resultados/calibra/`. Achados: (1) nenhuma execução MPI 32/64 converge em
  20 épocas — acc de validação das cópias 0,81–0,85 e divergência 0,9–2,5e-2,
  acima do `eps` 0,01; o híbrido (P = 4) converge em 8–17 épocas; (2) no
  híbrido a fase 2 (`avaliar` serial em 2.500 exemplos) leva ~750 ms por
  verificação, ~80% do tempo; (3) HT não acelera (4×16 ≈ 4×8, MPI 64 ≈ MPI
  32); (4) a troca gossip custa ~8 ms (2 × 800 KB), compatível com Gigabit.
- Decisão: para o MPI puro atingir o critério, estratificar o treino, afrouxar
  `alvo`/`eps` com base nas curvas de `acc` e `div` e manter `max_epocas` como
  garantia; o híbrido segue parando pelo critério (fases paralelas).
- `--estratificar` (só MPI): a raiz ordena o treino por classe (estável) e
  reparte em rodízio; cada fatia mantém a ordem do CSV e o tamanho de
  `bloco_tam`. P = 32: 9,9% a 10,1% por classe (antes 7,9% a 12,2%). Conferido:
  todos os 50.000 exemplos distribuídos uma vez (P = 1, 7, 32) e P = 1
  estratificado idêntico à serial. Coluna `estratificado` no fim do CSV;
  `validar.sh` com dois casos novos, 0 falhas.
- Decisão: a avaliação da validação passa da fase 2 para a fase 1, por ser
  computação local; a fase 2 fica só com os `Allreduce` e o critério. O OpenMP
  continua "só na fase 1", agora no `passo_sgd` (por neurônio) e no `avaliar`
  (por exemplo: acerto e perda de cada exemplo num vetor, somados em série
  depois, sem `reduction`). Motivo: na `calibra` a avaliação serial era ~80% do
  tempo do híbrido. Novo tempo `t_avalia` (CSV `t_avalia_med`, perfil
  `t_avalia`); `t_verifica` agora é só o `Allreduce` e o critério. O formato do
  CSV mudou: `resultados/calibra/tempos.csv` fica com o cabeçalho antigo.
  Conferido: acurácia e perda a cada verificação idênticas com T = 1, 4 e 8 e
  no MPI puro; `validar.sh` com 0 falhas e os mesmos números de antes; as fases
  somam o `tempo_total`.
- Etapa `curvas` criada (`experimentos.sbatch`, `submete.sh`; variáveis
  `CUR_B`, `CUR_K`, `CUR_MAX_EPOCAS`): 13 execuções com `--alvo 1 --debug`.
  Submetida no Atlantica (job 46115).
- Etapa `curvas` (job 46115, 30 min, nós atlantica03–06). Achados:
  (1) `--estratificar` não muda nada: acc e div iguais dentro do ruído;
  (2) a divergência fica em platô desde a época 2: ~0,011 com P = 32, ~0,016
  com P = 64, ~0,003 no híbrido P = 4; (3) a acurácia das cópias cresce devagar
  com P grande (época 10: serial 0,85, P = 32 0,81, P = 64 0,79), mas o teste
  depois da média final fica em 0,85–0,86 para todos; (4) o híbrido com o
  `avaliar` paralelo caiu de ~91 para ~26 ms por rodada (`t_avalia` 75 → 10 ms),
  no nível do MPI 32.
- Rede heterogênea: a troca da `curvas` levou 3–4× mais que na `calibra`. A
  etapa `teste` fixada em cada grupo (jobs 46116 e 46117) confirmou:
  atlantica03–06 com troca ~27–34 ms e `Allreduce` ~8–14 ms por rodada, contra
  ~8 ms e ~1 ms nos atlantica07–10; o cálculo é igual. `submete.sh` passa a
  fixar os nós (`NOS`, padrão `atlantica[07-10]`, `sbatch -w`). Os tempos da
  `curvas` valem pelas curvas, não pela comunicação.
- Decisão (opção i): critério afrouxado e `k = 2`. Novos padrões no código e no
  README: `b = 576`, `k = 2`, `alvo = 0,80`, `eps = 0,02`, `max_epocas = 30`
  (`lr` 0,1 confirmado). Com eles, nas curvas, todas as configurações param
  antes de 10 épocas (serial 2,2; híbrido 2,3; MPI 32 6,0; MPI 64 9,2). Tempo
  até 0,80 com `k = 1` nos atlantica07–10: serial 97 s, híbrido 4×8 5,2 s, MPI
  32 12,1 s, MPI 64 22,2 s. `validar.sh` continua com 0 falhas.
- Decisão sobre o `-v` (opção a): fica em 10; a análise reporta o speedup total
  e o só do treino (`t_local + t_troca`), porque a avaliação é ~40–60% do tempo
  da serial e paraleliza quase sem custo.
- Etapa `escala` montada: N = 1 a 4 nós, híbrido N × 8 / N × 16 e MPI 8N / 16N,
  gossip, 5 repetições intercaladas; `roda` agora aceita `tipo@N` (`mpi8n`,
  `mpi16n`, `hib8`, `hib16`; `mpi32`/`mpi64` continuam valendo). Nova coluna
  `nos` no CSV (hosts distintos contados na raiz). `submete.sh`: `escala` 2 h,
  `serial` 1 h; rodar `escala serial` num job só. Simulado com `srun` falso: 80
  execuções da `escala` com os `srun` certos.
- Etapas `escala` e `serial` (job 46118, 30 min, atlantica07–10, 85 execuções,
  todas convergiram). Serial: 67,8 s até o alvo (2,10 épocas; 37,9 s de treino,
  29,9 s de avaliação). Híbrido 4×8: 3,47 s (speedup 19,5, eficiência 0,61 em
  32 núcleos); 4×16: 3,38 s (20,0). MPI 32: 8,36 s (8,1); MPI 64: 12,8 s (5,3).
  Com 1 nó, o híbrido (P = 1, só OpenMP) dá 7,3× com 8 threads (eficiência
  0,91). O tempo por rodada é praticamente igual entre híbrido e MPI com o
  mesmo N (~32–34 ms com 4 nós); a diferença vem das épocas até o alvo, que
  crescem com P no MPI (3,0 com P = 8 até 9,2 com P = 64). HT ganha ~3% no
  híbrido e piora o MPI (dobra P). As 5 repetições têm as mesmas rodadas
  (mesma semente); as épocas do híbrido com P = 2 e 3 (3,0 e 3,5) acima de
  P = 4 (2,3) pedem mais sementes.
- `scripts/analise.py` (pandas + matplotlib em `.venv`): lê `escala_serial`,
  `curvas` (log do `--debug`) e `calibra`; gera `resumo.txt` (respostas às
  perguntas do `problema.md`), `escala.csv`, `fases.csv`, `balanceamento.csv`,
  `razao_kb.csv` e os gráficos `tempo_alvo`, `speedup`, `epocas`, `fases` e
  `curvas`. Decompõe o speedup total em speedup por rodada (mesmo trabalho:
  ~22–23× com 32 núcleos em todas as configurações) × razão de rodadas
  (0,90 no híbrido 4×N, 0,35 no MPI 32, 0,23 no MPI 64).
