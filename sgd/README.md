# T4 — SGD descentralizado (gossip) com MPI no modelo de fases paralelas

> **No trabalho do mestrado** esta é a aplicação **pesada em comunicação**. O código,
> os scripts, os `docs/` e os `resultados/` vieram do TP4 da graduação
> (`T4-PPGrad`) sem alterações. O que muda no mestrado está em
> [../docs/tasks.md](../docs/tasks.md).

Trabalho TP4 da disciplina de Programação Paralela (graduação, PUCRS). Treino de
uma rede neural (MLP) no **Fashion-MNIST** com **SGD descentralizado por gossip**
(D-PSGD, Lian et al., NeurIPS 2017), em **C + MPI** (Open MPI) e em **MPI +
OpenMP**, organizado no modelo de **fases paralelas** do enunciado
([docs/enunciado.md](docs/enunciado.md)).

Cada processo treina **a sua cópia do modelo** em 1/P dos dados. Os processos
formam um **anel** e, a cada rodada, fazem a média dos pesos com os dois vizinhos,
até todas as cópias convergirem para um modelo que atinge a acurácia-alvo.

São três programas, de dois fontes:

| Programa | Fonte | Compilação | Papel |
|---|---|---|---|
| `sgd_serial` | `src/sgd_serial.c` | `gcc` | SGD sequencial no dataset inteiro: referência e base do speedup |
| `sgd_gossip` | `src/sgd_gossip.c` | `mpicc` | **MPI puro**: 1 thread por processo |
| `sgd_gossip_omp` | `src/sgd_gossip.c` | `mpicc -fopenmp` | **Híbrido** MPI + OpenMP: T threads por processo |

O MPI puro e o híbrido são **o mesmo código**. Sem `-fopenmp` os `#pragma omp`
são ignorados, então a única diferença entre eles é o OpenMP, o que deixa a
comparação limpa.

## Problema e dados

**Fashion-MNIST** (Xiao et al., 2017): imagens 28×28 de roupas, 10 classes, em CSV
no diretório de `--data` (padrão `./data/fashion-mnist`). É o mesmo dataset e o
mesmo leitor (`src/dataset.c`) do T2 do mestrado.

| Conjunto | Origem | Amostras | Uso |
|---|---|---|---|
| treino | `train.csv`, linhas 0 a 49.999 | 50.000 | SGD; dividido em P fatias |
| validação | `train.csv`, linhas 50.000 a 59.999 | 10.000 | critério de parada (fase 2); dividido em P fatias |
| teste | `test.csv` | 10.000 | acurácia final do modelo médio, só na raiz, fora do tempo |

- **Formato:** uma linha de cabeçalho; depois uma imagem por linha, com `p0..p783`
  (0–255) e o rótulo (0–9) na **última** coluna.
- **Normalização:** `pixel / 255.0f`, em `float`.
- **Fora do git:** a pasta `data/` está no `.gitignore`. No Atlantica, apontar
  `--data` para a cópia do T2 (ou criar um link simbólico).

## Modelo

MLP com uma camada escondida: **784 → H → 10**, ReLU na camada escondida, softmax
na saída e **entropia cruzada** como perda. Com `H = 256` são
784·256 + 256 + 256·10 + 10 = **203.530 pesos** (≈ 800 KB em `float`).

- **Pesos num vetor só:** `W1`, `b1`, `W2` e `b2` ficam contíguos em um único
  `float *pesos`. A troca com os vizinhos manda esse vetor inteiro numa
  mensagem.
- **Inicialização:** He (normal com desvio `sqrt(2/entradas)`), vieses em 0, a
  partir de `--semente`. **Todos os processos geram os mesmos pesos iniciais**,
  sem comunicação.
- **Passo de SGD:** forward no minibatch, backpropagation e
  `w ← w − lr · gradiente médio do minibatch`.

## Algoritmo: D-PSGD (gossip) em fases paralelas

### Divisão do trabalho (1/P)

- **Leitura:** só a raiz lê os CSVs e distribui as fatias com **`MPI_Send` /
  `MPI_Recv`** (em `uint8`; cada processo converte a sua para `float`). Fatias
  em bloco: os `n % P` primeiros processos recebem uma amostra a mais.
  - A raiz percorre os processos 1..P−1 e envia a cada um 4 mensagens (`TAG_DADOS`):
    pixels e rótulos do treino, depois pixels e rótulos da validação. A própria
    fatia ela converte direto do dataset, sem mensagem. Cada processo calcula o
    tamanho da sua fatia com `bloco_tam`, então não é preciso mandar os tamanhos.
  - Os outros processos recebem as 4 mensagens e só depois convertem para
    `float`, para não atrasar os envios da raiz aos processos seguintes.
  - A raiz guarda também o conjunto de teste inteiro, para a avaliação final.
  - Se a leitura falhar na raiz, ela chama `MPI_Abort`, porque os outros estão
    bloqueados no `MPI_Recv`.
  - **`--estratificar`** (só o treino): as fatias em bloco têm as classes
    desequilibradas quando P cresce (com P = 64, de 6,9% a 13,7% por classe
    numa fatia de ~781 exemplos), o que afasta mais os gradientes locais. Com a
    opção, a raiz põe os exemplos em ordem de classe (estável) e os reparte em
    rodízio, o j-ésimo para o processo j % P; cada fatia mantém a ordem do CSV.
    O processo q recebe os mesmos `bloco_tam` exemplos, e de cada classe
    n_c / P ou n_c / P + 1 (com P = 32, 9,9% a 10,1%). Com P = 1 a fatia é o
    treino inteiro na ordem original, então P = 1 continua idêntico à serial.
    A validação continua em blocos (a fase 2 soma os acertos de todas as fatias).
  - Ponto a ponto em vez de `MPI_Scatterv` por escolha do grupo, para a
    distribuição aparecer explícita no código. Como ela fica fora do
    `tempo_total`, a escolha não muda as medições.
- **Minibatch global `b`:** cada processo usa `b / P` exemplos por passo
  (`b` precisa ser múltiplo de P). Assim, com qualquer P, um passo de todos os
  processos juntos consome `b` exemplos, como um passo da serial.
  - MPI puro com P = 64 e `b = 576`: 9 exemplos por processo;
  - híbrido com P = 4 e `b = 576`: 144 por processo (9 por thread com T = 16).
  - 576 é múltiplo de todos os P dos experimentos (4, 8, 16, 24, 32, 48, 64).
- **Amostragem:** cada processo embaralha a sua fatia (semente
  `--semente + 1 + rank`) e a percorre em sequência, `b / P` índices por passo.
  Quando não cabem mais `b / P`, a sobra é descartada e a fatia é
  reembaralhada (`Amostrador` em `sgd_base`, o mesmo na serial).
- **Rodada:** computação local (fase 1: k passos e, a cada `v` rodadas, a
  avaliação) + verificação coletiva (fase 2, a cada `v` rodadas) + troca (fase 3).
- **Época:** `rodada · k · b / 50.000`, igual para qualquer P.

### Anel

O vizinho da esquerda de `p` é `(p − 1 + P) % P` e o da direita é `(p + 1) % P`.

### Laço principal

```c
while (!terminou) {
    for (passo = 0; passo < k; passo++)          /* fase 1: local */
        passo_sgd(modelo, minha_fatia);
    if (rodada % v == 0)
        avaliar(modelo, minha_validacao);        /*   acertos, perda */
    if (rodada % v == 0)                         /* fase 2: coletiva */
        terminou = verifica(acertos, perda);     /*   MPI_Allreduce */
    if (!terminou)                               /* fase 3: vizinhos */
        media_com_vizinhos(modelo);              /*   2x MPI_Sendrecv */
    rodada++;
}
media_global(modelo);   /* MPI_Allreduce: um modelo unico, avaliado no teste */
```

### Fase 1: processamento local

Toda a computação local da rodada, sem comunicação. No híbrido, as threads
dividem o cálculo (ver "Versões").

1. `k` passos de SGD (`-k`, padrão 2; `k = 1` é o D-PSGD original) com minibatches
   de `b / P` exemplos da própria fatia;
2. a cada `v` rodadas, a avaliação do **seu modelo** na **sua fatia da
   validação** (10.000/P exemplos): acertos e soma da perda, entregues à fase 2.

A avaliação ficava na fase 2; foi trazida para a fase 1 porque é trabalho local
(nenhuma comunicação) e, assim, o OpenMP cobre toda a computação local. Cada
fase fica com um papel: calcular (1), decidir (2), trocar (3). O que roda e a
ordem não mudaram: a avaliação continua depois dos passos e antes do
`Allreduce`.

### Fase 2: verificação distribuída

A cada `v` rodadas (`-v`, padrão 10):

1. cada processo traz da fase 1 os acertos e a soma da perda do **seu modelo**
   na **sua fatia da validação**;
2. `MPI_Allreduce(SUM)` de `{acertos, soma_perda}`: dá a acurácia e a perda
   médias;
3. `MPI_Allreduce(MAX)` da **divergência** de cada processo, calculada na última
   troca (fase 3):

   ```
   divergencia_p = || w_p − media_vizinhos || / || media_vizinhos ||
   ```

   onde `media_vizinhos` é a média dos três modelos (esquerda, o próprio, direita);
4. **termina** se `acuracia >= --alvo` **e** `divergencia <= --eps` (convergiu),
   ou se passou de `--max-epocas` (não convergiu; marcado no CSV).

A avaliação fica a cada `v` rodadas porque custa mais que um passo de SGD (10.000/P
exemplos contra `b / P`). A divergência sai de graça na fase 3.

**O que é avaliado: as cópias, antes da troca.** Na ordem do enunciado (1, 2, 3),
a fase 2 vem logo depois do passo local, então cada processo avalia o seu modelo
depois de um passo feito com só `b / P` exemplos e antes da média da fase 3. Cada
cópia é o modelo médio mais um desvio aleatório, e por isso a acurácia medida
fica abaixo da do modelo médio entregue no fim. O critério é conservador: exige
que **as cópias**, que são os modelos que cada processo usa no D-PSGD, cheguem ao
alvo. Consequência: mais épocas até parar que a serial (ver `--troca global`).

### Fase 3: troca com os vizinhos (gossip)

1. `MPI_Sendrecv` dos pesos com a direita (envia) e a esquerda (recebe), e
   depois o contrário;
2. `w_p ← (w_esq + w_p + w_dir) / 3`;
3. calcula `divergencia_p` (usada na próxima fase 2).

**Casos especiais:**
- **P = 1:** não há troca. O programa fica **idêntico à serial** (ver "Validação").
- **P = 2:** os dois vizinhos são o mesmo processo. Uma troca só, com a média
  `(w_outro + w_p) / 2`.

**Variante `--troca global` (linha de base):** a fase 3 vira um
`MPI_Allreduce(SUM)` dos pesos, dividido por P. Com `k = 1` e todos partindo dos
mesmos pesos, isso é o **SGD síncrono** clássico (média dos gradientes). Serve
para medir o que o gossip ganha ou perde contra a soma exata. Só a fase 3 muda.

O modelo médio da global é o da serial com minibatch `b`, mas a fase 2 avalia as
cópias antes da média (ver fase 2), então ela **leva mais épocas que a serial**
para parar. Medido com P = 4, `lr 0.2` e 3 sementes: serial 4,9 épocas; global
7,3. Numa variante de teste que avaliava o modelo médio, a global levou 5,1,
confirmando a causa. Decisão do grupo: manter o critério nas cópias, igual para
gossip e global, e explicar na análise.

### Final

`MPI_Allreduce` dos pesos dividido por P gera o modelo médio, que a raiz avalia
no conjunto de teste (fora do tempo medido).

## Versões: MPI puro × híbrido

| | MPI puro (`sgd_gossip`) | Híbrido (`sgd_gossip_omp`) |
|---|---|---|
| Inicialização | `MPI_Init` | `MPI_Init_thread(MPI_THREAD_FUNNELED)` |
| Processos no Atlantica | 32 (8/nó) ou 64 (16/nó, HT) | 4 (1/nó) |
| Threads por processo | 1 | 8 ou 16 (`OMP_NUM_THREADS`) |
| Comunicação MPI | qualquer ponto | só fora das regiões paralelas (thread mestre) |

**Onde entra o OpenMP:** **só na fase 1** (a computação local), no `passo_sgd` e
no `avaliar` (`src/sgd_modelo.c`). A fase 2 (só `Allreduce` e o critério) e a
média da fase 3 rodam em série, também no híbrido.

- **Paralelismo por neurônio, não por exemplo:** o forward da camada escondida e
  o gradiente de `W1` são divididos por linha de `W1` (neurônio escondido): cada
  thread calcula todas as somas das suas linhas, para todos os exemplos do
  minibatch. Assim não existe redução entre threads.
- **Por que não por exemplo:** dividir os exemplos entre as threads exigiria um
  buffer de gradiente por thread e uma redução de T × 203 mil valores a cada passo,
  mais cara que o próprio cálculo com 8 exemplos por thread.
- **Também paralelos no passo:** a saída e o softmax (por exemplo) e a
  atualização dos pesos (por peso).
- **Avaliação, por exemplo:** cada thread avalia exemplos inteiros e grava o
  acerto e a perda de cada um num vetor; as somas são feitas depois, em série e
  na ordem dos exemplos. Sem `reduction`, então o resultado não depende de T.
  Medido na `calibra` (avaliação ainda em série): no híbrido 4×8, cada
  avaliação de 2.500 exemplos levava ~750 ms, ~80% do tempo da rodada.
- **Fora do OpenMP:** o critério (fase 2), a média dos vizinhos e a divergência
  (fase 3) e as chamadas MPI. A análise deve levar isso em conta: no híbrido,
  `t_verifica` e `t_troca` não ganham com as threads.

**Consequência (invariante):** nenhuma soma de ponto flutuante muda de ordem com o
número de threads. Logo, **o híbrido com P processos e T threads produz os mesmos
pesos, bit a bit, que o MPI puro com P processos**. É a principal verificação de
corretude do OpenMP.

## Parâmetros

| Flag | Significado | Padrão |
|---|---|---|
| `-H <int>` | neurônios da camada escondida | 256 |
| `-b <int>` | minibatch **global** (múltiplo de P) | 576 |
| `-k <int>` | passos locais por rodada | 2 |
| `-v <int>` | rodadas entre verificações (fase 2) | 10 |
| `--lr <float>` | taxa de aprendizado | 0.1 |
| `--alvo <float>` | acurácia de validação para parar | 0.80 |
| `--eps <float>` | divergência máxima para parar | 0.02 |
| `--max-epocas <int>` | teto de épocas | 30 |
| `--troca <gossip\|global>` | fase 3: média com vizinhos ou `Allreduce` | `gossip` |
| `--estratificar` | fatias do treino com as classes na mesma proporção | desligado |
| `--semente <int>` | semente da inicialização e do embaralhamento | 42 |
| `--data <dir>` | diretório do Fashion-MNIST | `./data/fashion-mnist` |
| `--csv <arq>` | anexa uma linha de resultados (cabeçalho se o arquivo for novo) | — |
| `--perfil <arq>` | (só MPI) anexa uma linha por processo | — |
| `--saida <arq>` | grava os pesos finais em binário (`float`) | — |
| `--debug` | imprime acurácia, perda e divergência a cada verificação | — |

`sgd_serial` aceita os mesmos parâmetros, menos `--troca`, `--estratificar` e `--perfil`.

**Como os padrões foram escolhidos** (etapas `calibra` e `curvas`, 20/11/2026):

- **`lr = 0,1`:** com P = 64, 0,05, 0,1 e 0,2 deram a mesma acurácia; `lr`
  menor só baixa a divergência, sem fazer convergir.
- **`b = 576`, `k = 2`:** 576 serve a todos os P; `k = 2` dá as mesmas curvas de
  acurácia que `k = 1` por época, com metade das trocas (cada época custa quase
  metade do tempo).
- **`alvo = 0,80`, `eps = 0,02`, `max_epocas = 30`:** a divergência do gossip em
  anel para num platô que cresce com P (~0,003 com P = 4, ~0,011 com P = 32,
  ~0,016 com P = 64), e a acurácia das cópias sobe devagar com P grande. Com o
  critério antigo (0,85 / 0,01) nenhuma execução MPI 32/64 parava. Com 0,80 /
  0,02 todas param antes de 10 épocas (serial 2,2; híbrido 2,3; MPI 32 6,0;
  MPI 64 9,2 com `k = 2`), e o `max_epocas` fica como garantia. As épocas a
  mais do MPI puro são o custo do gossip com muitas cópias e entram no tempo
  até o alvo. O modelo final (média das cópias) chega a 0,85–0,86 no teste em
  20 épocas com qualquer P.
- `--estratificar` foi testado e não mudou acurácia nem divergência; fica
  desligado.

## Validação

```bash
make teste            # gradiente da backpropagation x diferencas finitas
scripts/validar.sh
```

O `make teste` compara o gradiente de cada peso de um modelo pequeno (H = 6)
com as diferenças finitas centrais da perda. Os dados são sorteados longe da
quina da ReLU (|z₁| > 2h), onde a derivada não existe.

| Caso | Esperado |
|---|---|
| `sgd_gossip` com P = 1 (com e sem `--estratificar`) × `sgd_serial` | pesos idênticos (`cmp` das `--saida`) e mesmo número de rodadas |
| `sgd_gossip_omp` P = 4, T ∈ {1, 2, 8} × `sgd_gossip` P = 4 | pesos idênticos (invariante do híbrido) |
| `sgd_gossip` P ∈ {2, 3, 4, 8}, `--troca gossip` e `global`; P = 8 com `--estratificar` | atinge `--alvo`; no gossip a divergência estabiliza abaixo de `--eps` (não vai a zero) |
| `--troca global` com `k = 1` × `sgd_serial` | ambas convergem e a acurácia de teste do modelo final é próxima; a global leva mais épocas (a fase 2 avalia as cópias antes da média) |

O gossip com P > 1 **não** é igual à serial: cada processo vê dados diferentes e a
média é aproximada. A validação é pela acurácia e pelo consenso.

## Medições

Relógio de parede: `MPI_Wtime` nas versões MPI e `clock_gettime(CLOCK_MONOTONIC)`
na serial.

- **`tempo_total`:** de um `MPI_Barrier` depois da distribuição dos dados até a
  decisão de parar. Ficam de fora: leitura dos CSVs (`t_leitura`), distribuição
  (`t_distribui`: envios e conversões, até um `MPI_Barrier` com todos prontos), média global final e avaliação no teste.
- **Por processo** (juntados na raiz com `MPI_Gather` e gravados com `--perfil`):

| Tempo | O que mede |
|---|---|
| `t_local` | fase 1: passos de SGD |
| `t_avalia` | fase 1: avaliação na fatia da validação (a cada `v` rodadas) |
| `t_verifica` | fase 2: os dois `Allreduce` + o critério |
| `t_allreduce` | fase 2: só os dois `Allreduce` (quase todo o `t_verifica`; inclui a espera pelo processo mais lento na fase 1) |
| `t_troca` | fase 3: `Sendrecv` (inclui a espera pelos vizinhos) + média |

Linha do CSV (`--csv`), uma por execução:

```
versao,troca,processos,threads,H,b,k,v,lr,alvo,eps,semente,rodadas,epocas,convergiu,acc_valid,acc_teste,divergencia,t_leitura,t_distribui,tempo_total,t_local_med,t_avalia_med,t_verifica_med,t_allreduce_med,t_troca_med,estratificado,nos
```

- `versao`: `serial`, `mpi` ou `hibrido`; `troca`: `gossip`, `global` ou `-` (serial).
- `nos`: nós distintos usados (contados pelos hosts que a raiz junta no
  `MPI_Gather`); separa, por exemplo, MPI P = 16 em 2 nós × 8 de 1 nó × 16.
- `t_*_med`: média dos processos (o máximo e a distribuição estão no perfil).

Linha do perfil (`--perfil`), uma por processo:

```
versao,troca,processos,threads,b,k,rank,host,rodadas,t_local,t_avalia,t_verifica,t_allreduce,t_troca
```

**Speedup, total e só do treino (decisão de 20/11/2026):** a avaliação da
validação (a cada `v = 10` rodadas) toma ~60% do tempo da serial com `k = 1`
(300 de 508 ms por rodada) e ~40% com `k = 2`, e paraleliza quase sem custo
(cada processo avalia 1/P dos exemplos). Com uma fatia tão grande, o speedup
dependeria do `-v`, que é arbitrário. O `-v` fica em 10 (com `alvo` em ~2
épocas, um `v` maior atrasaria a detecção da parada em até `v` rodadas) e a
análise reporta dois speedups: **total** (`tempo_total`, o tempo real até o
alvo) e **só do treino** (`t_local + t_troca`, sem `t_avalia` e `t_verifica`).

## Experimentos (Atlantica, `scripts/submete.sh` e `scripts/experimentos.sbatch`)

Um job do SLURM por etapa, como no T3. Com **4 nós, a conta limita o job a 4 h**
(960 nós × minutos) e há no máximo 2 jobs por usuário.

| Etapa | O que roda | Nós | Tempo estimado |
|---|---|---|---|
| `teste` | distribuição (`hostname`, afinidade das threads) e execuções curtas de cada configuração | 4 | ~15 min |
| `calibra` | escolha de `b`, `k` e `lr`: grade de `b` × `k` (gossip, 1 repetição, até 20 épocas) nas 4 configurações de 4 nós, mais P = 64 com `lr` ∈ {0,05; 0,1; 0,2} | 4 | 52 min |
| `curvas` | trajetória de `acc` e `div` (`--alvo 1 --debug`, 20 épocas, `b = 576`, `k` ∈ {1, 2}): serial, MPI 32/64 com e sem `--estratificar`, híbrido 4×8 e 4×16; base para escolher `alvo` e `eps` | 4 | ~30 min |
| `escala` | **escalabilidade**, N = 1 a 4 nós: híbrido N × 8 e N × 16 (1 processo por nó), MPI puro 8N e 16N; gossip, padrões do código, 5 repetições | 4 | ~1 h |
| `serial` | `sgd_serial` (base do speedup), 5 repetições | 1 | ~10 min |
| `comparacao` | MPI puro P = 32 e 64; híbrido P = 4 com T = 8 e 16; `--troca gossip` e `global` | 4 | ? |
| `parametros` | as mesmas configurações variando `k` e `b` (razão cálculo/comunicação) | 4 | ? |

**Distribuição dos processos** em N nós (8 núcleos físicos e 16 CPUs com HT por
nó; conferida na etapa `teste` e no `perfil.csv`). Na `roda` do
`experimentos.sbatch`, `tipo@N`; sem `@N`, 4 nós (`mpi32` = `mpi8n@4`,
`mpi64` = `mpi16n@4`):

| Configuração | P | `srun` | Ambiente |
|---|---|---|---|
| `mpi8n@N` (MPI puro, núcleos físicos) | 8N | `-N N -n 8N --ntasks-per-node=8 --cpu-bind=cores` | — |
| `mpi16n@N` (MPI puro, com HT) | 16N | `-N N -n 16N --ntasks-per-node=16 --cpu-bind=threads` | — |
| `hib8@N` (híbrido, T = 8) | N | `-N N -n N --ntasks-per-node=1 --cpus-per-task=16` | `OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close` |
| `hib16@N` (híbrido, T = 16) | N | `-N N -n N --ntasks-per-node=1 --cpus-per-task=16` | `OMP_NUM_THREADS=16 OMP_PLACES=threads OMP_PROC_BIND=close` |

Com N = 1 o híbrido é um processo só (sem troca, P = 1 ≡ serial nos pesos) e
mede só o OpenMP. `b = 576` é múltiplo de todos os P (1 a 4, 8, 16, 24, 32, 48,
64).

O híbrido com T = 8 pede as 16 CPUs do nó e fixa uma thread por núcleo físico
(`OMP_PLACES=cores`); com `--cpus-per-task=8`, o SLURM poderia entregar 4 núcleos
com os seus dois HT.

**Repetições:** 5 por configuração (`REPETICOES`), intercaladas (a repetição 1 de
tudo, depois a 2, ...), como no T3. A análise usa média e desvio padrão.

**Saídas** em `resultados/<etapas>/` (ou `$OUT`), sempre anexadas: `tempos.csv`,
`perfil.csv` e o log `slurm-sgd_<etapa>-<jobid>.out` (os `*.out` não vão ao git).

**Como rodar:**

```bash
# no laptop: mandar o projeto ao cluster (os excludes com / so pegam os
# binarios da raiz; 'sgd_*' sem / excluiria tambem os fontes src/sgd_*.c)
rsync -av --exclude .git --exclude '/sgd_serial' --exclude '/sgd_gossip' \
    --exclude '/sgd_gossip_omp' --exclude '/teste_gradiente' --exclude '*.o' \
    --exclude /data --exclude /resultados ./ atlantica:'~/T4-PPGrad/'
# dataset, uma vez (conferir o md5sum dos dois CSV dos dois lados)
rsync -av --compress data/ atlantica:'~/T4-PPGrad/data/'

# na atlantica (ssh atlantica; cd ~/T4-PPGrad)
scripts/submete.sh teste          # conferir o log antes de seguir
scripts/submete.sh calibra        # escolher b, k e lr antes das medicoes
scripts/submete.sh escala serial  # escalabilidade e a base, no mesmo job (~3 h pedidas)
```

**Nós fixos (`NOS`, padrão `atlantica[07-10]`):** o `submete.sh` pede sempre os
mesmos nós (`sbatch -w`). Medido em 20/11/2026 com a etapa `teste` fixada em cada
grupo: o cálculo é igual, mas nos atlantica03–06 a troca gossip leva ~27–34 ms
por rodada e o `Allreduce` da fase 2 ~8–14 ms, contra ~8 ms e ~1 ms nos
atlantica07–10. Sem fixar, os tempos dependeriam de onde o SLURM pôs o job.
`NOS=` (vazio) deixa o SLURM escolher.

Variáveis do `experimentos.sbatch`: `REPETICOES`, `LISTA_K`, `LISTA_B`, `DATA`,
`ARGS` (parâmetros extras para todos os programas) e `OUT`; na etapa `calibra`,
`CAL_B`, `CAL_K`, `CAL_LR`, `CAL_B_LR` e `CAL_MAX_EPOCAS`; na `curvas`, `CUR_B`,
`CUR_K` e `CUR_MAX_EPOCAS`; na `escala`, `ESC_NOS` (padrão `1 2 3 4`) e
`ESC_TROCA` (padrão `gossip`; `"gossip global"` inclui a troca global).

**Etapa `escala`:** cada execução para pelo critério (alvo 0,80, `eps` 0,02) e
mede o tempo até o alvo. O speedup é `T_serial / T(N)`, em duas versões (ver
"Medições"): total (o `tempo_total`) e só do treino (`t_local + t_troca`, sem a
avaliação, que cresce com o `-v` e paraleliza quase sem custo). Serial e
escalabilidade no mesmo job, nos mesmos nós fixos.

**Etapa `calibra`:** um único `(b, k)` é escolhido para toda a escalabilidade,
pelo tempo até o alvo nas configurações de 4 nós (as mais exigentes), e não o
melhor de cada configuração: assim a curva mede só o efeito do número de nós.
Uma repetição basta, porque as rodadas até o alvo são determinísticas (mesma
semente). O laço externo é `(b, k)` e o interno são as configurações, para que
um job cortado no limite deixe as combinações completas. Os `b` são múltiplos de
192, para servirem também a P = 24 e 48.

## Expectativa

- **Tempo por rodada:** o MPI puro com P = 64 calcula 8 exemplos por processo e
  troca 2 × 800 KB. A comunicação (principalmente entre nós) deve dominar. No
  híbrido, a troca entre nós é a mesma por processo, mas só 4 processos trocam e
  o cálculo de 128 exemplos é dividido entre as threads.
- **Rodadas até o alvo:** num anel de P processos, a informação leva ~P/2 rodadas
  para atravessar o anel. P = 64 deve precisar de mais rodadas que P = 4 para o
  mesmo consenso.
- **Métrica principal:** **tempo até a acurácia-alvo** = rodadas × tempo por rodada.
  As duas parcelas puxam em sentidos opostos e a análise separa uma da outra.
- **HT:** P = 32 × 64 e T = 8 × 16 mostram o ganho do hyperthreading num cálculo
  limitado por memória (produto matriz × vetor).
- **`--troca global`:** tempo por rodada maior (coletiva entre todos), mas o
  consenso é exato; mostra o preço e o ganho do gossip.

## Entrega

Um PDF com:

- **página 1:** análise dos resultados;
- **páginas seguintes:** o código, em coluna única (`relatorio/relatorio.tex`).

## Referências

- Lian, X. et al. *Can Decentralized Algorithms Outperform Centralized Algorithms?
  A Case Study for Decentralized Parallel Stochastic Gradient Descent.* NeurIPS, 2017.
- Boyd, S. et al. *Randomized Gossip Algorithms.* IEEE Trans. Information Theory, 2006.
- Robbins, H.; Monro, S. *A Stochastic Approximation Method.* Ann. Math. Statistics, 1951.
- Xiao, H.; Rasul, K.; Vollgraf, R. *Fashion-MNIST: a Novel Image Dataset for
  Benchmarking Machine Learning Algorithms.* arXiv:1708.07747, 2017.

## Estrutura

```
├── Makefile                      # alvos: all, serial, mpi, hibrido, teste, clean
├── src/
│   ├── sgd_base.h / sgd_base.c   # parametros, gerador aleatorio, embaralhamento,
│   │                             # divisao em blocos, amostragem, parada, CSV
│   ├── dataset.h / dataset.c     # leitura do Fashion-MNIST em CSV (do T2)
│   ├── sgd_modelo.h / sgd_modelo.c # MLP: inicializacao, passo de SGD, avaliacao
│   │                             # (OpenMP: passo por neuronio, avaliacao por exemplo)
│   ├── sgd_tempos.h / sgd_tempos.c # tempos por processo: MPI_Gather e --perfil
│   ├── sgd_serial.c              # versao sequencial
│   ├── teste_gradiente.c         # backprop x diferencas finitas (make teste)
│   └── sgd_gossip.c              # MPI puro e hibrido (fases 1, 2 e 3)
├── scripts/
│   ├── validar.sh                # casos da secao "Validacao"
│   ├── submete.sh                # compila e submete uma ou mais etapas (sbatch)
│   ├── experimentos.sbatch       # corpo dos jobs: teste, serial, comparacao, parametros
│   └── analise.py                # tabelas e graficos a partir dos CSVs
├── resultados/                   # CSVs por etapa
├── relatorio/                    # relatorio.tex
└── docs/                         # enunciado, problema, tarefas, timeline
```
