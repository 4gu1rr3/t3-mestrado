# SPH — simulação de fluidos em fases paralelas

Simulação de um fluido por **SPH** (*Smoothed Particle Hydrodynamics*) em **C +
MPI** e **MPI + OpenMP**, organizada no modelo de **fases paralelas**. É a
aplicação **pesada em cálculo** do trabalho (a pesada em comunicação é o SGD, em
[../sgd](../sgd)).

## Origem do código

O professor pediu para partir de um código pronto e paralelizá-lo. A base é o SPH
serial em 3D do **David Bindel**, escrito para a disciplina CS 5220 (*Applications
of Parallel Computers*, Cornell) justamente para ser paralelizado pelos alunos. A
física segue Müller et al. (2003), *Particle-Based Fluid Simulation for Interactive
Applications*.

- O código original está em [original/](original), com o `README.md` do
  enunciado da Cornell e os `.tex` da documentação. Ele foi obtido
  do commit `48118fe` de um fork de aluno no GitHub (`ShinThirty/cs5220-s14-sph`,
  versão de 2014), que tem o código distribuído pelo professor.
- Uma única linha foi trocada: a contribuição da própria partícula na densidade,
  com a correção que o próprio Bindel distribuiu depois (commit `20b7d41` do mesmo
  fork).
- O código não tem licença explícita. O uso aqui é acadêmico, com crédito ao autor.

`make original` compila o original (O(n²), sem a grade). O `validar.sh` usa ele
para conferir que a física da nossa versão é a mesma.

## Programas

| Programa | Fonte | Compilação | Papel |
|---|---|---|---|
| `sph_serial` | `src/sph_serial.c` | `gcc` | referência de corretude e base do speedup |
| `sph_fp` | `src/sph_fp.c` | `mpicc` | **MPI puro**: 1 thread por processo |
| `sph_fp_omp` | `src/sph_fp.c` | `mpicc -fopenmp` | **híbrido** MPI + OpenMP |
| `original/sph.x` | `original/*.c` | `gcc` | o código do Bindel, para comparação |

Como no SGD, o MPI puro e o híbrido são **o mesmo código**. Sem `-fopenmp` os
`#pragma omp` são ignorados.

| Arquivo | Conteúdo |
|---|---|
| `src/sph_base.[ch]` | parâmetros, partícula, soma exata da energia, CSV, saída |
| `src/sph_fisica.[ch]` | estado inicial, grade de células, densidade, forças, leapfrog |
| `src/sph_serial.c` | versão sequencial |
| `src/sph_fp.c` | versão em fases paralelas (decomposição, troca) |
| `src/sph_tempos.[ch]` | junção dos tempos por processo e `--perfil` |

## O que mudou em relação ao original

A física (núcleos, constantes, leapfrog, paredes refletoras, posição inicial e
normalização da massa) é a mesma. As mudanças são de organização, para a
paralelização, e cada função de `sph_fisica.c` indica a função correspondente do
original.

1. **Grade de células.** O original compara todos os pares (O(n²)) e deixa a
   grade como tarefa (`BEGIN TASK` vazios em `binhash.c` e `interact.c`). Aqui
   cada partícula procura vizinhas só nas 27 células em volta, com células de
   lado ≥ h. Isso foi feito na serial também, senão o speedup das versões
   paralelas sairia inflado.
2. **Cada partícula soma as vizinhas sobre si mesma.** O original calcula o par
   (i, j) uma vez e soma nas duas partículas. Aqui cada partícula percorre as
   vizinhas e só escreve na própria memória. O cálculo de pares dobra, mas não há
   condição de corrida no OpenMP e a soma segue uma **ordem fixa**: células em
   ordem (dz, dy, dx) e, dentro da célula, partículas em ordem de `id`. Com a
   mesma ordem em todo lugar, **serial, MPI e híbrido dão o mesmo resultado bit a
   bit**, para qualquer P e T.
3. **Critério de parada.** O original roda um número fixo de quadros. Aqui a
   execução vai até o fluido parar: a velocidade RMS cai abaixo de `--eps` depois
   de ter passado dele. É a verificação coletiva da fase 2.
4. **Passo de tempo padrão 1e-3** (o original usa 1e-4). Com 1e-4 o fluido
   levaria cerca de 40 mil passos para parar. Com h = 0,05, 1e-3 é estável e
   2e-3 explode.
5. **Cena e domínio.** Nova cena `tanque` (padrão): água na largura toda, com a
   superfície inclinada em x, que balança e para. O domínio vai de 0 a `L` em z
   (no original, 0 a 1). As cenas do original continuam disponíveis
   (`--cena caixa` é o *dam break*, `--cena gota` é a esfera).
6. **Normalização da massa em `double`** (no original, `float`). Como é o mesmo
   código em todas as versões, a massa continua idêntica entre elas.
7. **Sem gravação de quadros** para visualização (`-o`, `-F`, `-f`). Fica como
   tarefa, se quisermos um vídeo para a apresentação.

## Algoritmo (fases paralelas)

O domínio [0,1] × [0,1] × [0,L] é dividido em **P faixas iguais em z**. O
processo r é dono das partículas com z em [r·L/P, (r+1)·L/P). O tanque é uniforme
em z, então as faixas têm o mesmo número de partículas (carga equilibrada).

Para calcular a densidade e a força das suas partículas, um processo precisa das
vizinhas que estão nas faixas ao lado. Ele guarda cópias delas, as **fantasmas**,
numa margem de G = 2,1 h de cada lado. A margem é 2h e não h porque a força
usa a densidade das vizinhas, e a densidade de uma vizinha precisa das vizinhas
dela. Com isso, cada passo precisa de **uma troca só**.

| Fase do enunciado | No SPH |
|---|---|
| 1/np do trabalho | cada processo gera o estado inicial inteiro (sem comunicação) e fica com a sua faixa e as fantasmas |
| 1. Processamento local | grade de células, densidade das locais e das fantasmas a menos de 1,05 h, aceleração e leapfrog das locais (OpenMP nos laços sobre partículas) |
| 2. Verificação coletiva | `MPI_Allreduce` da soma de \|v\|², do número de partículas inválidas e do total de locais. Para quando a velocidade RMS < `eps` |
| 3. Troca com vizinhos | `MPI_Sendrecv`: cada processo manda a cada vizinho as suas locais que caem na faixa estendida dele. Quem recebe guarda como locais as que agora são suas (migração) e como fantasmas o resto |

Os vizinhos são os processos a até R faixas de distância, com R = ⌈G / largura
da faixa⌉. Com faixas mais largas que G, R = 1 (só rank−1 e rank+1).

**Soma exata da energia.** Cada partícula contribui com |v|² arredondado para
unidades de 1e-9 m²/s², e a soma é feita em inteiro de 64 bits. Soma inteira não
depende da ordem, então o `MPI_Allreduce` dá o mesmo valor que a serial e o
critério para no mesmo passo em todas as versões.

**Verificações de segurança.** A fase 2 aborta se o total de partículas mudar
(erro na troca) ou se a velocidade RMS passar de 10 m/s (simulação instável). A
fase 3 aborta se uma partícula andar além do alcance da troca.

## Por que é pesada em cálculo

Medido localmente com o canal `-L 32` (h = 0,05, cerca de 175 mil partículas):

- **Cálculo:** cerca de 1 µs por partícula por passo na serial (dezenas de
  vizinhas candidatas, duas passadas por partícula, raiz quadrada e divisões).
- **Comunicação:** cerca de 1.000 fantasmas e 45 KB enviados por processo por
  passo, praticamente o mesmo com P = 4, 32 ou 64, porque a margem tem largura
  fixa (2,1 h) e só depende da área da fronteira entre faixas.

Com P = 64 cada processo tem cerca de 2.700 partículas locais (≈ 2,7 ms de cálculo
por passo) e manda 45 KB. Com o híbrido 4 × 16 são 43.700 locais por processo e
os mesmos 45 KB. No SGD, com k = 1, a troca passava do cálculo local (razão
troca/cálculo de 1,1 a 2,3).

O custo da decomposição aqui não é a rede, e sim o **cálculo redundante**: a
densidade das fantasmas internas é calculada pelo dono e pelo vizinho. Com P = 64
as fantasmas são cerca de 0,38 das locais, e com o híbrido 4 × N, cerca de 0,02.

## Parâmetros

| Opção | Significado | Padrão |
|---|---|---|
| `-s` | raio de interação h (como no original) | 0,05 |
| `-t` | passo de tempo | 1e-3 |
| `-d`, `-k`, `-v`, `-g` | densidade de referência, módulo volumétrico, viscosidade, gravidade (como no original) | 1000, 1000, 0,1, 9,8 |
| `-L`, `--comprimento` | comprimento do domínio em z | 1 |
| `--cena` | `tanque`, `caixa` (dam break) ou `gota` | tanque |
| `--razao` | h / espaçamento inicial | 1,3 |
| `--eps` | velocidade RMS (m/s) que indica fluido parado | 0,05 |
| `--max-passos` | limite de passos | 100000 |
| `--csv`, `--perfil` | resultado (uma linha) e tempos por processo, anexados | |
| `--saida` | posições finais em binário, em ordem de id | |
| `--debug n` | imprime o estado a cada n passos | |

O número de passos até parar praticamente não depende de L (o tanque balança em
x, igual em toda fatia de z), e o número de partículas cresce com L. Então **L
controla o tamanho do problema** sem mudar a dinâmica: com h = 0,05 são cerca de
5.460 partículas por unidade de L e cerca de 4.100 a 4.600 passos.

**`--razao` acima de 1,3 é instável** nos testes (1,6 e 2,0 explodiram mesmo com
dt de 5e-4 e 2,5e-4). Não usar sem calibrar o dt antes.

## Validação

`scripts/validar.sh` (dentro de `sph/`):

1. `sph_fp` com P = 1, 2, 3, 4, 8 e 16 grava as mesmas posições que a serial
   (`cmp`). Com P = 16 a faixa é mais fina que a margem, e a troca alcança dois
   vizinhos de cada lado.
2. `sph_fp_omp` com P = 3 e T = 1, 2 e 4, idem.
3. Dam break (muita migração entre faixas) com P = 5, idem.
4. Canal L = 3 até parar pelo `eps`: mesmos passos e mesmas posições que a serial.
5. Física igual à do original: depois de 1 passo, diferença máxima de 1,4e-7
   (precisão do arquivo de texto do original). Depois a diferença cresce, porque
   a ordem das somas é outra e o escoamento é caótico.

Todos passam (27/11/2026, Open MPI 4.1.6, gcc 13).

## Medições

Como no SGD: `MPI_Wtime` por fase e por processo, junção na raiz com
`MPI_Gather`. A geração do estado inicial fica fora do `tempo_total`.

- `--csv`: `versao, cena, processos, threads, nos, n, h, razao, L, dt, eps, passos,
  convergiu, rms_final, tempo_total, t_local_med, t_verifica_med, t_allreduce_med,
  t_troca_med, locais_min, locais_max, fantasmas_med, kb_enviados_med`.
- `--perfil`: uma linha por processo, com host, tempos das fases, locais no fim,
  fantasmas por passo e KB enviados por passo.

## Experimentos (Atlantica)

`scripts/submete.sh <etapa>` dentro de `sph/`, mesma distribuição de processos e
threads do SGD (MPI 32 e 64, híbrido 4 × 8 e 4 × 16, nós `atlantica[07-10]`).

| Etapa | O que roda |
|---|---|
| `teste` | onde caem processos e threads, execução curta de cada configuração |
| `calibra` | as 4 configurações com L = 16, 32 e 64, para escolher o L |
| `serial` | `sph_serial` com o L escolhido (`L_EXP`, padrão 32), base do speedup |
| `comparacao` | MPI 32/64 e híbrido 4×8/4×16, `REPETICOES` de cada |
| `escala` | 1 a 4 nós |

## Limitações conhecidas

- **Grade montada em série** dentro da fase 1. É O(n) e barata perto da
  densidade e das forças, mas no híbrido com 16 threads pode pesar (Amdahl).
  Medir antes de otimizar.
- **Só faixas em z.** Com P muito grande as faixas ficam finas e as fantasmas
  passam das locais. A decomposição em blocos (x e z) resolveria, com mais
  vizinhos por processo.
- **Partícula com 56 bytes na troca.** As fantasmas só precisam de id, posição e
  velocidade (28 bytes). Mandar tudo simplifica a migração, e o volume é pequeno.
