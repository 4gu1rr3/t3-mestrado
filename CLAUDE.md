# CLAUDE.md

Trabalho de Programação Paralela do mestrado (PUCRS): fases paralelas em MPI puro
e MPI + OpenMP, com uma aplicação pesada em comunicação (`sgd/`, SGD gossip) e
outra pesada em cálculo (`sph/`, simulação de fluido por SPH).

## Documentação

- [README.md](README.md): visão geral e comparação das duas aplicações.
- [docs/problema.md](docs/problema.md): o que foi pedido e as perguntas da análise.
- [docs/tasks.md](docs/tasks.md): o que falta. Marcar `[x]` ao terminar.
- [docs/timeline.md](docs/timeline.md): o que foi feito, com data.
- `sgd/README.md` e `sph/README.md`: especificação de cada aplicação. São a fonte
  da verdade, e o código segue eles. Ao mudar o design, atualizar o README da
  aplicação **e** registrar a decisão na timeline.
- `sgd/docs/` é a documentação do T4 (histórico).

## Comandos

```bash
cd sph && make && scripts/validar.sh
./sph_serial -L 2 --debug 500
mpirun -np 4 --oversubscribe ./sph_fp -L 2
OMP_NUM_THREADS=2 mpirun -np 2 --oversubscribe --bind-to none ./sph_fp_omp -L 2
scripts/submete.sh <etapa>        # no Atlantica: teste, calibra, serial, comparacao, escala

cd sgd && make && scripts/validar.sh   # precisa de sgd/data/fashion-mnist
```

## Invariantes que não podem quebrar

- **SPH:** `sph_fp` e `sph_fp_omp` gravam as mesmas posições que a `sph_serial`,
  bit a bit, para qualquer P e T. Depende de três coisas: cada partícula soma as
  vizinhas em ordem de célula e de id, a energia é somada em inteiro, e nenhuma
  soma de ponto flutuante é dividida entre threads.
- **SGD:** P = 1 idêntico à serial, híbrido idêntico ao MPI puro com o mesmo P
  (ver `sgd/README.md`).
- **MPI só fora das regiões paralelas** (`MPI_THREAD_FUNNELED`).
- Nunca `-ffast-math` nem `reduction(+:...)` em `float`/`double`.

## Convenções de código

- C11, sem warnings com `-Wall -Wextra`.
- Nomes e comentários **em português, sem acentos** no código.
- Cada arquivo começa com um comentário de bloco explicando o papel e o protocolo.
- O código vai impresso no relatório, então os comentários contam na avaliação.
- `sph/original/` não se mexe (é a referência do Bindel).

## Idioma

Documentação e respostas em português do Brasil.
