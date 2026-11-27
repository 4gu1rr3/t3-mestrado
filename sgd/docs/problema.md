# Problema

Trabalho TP4 de Programação Paralela (graduação, PUCRS). O enunciado está em
[enunciado.md](enunciado.md); o design completo, no [README](../README.md). Este
arquivo resume **o que** precisa ser resolvido e **por quê**.

## Objetivo

Implementar o treino de uma MLP no Fashion-MNIST com **SGD descentralizado por
gossip** (D-PSGD) no modelo de **fases paralelas**, em **MPI puro** e em **MPI +
OpenMP**, e comparar as duas versões no Atlantica com 4 nós.

## Por que este algoritmo encaixa no modelo

| Fase do enunciado | No D-PSGD |
|---|---|
| 1/np do trabalho | cada processo treina com 1/P dos dados |
| 1. Processamento local | k passos de SGD na própria fatia |
| 2. Verificação coletiva | `MPI_Allreduce` da acurácia de validação e da divergência entre as cópias |
| 3. Troca com vizinhos em busca de convergência | média dos pesos com os vizinhos do anel (consenso) |

## Requisitos

1. **Versão sequencial** (`sgd_serial`, sem MPI), medida no próprio Atlantica.
2. **Versão MPI puro** (`sgd_gossip`) com as três fases.
3. **Versão híbrida** (`sgd_gossip_omp`): o mesmo código com OpenMP dentro de cada
   processo, comunicação só na thread mestre.
4. **Corretude:**
   - P = 1 idêntico à serial;
   - híbrido com T threads idêntico ao MPI puro com o mesmo P;
   - com P > 1, atinge a acurácia-alvo e as cópias convergem.
5. **Medições** por fase e por processo, com `MPI_Wtime`.
6. **Configurações:** MPI puro com 32 e 64 processos; híbrido com 4 processos e 8
   e 16 threads.

## Ambiente alvo

- **Cluster:** Atlantica (PUCRS), 4 nós, 8 núcleos físicos por nó (16 com HT).
- **Limites da conta:** 960 nós × minutos por job (4 h com 4 nós) e 2 jobs por
  usuário.
- **Local:** sem `mpicc` no WSL atual; só a serial compila aqui.

## Perguntas que a análise deve responder

- Qual configuração chega antes à acurácia-alvo: MPI puro (32/64) ou híbrido
  (4 × 8/16)? Qual o speedup em relação à serial?
- Quanto do tempo de cada rodada vai para cada fase (cálculo, verificação,
  troca)? Como isso muda com P e com as threads?
- Quantas rodadas cada configuração precisa? Quanto o anel maior (P = 64) atrasa
  o consenso em relação a P = 4?
- Quanto o HT ganha (32 × 64 processos; 8 × 16 threads)?
- Como `k` e `b` mudam a razão entre cálculo e comunicação e o resultado acima?
- (Opcional) Quanto o gossip ganha ou perde contra o `Allreduce` global?
