# Fases paralelas: MPI puro × híbrido MPI + OpenMP

Trabalho de Programação Paralela do mestrado (PUCRS). Compara, no modelo de
**fases paralelas**, a versão **MPI puro** com a **híbrida MPI + OpenMP** em duas
aplicações de perfis opostos:

| Aplicação | Pasta | Perfil | Origem |
|---|---|---|---|
| SGD descentralizado (gossip) numa MLP no Fashion-MNIST | [sgd/](sgd) | **pesada em comunicação**: cada rodada troca os 203.530 pesos (≈ 800 KB) com os vizinhos do anel | TP4 da graduação (`T4-PPGrad`) |
| Simulação de fluido por SPH | [sph/](sph) | **pesada em cálculo**: ~1 µs por partícula por passo e ~45 KB trocados por processo por passo | código serial do David Bindel (Cornell), paralelizado aqui |

O enunciado e as perguntas da análise estão em [docs/problema.md](docs/problema.md).

## As três fases nas duas aplicações

| Fase | SGD (gossip) | SPH |
|---|---|---|
| 1/np do trabalho | 1/P dos dados de treino | uma faixa do domínio em z |
| 1. Processamento local | k passos de SGD na fatia | densidade, forças e leapfrog das partículas da faixa |
| 2. Verificação coletiva | `Allreduce` da acurácia e da divergência | `Allreduce` da energia cinética (fluido parou?) |
| 3. Troca com vizinhos | média dos pesos com os vizinhos do anel | partículas fantasmas e migração com as faixas vizinhas |

Nas duas, o **híbrido dá exatamente o mesmo resultado que o MPI puro** (bit a
bit), e o OpenMP fica só na fase 1. A diferença entre as versões é só de
execução. No SPH, além disso, o resultado é o mesmo para qualquer P (no SGD o
número de processos muda o algoritmo, porque muda o anel de consenso).

## Compilar e validar

```bash
cd sgd && make && scripts/validar.sh     # precisa do Fashion-MNIST em sgd/data/
cd sph && make && scripts/validar.sh     # gera os dados sozinho
```

Cada pasta tem o seu `README.md` com a especificação completa, os parâmetros e
os experimentos no Atlantica (`scripts/submete.sh`).

## Estado

Ver [docs/tasks.md](docs/tasks.md) e [docs/timeline.md](docs/timeline.md).
