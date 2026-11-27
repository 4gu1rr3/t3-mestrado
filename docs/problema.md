# Problema

Trabalho de Programação Paralela do **mestrado** (PUCRS). O enunciado ainda não
foi transcrito. Este arquivo registra o que sabemos dele.

## O que foi pedido

- Implementar aplicações no modelo de **fases paralelas** (processamento local,
  verificação coletiva, troca com vizinhos), em **MPI puro** e em **MPI +
  OpenMP**, e comparar as duas versões.
- Usar **uma aplicação pesada em cálculo e outra pesada em comunicação**.
- Uma delas é o **SGD** (o gossip do TP4 da graduação).
- O professor sugeriu **simulação de fluidos** para a outra, mas comentou que um
  Jacobi 2D não serviria, porque não daria para colocar carga suficiente (poucas
  operações por ponto, limitado pela memória).
- O professor orientou a **pegar um código pronto e paralelizar**.

## Escolhas

| Papel | Aplicação | Por quê |
|---|---|---|
| Pesada em comunicação | SGD gossip ([../sgd](../sgd)) | troca os pesos inteiros (≈ 800 KB) a cada rodada, e com k = 1 a troca leva mais que o cálculo |
| Pesada em cálculo | SPH ([../sph](../sph)) | milhares de operações por partícula por passo sobre poucos dados, e a troca é só a fronteira entre faixas |

O SPH partiu do código serial do Bindel (CS 5220, Cornell), feito para ser
paralelizado em aula. O Jacobi faz ~5 operações por ponto lido da memória. O SPH
faz dezenas de testes de distância e, para as vizinhas de fato, raiz quadrada e
divisões, por partícula e por passo.

## Configurações (a confirmar no enunciado)

Mesmas do TP4: Atlantica com 4 nós, MPI puro com 32 e 64 processos, híbrido com
4 processos e 8 e 16 threads.

## Perguntas que a análise deve responder

- Em cada aplicação, qual configuração termina antes: MPI puro (32/64) ou
  híbrido (4 × 8/16)? Qual o speedup sobre a serial?
- Quanto do tempo de cada rodada vai para cada fase? A razão troca/cálculo
  confirma que uma aplicação é pesada em comunicação e a outra em cálculo?
- O híbrido ganha mais na aplicação pesada em comunicação, como a intuição
  sugere? No SGD, separar o efeito de execução (tempo por rodada) do efeito
  algorítmico (rodadas até o alvo, que crescem com P).
- No SPH, quanto custa o cálculo redundante das fantasmas com P = 64 contra o
  híbrido?
- Quanto o HT ganha (32 × 64 processos, 8 × 16 threads) em cada aplicação?
