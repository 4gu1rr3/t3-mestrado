# Enunciado — TP4: Fases Paralelas (FP)

Transcrição do enunciado do Moodle (disciplina 4645J-04, atualizado em 12/11/2026).
O programa escolhido pelo grupo está no [README](../README.md).

## Texto

O objetivo do trabalho é implementar, usando a biblioteca MPI, uma versão paralela
seguindo o modelo fases paralelas, de um programa escolhido pelo grupo que seja
adequado a este modelo (uma versão MPI puro e uma versão híbrida MPI com OpenMP).
Após implementado, o programa deve ser executado no cluster Atlantica com 4 nós
(32/64 processos, no segundo caso com HT) para realização das medições de
desempenho. Cada grupo deve entregar um relatório em .pdf de uma página com a
análise dos resultados e o código em anexo (seguir modelo proposto).

Cada um dos processos é responsável por 1/np do trabalho, que já pode ser gerado
internamente em cada processo, ou gerado em um único processo e depois distribuído
em partes iguais entre os restantes. Depois, o processamento segue as seguintes
fases, que são executadas em paralelo por todos os processos até a conclusão da
ordenação (por isso o nome do modelo):

1. Processamento local: cada processo realiza a sua parte do trabalho global;
2. É feita uma verificação distribuída para identificar se o trabalho está pronto
   (comunicação coletiva);
3. Se não, cada processo troca valores com seus vizinhos em busca de convergência
   (padrão depende da lógica do problema).

O foco deste trabalho é a comparação da versão em MPI puro (np 32/64) com a versão
híbrida MPI/OpenMP (np 4, 8 e 16 threads dentro do nó).

Verificar os itens de avaliação na rubrica para este trabalho.

## Itens de avaliação

A rubrica está no Moodle e ainda não foi transcrita aqui.

## Leitura do grupo

- **"np 4, 8 e 16 threads":** lemos como 4 processos (um por nó) com 8 e com 16
  threads cada. Pode significar também np = 4 e np = 8. A confirmar com o professor.
- **"conclusão da ordenação":** o texto vem do exemplo de aula (ordenação). Neste
  trabalho o programa é escolhido pelo grupo e não precisa ser o do professor.
