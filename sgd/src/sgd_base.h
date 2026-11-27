/* Codigo comum a todas as versoes (serial, MPI puro e hibrido): constantes do
 * problema, parametros da linha de comando, gerador aleatorio reprodutivel,
 * divisao em blocos e escrita do CSV de resultados.
 *
 * Nada aqui usa MPI nem OpenMP, para a serial compilar com gcc puro.
 * Especificacao: README.md, secoes "Algoritmo" e "Parametros".
 */
#ifndef SGD_BASE_H
#define SGD_BASE_H

#include <stdint.h>
#include <stdio.h>

#define N_FEAT     784      // pixels por imagem (28 x 28)
#define N_CLASSES  10
#define N_TREINO   50000    // linhas 0..49999 do train.csv
#define N_VALID    10000    // linhas 50000..59999 do train.csv
#define N_TESTE    10000    // test.csv inteiro

typedef enum { TROCA_GOSSIP, TROCA_GLOBAL } TipoTroca;

typedef struct {
    int         oculta;       // -H: neuronios da camada escondida
    int         batch;        // -b: minibatch GLOBAL (cada processo usa batch / P)
    int         passos_locais;// -k: passos de SGD por rodada (fase 1)
    int         intervalo_verif; // -v: rodadas entre verificacoes (fase 2)
    float       lr;           // --lr
    double      alvo;         // --alvo: acuracia de validacao para parar
    double      eps;          // --eps: divergencia maxima para parar
    int         max_epocas;   // --max-epocas
    TipoTroca   troca;        // --troca gossip|global
    int         estratificar; // --estratificar: fatias do treino por classe (so MPI)
    uint64_t    semente;      // --semente
    const char *dir_dados;    // --data
    const char *arq_csv;      // --csv (NULL: nao grava)
    const char *arq_perfil;   // --perfil (NULL: nao grava; so versoes MPI)
    const char *arq_saida;    // --saida (NULL: nao grava os pesos)
    int         debug;        // --debug
} Parametros;

// Le os parametros da linha de comando; retorna 1 se algo for invalido
int ler_parametros(int argc, char **argv, int eh_serial, Parametros *p);

// Gerador aleatorio (splitmix64): o mesmo em todas as versoes, para reproduzir
typedef struct { uint64_t estado; } Rng;

void     rng_iniciar(Rng *r, uint64_t semente);
uint64_t rng_proximo(Rng *r);
double   rng_uniforme(Rng *r);   // [0, 1)
double   rng_normal(Rng *r);     // N(0, 1), Box-Muller

// Embaralha idx[0..n) (Fisher-Yates)
void embaralhar(int *idx, int n, Rng *r);

// Divisao de n itens em P blocos: os n % P primeiros recebem um a mais
int bloco_inicio(int n, int P, int rank);
int bloco_tam(int n, int P, int rank);

// Amostragem dos minibatches: percorre a fatia embaralhada, nb indices por vez
// A serial e o rank 0 com P = 1 usam a mesma semente, entao veem a mesma ordem
typedef struct {
    int *idx;   // permutacao atual de 0..n-1
    int  n;     // tamanho da fatia
    int  pos;   // proximo indice a usar
    Rng  rng;
} Amostrador;

int        amostrador_criar(Amostrador *a, int n, uint64_t semente);
const int *amostrador_lote(Amostrador *a, int nb);   // nb indices seguidos
void       amostrador_liberar(Amostrador *a);

// Epocas feitas apos 'rodadas' rodadas: rodadas * k * b / N_TREINO (igual p/ todo P)
double calcular_epocas(long rodadas, const Parametros *p);

// Criterio da fase 2: convergiu se acc >= alvo e divergencia <= eps
// Devolve 1 se convergiu ou se ja passou de max_epocas
int criterio_parada(const Parametros *p, double acc, double divergencia,
                    double epocas, int *convergiu);

// Resultado de uma execucao: uma linha do --csv
typedef struct {
    const char *versao;      // "serial", "mpi" ou "hibrido"
    int    processos, threads;
    int    nos;              // nos distintos usados (1 na serial)
    long   rodadas;
    double epocas;
    int    convergiu;
    double acc_valid, acc_teste, divergencia;
    double t_leitura, t_distribui, tempo_total;
    double t_local_med, t_avalia_med, t_verifica_med, t_allreduce_med, t_troca_med;
} Resultado;

// Anexa uma linha ao CSV (cabecalho se o arquivo for novo); retorna 0 se ok
int escrever_csv(const char *arq, const Parametros *p, const Resultado *r);

#endif
