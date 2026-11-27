/* Tipos e funcoes comuns as versoes do SPH: parametros da linha de comando,
 * a particula, o resultado de uma execucao (uma linha do --csv), a soma exata
 * da energia usada no criterio de parada e a gravacao das posicoes finais.
 *
 * A fisica e a do codigo serial do David Bindel (CS 5220, Cornell, 2014), que
 * esta em ../original/. Os nomes e os padroes dos parametros
 * fisicos sao os de original/params.c. O original ficou como veio, so com a
 * correcao do proprio Bindel na densidade da particula sobre si mesma.
 */
#ifndef SPH_BASE_H
#define SPH_BASE_H

#include <stdint.h>

// Estado inicial do fluido (funcao indicadora, como em original/sph.c)
typedef enum {
    CENA_TANQUE, // agua na largura toda, superficie inclinada em x (padrao)
    CENA_CAIXA,  // box_indicator do original: bloco num canto (dam break)
    CENA_GOTA    // circ_indicator do original: esfera no centro
} Cena;

typedef struct {
    // Fisica: mesmos significados e padroes do original (params.c)
    float h;    // raio de interacao (-s no original, "particle size")
    float dt;   // passo de tempo
    float rho0; // densidade de referencia
    float k;    // modulo volumetrico
    float mu;   // viscosidade
    float g;    // gravidade
    // Geometria (novos)
    float razao; // h / espacamento inicial das particulas (1,3 no original)
    float L;     // comprimento do dominio em z (1 no original); x e y vao de 0 a 1
    Cena  cena;
    // Parada (fase 2)
    double eps;       // para quando a velocidade RMS cai abaixo de eps (m/s)
    long   max_passos;
    // Saidas
    const char *arq_csv;    // uma linha de resultado por execucao (anexa)
    const char *arq_perfil; // tempos por processo (so nas versoes MPI)
    const char *arq_saida;  // posicoes finais em binario, em ordem de id
    int         debug;      // imprime o estado a cada 'debug' passos (0 = nunca)
} Parametros;

// Uma particula. 'id' e a posicao dela na geracao do estado inicial e nunca muda:
// as somas sobre vizinhas sao feitas em ordem de id, o que deixa o resultado
// independente de quantos processos e threads dividem o trabalho.
typedef struct {
    int32_t id;
    float   rho;   // densidade
    float   x[3];  // posicao
    float   v[3];  // velocidade no passo inteiro (aproximada)
    float   vh[3]; // velocidade no meio passo (leapfrog)
    float   a[3];  // aceleracao
} Particula;

// Uma execucao (uma linha do --csv)
typedef struct {
    const char *versao; // serial, mpi ou hibrido
    int    processos, threads, nos;
    int    n;           // particulas no total
    long   passos;
    int    convergiu;   // 1 se parou por eps, 0 se por max_passos
    double rms_final;   // velocidade RMS no ultimo passo
    double tempo_total;
    // Medias entre os processos (s). Na serial t_local e o tempo do calculo
    double t_local_med, t_verifica_med, t_allreduce_med, t_troca_med;
    int    locais_min, locais_max; // particulas por processo no fim
    double fantasmas_med;          // fantasmas por processo, media dos passos
    double kb_enviados_med;        // KB enviados por processo por passo
} Resultado;

// Le os parametros e devolve 0 se ok, 1 se pediu ajuda ou houve erro
int ler_parametros(int argc, char **argv, Parametros *p);

const char *nome_cena(Cena c);

// Soma de |v|^2 das particulas, quantizada em unidades de 1e-9 m^2/s^2 e somada
// em inteiro: a soma inteira e exata e nao depende da ordem, entao o criterio de
// parada da exatamente o mesmo resultado na serial, no MPI e no hibrido.
// *invalidas recebe quantas particulas tem velocidade nao finita (simulacao explodiu).
int64_t soma_v2_quantizada(const Particula *p, int n, int64_t *invalidas);

// Velocidade RMS a partir da soma quantizada
double velocidade_rms(int64_t soma, int n_total);

// Grava as posicoes (3 floats por particula) em ordem de id. p ja deve estar
// ordenado por id. Devolve 0 se ok.
int gravar_posicoes(const char *arq, const Particula *p, int n);

// Anexa uma linha ao CSV (cabecalho se o arquivo for novo)
void gravar_csv(const Parametros *p, const Resultado *r);

// Ordena por id (qsort)
void ordenar_por_id(Particula *p, int n);

#endif
