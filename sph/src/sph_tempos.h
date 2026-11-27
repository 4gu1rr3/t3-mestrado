/* Tempos por processo das versoes MPI do SPH: cada processo mede as suas tres
 * fases e a raiz junta tudo com MPI_Gather, calcula as medias do --csv e grava
 * o --perfil (uma linha por processo). Mesmo esquema do sgd_tempos do SGD.
 */
#ifndef SPH_TEMPOS_H
#define SPH_TEMPOS_H

#include "sph_base.h"

typedef struct {
    double t_local;       // fase 1: grade, densidade, aceleracao e leapfrog
    double t_verifica;    // fase 2: energia local + Allreduce + criterio
    double t_allreduce;   // fase 2: so o MPI_Allreduce (parte de t_verifica)
    double t_troca;       // fase 3: montar envios, Sendrecv (com a espera), separar
    double fantasmas_med; // fantasmas por passo, media
    double kb_por_passo;  // KB enviados por passo, media
    int    locais;        // particulas locais no fim
    int    pad_;
} TemposProcesso;

// Coletiva: a raiz junta os tempos de todos, preenche as medias de r e grava o
// --perfil
void juntar_tempos(const TemposProcesso *meus, const Parametros *p, const char *versao,
                   int threads, long passos, Resultado *r);

#endif
