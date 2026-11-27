/* Fisica do SPH: estado inicial, grade de celulas para achar vizinhas,
 * densidade, aceleracao e integracao leapfrog com paredes refletoras.
 *
 * As formulas sao as do original (interact.c, leapfrog.c, sph.c), com duas
 * mudancas de organizacao, feitas para a paralelizacao:
 *   1. vizinhas por grade de celulas de lado >= h (o original compara todos os
 *      pares, O(n^2), e deixa a grade como tarefa: os "BEGIN TASK" vazios).
 *   2. cada particula soma as contribuicoes das vizinhas sobre si mesma
 *      ("gather"), em vez de somar o par (i, j) nas duas de uma vez. Isso dobra
 *      o calculo de pares, mas cada particula so escreve na propria memoria
 *      (sem condicao de corrida no OpenMP) e a soma segue uma ordem fixa:
 *      celulas vizinhas em ordem (dz, dy, dx) e, dentro da celula, por id.
 *      Com a mesma ordem em todas as versoes, serial, MPI e hibrido dao o
 *      mesmo resultado bit a bit.
 * Os lacos sobre particulas tem #pragma omp, e sem -fopenmp sao ignorados.
 */
#ifndef SPH_FISICA_H
#define SPH_FISICA_H

#include "sph_base.h"

// Constantes derivadas dos parametros (as de compute_density e compute_accel)
typedef struct {
    float h, h2, massa, rho0, g, dt, L;
    float C;         // densidade: 315 m / (64 pi h^9)
    float C_proprio; // contribuicao da propria particula: 315 m / (64 pi h^3)
    float C0, Cp, Cv; // forcas: 45 m / (pi h^5), k/2, -mu
} Fisica;

void fisica_preparar(Fisica *f, const Parametros *p, float massa);

// Grade de celulas. Cobre x e y inteiros e, em z, so as celulas [z_ini, z_fim]:
// na versao MPI, a faixa do processo mais as faixas de fantasmas.
typedef struct {
    int    nx, ny, nz;         // celulas por eixo no dominio inteiro
    float  inv_x, inv_y, inv_z; // celulas por unidade de comprimento
    int    z_ini, z_fim;
    int    ncel;
    int   *inicio;  // particulas da celula c: itens[inicio[c] .. inicio[c+1]-1]
    int   *cursor;  // auxiliar da ordenacao por celula
    int   *itens;   // indices em p[], agrupados por celula e em ordem de id
    int    cap;     // capacidade de itens
} Grade;

// Cria a grade para o raio h e o dominio [0,1] x [0,1] x [0,L], cobrindo em z
// as celulas que contem z_min ate z_max
void grade_criar(Grade *g, float h, float L, float z_min, float z_max);
void grade_liberar(Grade *g);

// Distribui as n particulas pelas celulas. Devolve o numero de particulas fora
// da faixa da grade (deve ser 0).
int grade_montar(Grade *g, const Particula *p, int n);

// Densidade das particulas [ini, fim) de p, com as vizinhas da grade
void calcular_densidade(const Grade *g, Particula *p, int ini, int fim, const Fisica *f);

// Aceleracao das particulas [ini, fim). A densidade de todas as vizinhas ja
// deve estar calculada
void calcular_aceleracao(const Grade *g, Particula *p, int ini, int fim, const Fisica *f);

// Leapfrog (leapfrog_start e leapfrog_step do original) com reflexao nas paredes
void leapfrog_inicio(Particula *p, int n, const Fisica *f);
void leapfrog_passo(Particula *p, int n, const Fisica *f);

// Estado inicial completo (todas as particulas, ids 0..n-1) e massa normalizada
// para a densidade de referencia (place_particles e normalize_mass do original).
// Todo processo gera o estado inteiro e fica com a sua parte: sem comunicacao.
Particula *gerar_particulas(const Parametros *p, int *n, float *massa);

#endif
