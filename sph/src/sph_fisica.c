/* Fisica do SPH. Interface e decisoes de organizacao em sph_fisica.h.
 * Cada funcao indica a funcao correspondente do original (../original/).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sph_fisica.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void *alocar(size_t bytes)
{
    void *ptr = malloc(bytes);
    if (!ptr) {
        fprintf(stderr, "sem memoria (%zu bytes)\n", bytes);
        exit(1);
    }
    return ptr;
}

void fisica_preparar(Fisica *f, const Parametros *p, float massa)
{
    double h = p->h;
    f->h         = p->h;
    f->h2        = p->h * p->h;
    f->massa     = massa;
    f->rho0      = p->rho0;
    f->g         = p->g;
    f->dt        = p->dt;
    f->L         = p->L;
    f->C         = (float)(315.0 / 64.0 / M_PI * massa / (h * h * h * h * h * h * h * h * h));
    f->C_proprio = (float)(315.0 / 64.0 / M_PI * massa / (h * h * h));
    f->C0        = (float)(45.0 * massa / M_PI / (h * h * h * h * h));
    f->Cp        = p->k / 2;
    f->Cv        = -p->mu;
}

/* ---------------------------------------------------------------------------
 * Grade de celulas (substitui o binhash.c do original, que vem vazio)
 * ------------------------------------------------------------------------- */

// Indice da celula num eixo, preso a [0, n-1]: particulas que passaram um pouco
// da parede (antes da reflexao) ficam na celula da borda
static inline int celula_eixo(float x, float inv, int n)
{
    int c = (int)(x * inv);
    return c < 0 ? 0 : (c >= n ? n - 1 : c);
}

void grade_criar(Grade *g, float h, float L, float z_min, float z_max)
{
    memset(g, 0, sizeof(*g));
    // Lado da celula um pouco maior que h: a vizinha mais distante (< h) fica
    // sempre numa das 27 celulas em volta, mesmo com arredondamento
    g->nx    = (int)(1.0f / (h * 1.0001f));
    g->nz    = (int)(L / (h * 1.0001f));
    g->nx    = g->nx < 1 ? 1 : g->nx;
    g->nz    = g->nz < 1 ? 1 : g->nz;
    g->ny    = g->nx;
    g->inv_x = (float)g->nx;
    g->inv_y = (float)g->ny;
    g->inv_z = (float)g->nz / L;
    g->z_ini = celula_eixo(z_min, g->inv_z, g->nz);
    g->z_fim = celula_eixo(z_max, g->inv_z, g->nz);
    g->ncel  = g->nx * g->ny * (g->z_fim - g->z_ini + 1);
    g->inicio = alocar(sizeof(int) * (size_t)(g->ncel + 1));
    g->cursor = alocar(sizeof(int) * (size_t)g->ncel);
}

void grade_liberar(Grade *g)
{
    free(g->inicio);
    free(g->cursor);
    free(g->itens);
    memset(g, 0, sizeof(*g));
}

// Celula (na numeracao local da grade) da posicao x, ou -1 se esta fora da faixa em z
static inline int celula_de(const Grade *g, const float *x)
{
    int cx = celula_eixo(x[0], g->inv_x, g->nx);
    int cy = celula_eixo(x[1], g->inv_y, g->ny);
    int cz = celula_eixo(x[2], g->inv_z, g->nz);
    if (cz < g->z_ini || cz > g->z_fim) {
        return -1;
    }
    return ((cz - g->z_ini) * g->ny + cy) * g->nx + cx;
}

int grade_montar(Grade *g, const Particula *p, int n)
{
    if (n > g->cap) {
        free(g->itens);
        g->cap   = n + n / 4 + 16;
        g->itens = alocar(sizeof(int) * (size_t)g->cap);
    }

    // Ordenacao por contagem: conta por celula, acumula, distribui
    memset(g->inicio, 0, sizeof(int) * (size_t)(g->ncel + 1));
    int fora = 0;
    for (int i = 0; i < n; i++) {
        int c = celula_de(g, p[i].x);
        if (c < 0) {
            fora++;
        } else {
            g->inicio[c + 1]++;
        }
    }
    for (int c = 0; c < g->ncel; c++) {
        g->inicio[c + 1] += g->inicio[c];
        g->cursor[c] = g->inicio[c];
    }
    for (int i = 0; i < n; i++) {
        int c = celula_de(g, p[i].x);
        if (c >= 0) {
            g->itens[g->cursor[c]++] = i;
        }
    }

    // Dentro de cada celula, ordem de id (insercao: poucas particulas por celula)
    for (int c = 0; c < g->ncel; c++) {
        int *it = g->itens;
        for (int a = g->inicio[c] + 1; a < g->inicio[c + 1]; a++) {
            int idx = it[a], b = a - 1;
            while (b >= g->inicio[c] && p[it[b]].id > p[idx].id) {
                it[b + 1] = it[b];
                b--;
            }
            it[b + 1] = idx;
        }
    }
    return fora;
}

// Percorre as vizinhas candidatas de x: as celulas em volta em ordem (dz, dy, dx)
// e, dentro de cada uma, as particulas em ordem de id. O corpo (ultimo
// argumento, variadico por causa das virgulas) usa a variavel j.
#define PARA_CADA_CANDIDATA(g, x, ...)                                         \
    do {                                                                         \
        int cx_ = celula_eixo((x)[0], (g)->inv_x, (g)->nx);                      \
        int cy_ = celula_eixo((x)[1], (g)->inv_y, (g)->ny);                      \
        int cz_ = celula_eixo((x)[2], (g)->inv_z, (g)->nz);                      \
        for (int z_ = cz_ - 1; z_ <= cz_ + 1; z_++) {                            \
            if (z_ < (g)->z_ini || z_ > (g)->z_fim) continue;                    \
            for (int y_ = cy_ - 1; y_ <= cy_ + 1; y_++) {                        \
                if (y_ < 0 || y_ >= (g)->ny) continue;                           \
                for (int x_ = cx_ - 1; x_ <= cx_ + 1; x_++) {                    \
                    if (x_ < 0 || x_ >= (g)->nx) continue;                       \
                    int c_ = ((z_ - (g)->z_ini) * (g)->ny + y_) * (g)->nx + x_;  \
                    for (int k_ = (g)->inicio[c_]; k_ < (g)->inicio[c_ + 1]; k_++) { \
                        int j = (g)->itens[k_];                                  \
                        __VA_ARGS__                                              \
                    }                                                            \
                }                                                                \
            }                                                                    \
        }                                                                        \
    } while (0)

/* ---------------------------------------------------------------------------
 * Densidade (compute_density e update_density do original)
 *   rho_i = 315 m / (64 pi h^9) * soma_{j em N_i} (h^2 - r^2)^3
 * ------------------------------------------------------------------------- */
void calcular_densidade(const Grade *g, Particula *p, int ini, int fim, const Fisica *f)
{
    const float h2 = f->h2, C = f->C;
    #pragma omp parallel for schedule(static)
    for (int i = ini; i < fim; i++) {
        const float *xi = p[i].x;
        float rho = f->C_proprio; // a propria particula (correcao do Bindel)
        PARA_CADA_CANDIDATA(g, xi, {
            if (j != i) {
                float dx = xi[0] - p[j].x[0];
                float dy = xi[1] - p[j].x[1];
                float dz = xi[2] - p[j].x[2];
                float z  = h2 - (dx * dx + dy * dy + dz * dz);
                if (z > 0) {
                    rho += C * z * z * z;
                }
            }
        });
        p[i].rho = rho;
    }
}

/* ---------------------------------------------------------------------------
 * Aceleracao (compute_accel e update_forces do original)
 *   a_i = g + soma_{j em N_i} (forca de pressao + forca viscosa)
 * ------------------------------------------------------------------------- */
void calcular_aceleracao(const Grade *g, Particula *p, int ini, int fim, const Fisica *f)
{
    const float h2 = f->h2, rho0 = f->rho0;
    const float C0 = f->C0, Cp = f->Cp, Cv = f->Cv;
    #pragma omp parallel for schedule(static)
    for (int i = ini; i < fim; i++) {
        const float *xi = p[i].x, *vi = p[i].v;
        const float rhoi = p[i].rho;
        float a[3] = { 0, -f->g, 0 }; // gravidade
        PARA_CADA_CANDIDATA(g, xi, {
            if (j != i) {
                float dx[3] = { xi[0] - p[j].x[0], xi[1] - p[j].x[1], xi[2] - p[j].x[2] };
                float r2    = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                if (r2 < h2 && r2 > 0) {
                    const float rhoj = p[j].rho;
                    float q  = sqrtf(r2 / h2);
                    float u  = 1 - q;
                    float w0 = C0 * u / rhoi / rhoj;
                    float wp = w0 * Cp * (rhoi + rhoj - 2 * rho0) * u / q;
                    float wv = w0 * Cv;
                    float dv[3] = { vi[0] - p[j].v[0], vi[1] - p[j].v[1], vi[2] - p[j].v[2] };
                    // Pressao e depois viscosidade, como no update_forces
                    for (int d = 0; d < 3; d++) a[d] += wp * dx[d];
                    for (int d = 0; d < 3; d++) a[d] += wv * dv[d];
                }
            }
        });
        p[i].a[0] = a[0];
        p[i].a[1] = a[1];
        p[i].a[2] = a[2];
    }
}

/* ---------------------------------------------------------------------------
 * Leapfrog e paredes (leapfrog.c do original). A reflexao e feita por
 * particula logo depois do passo, o que da o mesmo resultado do reflect_bc
 * do original (que percorre todas depois).
 * ------------------------------------------------------------------------- */

// damp_reflect do original: parede inelastica com coeficiente de restituicao DAMP
static void refletir_eixo(int eixo, float parede, float *x, float *v, float *vh)
{
    const float DAMP = 0.75f;
    if (v[eixo] == 0) {
        return;
    }
    // Recua a distancia percorrida desde a colisao
    float t_batida = (x[eixo] - parede) / v[eixo];
    for (int d = 0; d < 3; d++) x[d] += -(1 - DAMP) * t_batida * v[d];
    // Reflete posicao e velocidades
    x[eixo]  = 2 * parede - x[eixo];
    v[eixo]  = -v[eixo];
    vh[eixo] = -vh[eixo];
    // Amortece
    for (int d = 0; d < 3; d++) {
        v[d]  *= DAMP;
        vh[d] *= DAMP;
    }
}

// reflect_bc do original para uma particula, com a parede de z fica em L
static void refletir(Particula *q, float L)
{
    const float min[3] = { 0, 0, 0 }, max[3] = { 1, 1, L };
    for (int e = 0; e < 3; e++) {
        if (q->x[e] < min[e]) refletir_eixo(e, min[e], q->x, q->v, q->vh);
        if (q->x[e] > max[e]) refletir_eixo(e, max[e], q->x, q->v, q->vh);
    }
}

void leapfrog_inicio(Particula *p, int n, const Fisica *f)
{
    const float dt = f->dt;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        Particula *q = p + i;
        for (int d = 0; d < 3; d++) {
            q->vh[d] = q->v[d] + dt / 2 * q->a[d];
            q->v[d] += dt * q->a[d];
            q->x[d] += dt * q->vh[d];
        }
        refletir(q, f->L);
    }
}

void leapfrog_passo(Particula *p, int n, const Fisica *f)
{
    const float dt = f->dt;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        Particula *q = p + i;
        for (int d = 0; d < 3; d++) {
            q->vh[d] += dt * q->a[d];
            q->v[d]   = q->vh[d] + dt / 2 * q->a[d];
            q->x[d]  += dt * q->vh[d];
        }
        refletir(q, f->L);
    }
}

/* ---------------------------------------------------------------------------
 * Estado inicial (sph.c do original)
 * ------------------------------------------------------------------------- */

// Funcoes indicadoras: 1 onde ha fluido no instante inicial
static int dentro(Cena c, float x, float y, float z, float L)
{
    switch (c) {
    case CENA_CAIXA: // box_indicator, com z escalado pelo comprimento
        return (x < 0.5f) && (y < 0.75f) && (z < 0.5f * L);
    case CENA_GOTA: { // circ_indicator (o raio^2 0,25^3 e o do original)
        float dx = x - 0.5f, dy = y - 0.5f, dz = z - 0.5f * L;
        return dx * dx + dy * dy + dz * dz < 0.25f * 0.25f * 0.25f;
    }
    default: // tanque: superficie inclinada em x, de y = 0,1 a y = 0,5, em todo z
        return y < 0.3f + 0.4f * (x - 0.5f);
    }
}

Particula *gerar_particulas(const Parametros *p, int *n_saida, float *massa_saida)
{
    // place_particles: malha regular de lado h / razao (h / 1,3 no original),
    // com os mesmos lacos em float
    const float hh = p->h / p->razao;
    int n = 0;
    for (float x = 0; x < 1; x += hh)
        for (float y = 0; y < 1; y += hh)
            for (float z = 0; z < p->L; z += hh)
                n += dentro(p->cena, x, y, z, p->L);

    Particula *part = alocar(sizeof(Particula) * (size_t)(n > 0 ? n : 1));
    memset(part, 0, sizeof(Particula) * (size_t)(n > 0 ? n : 1));
    int i = 0;
    for (float x = 0; x < 1; x += hh)
        for (float y = 0; y < 1; y += hh)
            for (float z = 0; z < p->L; z += hh)
                if (dentro(p->cena, x, y, z, p->L)) {
                    part[i].id   = i;
                    part[i].x[0] = x;
                    part[i].x[1] = y;
                    part[i].x[2] = z;
                    i++;
                }

    // normalize_mass: densidade com massa 1, depois a massa que leva a media
    // ponderada da densidade a rho0. As somas aqui sao em double (no original,
    // float). E o mesmo codigo em todas as versoes, entao a massa e identica.
    Fisica f;
    fisica_preparar(&f, p, 1.0f);
    Grade g;
    grade_criar(&g, p->h, p->L, 0.0f, p->L);
    grade_montar(&g, part, n);
    calcular_densidade(&g, part, 0, n, &f);
    grade_liberar(&g);
    double rho2s = 0, rhos = 0;
    for (int k = 0; k < n; k++) {
        rho2s += (double)part[k].rho * part[k].rho;
        rhos  += part[k].rho;
    }
    *massa_saida = (float)(p->rho0 * rhos / rho2s);
    *n_saida     = n;
    return part;
}
