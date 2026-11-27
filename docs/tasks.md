# Tarefas

Marcar `[x]` ao concluir e registrar em [timeline.md](timeline.md).

## 0. Infraestrutura

- [x] Repositório com `sgd/` (vindo do T4) e `sph/` (novo).
- [ ] Transcrever o enunciado e a rubrica do Moodle em `docs/problema.md`.
- [ ] Confirmar com o professor as configurações (MPI 32/64, híbrido 4 × 8/16).
- [ ] Confirmar com o professor o SPH como aplicação pesada em cálculo.

## 1. SGD (pesado em comunicação)

- [x] Código, validação e experimentos do T4 (`sgd/resultados/`).
- [ ] Ajustar `sgd/scripts/submete.sh` e o caminho do projeto no Atlantica
      (o T4 usava `~/T4-PPGrad`).
- [ ] Decidir se os resultados do T4 bastam ou se roda de novo junto com o SPH.
- [ ] Rodar com `k = 1` (troca dominante) além do `k = 2` do T4.

## 2. SPH (pesado em cálculo)

- [x] Código original do Bindel em `sph/original/` (com a correção dele).
- [x] `sph_serial`: grade de células, soma por partícula em ordem de id,
      critério de parada pela velocidade RMS.
- [x] `sph_fp` / `sph_fp_omp`: faixas em z, fantasmas de 2,1 h, troca única por
      passo (migração + fantasmas), soma exata da energia.
- [x] `scripts/validar.sh`: MPI e híbrido idênticos à serial (P até 16, alcance 2),
      dam break, parada pelo eps, física igual à do original.
- [x] Scripts do Atlantica (`teste`, `calibra`, `serial`, `comparacao`, `escala`).
- [ ] Etapa `teste` no Atlantica (afinidade das threads, processos por nó).
- [ ] Etapa `calibra`: escolher L (tempo da serial, razão troca/cálculo no MPI 64).
- [ ] Medir quanto a grade montada em série pesa no híbrido com 16 threads.
- [ ] (Opcional) gravar quadros para um vídeo na apresentação.

## 3. Análise e entrega

- [ ] Script de análise do SPH (pode partir do `sgd/scripts/analise.py`).
- [ ] Gráficos comparando as duas aplicações (razão troca/cálculo, speedup).
- [ ] Relatório no modelo do professor.
