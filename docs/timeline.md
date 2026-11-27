# Linha do tempo

## 27/11/2026

- Trabalho do mestrado definido: fases paralelas (não coordenador/trabalhador),
  MPI puro × híbrido, uma aplicação pesada em comunicação e outra em cálculo.
- Pesada em comunicação: o SGD gossip do T4, copiado para `sgd/` com o código,
  os scripts, os docs e os resultados.
- Pesada em cálculo: SPH. O Jacobi 2D foi descartado pelo professor (carga
  insuficiente). Ele pediu para paralelizar um código pronto, então a base é o
  SPH 3D do Bindel (CS 5220, Cornell, 2014), em `sph/original/`.
- `sph/` criado: serial com grade de células, versão em fases paralelas por
  faixas em z (MPI e híbrido do mesmo fonte), medições por fase como no SGD.
  Decisões:
  - soma por partícula em ordem de id, para o resultado não depender de P e T.
  - fantasmas numa margem de 2,1 h, para uma troca só por passo.
  - energia somada em inteiro (exata), para o critério parar no mesmo passo.
  - dt padrão 1e-3 (o original usa 1e-4 e levaria ~40 mil passos para parar).
  - cena `tanque` num canal de comprimento L: carga equilibrada entre as faixas
    e tamanho do problema controlado por L sem mudar a dinâmica.
- Medido localmente: ~1 µs por partícula por passo. O tanque para em 4.100 a 4.600
  passos com eps = 0,05. Com L = 32 (~175 mil partículas), ~1.000 fantasmas e
  ~45 KB por processo por passo com P = 4, 32 ou 64.
- `--razao` > 1,3 explodiu nos testes (1,6 e 2,0, com dt até 2,5e-4).
- `sph/scripts/validar.sh` com 0 falhas.
