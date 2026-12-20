# Robots · Série RB

[![Verificações do RB-008](https://github.com/Miguell-J/Robots/actions/workflows/rb-008.yml/badge.svg?branch=main)](https://github.com/Miguell-J/Robots/actions/workflows/rb-008.yml)
[![GR00T v1](https://img.shields.io/badge/RB--008-GR00T%20v1-772940)](https://github.com/Miguell-J/Robots/releases/tag/rb-008-groot-v1)
[![Licença do código](https://img.shields.io/badge/c%C3%B3digo-MIT-475569)](LICENSE)

Modelos robóticos para estudar como a geometria, a distribuição de massa e o controle articular afetam a locomoção e a manipulação. Cada projeto da série RB reúne a descrição mecânica, o simulador, os experimentos de aprendizagem e os testes que sustentam os resultados publicados.

| Modelo | Arquitetura | Eixos articulados | Último marco experimental |
| --- | --- | ---: | --- |
| [**RB-008 · Robbie**](rb-008/) | Base hexápode, tronco humanoide e duas mãos de cinco dedos | 69 | [Alcance bilateral com GR00T N1.7](rb-008/milestones/rb-008-groot-v1/) |

<p align="center">
  <a href="rb-008/model/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="rb-008/model/renders/geral.png">
      <img src="rb-008/model/renders/estudio.png" width="600" alt="Robbie em postura neutra, com os seis pés apoiados e os braços ao lado do tronco">
    </picture>
  </a>
</p>

<p align="center">
  <a href="rb-008/model/">Engenharia mecânica</a> ·
  <a href="rb-008/docs/">Diagramas</a> ·
  <a href="rb-008/README.md#aprendizado-de-marcha">Evolução da marcha</a> ·
  <a href="https://github.com/Miguell-J/Robots/releases/download/rb-008-groot-v1/rb-008-groot-v1.mp4">Vídeo do marco v1</a>
</p>

## RB-008 em simulação

Robbie alterna dois tripés para caminhar. Ao chegar à estação, estabiliza a base sobre seis pés e move o braço indicado pela instrução. Essa divisão permite avaliar o alcance com a mesma estratégia de aproximação em todos os ensaios.

| Experimento | Resultado observado no MuJoCo | Alcance da evidência |
| --- | --- | --- |
| [Marcha por entropia cruzada](rb-008/media/gait.json) | 1,296 m em 6 s, média de **0,216 m/s** | Piso plano do próprio ajuste. A meta era 0,25 m/s |
| [GR00T v1 · braços e punhos](rb-008/milestones/rb-008-groot-v1/result.json) | **2/2** contatos com retorno à postura neutra | Uma tentativa por lado a 0,50 m, com os dedos abertos |
| [Controle de referência das mãos](rb-008/docs/reference/maos.json) | **24/24** sequências de toque, gesto e elevação guiada | Controlador que gera as demonstrações. A avaliação do GR00T v2 está pendente |

Os dois contatos da v1 verificam a execução das instruções nessa estação. Para estimar a taxa de sucesso em novas condições, é preciso variar a cena e repetir cada tarefa.

## Quanto custa passar de seis apoios para três?

Na postura neutra do RB-008, a projeção do centro de massa fica dentro dos dois tripés. Ao retirar a carga de três pés, o pico de utilização do torque nominal nas pernas sobe de 22,6% para 69,5%, um fator de **3,08**. A geometria permanece fixa nos dois cálculos.

| Apoios ativos | Margem até a borda do polígono | Menor pico de utilização de torque nas pernas |
| --- | ---: | ---: |
| Seis pés | 750,6 mm | 22,6% |
| Tripé A ou B | 365,9 mm | 69,5% |

O [cálculo estático](rb-008/model/src/statics.py) distribui as reações verticais $f$ entre os pés ativos para minimizar o maior esforço relativo das juntas. Para uma massa nominal de 84,89 kg, sem carga nas mãos e com o corpo imóvel, resolve-se

$$
\min_{f \ge 0}\ \left\|D^{-1}\left(\tau_g-J_z^\top f\right)\right\|_\infty
\qquad
\text{sujeito a}\quad
\mathbf{1}^\top f = mg,\quad P f = mg\,c_{xy}.
$$

As colunas de $P$ são as posições horizontais dos apoios e $c_{xy}$ é a projeção do centro de massa. As igualdades impõem equilíbrio de forças verticais e de momentos em torno dos eixos horizontais. O termo $J_z^\top f$ converte reações em torques articulares, $\tau_g$ representa a compensação da gravidade e $D$ reúne os limites nominais de torque na diagonal.

A margem geométrica indica quanto a projeção do centro de massa pode se deslocar até a borda mais próxima. O esforço relativo indica quanta capacidade de atuação essa postura exige. Durante a marcha, acelerações e impactos também influenciam as cargas.

[Polígonos de apoio](rb-008/model/checks/apoios.svg) · [Forças e torques por junta](rb-008/model/checks/statics.json) · [Interferências e limites do modelo](rb-008/model/README.md#movimento-e-interferências)

## Reproduzir os experimentos

| Objetivo | Ponto de partida | Requisitos |
| --- | --- | --- |
| Executar uma missão com cinemática inversa | [Teste local](rb-008/README.md#teste-local) | Linux, Python 3.12 e FFmpeg. Dispensa pesos e GPU |
| Ajustar a v1 para alcançar os alvos | [Abrir treino v1 no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/rb-008-groot-v1/rb-008/notebooks/treino.ipynb) | A100 de 40 GB ou maior, `HF_TOKEN` e Drive |
| Acrescentar os 28 eixos dos dedos | [Abrir treino v2 no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/maos.ipynb) | Mesmo ambiente, pesos da v1 no Drive e 28 GB livres recomendados |
| Treinar uma política de marcha com PPO | [Ambiente e protocolo](rb-008/rl/) | Experimento independente com 24 juntas das pernas |

Na v2, use **Executar tudo** para calibrar a flexão, gerar 144 demonstrações, treinar e avaliar o modelo. O [plano de treinamento](rb-008/docs/treinamento.md) define os critérios de aprovação por tarefa e as próximas etapas, da preensão de objetos livres às missões em linguagem natural.

## Organização e licença

O identificador `rb-NNN` acompanha o projeto mecânico. As versões de treinamento recebem nomes próprios, como [`rb-008-groot-v1`](https://github.com/Miguell-J/Robots/releases/tag/rb-008-groot-v1). Cada novo robô mantém dependências, modelos, testes e resultados em seu diretório. Os pesos ajustados ficam no Drive privado.

O [código tem licença MIT](LICENSE). Consulte os [avisos do Archify](rb-008/docs/archify/NOTICE) e os [termos dos modelos usados no RB-008](rb-008/milestones/rb-008-groot-v1/). Built on NVIDIA Cosmos.
