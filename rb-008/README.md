# RB-008 · Robbie

[Catálogo RB](../) · [Modelo mecânico](model/) · [Diagramas](docs/) · [Resultados da v1](milestones/rb-008-groot-v1/) · [Plano de treinamento](docs/treinamento.md) · [Teste local](#teste-local)

Robbie combina seis pernas com dois braços de sete eixos e duas mãos articuladas. O simulador permite trocar a estratégia de alcance sem alterar a marcha, a dinâmica de contato ou os critérios de sucesso. O experimento central mede se a mão solicitada atinge o alvo correto e retorna à postura neutra.

<p align="center">
  <img src="model/renders/alcance.png" width="580" alt="Robbie com os dois braços elevados sobre o conjunto de seis pernas">
</p>

[Visualizador offline](model/viewer.html) · [GLB em metros](model/rb-008.glb) · [URDF completo](model/rb-008.urdf) · [Inspeção da mão](model/renders/maos.png)

Baixe `viewer.html` e abra o arquivo localmente em um navegador com WebGL 2. A geometria está incorporada ao arquivo.

## Resultados e treinamento

| Etapa | O que controla | Como executar |
| --- | --- | --- |
| [Missão de referência](missions/) | Marcha de tripés e alcance por cinemática inversa. Interpretação opcional da ordem com Qwen3-VL | [Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/missions.ipynb) · [Vídeo](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/mission.mp4) · [Amostras](missions/sample/) |
| [GR00T v1](https://github.com/Miguell-J/Robots/releases/tag/rb-008-groot-v1) | 14 juntas dos braços e punhos. Os dedos ficam abertos | [Reproduzir treino](https://colab.research.google.com/github/Miguell-J/Robots/blob/rb-008-groot-v1/rb-008/notebooks/treino.ipynb) · [Comparar os lados](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/rb-008-groot-v1.mp4) |
| [GR00T v2](docs/treinamento.md) | 42 juntas, incluindo os dedos. Treino preparado para continuar da v1 | [**Treinar mãos no Colab**](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/maos.ipynb) · [Vídeo do controlador de referência](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/maos-referencia.mp4) |
| [Marcha com PPO](rl/) | 24 juntas das pernas com a parte superior fixa | [Treinar locomoção](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/robbie.ipynb) |

**Marco v1.** Foram 1.000 passos acumulados com 50 episódios e 1.875 amostras sincronizadas. Em duas execuções independentes a 0,50 m, Robbie completou o contato e o retorno à esquerda em 7,60 s e à direita em 7,64 s. A aproximação e o recolhimento dos braços usam controladores programados. O [registro do experimento](milestones/rb-008-groot-v1/) identifica a versão do código e o reinício do otimizador no passo 200.

**Próximo ensaio.** A v2 acrescenta flexão e abertura da mão, toque com o indicador e elevação de uma barra em guia vertical. Cada mão tem quatro dedos com três juntas e um polegar com duas. O [controlador de referência](docs/reference/maos.json) completou as 24 sequências de avaliação. A política aprendida passará pelos mesmos testes após 4.000 atualizações adicionais. A barra guiada restringe o movimento a um eixo. A preensão de objetos livres fica para a v3.

## Arquitetura de controle

![Distribuição dos 69 eixos do Robbie](docs/estrutura.png)

A [simulação de corpo inteiro](missions/body.py) distribui os eixos entre pernas (24), cintura e cabeça (3), braços e punhos (14) e dedos (28). A base livre acrescenta três coordenadas de translação e um quatérnio unitário. Assim, o robô tem 76 coordenadas de posição e 75 componentes de velocidade. A barra guiada, quando presente, adiciona um grau de liberdade à cena.

| Camada | Período | Operação |
| --- | ---: | --- |
| Previsão GR00T | Até 160 ms de tempo simulado entre consultas durante o alcance | Recebe imagem RGB de 336 × 224, estado articular e instrução. Prevê 16 ações e executa até quatro antes de observar novamente |
| Ação de manipulação | 40 ms | Mantém cada comando durante dois ciclos de controle |
| Referências articulares | 20 ms | Limita a variação dos alvos de posição |
| Dinâmica e atuação | 2,5 ms | Recalcula os torques, integra o estado e mede os contatos |

### Da posição do alvo aos ângulos do braço

O [gerador de demonstrações](missions/skills.py) calcula a posição da falange distal em uma cópia cinemática do robô. Para o braço ativo, $q$ contém sete ângulos e $J$ é o jacobiano de posição de dimensão $3 \times 7$. A cada iteração, o erro cartesiano $e_k = p_{\mathrm{ref}} - p(q_k)$ determina o incremento por mínimos quadrados amortecidos.

$$
q_{k+1} = \Pi_{\mathcal Q}\left(q_k + J_k^\top
\left(J_k J_k^\top + 10^{-3} I_3\right)^{-1} e_k\right)
$$

A projeção $\Pi_{\mathcal Q}$ respeita os intervalos articulares. A referência fica 38 mm antes do centro do alvo ao longo de X. O algoritmo aceita erro inferior a 2 mm e interrompe a busca após 18 iterações. A convergência indica que existe uma postura candidata. O contato medido durante a execução determina o sucesso da tarefa.

### Das referências ao torque

Para cada junta, o controlador combina compensação $b$, erro de posição e amortecimento. Antes da restrição de velocidade, o torque é

$$
\hat{\tau}_i = \operatorname{clip}\left(
b_i + k_{p,i}(q_i^\star-q_i)-k_{d,i}\dot q_i,
-\tau_{i,\max},\tau_{i,\max}
\right).
$$

Nas [pernas](rl/control.py), $b$ vem do equilíbrio estático sobre seis pés. Na [parte superior](missions/body.py), o MuJoCo calcula a compensação a partir do estado atual. Quando a velocidade atinge ou supera o limite nominal em módulo, o controlador zera o torque se $\hat{\tau}_i \dot q_i > 0$ e conserva o torque de frenagem. O simulador mede os picos porque a inércia e as forças externas ainda podem levar a junta além do limite.

### Limites de engenharia

A carcaça digital está concluída. Massas, inércias e limites dos atuadores ainda são estimativas. **Ao girar a cintura a 90° com os braços baixos, as duas mãos interferem com os fêmures.** A trava do visualizador não atua no URDF. A [análise de interferências](model/README.md#movimento-e-interferências) documenta as posturas examinadas e as limitações das caixas de colisão.

## Aprendizado de marcha

![Oitava geração da marcha do Robbie no MuJoCo](media/marcha.webp)

Cada vídeo mostra seis segundos de simulação em piso plano. A linha dourada marca a origem e a grade tem espaçamento de 0,5 m. Os pontos indicam contato dos pés esquerdos e direitos, da frente para trás. A câmera acompanha a pelve.

| Vídeos MP4 | Candidatos avaliados | Avanço em X | Velocidade média | Pontuação |
| --- | ---: | ---: | ---: | ---: |
| [Início](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/robbie-00.mp4) | 0 | -0,025 m | -0,004 m/s | 0,051 |
| [Geração 1](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/robbie-01.mp4) | 16 | 0,847 m | 0,141 m/s | 0,553 |
| [Geração 8](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/robbie-08.mp4) | 128 | 1,296 m | 0,216 m/s | 0,847 |

O método de entropia cruzada (CEM) ajustou frequência, meia passada, elevação, fase e compressão de apoio de uma marcha de tripés alternados. A alternância foi programada. A cada geração, os quatro melhores candidatos entre 16 orientaram a próxima distribuição. A pontuação considera a meta de 0,25 m/s e penaliza oscilação, desvio lateral, inclinação, esforço e queda. O [histórico](media/gait.json) registra o melhor resultado acumulado de cada geração.

O controle dos tornozelos usa ganho derivativo de 8 N·m·s/rad. A busca penaliza ultrapassagens de velocidade. A cada 2,5 ms, o simulador registra o pico de velocidade e de torque em relação ao limite de cada junta. O teste de reprodução exige que os três vídeos permaneçam dentro desses limites nominais. A média final ficou abaixo da meta. Estes ensaios usam o mesmo cenário da otimização. Faltam ensaios com perturbações, pisos e cargas diferentes. Os [experimentos com PPO](rl/) usam outra política, que recebe observações e comanda as juntas diretamente.

## Teste local

Execute a partir desta pasta com Python 3.12 e FFmpeg em Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-missions.txt
python -m unittest discover -s tests -v
python -m missions.run --distance 0.5 --targets right left
```

O último comando executa a missão de referência em CPU, sem carregar pesos. A saída esperada inclui `"completed": ["right", "left"]` e aproximadamente 11,36 s de tempo simulado. Para gravar a execução, consulte as [instruções de captura com EGL](missions/README.md#reproduzir-a-missão).

Os testes conferem a geometria referenciada, inércias, limites, equilíbrio por jacobianos, API Gymnasium, controle de torque, detecção de queda e reprodução das três marchas. Consulte também a [rotina de integração contínua](../.github/workflows/rb-008.yml).
