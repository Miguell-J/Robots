# RB-008 · Robbie

[Catálogo RB](../) · [Modelo e verificações](model/) · [Diagramas](docs/) · [Treinamento](rl/) · [Abrir no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/robbie.ipynb)

Robbie é um hexápode com dois braços e mãos articuladas. Os 69 eixos se distribuem entre pernas, tronco, cabeça, braços e mãos. A carcaça digital está concluída. O modelo físico ainda usa massas, inércias e limites de atuação estimados.

![Robbie em estúdio](model/renders/estudio.png)

Para explorar o conjunto, baixe [viewer.html](model/viewer.html) e abra o arquivo localmente em um navegador com WebGL 2. O visualizador inclui a geometria. Também há um [GLB em metros](model/rb-008.glb) para importar em ferramentas 3D.

## Próximo treino · braços e mãos

[**Executar tudo no Colab**](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/maos.ipynb) · [Plano e critérios](docs/treinamento.md) · [Vídeo de referência das mãos](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/maos-referencia.mp4) · [Release v1](https://github.com/Miguell-J/Robots/releases/tag/rb-008-groot-v1)

O treino v2 usa os pesos privados da v1 e acrescenta os 28 eixos dos dedos aos 14 canais de braços e punhos. O notebook calibra a flexão, gera 144 demonstrações e testa o candidato em 24 sequências. O vídeo das mãos mostra o controlador que gera as demonstrações.

## Missões simuladas

[**Reproduzir o treino v1 no Colab**](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/treino.ipynb) · O ajuste para alcance dos braços usa 50 demonstrações, soma 1.000 passos e grava pesos e duas tentativas de contato no Drive.

[Executar no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/missions.ipynb) · [Assistir à missão](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/mission.mp4) · [Guia de adaptação](missions/) · [Demonstrações](missions/sample/)

O simulador de corpo inteiro usa os 69 eixos. Robbie anda até uma estação em posição conhecida, toca dois alvos na ordem pedida e recolhe os braços. O vídeo usa marcha de tripés e cinemática inversa. O notebook permite testar Qwen3-VL para interpretar a ordem e ajustar GR00T N1.7 para controlar os braços. No [marco rb-008-groot-v1](milestones/rb-008-groot-v1/), o modelo ajustado completou as duas tentativas de contato a 0,50 m. [Assistir à comparação](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/rb-008-groot-v1.mp4).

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

## Estrutura

![Divisão dos 69 eixos do Robbie](docs/estrutura.png)

A [documentação de engenharia](model/) descreve os três arquivos do mesmo robô. O treino PPO de marcha usa 45 eixos superiores fixos. O adaptador de missões combina o URDF completo com a base livre em memória. **Com os braços baixos, girar a cintura a 90° causa interferência entre as mãos e os fêmures.** A trava do visualizador não atua no URDF.

## Teste local

Execute a partir desta pasta com Python 3.12 e FFmpeg em Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-missions.txt
python -m unittest discover -s tests -v
```

Os testes conferem a geometria referenciada, inércias, limites, equilíbrio por jacobianos, API Gymnasium, controle de torque, detecção de queda e reprodução das três marchas. Consulte também a [rotina de integração contínua](../.github/workflows/rb-008.yml).
