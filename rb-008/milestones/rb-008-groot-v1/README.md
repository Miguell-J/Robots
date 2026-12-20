# RB-008 · GR00T v1

Robbie tocou o alvo esquerdo com a mão esquerda e o direito com a direita em duas execuções independentes no MuJoCo, com a estação a 0,50 m. O controlador de tripé fez a aproximação. O GR00T comandou 14 juntas dos braços e punhos a partir de imagens, posições articulares e instruções. O controlador de posição manteve os dedos abertos e recolheu os braços. Duas tentativas em uma estação não medem generalização.

[Ver as duas tentativas](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/rb-008-groot-v1.mp4) · [Resultado](result.json) · [Histórico de treino](training.csv) · [Reproduzir o fluxo no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/rb-008-groot-v1/rb-008/notebooks/treino.ipynb)

| Ensaio | Contato e retorno | Tempo simulado |
| --- | --- | ---: |
| Esquerda | Sucesso | 7,60 s |
| Direita | Sucesso | 7,64 s |

A etapa começou com os pesos do passo 200 e um novo otimizador. O ajuste em A100 completou mais 800 passos, com 50 episódios sintéticos e 1.875 amostras sincronizadas. O CSV soma 200 ao contador da etapa. A perda média foi 1,07149. O nome do checkpoint final é `checkpoint-800` e o total acumulado é 1.000.

O notebook consulta `Robbie/rb-008/rb008-groot-auto/modelo.json` no Drive montado. Esse arquivo indica onde estão os pesos da execução local. Os arquivos binários do GR00T ficam fora da árvore Git. O manifesto informa os tamanhos observados no Drive. Reexecutar o treino com os mesmos parâmetros não garante pesos idênticos.

Base [GR00T N1.7 3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) sob a [licença de modelos abertos da NVIDIA](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Built on NVIDIA Cosmos. Os pesos não estão cobertos pela licença MIT do código deste repositório. Resultados exclusivos de simulação.
