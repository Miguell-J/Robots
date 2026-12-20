# Missões do Robbie no MuJoCo

Para continuar a partir da v1, abra [Braços e mãos no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/maos.ipynb). O [plano da v2](../docs/treinamento.md) descreve a avaliação com 42 canais. Os comandos abaixo usam a interface da v1, com 14 canais.

[Abrir o Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/missions.ipynb) · [Vídeo de referência](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/mission.mp4) · [Dados de exemplo](sample/)

A cena tem dois alvos esféricos laranja e uma estação a uma distância conhecida da pose inicial. O robô pode se aproximar em linha reta, alcançar um ou dois alvos e recolher o braço entre os contatos. A simulação termina com erro se a mão não alcançar o alvo correto, se houver colisão inesperada entre os elos verificados ou se os limites de esforço e velocidade forem excedidos. A saída JSON registra a ordem confirmada e os picos em frações dos limites das juntas.

## Reproduzir a missão

Execute em `rb-008/` com Python 3.12, FFmpeg com H.264, ffprobe e EGL para capturar vídeo. Para executar somente a física, omita `--video`. Use um caminho novo para cada gravação.

```bash
python -m pip install -r requirements-missions.txt
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
python -m missions.run --distance 0.5 --targets right left --video runs/mission.mp4
python -m unittest discover -s tests -v
```

A posição nominal da estação aceita 0, 0,3, 0,5, 0,75 e 1 m. O comando aceita `left` ou `right`, isolados ou em sequência sem repetição. Na missão filmada o Robbie percorreu 0,475 m no eixo X, com desvio lateral de −0,023 m. O contato ocorreu primeiro à direita e depois à esquerda. O tempo simulado foi de 11,36 s. Os picos atingiram 83,85% da velocidade e 70,31% do torque nominais. Os dez ensaios locais combinaram as cinco distâncias e as duas ordens de toque em piso plano.

## O que cada modelo controla

| Etapa | Referência executada | Opção com pesos |
| --- | --- | --- |
| Ordem | Lista de lados validada antes de andar | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) recebe a câmera frontal e a instrução em português. A resposta precisa corresponder ao esquema de alvos |
| Aproximação | Marcha CEM, distância medida pela pose do simulador e parada com tolerância longitudinal de 5 cm | As pernas mantêm o mesmo controlador durante os testes dos braços |
| Alcance | Cinemática inversa com jacobiano amortecido e posição conhecida do alvo | [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f) ajustado para prever 14 posições articulares |
| Verificação | Contato físico mão/alvo, retorno à posição neutra, estabilidade, torque e velocidade | Mesmos critérios. Uma falha da rede encerra a missão |

O controle de pernas e braços atualiza os alvos a 50 Hz e os torques a 400 Hz. A câmera virtual fica junto à cabeça. O renderizador separado reutiliza as 274 malhas e não altera a física. A cintura permanece com alvo zero e os dedos têm alvo de abertura constante. O movimento da base e a reação ao contato são simulados. O sistema ainda não localiza estações desconhecidas, desvia de obstáculos, segura objetos ou realiza missões abertas. A validação do JSON não garante que a ordem interpretada corresponda ao pedido.

## Dados e ajuste

O notebook começa com a missão local. Ative `qwen` para experimentar a interpretação de linguagem em GPU. Para o ajuste, selecione uma A100 com pelo menos 40 GB, solicite acesso ao [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B), configure o segredo `HF_TOKEN` no Colab e ative `treinar`. A configuração segue o [guia de hardware da NVIDIA](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/getting_started/hardware_recommendation.md). Use FFmpeg 4 a 7 no ambiente do TorchCodec 0.8. O notebook cria um ambiente separado para as dependências oficiais, salva checkpoints no Drive e permite retomar o treino. A GPU acelera as redes. A dinâmica do MuJoCo usa CPU.

Cada um dos oito episódios de exemplo registra o alcance até o contato. São 299 pares de estado e alvo em radianos com RGB 336 × 224 a 25 Hz. Cada linha traz o estado e a imagem antes do comando, que vale por dois ciclos de controle. O [esquema](sample/meta/info.json) fixa os sete eixos esquerdos seguidos pelos sete direitos. A [configuração](groot_config.py) usa uma janela de 16 ações relativas ao estado. Na inferência, a API da NVIDIA devolve alvos físicos decodificados. O adaptador executa até quatro antes de observar novamente.

Para criar dados adicionais a partir de posições iniciais variadas, use uma nova pasta e mantenha a mesma versão da geometria. O simulador grava somente episódios completos.

```bash
python -m missions.dataset --pairs 12 --out runs/demos
```

No ambiente Python 3.12 do [código NVIDIA fixado](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f), com MuJoCo 3.3.0 instalado, execute os comandos abaixo em `rb-008/`. A variável `GROOT` indica a raiz do checkout oficial. O primeiro comando valida os dados e calcula as estatísticas sem baixar pesos.

```bash
python -m missions.train --repo "$GROOT" --data runs/demos
python -m missions.train --repo "$GROOT" --data runs/demos --out runs/groot --steps 100
python -m missions.run --targets right left --checkpoint runs/groot/checkpoint-100
python -m missions.run --request "Toque primeiro o alvo direito e depois o esquerdo" --checkpoint runs/groot/checkpoint-100
```

Os dados servem para verificar a interface. O controlador de referência tem acesso direto às coordenadas dos alvos. A política aprendida recebe apenas imagem, estado dos braços e instrução. Aumentar o número de pares varia a distância de aproximação, com pouca diversidade visual. Antes de concluir que a rede generaliza, separe cenas de avaliação, varie posições laterais, iluminação e objetos e compare a taxa de sucesso, falhas de contato e picos de atuação. O exemplo de 100 passos testa o fluxo e não estabelece convergência.

## Verificações realizadas

- O leitor oficial da NVIDIA processou os oito arquivos Parquet e calculou as estatísticas de estado, ação e ação relativa. O ffprobe contou os quadros de cada MP4.
- O teste do adaptador usa uma política simulada. O notebook valida a decodificação pelo TorchCodec no ambiente de treino antes de carregar pesos. O [marco v1](../milestones/rb-008-groot-v1/) registra o ajuste do GR00T em A100 e a inferência nas duas tarefas. A avaliação usa instruções fixas e não mede o planejamento com Qwen.
- O teste de desempenho local mediu cinco repetições de três trajetórias de 300 passos com `OPENBLAS_NUM_THREADS=1`. A mediana caiu de 0,734 para 0,650 s ao agrupar as reduções de velocidade e torque dos oito subpassos e evitar cópias de índices contíguos. O deslocamento final, os picos e a pontuação permaneceram idênticos no ensaio. O resultado depende da máquina.

## Treino automático no Colab

O [notebook de treino](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/treino.ipynb) executa uma versão fixa de [missions.colab](colab.py). Selecione A100 de 40 GB ou superior, habilite o segredo `HF_TOKEN` e execute a célula. Autorize o Drive no início. Use uma única sessão de treino. O bloqueio de execução simultânea vale apenas na mesma máquina.

O programa gera 25 pares de demonstrações com distâncias determinísticas. Ele considera os pesos de `rb008-groot-v1` e os deste fluxo em `rb008-groot-auto`. Se encontrar apenas checkpoints ilegíveis, interrompe o treino e preserva a pasta. Uma nova etapa de ajuste usa um novo otimizador e um novo agendamento. O nome `checkpoint-N` registra os passos da etapa atual. Some o campo `offset` de `start.json` para obter o total acumulado. A gravação intermediária ocorre na metade dos passos restantes se houver 28 GB livres no Drive. Com menos de 14 GB, o treino para antes de instalar o GR00T.

Se o Colab encerrar a sessão, execute novamente para recuperar o último conjunto de pesos persistido. A pasta temporária da máquina pode desaparecer na desconexão. O notebook não apaga os treinos anteriores. A gravação final usa `Meu Drive/Robbie/rb-008/rb008-groot-auto/modelo.json` para indicar o caminho relativo à pasta `rb-008`. As avaliações independentes usam a estação a 0,5 m. Confira os contatos em `eval-*/results.json`. A meta de passos e dois vídeos não estabelecem generalização.

## Recuperação de treino no Colab

Se uma chamada a `missions.train` terminar com código 2, confira as linhas de diagnóstico acima do traceback. Uma pasta de saída existente sem `--resume` gera esse código antes de iniciar o treinamento. A montagem bem-sucedida do Drive não comprova que todos os arquivos sincronizaram.

Na sessão atual, esta célula consulta o que o próprio Colab enxerga. Ela atualiza o código local e usa as variáveis do notebook sem alterar checkpoints.

```python
run("git", "pull", "--ff-only", cwd=root)
!{py} -m missions.checkpoints "{out}"
```

| Resultado | Campos na célula de treino |
| --- | --- |
| O checkpoint mais recente tem pesos e arquivos de retomada | Mantenha `nome` e os mesmos dados. Marque `retomar`, deixe `pesos_iniciais` vazio e informe o total desejado de `passos`. |
| Há pesos completos, mas falta o estado do otimizador | Escolha um `nome` novo, desmarque `retomar` e preencha `pesos_iniciais` com o caminho completo da pasta do checkpoint verificado. Os passos são adicionais. O otimizador e o agendamento recomeçam. |
| Faltam partes dos pesos | Aguarde a sincronização e repita a verificação. Use uma pasta anterior verificada para iniciar um novo ajuste. Mantenha os originais intactos. |

O diagnóstico confere o índice, os cabeçalhos, os tamanhos dos tensores e a presença dos arquivos de estado de uma GPU. Ele não desserializa o otimizador nem comprova a integridade de cada valor. Use apenas arquivos do seu próprio treino. A opção `somente_pesos` reduz o consumo de armazenamento e desativa a retomada completa. Reserve espaço para checkpoints temporários, estados do otimizador e a cópia final do modelo. Verifique tanto o disco do Colab quanto a cota do Drive. A célula de avaliação verifica o checkpoint mais recente antes de carregá-lo.
