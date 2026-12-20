# Robbie · Plano de treinamento

[Executar a v2 no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/maos.ipynb) · [Vídeo de referência dos dedos](https://raw.githubusercontent.com/Miguell-J/Robots/main/rb-008/media/maos-referencia.mp4) · [Release v1](https://github.com/Miguell-J/Robots/releases/tag/rb-008-groot-v1)

## O que rodar agora

Use uma A100 de 40 GB ou maior, habilite o segredo `HF_TOKEN` para o novo notebook e clique em **Executar tudo**. Autorize o Drive com a mesma conta do treino anterior. Uma sessão nova evita ocupar o disco local com os checkpoints da v1. Use uma sessão por vez. O bloqueio de execução vale apenas na mesma máquina. O notebook não exige um servidor MCP.

A referência é a [v1 com 1.000 passos](../milestones/rb-008-groot-v1/). O notebook lê `Robbie/rb-008/rb008-groot-auto/modelo.json` no seu Drive, valida os pesos e mantém essa pasta intacta. Para a v2 escolhemos 4.000 atualizações adicionais como primeiro orçamento de teste. A contagem de passos mede trabalho realizado. A aprovação depende das tarefas.

| Fase automática | Procedimento | Evidência gravada |
| --- | --- | --- |
| 1. Conferir a origem | Conferir índice dos pesos, tamanhos, passo acumulado, arquitetura e dimensão do estado e da ação | Caminho do checkpoint e contador inicial em `start.json` |
| 2. Calibrar os dedos | Usar o método da entropia cruzada para ajustar a amplitude de flexão da mão esquerda. Três gerações de seis candidatos. Maximizar a menor elevação final com cargas de 40, 45, 50, 55 e 60 g e exigir soltura em todas elas | `grip.json` com semente, amplitudes e elevações |
| 3. Gerar demonstrações | Repetir 12 instruções em 12 configurações, com variações de distância, alvos, luz e carga. Validar os contatos das duas mãos, alinhamento temporal e dimensões antes de treinar | 144 episódios LeRobot no disco temporário. Parâmetros em `scenarios.json` no Drive |
| 4. Ajustar GR00T N1.7 | Inicializar com os pesos da v1. Recalcular estatísticas para 42 canais. Usar lote 4, horizonte de 16 ações e uma GPU | Checkpoint intermediário e final conforme o espaço disponível |
| 5. Testar em simulação | Executar os primeiros quatro comandos de cada previsão e observar novamente. Usar as duas mãos em três cenários. Registrar falhas sem substituir as ações do modelo | `trials.json`, `results.json` e até oito vídeos da primeira configuração |
| 6. Registrar a decisão | Conferir a pontuação de cada família e as duas ordens de contato a 0,50 m | `modelo.json` indica os pesos, o resultado e `qualified`. A v1 permanece disponível mesmo se a v2 passar |

### Recuperação e orçamento

A saída privada fica em `Meu Drive/Robbie/rb-008/rb-008-groot-v2/`. Reserve 28 GB livres no Drive para duas cópias. Entre 14 GB e menos de 28 GB, só os pesos finais vão para o Drive. Com menos de 14 GB o treino para. A máquina precisa de 46 GB locais após a instalação para duas cópias ou 34 GB para uma. O Drive pode levar tempo para sincronizar. Antes de encerrar a sessão, confira se a pasta final contém o índice, as três partes dos pesos, os arquivos do processador e a avaliação.

Se a conexão cair, use **Executar tudo** de novo. O notebook procura a maior soma válida de `offset` e passo da etapa. Com espaço para as duas cópias, o primeiro ajuste grava os passos acumulados 3.000 e 5.000 como `checkpoint-2000` e `checkpoint-4000`. Cada retomada pelos pesos cria uma nova etapa com novo otimizador e nova curva de aprendizado. A última execução válida é preservada. Uma avaliação interrompida pode ser refeita sem treinar mais. Se a pontuação ficar abaixo da meta, o notebook conserva a evidência e evita repetir o treino automaticamente.

## Como medir as mãos

A ordem de [UPPER](../missions/body.py) preserva os 14 canais dos braços e punhos e acrescenta 14 por mão. Indicador, médio, anelar e mínimo têm três juntas cada e o polegar tem duas. A chave LeRobot `arms` passa a agrupar os 42 canais. O programa usa os limites angulares, de esforço e de velocidade das juntas. A marcha, a parada na estação e o recolhimento depois de tocar continuam a cargo dos controladores existentes. O teste usa instruções fixas em inglês.

O atuador da barra é a própria mão em contato no MuJoCo. A barra pode se deslocar verticalmente sob gravidade em uma guia de 12 cm. A posição da barra não é fornecida ao GR00T. O teste é restrito à elevação guiada. A câmera de avaliação mostra os dedos de perto. O modelo vê a câmera frontal, o estado articular e o texto.

| Família | Critério da sequência |
| --- | --- |
| Toque | Acertar os dois alvos na ordem solicitada, com as mãos corretas abertas e retorno controlado |
| Indicador | Apenas a falange distal do indicador escolhido toca o alvo. Erro máximo de postura dos dedos inferior a 0,25 rad |
| Fechar e abrir | Atingir a postura de flexão e depois abrir, com erro máximo inferior a 0,18 rad em cada etapa |
| Elevar e soltar | Manter contato e pelo menos 6 mm de elevação nas oito últimas amostras a 25 Hz. Voltar abaixo de 2 mm, sem contato e com a mão aberta |

São seis sequências por família. Cada uma usa a esquerda e a direita em três cenários. As estações de alcance ficam a 0,50, 0,43 e 0,79 m. As barras usam as massas de 42, 52 e 58 g. Na barra e nos gestos a base fica parada. Essas combinações ficam fora das demonstrações da v2. São testes de simulação, sem equivalência demonstrada para hardware.

**Critério proposto para a v2** · Pelo menos cinco acertos em seis por família, sucesso nas duas ordens de toque a 0,50 m e nenhuma exceção de execução. Um resultado ruim em uma mão deve ser investigado antes de ampliar o orçamento. Confira o erro articular, os contatos, o tempo de sustentação e os picos de atuação em `trials.json`.

**Evidência local** · O [controlador de referência](reference/maos.json) completou 24/24 sequências após a [calibração](reference/flexao.json). O vídeo de referência usa amplitude 0,71. A avaliação do GR00T v2 será produzida no Colab. Os ensaios do controlador demonstram que as tarefas são possíveis no simulador.

## Etapas posteriores

O programa atual vai até a decisão da v2. As metas abaixo orientam as próximas versões. Exigem novos ambientes e testes antes de automatizar o treino. Se houver regressão, o primeiro passo é separar as falhas por mão e cenário e coletar exemplos específicos, preservando os exemplos anteriores.

| Etapa planejada | Experimento | Condição proposta para avançar |
| --- | --- | --- |
| v3 · Preensão livre | Inserir corpos livres sobre mesa, calibrar atrito e oposição do polegar, treinar aproximação, pinça, elevação, transporte e soltura em recipiente | Por mão, 40/50 objetos de teste a 5 cm por 2 s e colocação no recipiente. Incluir quedas e colisões como falha |
| v4 · Duas mãos | Transferir entre mãos, estabilizar peças, variar forma, massa, pose e iluminação. Reservar famílias de objetos para avaliação | 40/50 transferências completas e manutenção da pontuação v2 e v3 |
| v5 · Locomoção | Usar o [notebook de PPO](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/robbie.ipynb) como linha de base em piso plano. Depois introduzir curvas, rampas, obstáculos, carga e perturbações no corpo inteiro | Em 100 trajetos reservados, concluir 90 sem queda, colisão indevida ou excesso de atuação. Comparar com a marcha de tripé |
| v6 · Missões em linguagem natural | Estender o planejador a habilidades aprovadas, medir progresso após cada ação, treinar recuperação e recusa de ordens ambíguas | Avaliar 100 pedidos novos em português. Medir conclusão integral, escolha do objeto, pedidos de esclarecimento e falhas por etapa |
| v7 · Robustez e engenharia | Variar ruído, atrasos, inércia, atrito e falhas de sensores. Medir piores casos em sementes separadas. Revisar atuadores, forças de contato e parada independente | Revisão de engenharia e testes em bancada antes de qualquer transferência física |

Os resultados e o código podem ser publicados separadamente. Os pesos permanecem privados no Drive. Built on NVIDIA Cosmos.
