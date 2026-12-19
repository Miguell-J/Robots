# Diagramas do Robbie

Gerados com [Archify 3.4.0](https://github.com/tt-a1i/archify/tree/7b8bf79125ce839b775cb5d538976f041ebaa3e2/archify) em português. Baixe o HTML e abra no navegador para explorar os detalhes.

## Estrutura mecânica

[Interativo](estrutura.html) · [Fonte](estrutura.json) · [URDF](../model/rb-008.urdf)

![Distribuição dos eixos](estrutura.png)

## Treinamento com PPO

[Interativo](treino.html) · [Fonte](treino.json) · [Ambiente](../rl/env.py)

![Controle e simulação com PPO](treino.png)

## Regeneração

Com Node.js, Chromium e a variável `ARCHIFY` apontando para a pasta `archify` do código acima, execute nesta pasta em uma cópia de trabalho. Os arquivos de revisão ficam locais. As prévias PNG são capturas dos SVGs em tema claro com escala 2×.

```bash
node "$ARCHIFY/bin/archify.mjs" finalize tree estrutura.json estrutura.html --quality showcase --json
node "$ARCHIFY/bin/archify.mjs" finalize workflow treino.json treino.html --quality showcase --json
node "$ARCHIFY/bin/export-svg.mjs" estrutura.html estrutura.svg light
node "$ARCHIFY/bin/export-svg.mjs" treino.html treino.svg light
```

O código incorporado aos HTML está sujeito às [licenças e avisos do Archify](archify/NOTICE).
