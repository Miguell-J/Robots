# Locomoção do RB-008

[Abrir notebook no Colab](https://colab.research.google.com/github/Miguell-J/Robots/blob/main/rb-008/notebooks/robbie.ipynb) · [Ver os vídeos](../README.md#aprendizado-de-marcha) · [Código do ambiente](env.py)

![Fluxo de treinamento do Robbie](../docs/treino.png)

## Treinar com PPO

No Colab, selecione o acelerador e execute o notebook em uma sessão nova. Ele preserva o PyTorch do ambiente, testa o modelo e cria uma pasta por execução. O Drive é opcional e permite recuperar checkpoints após perder a sessão. O modo `auto` usa CUDA quando disponível. O MuJoCo roda na CPU e cada ambiente paralelo usa um processo. Para esta rede pequena, compare os passos por segundo em CPU e GPU antes de ampliar o orçamento. Ajuste o número de processos à memória disponível.

Para execução local, use o [ambiente Python](../README.md#teste-local) e execute **na pasta rb-008**. Para CPU em Linux, é possível instalar antes o PyTorch com `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`.

```bash
python -m pip install -r requirements-rl.txt
python -m rl.train --task stand --steps 65536 --out runs/stand
python -m rl.train --task walk --steps 65536 --envs 2 --device auto --out runs/walk
python -m rl.train --task walk --steps 32768 --resume runs/walk/policy.zip --out runs/continuacao
```

O treino salva `run.json` com semente, versões, ordem das juntas e hashes das entradas, checkpoints periódicos e `policy.zip`. Os passos adicionais são arredondados para completar coletas de 256 passos por ambiente. A retomada carrega a política e o otimizador e reinicia o simulador. Carregue apenas checkpoints confiáveis e compatíveis. Os diretórios de saída devem ser novos.

## Interface do ambiente

A física usa 400 Hz. O controlador atualiza os alvos a 50 Hz e calcula o torque a cada subpasso. São seis pernas na ordem L1, L2, L3, R1, R2, R3, cada uma com coxa, fêmur, tíbia e pé. Os 24 comandos em [−1, 1] interpolam da posição neutra aos limites de cada junta. O [controlador](control.py) limita a taxa do alvo e o torque. Acima da velocidade nominal permite frenagem. O limite de velocidade não é uma trava mecânica.

| Índices da observação | Dados |
| --- | --- |
| 0–4 | Altura da pelve em m e quaternion wxyz |
| 5–10 | Velocidades linear global em m/s e angular local em rad/s |
| 11–34 | Ângulos em rad |
| 35–58 | Velocidades articulares em rad/s |
| 59–82 | Alvos limitados em rad |
| 83–106 | Ação anterior |
| 107–112 | Contatos dos seis pés com o piso |
| 113–115 | Velocidade linear desejada em XYZ, m/s |

Em `stand` o comando é zero. Em `walk` a meta em X é sorteada entre 0,1 e 0,4 m/s a cada reinício. A recompensa combina seguimento da velocidade e postura, com penalidades de esforço, mudanças de ação e queda. O episódio termina se a altura da pelve cair abaixo de 0,45 m ou o produto escalar entre as verticais da pelve e do mundo cair abaixo de 0,65. O horizonte padrão trunca a trajetória em 10 s. Ganhos, inércia dos motores e contato são hipóteses de simulação.

## Reproduzir os vídeos

Os exemplos abaixo usam FFmpeg com H.264, Fontconfig, uma fonte sem serifa e EGL em Linux. O vídeo é uma nova simulação com meta de 0,25 m/s. Cada quadro usa a pose calculada na física e as 274 malhas visuais numa cena separada, a 25 quadros por segundo. O último comando requer o treino PPO acima.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
mkdir -p runs
python -m rl.gait --workers 2 --seed 8 --generations 8 --out runs/gait.json
for n in 0 1 8; do
  python -m rl.video --gait media/gait.json --generation "$n" --out "runs/geracao-$n.mp4"
done
python -m rl.video --policy runs/walk/policy.zip --out runs/ppo.mp4
```

Os três exemplos CEM usam os parâmetros publicados. Para avaliar uma nova busca, troque `media/gait.json` por `runs/gait.json`. A política de tripés é de malha aberta. Ela usa uma aproximação linear dos movimentos dos pés em torno da pose neutra. O PPO observa o estado e pode aprender outras estratégias. Antes de considerar transferência para hardware, compare várias sementes, verifique escorregamento e forças de contato e avalie terrenos e cargas fora do treino.
