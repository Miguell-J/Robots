# RB-008 · Engenharia e carcaça de Robbie

[Explorar em 3D](viewer.html) · [GLB](rb-008.glb) · [Braços elevados](renders/alcance.png) · [Frente](renders/frente.png) · [Perfil](renders/perfil.png) · [Costas](renders/costas.png) · [Planta](renders/planta.png)

![Robbie em posição inicial](renders/geral.png)

O marfim cobre o capacete, os ombros, o peito e as lâminas curvas das pernas. O vinho tem dois tons, com granada junto às articulações. Um filete champanhe percorre o visor e reaparece no contorno do 08, nos punhos e nos joelhos. As três marcas inclinadas do peito se repetem nos antebraços.

[Retrato](renders/retrato.png) · [Acabamento do torso](renders/detalhe.png) · [Visor](renders/olhos.png) · [Ombro](renders/ombro.png) · [Mão](renders/maos.png) · [Joelho](renders/joelho.png) · [Fundo claro](renders/estudio.png)

## Acabamento e dimensões

![Detalhes do tronco de Robbie](renders/detalhe.png)

A [paleta](parameters.json) define as nove cores. Os [filetes e as marcações](src/finish.py) acompanham as superfícies de cada elo. Os anéis fazem parte do acabamento visual das juntas. Os materiais do [GLB](rb-008.glb) distinguem a pintura acetinada, o metal e o vidro. As marcas são decorativas.

O modelo completo contém 69 eixos e 112 caixas de colisão. As [dimensões externas](checks/measurements.json) na pose inicial são 1.781,46 × 2.690 × 1.861 mm nos eixos X, Y e Z. São 670 mm entre ombros e 917 mm na soma dos segmentos do braço e do antebraço.

## Movimento e interferências

No [visualizador offline](viewer.html), abra **Braço** para inspecionar o lado direito. Em **Conjunto**, use **Elevar braços** antes de mover a cintura. Arraste para girar, use a roda para aproximar e Shift com arraste para deslocar. A separação é ilustrativa. A trava de giro existe somente no visualizador. Os [testes de geometria do visualizador](checks/webgl.log) percorrem oito vistas e verificam os shaders.

Os ensaios usaram pés e pernas na posição zero, piso plano, dimensões nominais, X para a frente, Y para a esquerda e Z para cima. Os limites de triagem são geométricos e provisórios. Não incluem tolerâncias de fabricação.

| Verificação | Critério | Resultado |
|---|---|---|
| [Seis solas](checks/measurements.json) | Desvio absoluto menor que 0,001 mm | Passou. Todas no piso |
| [Elevação dos braços](checks/arm_gap.csv) | Separação positiva entre braços e pernas ou pelve | Passou. Limite inferior de 109,1 mm nas 89 amostras de 0 a −0,76 rad com cintura reta |
| [Giro com braços elevados](checks/measurements.json) | Braços acima da base | Passou. Separação vertical de 64,0 mm em qualquer ângulo de cintura nessa configuração |
| [Superfícies não vizinhas](checks/contacts.csv) | Zero cruzamentos na elevação e a 90° com braços elevados | Passou. Nenhum cruzamento detectado |
| [Giro a 90° com braços baixos](checks/box_contacts.csv) | Zero cruzamentos | **Falhou.** Duas mãos cruzam os fêmures nas malhas. As caixas apontam dois punhos com sobreposição de 6,5 mm |
| [Encaixes entre vizinhos](checks/contacts.csv) | Depende do desenho dos assentos | Em aberto. 65 pares com contato na posição zero |
| [Cobertura das caixas](checks/coverage_RB-008.csv) | Comparação sem tolerância definida | Em aberto. A tíbia ultrapassa a união das caixas em até 49,7 mm |

A verificação reconstrói as poses do URDF e lê os STL. O VTK detecta interseções de superfícies. A projeção em planos inclinados ajuda a estimar a folga entre braços, pernas e pelve. A margem é o maior intervalo positivo encontrado por par de elos, minimizado entre os pares. A amostragem não certifica a trajetória contínua.

## Estabilidade em repouso

![Distâncias da projeção do centro de massa até a borda de cada polígono](checks/apoios.svg)

Na pose inicial, a projeção do centro de massa fica **750,6 mm dentro do polígono de seis apoios** e **365,9 mm dentro de cada tripé alternado**. O modelo considera reações verticais no centro das solas, ausência de carga nas mãos e gravidade de 9,81 m/s². Nos tripés, os outros três pés recebem força zero, mantendo a geometria fixa. Os [cálculos de equilíbrio](checks/statics.json) minimizam a maior fração do limite de torque das pernas. Essa fração passa de 22,6% com seis apoios a 69,5% com três. O maior torque gravitacional de braço nas três posturas foi 14,6 N·m no ombro, com limite nominal de 60 N·m.

A massa de 84,89 kg é uma hipótese herdada. A estimativa dos centros de massa e inércias dos braços conserva a massa por elo ao alongar os segmentos. Os volumes são de apresentação. Faltam paredes, materiais, interfaces, cabos e atuadores dimensionados. A margem positiva descreve equilíbrio estático ideal. Para avaliar marcha, medir primeiro a massa e o centro de massa de um braço montado, revisar colisões e testar a transferência de peso para um tripé com a carga prevista.

## Um modelo e três usos

| Arquivo | Uso | Limite |
| --- | --- | --- |
| [rb-008.urdf](rb-008.urdf) | Inspeção e cinemática completa. Mantenha a pasta de malhas junto ao arquivo. | Quatro elos virtuais dos ombros não têm massa. A [importação dinâmica direta](checks/full.log) falha no MuJoCo 3.3.0. |
| [rb-008_walk.urdf](rb-008_walk.urdf) | Pernas articuladas com raiz fixa na importação direta. | O motor incorpora o tronco ao mundo. A massa móvel de 37,50 kg representa apenas as pernas. |
| [rb-008_mujoco.urdf](rb-008_mujoco.urdf) | Locomoção com base livre, pelve a 0,730 m e parte superior fixa. | 31 posições, 30 velocidades e 112 caixas antes de adicionar o piso. |

A [leitura pelo MuJoCo](checks/import.log) recuperou 84,89 kg e centro de massa em (0,03239, 0, 0,88387) m. O desvio frente ao cálculo independente foi inferior a 0,001 mm. O [teste de equilíbrio](../tests/test_rl.py) aplica a compensação estática e controle proporcional e derivativo por 10 s. Exige seis contatos, desvio da altura da pelve abaixo de 1 mm e alinhamento vertical acima de 0,999 em cada amostra de 20 ms.

### Simulação com os 69 eixos
O [adaptador de corpo inteiro](../missions/body.py) recupera a base flutuante e agrupa os três eixos coincidentes de cada ombro no braço, na sequência original Z, X, Y. O MuJoCo pode assim fundir os quatro referenciais vazios. O arquivo URDF completo permanece inalterado. O resultado tem 76 posições e 75 velocidades. Os [testes](../tests/test_missions.py) comparam centro de massa, massa, orientação dos ombros e cobertura dos índices de comando. A cintura tem referência zero. Na v1 os dedos permanecem abertos durante o alcance. O [protocolo da v2](../docs/treinamento.md) acrescenta comandos para as 28 juntas dos dedos.

## Reconstrução

O [gerador](src/model.py) usa [parâmetros em milímetros](parameters.json), um [esqueleto sem carcaça](src/reference.urdf) e [ajustes de pivôs e inércias](src/skeleton.py). Os STL estão em milímetros, o URDF usa metros e radianos e o GLB usa metros com Y para cima. O [inventário](components.csv) associa cada uma das 527 peças visuais a elo, material e malha.

Ative o [ambiente Python](../README.md#teste-local) e entre nesta pasta. A reconstrução padrão requer Node.js 22, GCC, glslangValidator e Python do sistema com VTK. A biblioteca C do MuJoCo vem do pacote Python. Use `MJ` para informar outro diretório com a biblioteca 3.3.0 e os cabeçalhos.

```bash
./rebuild.sh
```

Use `VTK_PYTHON=/caminho/python ./rebuild.sh` se o VTK estiver em outro interpretador. Para renderizar as imagens, acrescente `RENDER=1` e instale G++ com OpenMP e Embree 4. O processo sobrescreve os artefatos gerados. Execute sem otimização Python para manter as asserções ativas.

A montagem física exige validar os encaixes, a folga da carcaça em movimento, os limites reais dos motores, o cabeamento e a resistência estrutural com as cargas de projeto. Os STL de apresentação e as caixas simplificadas não qualificam o robô para fabricação.
