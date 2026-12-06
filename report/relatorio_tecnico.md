# Detecção e segmentação de áreas desmatadas na Amazônia Legal com Deep Learning em imagens Sentinel-2

## Resumo

Este trabalho constrói um pipeline que vai da aquisição de dados à avaliação de modelos para identificar desmatamento em uma área piloto de Altamira (PA). Foram usadas seis bandas do Sentinel-2 L2A como entrada e polígonos do PRODES/INPE como rótulo. No teste, a classificação de patches obteve F1 de 0,933 (CNN simples) e 0,968 (ResNet18), e a segmentação com U-Net obteve IoU de 0,785 e Dice de 0,880. Os resultados se referem a uma única área, cena e data, e não demonstram generalização.

## 1. Problema

Duas tarefas foram tratadas sobre patches de 128 × 128 pixels com seis bandas:

- classificação binária: o patch é positivo quando ao menos 5% dos pixels válidos são desmatamento;
- segmentação semântica: cada pixel é classificado como floresta ou desmatamento.

O solo exposto pode se confundir espectralmente com outras superfícies, as classes são desbalanceadas por pixel e o rótulo disponível é uma referência cartográfica, não uma verdade de campo.

## 2. Dados

| Fonte | Produto | Uso |
|---|---|---|
| Copernicus | Sentinel-2 L2A, S2B, 03/08/2024, tile T21LYL, baseline 05.11 | imagem |
| PRODES/INPE (v20261119) | acumulado até 2007 e incrementos anuais até 2024 | rótulo |
| IBGE | Malha Municipal 2024 | limite de Altamira (código 1500602) |

A área piloto tem cerca de 50,4 × 50,4 km. Ela foi escolhida entre janelas candidatas pela proximidade de 40% de blocos de 2,5 km com desmatamento relevante, o que torna a proporção de patches positivos artificialmente alta. A data da cena coincide com a data de imagem dos polígonos de 2024 presentes na área.

## 3. Processamento geoespacial

![Imagem e classificação de cena](../../results/figures/s2_piloto_rgb_scl.png)

- Bandas B2, B3, B4, B8, B11 e B12 em grade de 20 m (EPSG:32721), com 2521 × 2522 pixels. As bandas de 10 m foram reamostradas por média de blocos 2 × 2.
- Rótulo acumulado até 2024, rasterizado na grade exata da imagem, com 0 para floresta, 1 para desmatamento e 255 para ignorado.
- Recebem 255 a hidrografia, as áreas não florestais, o resíduo do PRODES e as classes de qualidade 0, 1, 2, 3, 6, 8, 9, 10 e 11 da camada SCL.
- Reflectância calculada como (DN − 1000) / 10000, com valores negativos zerados.

![Máscara sobreposta à imagem](../../results/figures/s2_piloto_mascara_sobreposicao.png)

## 4. Conjuntos de dados

A divisão é geográfica, por faixas de linhas da grade de patches, com faixas de separação de 2,56 km. Não há pixel em comum entre os conjuntos. Foram descartados patches com menos de 70% de pixels válidos.

| Conjunto | Patches | Positivos | Floresta | Desmatamento | Ignorado |
|---|---|---|---|---|---|
| Treino | 587 | 282 | 71,8% | 26,2% | 1,9% |
| Validação | 38 | 19 | 62,3% | 36,6% | 1,1% |
| Teste | 35 | 16 | 80,2% | 17,9% | 1,8% |

O treino usa 50% de sobreposição e equivale a cerca de 169 patches sem sobreposição. A proporção planejada de 70/15/15 não foi atingida. A normalização é um z-score por banda ajustado somente com pixels do treino.

![Divisão geográfica](../../results/figures/split_geografico.png)

![Distribuição das bandas por classe](../../results/figures/hist_bandas_por_classe.png)

As bandas do infravermelho de ondas curtas foram as que mais separaram as classes (d de Cohen de 2,44 em B11 e 2,24 em B12), e a B8 a que menos separou (0,54).

## 5. Modelos e treinamento

| Modelo | Tarefa | Parâmetros | Época escolhida |
|---|---|---|---|
| CNN simples: quatro blocos convolucionais (32 a 256 canais) | classificação | 390.017 | 16 |
| ResNet18 com seis canais, inicialização aleatória | classificação | 11.186.433 | 26 |
| U-Net com quatro níveis e 16 canais base | segmentação | 1.943.009 | 22 |

Configuração comum: Adam, taxa de aprendizado 0,001, sem weight decay, lote 32, 30 épocas, semente 42, CPU. Os classificadores usam entropia cruzada binária. A U-Net usa a combinação, em partes iguais, de entropia cruzada binária e Dice, excluindo os pixels ignorados. O checkpoint escolhido é o de menor perda de validação.

## 6. Métricas

Classificação: accuracy, precision, recall, F1, average precision e matriz de confusão. Segmentação: IoU, Dice, precision, recall, accuracy e average precision, com contagens somadas sobre todos os pixels válidos do conjunto. Os intervalos de 95% foram obtidos por reamostragem de patches (bootstrap).

## 7. Ajuste

Foram testados augmentation com as oito orientações do quadrado e um scheduler cosseno, cada um com três sementes. A regra, fixada antes dos resultados, era adotar uma mudança apenas se o ganho médio superasse a amplitude entre sementes do treino base. Nenhuma foi adotada.

O limiar 0,5 foi mantido. Na U-Net, o melhor limiar de validação (0,41) elevaria a IoU de 0,9237 para apenas 0,9259, e o ótimo variou entre sementes. Modelos, limiar e normalizador foram congelados, com hashes registrados, antes da abertura do teste.

![Limiares na validação](../../results/figures/limiares_validacao.png)

## 8. Resultados no teste

### 8.1 Classificação

| Modelo | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 (IC 95%) |
|---|---|---|---|---|---|---|---|---|
| CNN simples | 14 | 0 | 2 | 19 | 0,943 | 1,000 | 0,875 | 0,933 (0,815 a 1,000) |
| ResNet18 | 15 | 0 | 1 | 19 | 0,971 | 1,000 | 0,938 | 0,968 (0,889 a 1,000) |

A diferença de um patch não demonstra superioridade: o intervalo da diferença de F1 (0,000 a 0,122) inclui zero. Os dois modelos tiveram average precision 1,000, ou seja, ordenaram corretamente todos os patches, e os erros decorrem do limiar fixo.

![Matrizes de confusão](../../results/figures/matrizes_confusao_teste.png)

![Exemplos dos classificadores](../../results/figures/classificadores_exemplos_teste.png)

### 8.2 Segmentação

| Conjunto | IoU | Dice |
|---|---|---|
| Validação | 0,924 | 0,960 |
| Teste | 0,785 | 0,880 |

No teste: IC 95% da IoU de 0,711 a 0,849 e do Dice de 0,831 a 0,918; precision 0,870; recall 0,890; accuracy 0,956; average precision 0,930; 91.379 TP, 13.671 FP, 11.350 FN e 446.436 TN. Prever todos os pixels como floresta daria accuracy próxima de 0,817.

![Exemplos de segmentação](../../results/figures/unet_exemplos_teste.png)

![Mapa da faixa de teste](../../results/figures/mapa_faixa_teste.png)

### 8.3 Coerência entre tarefas

O rótulo de patch derivado da máscara da U-Net coincidiu com a referência em 35 de 35 casos, concordando com a CNN em 33 e com a ResNet18 em 34. Isso não demonstra que a segmentação seja um classificador superior.

## 9. Análise de erros

Os pixels a até 2 pixels (40 m) dos limites são 6,0% dos válidos e concentram 58,1% dos falsos positivos e 47,3% dos falsos negativos.

| Grupo de pixels | NDVI médio |
|---|---|
| Verdadeiro positivo | 0,540 |
| Falso positivo | 0,720 |
| Falso negativo | 0,813 |
| Verdadeiro negativo | 0,858 |

Os falsos negativos têm NDVI próximo ao da floresta, o que é compatível com rebrota em áreas do acumulado ou com ruído de rótulo. Essas explicações não foram verificadas em campo.

A queda entre validação e teste é compatível com a menor proporção de desmatamento no teste, com um desmatamento espectralmente mais próximo da floresta e com o otimismo da validação usada para escolher o checkpoint. O efeito de cada fator não foi isolado.

## 10. Limitações

- Uma área, uma cena e uma data.
- Teste pequeno, com patches espacialmente correlacionados; os intervalos podem ser otimistas.
- Todos os patches negativos do teste têm 0% de desmatamento; a faixa entre 0% e 5% não foi avaliada.
- Das 57 posições da faixa de teste, 22 ficaram fora pelo critério mínimo de pixels válidos.
- O PRODES representa corte raso e não é verdade de campo.
- Pixels ignorados permanecem na entrada dos modelos, embora fiquem fora da perda e das métricas.
- Não foi avaliada uma referência sem aprendizado profundo.
- Weight decay, pesos da perda, outras taxas de aprendizado, arquiteturas e índices espectrais não foram explorados.
- Os checkpoints não são distribuídos, e um novo treino pode não reproduzir os mesmos pesos.

## 11. Conclusão

No recorte avaliado, foi possível identificar patches com desmatamento e delimitar a maior parte das áreas da referência a partir de seis bandas do Sentinel-2. A delimitação das bordas é o ponto mais frágil. Os dados não permitem escolher entre os classificadores pelo desempenho; a CNN simples é uma alternativa razoável pelo custo menor.

## 12. Trabalhos futuros

- Avaliar em outras áreas, anos e datas, com um novo conjunto de teste.
- Incluir patches negativos com pequenas frações de desmatamento.
- Comparar com um limiar em índice espectral.
- Revisar o ruído de rótulo em polígonos antigos.
- Explorar séries temporais e o incremento anual.

## Referências

- INPE. PRODES: monitoramento do desmatamento por satélite. TerraBrasilis.
- Copernicus Data Space Ecosystem. Sentinel-2 Level-2A.
- IBGE. Malha Municipal 2024.
- Ronneberger, O.; Fischer, P.; Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015.
- He, K.; Zhang, X.; Ren, S.; Sun, J. Deep Residual Learning for Image Recognition. CVPR, 2016.