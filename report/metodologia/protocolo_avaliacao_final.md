# Protocolo da avaliação final

Definido em 05/12/2026, antes de qualquer modelo ser aplicado ao conjunto de teste.

## 1. Objetivo e alcance

Medir o desempenho dos três modelos congelados em uma faixa geográfica não usada no treino nem na seleção, e descrever os erros.

O resultado vale para uma área piloto em Altamira (PA), uma cena Sentinel-2 L2A (03/08/2024) e rótulos derivados do PRODES. Não mede generalização para outras datas, regiões ou para a Amazônia Legal.

A composição espectral e a proporção de classes do teste já haviam sido descritas na exploração dos dados. Nenhum modelo foi avaliado nele.

## 2. Regras

- Modelos, pesos, normalizador e limiares ficam como estão no manifesto `results/ajuste_fino/modelos_congelados.json`.
- Limiar 0,5 nos três modelos. Patch positivo: pelo menos 5% dos pixels válidos.
- Sem pós-processamento, augmentation no teste ou combinação de modelos.
- Os hashes são conferidos antes da execução. Divergência interrompe a avaliação.
- Só a semente 42 é avaliada.
- A avaliação só é repetida para corrigir erro de implementação, nunca por causa do desempenho. A repetição é registrada com o motivo.
- Todos os resultados são reportados, inclusive os desfavoráveis.

## 3. Métricas

### 3.1 Classificação (CNN simples e ResNet18)

TP, FP, FN, TN, accuracy, precision, recall, F1, average precision e matriz de confusão.

### 3.2 Segmentação (U-Net)

Contagens de pixels somadas em todo o conjunto, apenas onde a máscara é diferente de 255: TP, FP, FN, TN, IoU e Dice da classe desmatamento, precision, recall, accuracy e average precision.

### 3.3 Referências triviais

| Preditor | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Todo patch positivo | 0,457 | 0,457 | 1,000 | 0,627 |
| Todo patch negativo | 0,543 | indefinida | 0,000 | 0,000 |

Na segmentação, marcar todos os pixels como desmatamento dá IoU igual à prevalência (cerca de 0,18). Marcar todos como floresta dá accuracy de cerca de 0,82 e IoU zero.

### 3.4 Incerteza

- Reamostragem bootstrap dos patches: 10.000 repetições, semente 42, intervalo percentil de 95%.
- Na segmentação, as contagens dos patches sorteados são somadas antes do cálculo do IoU e do Dice.
- CNN e ResNet18 são comparadas nos mesmos sorteios. Um modelo só é descrito como superior se o intervalo da diferença de F1 excluir zero. Os patches em que os dois discordam são listados.
- Patches vizinhos são correlacionados, portanto os intervalos tendem a ser estreitos demais.

Um patch equivale a 2,9 pontos percentuais de accuracy, e um patch positivo a 6,25 pontos de recall.

## 4. Análises

### 4.1 Validação contra teste

| Métrica na validação | Valor |
|---|---|
| U-Net IoU | 0,9237 |
| U-Net Dice | 0,9604 |
| U-Net precision | 0,9521 |
| U-Net recall | 0,9688 |
| CNN F1 | 1,0 |
| ResNet18 F1 | 1,0 |

Reporta-se a diferença entre teste e validação. Os valores de validação são otimistas, pois a época foi escolhida nela.

### 4.2 Por fração de desmatamento do patch

Faixas da referência: 0%; acima de 0% e abaixo de 5%; 5% a 20%; 20% a 50%; 50% a 80%; 80% ou mais.

Em cada faixa: número de patches, erros de cada classificador e contagens de pixels da U-Net. Sem pixel de desmatamento na referência, reportam-se apenas os falsos positivos.

### 4.3 Bordas

Fração dos falsos positivos e falsos negativos da U-Net a até 2 pixels (40 m) de uma borda da referência, comparada à fração de todos os pixels válidos nessa mesma zona.

### 4.4 Perfil espectral dos erros

Reflectância média das seis bandas e NDVI dos pixels TP, FP, FN e TN da U-Net.

### 4.5 Coerência entre tarefas

A fração de pixels previstos como desmatamento pela U-Net, entre os pixels válidos da referência, é convertida em rótulo de patch com o limiar de 5%. Esse rótulo é comparado com a referência, com a CNN e com a ResNet18.

## 5. Hipóteses registradas

1. As métricas no teste serão menores que na validação.
2. Os falsos negativos da U-Net terão assinatura mais vegetada que os verdadeiros positivos (maior NDVI, menor SWIR).
3. Os erros dos classificadores se concentrarão em patches próximos do limiar de 5%.
4. Parte relevante dos erros da U-Net estará nas bordas dos polígonos.

Cada hipótese é reportada como compatível, não compatível ou inconclusiva.

## 6. Seleção dos exemplos visuais

### 6.1 U-Net

O IoU por patch considera apenas patches com pelo menos 5% de desmatamento na referência. A seleção segue esta ordem, sem repetir patch:

| Ordem | Critério | Quantidade |
|---|---|---|
| 1 | Mais pixels falsos negativos | 2 |
| 2 | Mais pixels falsos positivos | 2 |
| 3 | Menor IoU | 2 |
| 4 | Maior IoU | 2 |
| 5 | IoU mediano (posição central, arredondada para baixo) | 1 |

Em caso de repetição, passa-se ao próximo da ordenação. Empates são resolvidos pelo menor índice do patch.

### 6.2 Classificadores

- Todos os erros, se um modelo tiver até 8. Acima disso, os 4 falsos positivos e os 4 falsos negativos de maior confiança.
- O verdadeiro positivo e o verdadeiro negativo de maior confiança e o acerto de menor confiança.

### 6.3 Painéis

Colunas: RGB (B4, B3, B2; reflectância de 0 a 0,2), composição B12, B8, B4 (0 a 0,45), referência, predição e mapa de TP, FP, FN e ignorado. O realce é o mesmo em todos os painéis.

Também é produzido um mapa da faixa de teste com os patches nas suas posições.

## 7. Interpretação dos erros

São explicados pelo menos quatro casos. Se os classificadores tiverem menos de quatro erros, os casos são completados com regiões de erro da U-Net.

| Categoria | Indício esperado |
|---|---|
| Borda ou desalinhamento | faixa fina ao longo do polígono |
| Rebrota em área acumulada | falso negativo com aparência vegetada |
| Clareira não mapeada | falso positivo compacto com aparência de solo exposto |
| Solo exposto, agricultura ou pastagem | resposta alta em SWIR |
| Várzea ou água | área escura próxima a drenagem |
| Sombra ou nuvem | área escura ou clara com forma associada |
| Indeterminado | nenhum indício suficiente |

As categorias vêm de interpretação visual e são hipóteses, pois não há verificação de campo. Categoria não observada é registrada como tal. A cena quase não tem nuvens na área piloto.

## 8. Limitações conhecidas de antemão

- 35 patches de uma única faixa, cena e data.
- Pela definição da faixa de teste (3 linhas por 19 colunas), há 57 posições possíveis. As demais ficaram fora do conjunto, pelo critério de pixels válidos. A avaliação não cobre essas áreas.
- Distância mínima de 2,56 km entre treino e teste, na mesma cena.
- O PRODES é referência cartográfica, com área mínima de mapeamento e possível rebrota em polígonos acumulados.
- A proporção de patches positivos decorre da escolha da área piloto.

## 9. Saídas

Em `results/avaliacao_final/`: métricas em JSON, tabela por patch em CSV e predições (probabilidades por patch e por pixel). Figuras em `results/figures/`.