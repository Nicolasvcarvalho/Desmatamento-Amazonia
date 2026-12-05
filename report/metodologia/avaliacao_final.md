# Avaliação final

## 1. Procedimento

Os três modelos congelados (semente 42, limiar 0,5) foram aplicados ao conjunto de teste, com 35 patches e 562.836 pixels válidos. O protocolo (`protocolo_avaliacao_final.md`) foi registrado antes da avaliação. Não houve ajuste de modelo, limiar ou pré-processamento depois dela. O código novo reproduziu os resultados de validação antes de ser aplicado ao teste.

## 2. Classificação

| Modelo | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 (IC 95%) | AP |
|---|---|---|---|---|---|---|---|---|---|
| CNN simples | 14 | 0 | 2 | 19 | 0,943 | 1,000 | 0,875 | 0,933 (0,815 a 1,000) | 1,000 |
| ResNet18 | 15 | 0 | 1 | 19 | 0,971 | 1,000 | 0,938 | 0,968 (0,889 a 1,000) | 1,000 |

Marcar todo patch como positivo daria F1 de 0,627. O intervalo da diferença de F1 (ResNet18 menos CNN) vai de 0,000 a 0,122 e não exclui zero: não se afirma superioridade. Os modelos discordam apenas no patch 26.

## 3. Segmentação

| Métrica | Validação | Teste | IC 95% no teste |
|---|---|---|---|
| IoU | 0,924 | 0,785 | 0,711 a 0,849 |
| Dice | 0,960 | 0,880 | 0,831 a 0,918 |
| Precision | 0,952 | 0,870 | 0,809 a 0,921 |
| Recall | 0,969 | 0,890 | 0,801 a 0,952 |

Contagens: TP 91.379, FP 13.671, FN 11.350, TN 446.436. Accuracy 0,956 e AP 0,930. Marcar todos os pixels como desmatamento daria IoU de 0,183.

![Matrizes de confusão](../../results/figures/matrizes_confusao_teste.png)

## 4. Diagnóstico de erros

### 4.1 Fração de desmatamento

| Faixa | Patches | Erros CNN | Erros ResNet18 | IoU U-Net |
|---|---|---|---|---|
| 0% | 19 | 0 | 0 | não se aplica (60 FP) |
| acima de 0% e abaixo de 5% | 0 | | | |
| 5% a 20% | 3 | 2 | 1 | 0,776 |
| 20% a 50% | 7 | 0 | 0 | 0,757 |
| 50% a 80% | 5 | 0 | 0 | 0,763 |
| 80% ou mais | 1 | 0 | 0 | 0,940 |

### 4.2 Bordas

A zona de borda reúne os pixels em uma vizinhança quadrada de 2 pixels em torno do contato entre floresta e desmatamento na referência, calculada dentro de cada patch. Ela contém 6,0% dos pixels válidos, 58,1% dos falsos positivos e 47,3% dos falsos negativos.

### 4.3 Perfil espectral

| Grupo | B11 | B12 | NDVI |
|---|---|---|---|
| TP | 0,268 | 0,155 | 0,540 |
| FP | 0,204 | 0,104 | 0,720 |
| FN | 0,163 | 0,075 | 0,813 |
| TN | 0,136 | 0,057 | 0,858 |

### 4.4 Casos

| Caso | Observação | Hipótese |
|---|---|---|
| Patch 14 | 3.355 FN em área com aparência de floresta | rebrota em área acumulada |
| Patch 13 | 3.835 FP em área avermelhada e de vegetação rala | solo exposto ou clareira não mapeada |
| Patches 3 e 4 | FP em corredores estreitos de vegetação | suavização de feições finas |
| Patch 26 | polígono pequeno sem clareira evidente | rebrota ou indeterminado |
| Patch 29 | desmatamento só em pequenas áreas na margem | fração próxima do limiar |

Sombra, nuvem, água e várzea não foram identificadas como causa nos exemplos analisados. As interpretações são visuais, sem verificação de campo.

![Exemplos de segmentação](../../results/figures/unet_exemplos_teste.png)

![Exemplos dos classificadores](../../results/figures/classificadores_exemplos_teste.png)

![Mapa da faixa de teste](../../results/figures/mapa_faixa_teste.png)

## 5. Coerência entre tarefas

O rótulo derivado da máscara da U-Net (pelo menos 5% dos pixels válidos) acertou os 35 patches, com 33 concordâncias com a CNN e 34 com a ResNet18. A maior área prevista em patch negativo foi de 0,26% e a menor em patch positivo, de 5,17%. A margem sobre o limiar é estreita no patch 29, e a diferença de um ou dois patches não demonstra superioridade.

## 6. Hipóteses

| Hipótese | Resultado |
|---|---|
| Métricas menores no teste que na validação | compatível |
| FN com assinatura mais vegetada que TP | compatível |
| Erros dos classificadores próximos do limiar | compatível, com apenas dois erros |
| Parte relevante dos erros da U-Net nas bordas | compatível |

## 7. Limitações

- Uma área piloto, uma cena e uma data. Os resultados não medem generalização para outras regiões, datas ou para a Amazônia Legal.
- 35 patches vizinhos e correlacionados; os intervalos tendem a ser estreitos demais.
- Todos os negativos têm 0% de desmatamento. O comportamento em patches com desmatamento abaixo de 5% não foi testado.
- Das 57 posições da faixa de teste, 22 ficaram fora pelo critério de pixels válidos, quase todas em um bloco a oeste.
- Treino e teste vêm da mesma cena, a pelo menos 2,56 km de distância.
- O PRODES é referência cartográfica, não verdade de campo.
- Apenas a semente 42 foi avaliada.