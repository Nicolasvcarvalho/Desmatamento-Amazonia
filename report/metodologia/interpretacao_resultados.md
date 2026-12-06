# Interpretação dos resultados

## 1. Escopo da evidência

Os resultados vêm de uma área de cerca de 50 × 50 km em Altamira (PA), uma cena Sentinel-2 L2A de 03/08/2024 e rótulos PRODES acumulados até 2024. O teste tem 35 patches (16 positivos) e 562.836 pixels válidos. Modelos, limiar (0,5) e normalizador foram congelados antes da abertura do teste.

As conclusões valem para esse recorte. Elas não medem generalização para outras datas, áreas ou para a Amazônia Legal.

## 2. Resposta aos objetivos

O pipeline foi executado de ponta a ponta: aquisição, alinhamento de imagem e máscara, divisão geográfica, treino e avaliação em faixa não usada no treino nem na seleção de modelos.

A divisão não atingiu a proporção planejada de 70/15/15. Com faixas espaciais e zonas de separação, ficaram 587, 38 e 35 patches. O treino usa sobreposição de 50% e equivale a cerca de 169 patches sem sobreposição.

## 3. Classificação de patches

| Modelo | Parâmetros | Acertos | FP | FN | F1 (IC 95%) |
|---|---|---|---|---|---|
| CNN simples | 390.017 | 33 de 35 | 0 | 2 | 0,933 (0,815 a 1,000) |
| ResNet18 | 11.186.433 | 34 de 35 | 0 | 1 | 0,968 (0,889 a 1,000) |

Os dois modelos superam com folga a referência trivial de prever sempre "negativo" (19 de 35 acertos). Nenhum produziu falso positivo. Ambos tiveram average precision 1,000 no teste: as probabilidades ordenaram corretamente todos os patches, e os erros decorrem do limiar fixo de 0,5, que não foi reajustado após a abertura do teste.

A diferença entre eles é de um patch, e o intervalo da diferença de F1 (0,000 a 0,122) inclui zero. Não há superioridade demonstrada da ResNet18, apesar de ela ter cerca de 29 vezes mais parâmetros.

A tarefa no teste é favorável em um aspecto: todos os negativos têm 0% de desmatamento. O comportamento entre 0% e 5%, junto ao limiar de decisão do rótulo, não foi avaliado.

## 4. Segmentação

A U-Net obteve IoU 0,785 (IC 95%: 0,711 a 0,849), Dice 0,880, precision 0,870, recall 0,890 e average precision 0,930. Foram 91.379 TP, 13.671 FP, 11.350 FN e 446.436 TN.

A accuracy de 0,956 deve ser lida com cautela: prever todos os pixels como floresta já daria cerca de 0,817. IoU e Dice são mais informativos neste caso.

## 5. Classificação e segmentação

As métricas das duas tarefas têm unidades diferentes (patch e pixel) e não são comparáveis diretamente.

Aplicando a regra de 5% à máscara prevista pela U-Net, o rótulo do patch coincidiu com a referência em 35 de 35 casos, com concordância de 33 com a CNN e 34 com a ResNet18. Isso mostra coerência entre as tarefas, mas não demonstra que a segmentação seja um classificador melhor. Além disso, ela é treinada com rótulos por pixel, mais informativos que um rótulo por patch.

## 6. Diferença entre validação e teste

A IoU caiu de 0,924 na validação para 0,785 no teste, e o Dice de 0,960 para 0,880. A F1 dos classificadores foi 1,000 na validação.

Fatores compatíveis com a queda:

- o teste tem menor proporção de pixels desmatados (17,9% contra 36,6%) e patches positivos menos densos;
- o desmatamento do teste é espectralmente mais próximo da floresta;
- o checkpoint foi escolhido pela própria validação, o que torna seu valor otimista.

O efeito de cada fator não foi isolado, portanto a causa da queda não está demonstrada. A validação saturada também não permitiu discriminar modelos ou configurações; augmentation e scheduler cosseno não foram adotados porque o ganho não superou a variação entre sementes de forma consistente com a regra definida previamente.

## 7. Padrões de erro

Os pixels a até 2 pixels (40 m) dos limites são 6,0% dos válidos, mas concentram 58,1% dos falsos positivos e 47,3% dos falsos negativos. A delimitação de bordas é a principal dificuldade observada. Mistura espectral, reamostragem e imprecisão do contorno de referência são explicações possíveis, não separadas neste estudo.

| Grupo de pixels | NDVI médio |
|---|---|
| Verdadeiro positivo | 0,540 |
| Falso positivo | 0,720 |
| Falso negativo | 0,813 |
| Verdadeiro negativo | 0,858 |

Os falsos negativos têm NDVI próximo ao da floresta corretamente classificada. Isso é compatível com rebrota em áreas do acumulado PRODES ou com ruído de rótulo, sem verificação de campo. Nos 19 patches sem desmatamento houve apenas 60 falsos positivos.

## 8. Limitações

- Uma área, uma cena e uma data.
- Teste pequeno e com patches espacialmente correlacionados; os intervalos podem ser otimistas.
- Parte da faixa de teste ficou fora da avaliação (22 de 57 posições).
- PRODES é referência cartográfica de corte raso, não verdade de campo.
- Não foi avaliada uma referência sem aprendizado profundo, como limiar em índice espectral.
- Weight decay, pesos da perda, outras taxas de aprendizado, arquiteturas e índices espectrais não foram explorados.

## 9. Conclusão

No recorte avaliado, seis bandas do Sentinel-2 permitiram identificar patches com desmatamento e delimitar a maior parte das áreas da referência PRODES. A delimitação nas bordas é menos confiável que a detecção por patch. Os dados não sustentam escolher entre CNN e ResNet18 por desempenho; pelo custo menor, a CNN é uma alternativa razoável. A generalização espacial e temporal permanece em aberto.