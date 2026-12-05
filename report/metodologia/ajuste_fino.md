# Ajuste de treinamento e limiares de decisão

## Objetivo

Verificar se augmentation geométrico, scheduler de taxa de aprendizado ou outro limiar de decisão melhoram os modelos. Foram usados apenas os conjuntos de treino e validação.

## Protocolo

- Três sementes (42, 43 e 44) por configuração, 30 épocas, um fator alterado por vez.
- Comparação pela média das 10 últimas épocas: IoU na segmentação e F1 na classificação.
- Uma mudança só é adotada se o ganho médio superar a amplitude entre sementes do treino base.
- O limiar só deixa de ser 0,5 se o ganho na validação superar essa mesma amplitude.

## Experimentos

- base: sem augmentation e sem scheduler.
- aug: flips e rotações de 90 graus (8 orientações), somente no treino, iguais para imagem e máscara.
- cos: scheduler cosseno de 1e-3 a 1e-5, sem augmentation.

```
  modelo experimento   mean    min    max  amplitude   ganho
     cnn         aug 0.9749 0.9538 0.9897     0.0359  0.0195
     cnn        base 0.9555 0.9047 0.9872     0.0825  0.0000
     cnn         cos 0.9915 0.9821 1.0000     0.0179  0.0360
resnet18         aug 0.9680 0.9605 0.9772     0.0167 -0.0103
resnet18        base 0.9784 0.9691 0.9866     0.0175  0.0000
resnet18         cos 0.9752 0.9744 0.9769     0.0026 -0.0031
    unet         aug 0.9160 0.9137 0.9188     0.0050  0.0086
    unet        base 0.9074 0.8942 0.9158     0.0216  0.0000
    unet         cos 0.9177 0.9140 0.9230     0.0091  0.0103
```

## Resultado

Nenhum experimento superou o critério. Mantida a configuração base.

## Limiares na validação

```
  modelo  semente metrica  em_0.5  maximo  ganho  otimo_min  otimo_max     ap
    unet       42     iou  0.9237  0.9259 0.0022       0.41       0.41 0.9892
    unet       43     iou  0.9224  0.9224 0.0001       0.48       0.48 0.9867
    unet       44     iou  0.9233  0.9268 0.0034       0.32       0.32 0.9912
     cnn       42      f1  1.0000  1.0000 0.0000       0.10       0.99 1.0000
     cnn       43      f1  1.0000  1.0000 0.0000       0.08       0.99 1.0000
     cnn       44      f1  1.0000  1.0000 0.0000       0.13       0.77 1.0000
resnet18       42      f1  1.0000  1.0000 0.0000       0.04       0.93 1.0000
resnet18       43      f1  1.0000  1.0000 0.0000       0.04       0.99 1.0000
resnet18       44      f1  1.0000  1.0000 0.0000       0.14       0.99 1.0000
```

Os três modelos permanecem com limiar 0,5. Figura: `results/figures/limiares_validacao.png`.

## Modelos congelados

```
  modelo                                         arquivo epoca semente limiar otimizador     lr weight_decay batch epocas_treinadas
    unet       results/segmentation/unet_b16_s42/best.pt    22      42    0.5       Adam  0.001          0.0    32               30
     cnn  results/classification/cnn_simples_s42/best.pt    16      42    0.5       Adam  0.001          0.0    32               30
resnet18 results/classification/resnet18_6ch_s42/best.pt    26      42    0.5       Adam  0.001          0.0    32               30
```

Hashes em `results/ajuste_fino/modelos_congelados.json`.

## Limitações

- A validação tem 38 patches de uma única região e está saturada: os classificadores atingem F1 1,0 em uma ampla faixa de limiares, e a CNN não teria como superar o critério de adoção.
- Três sementes não constituem teste de significância.
- Não foram testados weight decay, pesos da função de perda, outras taxas de aprendizado iniciais, outras arquiteturas nem índices espectrais.
- A ausência de ganho medido não demonstra que augmentation ou scheduler sejam inúteis em outras regiões.
- O conjunto de teste não foi utilizado.
