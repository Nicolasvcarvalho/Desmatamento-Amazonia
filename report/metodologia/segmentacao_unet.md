# Segmentação semântica com U-Net multiespectral

## Objetivo

Delimitar, pixel a pixel, as áreas desmatadas a partir dos patches de seis bandas (128 x 128), com o mesmo recorte, a mesma normalização e a mesma divisão geográfica usados na classificação.

## Configuração

- Modelo: U-Net com 6 canais de entrada, 4 níveis e 16 canais-base (1,943,009 parâmetros); saída com um logit por pixel.
- Perda: 0,5 BCE com logits + 0,5 Dice, calculadas somente nos pixels válidos (valor 255 excluído).
- Otimização: Adam, taxa de aprendizado 1e-3, sem weight decay, 30 épocas, batch 32, semente 42, CPU, sem data augmentation.
- Limiar de decisão: 0,5. Seleção do checkpoint: menor perda de validação.
- Métricas: IoU, Dice, precision e recall da classe desmatamento, com TP/FP/FN/TN somados sobre todos os pixels válidos do conjunto.
- Tempo: média de 31 s por época (treino e validação), 15.5 min no total.

## Resultados na validação

Melhor checkpoint (época 22, perda 0.1501):

| IoU | Dice | Precision | Recall | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|
| 0.9237 | 0.9604 | 0.9521 | 0.9688 | 220495 | 11104 | 7103 | 376846 |

Estabilidade (últimas 10 épocas): IoU médio 0.9122 (mínimo 0.8894, máximo 0.9237), Dice médio 0.9541, mediana da perda de validação 0.1598, perda de treino final 0.1090.

## Leitura

- Na primeira época o IoU de validação já era 0.9085; no fim ficou em torno de 0.9122. A perda continuou caindo, o que sugere ganho de calibração das probabilidades mais do que de sobreposição.
- As oscilações do IoU entre épocas acompanham trocas entre precision e recall com o limiar fixo em 0,5.
- A validação tem 38 patches de uma única região, com cerca de 37% de pixels de desmatamento e positivos densos. Os valores não devem ser extrapolados para o conjunto de teste, cuja composição é diferente.

## Limitações

- Uma execução, uma semente e uma região; a seleção de época é ruidosa.
- O melhor ponto é otimista, pois foi escolhido na própria validação.
- Os rótulos PRODES têm ruído (rebrota, clareiras pequenas, classes agregadas) e os pixels ignorados permanecem com seus valores espectrais na entrada.
- O conjunto de teste não foi utilizado.
