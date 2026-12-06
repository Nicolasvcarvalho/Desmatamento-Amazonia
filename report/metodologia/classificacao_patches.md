# Classificação de patches (CNN simples × ResNet18 de seis canais)

Registro metodológico. Data: 24/11/2026. Dados: `data/processed/patches_area_piloto_v1/`
(treino 587, validação 38, teste 35). **O conjunto de teste não foi utilizado nesta etapa.**

## 1. Implementação
- `src/dataset/torch_dataset.py`: `PatchDataset` (DN -> reflectância -> z-score do treino, parâmetros de
  `data/splits/normalizer_v1.json`), `make_loaders` (só o treino embaralha, semente 42), `pos_weight_from`.
- `src/classification/metrics.py`: TP/FP/FN/TN, accuracy, precision, recall, F1, average precision, `evaluate`.
- `src/classification/models.py`: `SimpleCNN` (390,017 parâmetros) e `build_resnet18_6ch`
  (11,186,433 parâmetros, `conv1` de 6 canais, `fc` de 1 logit, inicialização aleatória).
- `src/classification/train.py`: laço de treino/validação, checkpoint por menor perda de validação.

## 2. Condições comuns de treino
Semente 42; Adam, lr 1e-3, sem weight decay; `BCEWithLogitsLoss` sem `pos_weight`; 30 épocas; batch 32;
limiar de decisão 0,5; CPU (8 threads); sem data augmentation (avaliado no ajuste fino).

## 3. Resultados na validação (melhor época por menor perda de validação)
| Modelo | Melhor época | Perda | Acc | Precision | Recall | F1 | AP | TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|---|
| CNN simples | 16 | 0.0035 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19/0/0/19 |
| ResNet18 (6 canais) | 26 | 0.0034 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19/0/0/19 |

Médias das últimas 10 épocas: F1 0.987 (CNN) e 0.987 (ResNet18);
AP 1.000 (CNN) e 0.999 (ResNet18).
Mediana da perda de validação nas últimas 10 épocas: 0.033 (CNN) e 0.013 (ResNet18).
Maior perda de validação nas últimas 10 épocas: 0.143 (CNN) e 0.323 (ResNet18).

Custo em CPU: mediana de 13.6 s/época (CNN) e 16.0 s/época (ResNet18);
tempo total 73.3 min e 47.3 min.

Figuras: `results/figures/classificacao_matrizes_confusao_val.png`, `results/figures/classificacao_curvas_aprendizado.png`.
Tabela: `results/classification/comparacao_validacao.csv`. Checkpoints: `results/classification/cnn_simples_s42/`
e `results/classification/resnet18_6ch_s42/`.

## 4. Interpretação e limitações
- A validação (38 patches, 19/19) está saturada: os dois modelos atingem F1 e AP próximos de 1 e erram
  no máximo 1–2 patches nas épocas finais. **Esta validação não permite afirmar que um modelo é melhor que o outro.**
- O "melhor ponto" é selecionado sobre a própria validação, então seus 100% são otimistas. As médias das
  últimas 10 épocas são a referência mais honesta.
- Os positivos da validação são densos (mediana de desmatamento 0,75; nenhum positivo com menos de 20%),
  enquanto no teste a mediana é 0,39 e 18,75% dos positivos têm menos de 20%. O teste tende a ser mais difícil.
- Treino com 50% de sobreposição: ~169 patches independentes; área, cena e data únicas. Nenhuma conclusão
  sobre generalização temporal ou para outras regiões.
- A ResNet18 apresentou saltos pontuais na perda de validação com lr constante (máximo 0.323 contra 0.143 da CNN nas últimas 10 épocas), embora sua mediana seja menor (0.013 contra 0.033; ver curvas). Scheduler,
  weight decay e lr serão tratados no ajuste fino.
- A variante com pesos ImageNet adaptados (`pretrained=True`) não foi treinada; fica como experimento opcional.
- Limiar fixo em 0,5; a calibração na validação pertence ao ajuste fino. O teste só será aberto na avaliação final.
