# Fase 3 — Exploração espectral e engenharia de patches

Registro metodológico. Caminho de destino: `report/metodologia/fase3_exploracao_patches.md`.
Notebook: `notebooks/03_exploracao_espectral_e_patches.ipynb`.
Código reutilizável: `src/dataset/preprocessing.py`, `splits.py`, `normalization.py`, `patches.py`.

## 1. Resumo

A partir da imagem de seis bandas (20 m) e da máscara PRODES da área piloto (Fase 2), foram: explorados os
espectros por classe; definidas as regras de qualidade; criada uma divisão geográfica em faixas com zona de
separação; ajustada uma normalização z-score só com o treino; e extraídos 660 patches 128 × 128 (587 treino,
38 validação, 35 teste) com máscara e rótulo binário. Toda a Fase 3 usa uma única cena (S2B 2024-08-03) e
uma única área de ~50 km.

## 2. Exploração espectral

Reflectância = (DN + offset) / quantificação (offset −1000, quantificação 10000, baseline 05.11).

- Balanço de classes na área (pixels válidos): 3,14 de floresta para 1 de desmatamento. Esta prevalência
  vem da escolha da área piloto e não representa a Amazônia como um todo.
- Reflectâncias negativas: ≤ 0,0001% dos pixels válidos; acima de 1: ≤ 0,0005%.

Média de reflectância por classe (pixels válidos):

| Banda | Floresta | Desmatamento |
|---|---|---|
| B2 | 0,0245 | 0,0524 |
| B3 | 0,0408 | 0,0765 |
| B4 | 0,0246 | 0,0914 |
| B8 | 0,2914 | 0,2694 |
| B11 | 0,1431 | 0,2906 |
| B12 | 0,0620 | 0,1766 |

Separabilidade (d de Cohen): B11 2,44; B12 2,24; B3 2,04; B4 2,04; B2 1,98; B8 0,54. Diagnósticos (não usados
no treinamento): NBR 2,65; NDVI 0,04. O NDVI quase não separa as classes nesta cena porque o NIR do
desmatamento (pastagem, rebrota) permanece alto. As distribuições de B11 e B12 do desmatamento são
multimodais, compatível com mistura de solo exposto, pasto, rebrota e degradação progressiva dentro da
classe 1.

## 3. Regras de qualidade

| Tema | Decisão |
|---|---|
| Reflectância negativa | recorte em 0 (`to_reflectance`) |
| Reflectância > 1 | mantida |
| Pixels 255 | mantêm o valor da imagem; excluídos do rótulo e da perda |
| Descarte de patch | fração de pixels válidos < 0,7 (`MIN_VALID_FRACTION`) |
| Patch positivo | ≥ 5% dos pixels válidos são desmatamento |

Grade 128 × 128 sem sobreposição: 361 patches; 307 com ≥ 70% de pixels válidos (145 positivos, 162
negativos). Com passo 64: 1.223 patches (556 positivos, 667 negativos), fortemente correlacionados.
Distribuição da fração de desmatamento nos 307 patches: 145 com 0%; 17 com 0–5%; 13 com 5–20%; 52 com 20–50%;
54 com 50–80%; 26 com ≥ 80%.

## 4. Divisão geográfica

Faixas de linhas da grade 128 × 128 (norte → sul), com uma linha (2,56 km) de separação:

| Conjunto | Linhas | Passo | Patches | Positivos | Negativos |
|---|---|---|---|---|---|
| Treino | 0–1, 6–11, 17–18 | 64 | 587 | 282 | 305 |
| Validação | 3–4 | 128 | 38 | 19 | 19 |
| Teste | 13–15 | 128 | 35 | 16 | 19 |
| Separação (descartada) | 2, 5, 12, 16 | – | 65 | – | – |

- Treino sem sobreposição (grade 128): 169 patches (81 positivos, 88 negativos).
- Distância mínima: treino–validação e treino–teste 2,56 km; validação–teste 20,48 km. Não há pixel em comum
  entre conjuntos.
- Por que faixas: o desmatamento se concentra no oeste e numa diagonal noroeste–sudeste; faixas oeste–leste
  deixariam o teste sem positivos. A busca comparou faixas de 2 a 4 linhas e separações de 1 e 2 linhas
  (2 linhas reduziam o treino para ~113 patches).
- Composição por pixel (floresta / desmatamento / ignorado): treino 71,8 / 26,2 / 1,9%; validação
  62,3 / 36,6 / 1,1%; teste 80,2 / 17,9 / 1,8%.
- Área extra como teste independente: adiada; reavaliar após a Fase 4.

Arquivos: `data/splits/area_piloto_patches_v1.csv`, `data/splits/area_piloto_split_v1.json`.

## 5. Normalização

Z-score por banda, ajustado com os 2.824.007 pixels válidos cobertos por patches de treino (cada pixel conta
uma vez), aplicado igualmente a validação e teste (`data/splits/normalizer_v1.json`).

| Banda | Média | Desvio |
|---|---|---|
| B2 | 0,0319 | 0,0170 |
| B3 | 0,0500 | 0,0214 |
| B4 | 0,0424 | 0,0400 |
| B8 | 0,2836 | 0,0447 |
| B11 | 0,1837 | 0,0848 |
| B12 | 0,0937 | 0,0677 |

Comparação de estratégias (treino): o z-score tem p99,9 entre 3,8 e 5,4 e no máximo 0,15% dos pixels com
|z| > 5; a robusta (mediana/IQR) chega a 10,8 em B4 com 7,4% acima de |5|. Escolhido z-score, sem recorte.

## 6. Patches

`data/processed/patches_area_piloto_v1/` (141 MB): por conjunto, `<s>_X.npy` (N, 6, 128, 128) `uint16` com
DN originais, `<s>_mask.npy` (N, 128, 128) `uint8` (0/1/255), `<s>_y.npy` (N,) e `<s>_meta.csv`. A
conversão para reflectância e a normalização são aplicadas no `Dataset`. O rótulo foi recalculado da
máscara extraída e coincide com o índice; a releitura do disco reproduz a cena original.

## 7. Inspeção visual (14 painéis)

Figura: `results/figures/patches_amostra_inspecao.png` (treino, validação e teste; positivos densos e
marginais, negativos puros e com traço, patches com pixels ignorados).

- Os contornos da máscara acompanham as bordas dos talhões desmatados, sem deslocamento sistemático.
- Positivos marginais (12–16%) correspondem a clareiras reais visíveis; negativos com traço (1–3%) correspondem
  a pedaços reais de clareira na borda do patch, abaixo do limiar de 5%.
- Áreas ignoradas (ciano) aparecem ao longo de igarapés e trilhas e em manchas rosadas.
- Vários negativos puros contêm manchas pequenas rosadas/marrons dentro da floresta, não rotuladas como
  desmatamento (possivelmente clareiras abaixo da área mínima de mapeamento do PRODES ou aberturas naturais);
  são candidatos a falsos positivos aparentes na Fase 7.
- A classe 1 inclui áreas com textura heterogênea/verde (pasto com rebrota, degradação progressiva), além de
  solo exposto.

## 8. Diferenças entre conjuntos

Dificuldade do rótulo (patches positivos):

| Conjunto | Mediana da fração de desmatamento | Positivos < 20% | Positivos ≥ 80% | Negativos com traço |
|---|---|---|---|---|
| Treino | 0,57 | 7,8% | 18,8% | 26 |
| Validação | 0,75 | 0% | 42,1% | 2 |
| Teste | 0,39 | 18,8% | 6,3% | 0 |

Média normalizada (z) por classe, treino / validação / teste:

| Classe | B2 | B3 | B4 | B8 | B11 | B12 |
|---|---|---|---|---|---|---|
| Floresta | −0,43 / −0,41 / −0,48 | −0,43 / −0,42 / −0,44 | −0,43 / −0,44 / −0,48 | 0,11 / 0,21 / 0,30 | −0,46 / −0,46 / −0,54 | −0,45 / −0,46 / −0,52 |
| Desmatamento | 1,33 / 1,27 / 0,74 | 1,33 / 1,31 / 0,89 | 1,36 / 1,29 / 0,82 | −0,37 / −0,24 / −0,36 | 1,44 / 1,23 / 0,86 | 1,41 / 1,22 / 0,78 |

Leitura: a floresta é espectralmente parecida entre conjuntos (pequena tendência de B8 maior no teste). O
desmatamento do teste é espectralmente mais escuro (menor reflectância no visível e no SWIR) e menos denso
por patch; a validação tem os positivos mais densos. Hipótese (consistente com os painéis, não verificada por
`sub_class`): o desmatamento do teste tem menos solo exposto e mais cobertura vegetada, aproximando-se da
floresta.

## 9. Limitações

- Teste com 35 patches (16 positivos): erro padrão de ~7 pontos percentuais numa acurácia de ~80%; as métricas
  de patch serão ruidosas. Métricas de segmentação têm mais pixels, mas fortemente correlacionados.
- A separação de 2,56 km reduz, mas não elimina, a autocorrelação espacial entre faixas vizinhas.
- Validação (positivos densos, 36,6% de desmatamento por pixel) e teste (positivos mais ralos e escuros, 17,9%)
  diferem; limiares escolhidos na validação podem não transferir ao teste. Não comparar os dois diretamente.
- Teste concentrado na região sul da diagonal de desmatamento; não é amostra aleatória da área.
- Cena única, data única, tile único: sem avaliação de generalização temporal ou para outras áreas.
- Ruído de rótulo: rebrota em polígonos acumulados, clareiras pequenas ausentes do PRODES, classe 1
  heterogênea; resíduo e não floresta tratados como ignorados sem verificação de campo.
- Treino com sobreposição de 50% (passo 64): o número de exemplos independentes é próximo de 169.

## 10. Pendências para a Fase 4

- Implementar `Dataset` e `DataLoader` (conversão DN → reflectância → z-score com `normalizer_v1.json`).
- Definir o tratamento do desbalanceamento (prevalência de patches positivos próxima de 48%).
- Augmentation sincronizado apenas no treino (Fase 6).