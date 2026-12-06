---
marp: true
paginate: true
size: 16:9
style: |
  section { font-size: 26px; }
  table { font-size: 22px; }
---

# Desmatamento na Amazônia Legal
## Classificação e segmentação com Deep Learning em imagens Sentinel-2

Área piloto em Altamira (PA)

---

# Problema

- Identificar e delimitar áreas desmatadas em imagens de satélite
- **Classificação:** o patch tem ao menos 5% de desmatamento?
- **Segmentação:** quais pixels são desmatamento?
- Desafios: confusão espectral, desbalanceamento e rótulo que não é verdade de campo

---

# Pipeline

1. Aquisição: Sentinel-2, PRODES e IBGE
2. Alinhamento de imagem e máscara em 20 m
3. Divisão geográfica, normalização e patches
4. Treino: CNN simples, ResNet18 e U-Net
5. Ajuste e limiares somente na validação
6. Avaliação única no teste, com modelos congelados

---

# Dados

| Item | Valor |
|---|---|
| Imagem | Sentinel-2 L2A, 03/08/2024 |
| Bandas | B2, B3, B4, B8, B11, B12 |
| Rótulo | PRODES acumulado até 2024 |
| Área | cerca de 50 × 50 km |
| Patches | 128 × 128 pixels (2,56 km) |

---

# Alinhamento geoespacial

![bg right:60% contain](../results/figures/s2_piloto_mascara_sobreposicao.png)

- Mesma grade para imagem e máscara
- 0: floresta
- 1: desmatamento
- 255: ignorado

---

# Divisão geográfica

![bg right:55% contain](../results/figures/split_geografico.png)

| Conjunto | Patches | Positivos |
|---|---|---|
| Treino | 587 | 282 |
| Validação | 38 | 19 |
| Teste | 35 | 16 |

Faixas separadas por 2,56 km

---

# Modelos

| Modelo | Tarefa | Parâmetros |
|---|---|---|
| CNN simples | classificação | 390 mil |
| ResNet18 (6 canais) | classificação | 11,2 milhões |
| U-Net (6 canais) | segmentação | 1,94 milhão |

Adam, taxa 0,001, lote 32, 30 épocas, CPU

---

# Ajuste

- Testados: augmentation e scheduler cosseno, com três sementes
- Regra prévia: adotar só se o ganho superar a variação entre sementes
- Nenhuma mudança adotada
- Limiar mantido em 0,5

---

# Classificação no teste

![bg right:55% contain](../results/figures/matrizes_confusao_teste.png)

| Modelo | F1 | FP | FN |
|---|---|---|---|
| CNN | 0,933 | 0 | 2 |
| ResNet18 | 0,968 | 0 | 1 |

Diferença de um patch: não há superioridade demonstrada

---

# Segmentação no teste

| Conjunto | IoU | Dice |
|---|---|---|
| Validação | 0,924 | 0,960 |
| Teste | 0,785 | 0,880 |

- Teste: precision 0,870 e recall 0,890
- IC 95% da IoU: 0,711 a 0,849
- A causa da queda não foi isolada

---

# Exemplos de segmentação

![h:500](../results/figures/unet_exemplos_teste_slide.png)

---

# Onde o modelo erra

- Faixa de 40 m junto aos limites: 6,0% dos pixels
- Concentra 58,1% dos falsos positivos e 47,3% dos falsos negativos
- Falsos negativos têm NDVI próximo ao da floresta (0,813 contra 0,858)
- Hipótese não verificada: rebrota ou ruído de rótulo

---

# Limitações

- Uma área, uma cena e uma data
- Teste pequeno e espacialmente correlacionado
- Negativos do teste sem nenhum desmatamento
- PRODES não é verdade de campo
- Sem comparação com método sem aprendizado profundo

---

# Conclusões

- O pipeline funcionou de ponta a ponta
- Foi possível detectar e delimitar desmatamento no recorte avaliado
- As bordas são o ponto mais frágil
- A CNN simples é uma alternativa razoável pelo menor custo
- Próximo passo: avaliar em outras áreas e datas