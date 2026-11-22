# Fase 2 — Aquisição e alinhamento geoespacial piloto

Registro metodológico. Caminho de destino: `report/metodologia/fase2_aquisicao_alinhamento.md`.
Notebooks de origem: `notebooks/01_exploracao_dados.ipynb` e `notebooks/02_alinhamento_geoespacial.ipynb`.

## 1. Resumo

Foi produzido, para uma área piloto de ~50,4 × 50,4 km em Altamira (PA), um GeoTIFF multiespectral de seis
bandas a 20 m e uma máscara PRODES (0/1/255) rasterizada na grade exata da imagem. Imagem, máscara e SCL
compartilham CRS, transform e dimensões. O ano de referência é 2024 e a estratégia temporal é acumulada.

## 2. Fontes de dados

| Fonte | Detalhe | Origem / registro |
|---|---|---|
| Malha municipal IBGE 2024 (PA) | `data/raw/auxiliary/ibge/PA_Municipios_2024.shp`; Altamira = `CD_MUN 1500602`; CRS EPSG:4674; 144 municípios | IBGE |
| PRODES/INPE (incrementos anuais) | `yearly_deforestation_amazonia_legal_v20261119.shp`; 835.364 feições na Amazônia Legal; anos 2008–2025 | TerraBrasilis, baixado em 20/11/2026 |
| PRODES/INPE (GeoPackage) | `prodes_amazonia_legal_v20261119.gpkg`; camadas `accumulated_deforestation_2007`, `yearly_deforestation`, `hydrography`, `no_forest`, `residual`; `pub_date` 20261119 | TerraBrasilis |
| Sentinel-2 L2A | `S2B_MSIL2A_20240803T135709_N0511_R067_T21LYL_20240803T161428` (Sentinel-2B, tile T21LYL, baseline 05.11, nuvens da cena 0,0%) | Copernicus Data Space (STAC `https://stac.dataspace.copernicus.eu/v1`; download via S3) |

Ativos Sentinel-2 baixados em `data/raw/sentinel2/<cena>/`: B02, B03, B04, B08 (10 m), B11, B12, SCL (20 m) e
`MTD_MSIL2A.xml`. Tamanhos, hashes SHA-256 e origens S3 estão em `registro_origem.json` na mesma pasta.

## 3. Decisões

### 3.1 Ano de referência: 2024
- PRODES 2024 cobre 01/08/2023 a 31/07/2024. Em Altamira, 97,3% dos polígonos de 2024 foram mapeados com
  Sentinel-2 (contra 0% até 2023), com `image_date` entre 2024-07-29 e 2024-08-11.
- Em 2025, várias cenas da janela de imagens do PRODES tinham 16–76% de nuvens; em 2024, 10 das 12 cenas
  da janela 15/07–15/09 tinham até 1%.
- `REFERENCE_YEAR = 2024` em `src/config.py`.

### 3.2 Cena: 2024-08-03
Na área piloto, os 50 polígonos `d2024` foram todos mapeados pelo PRODES com Sentinel-2 de **2024-08-03**.
A cena foi escolhida para coincidir com essa data (a escolha inicial por 2024-08-08 foi corrigida).
Cobertura da área piloto pela cena: 100%. Tile único (sem mosaico).

### 3.3 Área piloto
- Critério: janelas de 50 × 50 km, ≥90% dentro de Altamira, ranqueadas pela proximidade de ~40% de
  blocos de 2,5 km (≈ patch 128 × 128 a 20 m) com ≥5% de desmatamento acumulado (máscara até 2007 +
  incrementos até 2024). Escolhida a candidata 2 (141 polígonos de 2024–25).
- Arquivo: `data/processed/area_piloto.gpkg`. Janela na grade de 20 m (EPSG:32721): colunas 2124 a 4646,
  linhas 1511 a 4032; 2522 × 2521 pixels; bounds (742440, 9019360, 792880, 9069780).

## 4. Processamento da imagem

- Bandas: B2, B3, B4, B8, B11, B12 (`BANDS` em `src/config.py`).
- Reamostragem 10 m → 20 m por **média de blocos 2 × 2** (grades alinhadas, bounds idênticos) para B2, B3, B4
  e B8; B11 e B12 nativas.
- Valores armazenados como **DN originais** (`uint16`, `nodata=0`). Quantificação e offset BOA lidos do
  `MTD_MSIL2A.xml` e gravados nas tags do GeoTIFF; reflectância = (DN + offset) / quantificação. A conversão
  fica para a normalização (Fase 3).
- Nenhuma banda apresentou pixels com valor 0 na área piloto.
- Saídas: `data/processed/s2_piloto_20240803_6b_20m.tif` e `data/processed/s2_piloto_20240803_scl_20m.tif`.

### Qualidade (SCL sobre a área piloto)
Vegetação 92,83%; não vegetado 7,13%; área escura 0,01%; água 1 pixel; não classificado 0,02%; cirrus fino 9
pixels. Não há nuvens nem sombras de nuvem na área piloto.

## 5. Máscara PRODES

Arquivo: `data/processed/prodes_mask_piloto_2024_cum_20m.tif` (uint8, `nodata=255`).

| Valor | Regra |
|---|---|
| 1 | `accumulated_deforestation_2007` ∪ `yearly_deforestation` com `year <= 2024` |
| 255 | `hydrography` ∪ `no_forest` ∪ `residual` ∪ SCL ∈ {0, 1, 2, 3, 6, 8, 9, 10, 11} |
| 0 | restante |

Regras adicionais: o valor 255 prevalece em colisões; incrementos de 2025 permanecem 0 (em 2024-08-03 a área
ainda era floresta); todas as `sub_class` de `DESMATAMENTO` entram como 1 (inclui corte raso, degradação
progressiva e mineração); resíduo vai para 255 por cautela; a SCL só invalida pixels, nunca define a classe 1.
Rasterização com `all_touched=False` na grade exata da imagem.

### Resultado
| Componente | % da área |
|---|---|
| Acumulado até 2007 | 5,68 |
| Incrementos ≤ 2024 | 14,50 |
| Incrementos > 2024 (rótulo 0, diagnóstico) | 0,33 |
| Não floresta | 16,21 |
| Resíduo | 0,15 |
| Hidrografia | 0 (0 feições na área) |
| SCL inválida | 0,01 |

Colisões desmatamento × regras de ignorar: 0 px (hidrografia, não floresta, resíduo) e 73 px (SCL).
Máscara final: classe 0 = 63,45%; classe 1 = 20,18%; classe 255 = 16,37%.
Desmatamento entre pixels válidos: **24,13%**.

## 6. Validação do alinhamento

- Imagem e máscara: CRS (EPSG:32721), transform, largura e altura idênticos (verificado em código).
- Imagem e SCL: mesmos CRS, transform e dimensões.
- Visual (`results/figures/s2_piloto_mascara_sobreposicao.png`): as bordas dos polígonos acompanham os
  talhões desmatados na imagem; as áreas ignoradas (azul) correspondem principalmente ao bloco de não
  floresta no sudoeste e a manchas isoladas.

## 7. Limitações

- **Referência cartográfica:** o PRODES mede corte raso de floresta primária, tem área mínima de mapeamento
  (~6,25 ha) e não representa toda degradação; clareiras pequenas podem estar ausentes dos rótulos.
- **Acumulado sem regeneração:** polígonos antigos permanecem como desmatamento mesmo com rebrota; isso
  aparece como áreas escuras dentro de polígonos rotulados 1 (ruído de rótulo esperado).
- **Classes mistas:** degradação progressiva e mineração entram como 1 e podem ser mais difíceis de separar
  espectralmente.
- **Uma cena, uma data, um tile:** a generalização a outras áreas, estações e condições atmosféricas não é
  avaliável com estes dados.
- **Área ignorada elevada (16,4%)**, dominada pela máscara de não floresta; resíduo e não floresta foram
  tratados como 255 sem validação de campo.
- **Água:** a camada de hidrografia não tem feições na área; a água depende da SCL (1 pixel).
- **Reamostragem:** a média 2 × 2 suaviza bordas das bandas de 10 m.

## 8. Pendências para a Fase 3

- Registrar quantificação e offset lidos do XML (`QUANT`, `OFFSET`).
- Avaliar a suficiência de dados: uma área de ~50 km rende poucas centenas de patches 128 × 128 sem
  sobreposição.
- Definir a divisão geográfica considerando o gradiente leste–oeste da área (desmatamento concentrado
  no oeste), de modo que treino, validação e teste tenham positivos.