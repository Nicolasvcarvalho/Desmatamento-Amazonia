# Detecção e Segmentação de Desmatamento na Amazônia Legal

Classificação de patches e segmentação semântica de áreas desmatadas com imagens Sentinel-2 L2A e rótulos PRODES/INPE, em uma área piloto em Altamira (PA).

## Resultados no teste

| Modelo | Tarefa | Resultado |
|---|---|---|
| CNN simples | classificação de patches | F1 0,933 |
| ResNet18 (6 canais) | classificação de patches | F1 0,968 |
| U-Net (6 canais) | segmentação | IoU 0,785, Dice 0,880 |

Teste com 35 patches de uma única área, cena e data. Os resultados não demonstram generalização. Ver `report/metodologia/interpretacao_resultados.md`.

## Ambiente

Linux, Python 3.12.3, execução em CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Dados

Os dados brutos não são versionados.

| Fonte | Conteúdo | Destino |
|---|---|---|
| IBGE | Malha Municipal 2024 do Pará | `data/raw/auxiliary/ibge/` |
| PRODES/INPE (TerraBrasilis), v20261119 | incrementos anuais (Shapefile) e GeoPackage | `data/raw/prodes/` |
| Copernicus Data Space | cena S2B 2024-08-03, tile T21LYL | `data/raw/sentinel2/` |

O download da cena exige chaves S3 do Copernicus Data Space, informadas em tempo de execução.

## Execução

Os notebooks usam o diretório `notebooks/` como diretório de trabalho.

| Notebook | Conteúdo |
|---|---|
| `01_exploracao_dados` | fontes, área piloto e download |
| `02_alinhamento_geoespacial` | imagem de seis bandas e máscara |
| `03_exploracao_espectral_e_patches` | divisão geográfica, normalização e patches |
| `04_classificacao_modelos` | CNN simples e ResNet18 |
| `05_segmentacao_unet` | U-Net |
| `06_ajuste_e_comparacao` | augmentation, scheduler e limiares |
| `07_avaliacao_final` | avaliação no teste e diagnóstico de erros |
| `08_resultados_e_visualizacoes` | tabelas consolidadas |

## Estrutura

- `src/`: código reutilizável
- `data/splits/`: divisão geográfica e normalizador
- `results/`: métricas, históricos e figuras
- `report/`: documentação técnica

## Reprodutibilidade

- Semente 42, limiar 0,5, seleção do checkpoint por menor perda de validação.
- Hashes dos modelos avaliados em `results/ajuste_fino/modelos_congelados.json`.
- Os checkpoints não são distribuídos. Um novo treino pode gerar pesos diferentes, e a conferência de hashes do notebook 07 não passará com eles.
- O teste já foi aberto; nenhum ajuste deve ser feito com base nele.