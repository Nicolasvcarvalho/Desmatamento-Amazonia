"""
Configurações centrais do projeto de detecção e segmentação
de áreas desmatadas na Amazônia Legal.
"""

# Estratégia: desmatamento acumulado até o ano de referência.
TEMPORAL_STRATEGY = "cumulative"

# Ano de referência será definido após a escolha da cena e
# da disponibilidade dos dados.
REFERENCE_YEAR = 2024

# Produtos utilizados no projeto.
SATELLITE_PRODUCT = "Sentinel-2 L2A"
DEFORESTATION_PRODUCT = "PRODES"

# Bandas espectrais utilizadas.
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]

# Quantidade de bandas de entrada.
NUM_BANDS = len(BANDS)

# Resolução espacial comum das imagens, em metros.
SPATIAL_RESOLUTION = 20

# Dimensões dos patches, em pixels.
PATCH_SIZE = 128

# Formato espacial esperado: altura e largura.
PATCH_SHAPE = (PATCH_SIZE, PATCH_SIZE)

# Percentual mínimo de pixels desmatados para classificar
# um patch como positivo.
POSITIVE_PATCH_THRESHOLD = 0.05

# Classes utilizadas na máscara de segmentação.
CLASS_FOREST = 0
CLASS_DEFORESTATION = 1
IGNORE_INDEX = 255

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

MIN_VALID_FRACTION = 0.7