#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inferência local — Fotovoltaica (Planet NICFI)
================================================
Parâmetros são pedidos interativamente via input() (Enter = valor padrão).
Rode dentro de tmux/screen, pois o processo é longo:

  cd src/processClass
  python makePredict_patchinServer_v2.py

Formatos de entrada:
  • tif          → GeoTIFFs 5 bandas Int16 (blue, green, red, pvi, pvpi ×10000)
                   gerados por export_mosaicTIF_GEEtoDrive.py
                   (padrão: ~/almacen/db_images/tif_planet_2025)
  • npy          → patches de download_dataset_predict_fotovoltaica.py
  • tfrecord     → patches de convert_npy_to_tfrecord_fotovoltaica.py
  • gee-tfrecord → patches de download_predict_as_tfrecord_fv.py

Modelo padrão: models/V_1/best_5L_unet_resnet50_20261127_2149_v4.keras
  (menor val_loss 0.2508 e maior val_dice 0.7903 entre os 3 modelos de V_1)

Saída do modo tif (em <output-dir>):
  <nome>_pred.tif         → uint8 binário (1 = FV), só para imagens com FV;
                            apenas os pedaços FV são gravados (sparse, deflate)
  grade_imagens.geojson   → bounds de cada TIF processado (EPSG:4326)
  grade_patches_fv.geojson→ bounds de cada pedaço 256×256 com FV (EPSG:4326)
  grade_predict_fv.gpkg   → as duas camadas acima (se geopandas disponível)
  progresso.csv           → status por imagem (usado para retomar)

Staging SSD (opcional, padrão /home/superusuario/Dados/db_image_tmp):
  copia lotes de N TIFs (padrão 10) do HD para <staging>/lote_NNNN/entrada,
  prediz no SSD (<staging>/lote_NNNN/pred), move os _pred.tif para o HD e
  apaga o lote. O próximo lote é copiado em segundo plano durante o predict.

Saída dos modos npy/tfrecord (por patch):
  <output-dir>/<region_id>/<year>/patch_r<row>_c<col>_pred.npy   →  (256,256) float32 [0,1]
  <output-dir>/<region_id>/<year>/patch_r<row>_c<col>_pred.json  →  metadados + params
"""

import sys
import os
import json
import time
import logging
import argparse
import numpy as np
from pathlib import Path

import tensorflow as tf
# memory_growth deve ser configurado antes de qualquer operação que inicialize o contexto CUDA
for _gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(_gpu, True)
import keras
import keras.ops as kops
tf.keras.mixed_precision.set_global_policy('mixed_float16')
print(f'TensorFlow: {tf.__version__}  |  Keras: {keras.__version__}')

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

    class tqdm:
        """Barra de progresso mínima (fallback quando tqdm não está instalado)."""
        def __init__(self, iterable=None, total=None, desc='', unit='it', **kw):
            self.iterable = iterable
            self.total = total if total is not None else (
                len(iterable) if iterable is not None else 0)
            self.desc, self.unit, self.n, self.postfix = desc, unit, 0, ''
            self.t0 = __import__('time').time()

        def __iter__(self):
            for x in self.iterable:
                yield x
                self.update(1)
            self.close()

        def set_postfix_str(self, s, refresh=True):
            self.postfix = s

        def update(self, k=1):
            self.n += k
            if self.n == self.total or self.n % max(1, self.total // 100) == 0:
                self._draw()

        def _draw(self):
            frac = self.n / self.total if self.total else 1.0
            width = 30
            bar = '█' * int(frac * width) + '░' * (width - int(frac * width))
            dt = __import__('time').time() - self.t0
            eta = dt / self.n * (self.total - self.n) if self.n else 0
            sys.stderr.write(f'\r{self.desc} |{bar}| {self.n}/{self.total} {self.unit} '
                             f'{frac:4.0%} [{dt:.0f}s<{eta:.0f}s] {self.postfix}   ')
            sys.stderr.flush()

        def close(self):
            self._draw()
            sys.stderr.write('\n')
            sys.stderr.flush()

# Registra todos os custom objects com os packages corretos (igual ao Colab)
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
pathparent = str(Path(os.getcwd()).parents[0])
print(pathparent)
from custom_losses import (
    build_custom_objects,
    dice_coef, dice_loss,
    focal_tversky_loss, boundary_loss, focal_tversky_boundary_loss,
)
from segmentation_model_factory import ResizeLike, bce_dice_loss, hybrid_focal_loss
# sys.exit()
# ==============================================================================
# 1. LOGGING
# ==============================================================================

LOG_FILE = Path('predict_fotovoltaica.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
    ],
)
log = logging.getLogger(__name__)

# ==============================================================================
# 2. CUSTOM OBJECTS
# ==============================================================================
## célula no. 24
@keras.utils.register_keras_serializable(package='Custom')
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = kops.reshape(kops.cast(y_true, 'float32'), [-1])
    y_pred_f = kops.reshape(kops.cast(y_pred, 'float32'), [-1])
    intersection = kops.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (kops.sum(y_true_f) + kops.sum(y_pred_f) + smooth)

@keras.utils.register_keras_serializable(package='Custom')
def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

@keras.utils.register_keras_serializable(package='RemoteSensing')
def focal_tversky_loss(y_true, y_pred, alpha=0.3, beta=0.7, gamma=1.25, smooth=1e-6):
    """
    Focal Tversky Loss — alpha=0.3, beta=0.7 foca em Recall (reduz FN).
    Captura estruturas finas/esparsas que Dice/BCE ignoram.
    """
    y_true = kops.cast(y_true, 'float32')
    y_pred = kops.cast(y_pred, 'float32')
    y_true_f = kops.reshape(y_true, [-1])
    y_pred_f = kops.reshape(y_pred, [-1])
    tp = kops.sum(y_true_f * y_pred_f)
    fp = kops.sum((1 - y_true_f) * y_pred_f)
    fn = kops.sum(y_true_f * (1 - y_pred_f))
    tversky_index = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return kops.power((1 - tversky_index), gamma)


@keras.utils.register_keras_serializable(package='RemoteSensing')
def boundary_loss(y_true, y_pred, smooth=1e-6):
    """
    BCE concentrado nos pixels de borda do GT.
    Borda = dilatação morfológica − erosão (kernel 3×3).
    Força o modelo a ser preciso nos contornos — reduz bordas arredondadas.
    """
    y_true = kops.cast(y_true, 'float32')
    y_pred = kops.cast(y_pred, 'float32')

    # Morfologia diferenciável via max-pool 3×3
    dilated  =  tf.nn.max_pool2d( y_true, ksize=3, strides=1, padding='SAME')
    eroded   = -tf.nn.max_pool2d(-y_true, ksize=3, strides=1, padding='SAME')
    boundary = dilated - eroded   # (B, H, W, 1) — pixels exatamente na borda do GT

    # BCE pixel a pixel estável numericamente
    p   = kops.clip(y_pred, 1e-7, 1.0 - 1e-7)
    bce = -(y_true * kops.log(p) + (1 - y_true) * kops.log(1 - p))

    # Gradiente concentrado nos pixels de borda
    return kops.sum(bce * boundary) / (kops.sum(boundary) + smooth)


@keras.utils.register_keras_serializable(package='RemoteSensing')
def focal_tversky_boundary_loss(y_true, y_pred,
                                 alpha=0.3, beta=0.7, gamma=1.25,
                                 boundary_weight=0.85, smooth=1e-6):
    """
    Focal Tversky  +  Boundary Loss.
      Tversky  (peso 1.0) → captura estruturas finas, penaliza FN
      Boundary (peso 0.5) → nitidez nas bordas, penaliza erros no contorno
    Total ≈ 67 % Tversky + 33 % Boundary.
    """
    tversky  = focal_tversky_loss(y_true, y_pred, alpha=alpha, beta=beta,
                                   gamma=gamma, smooth=smooth)
    boundary = boundary_loss(y_true, y_pred, smooth=smooth)
    return tversky + boundary_weight * boundary


print('Losses e métricas definidas:')
print('  focal_tversky_loss          (alpha=0.3  beta=0.7  gamma=1.25)')
print('  boundary_loss               (kernel 3×3  morfologia diferenciável)')
print('  focal_tversky_boundary_loss (tversky + 0.5 × boundary)')
# CUSTOM_OBJECTS = build_custom_objects()
CUSTOM_OBJECTS = {
    'dice_coef': dice_coef, # métrica
    'focal_tversky_boundary_loss': focal_tversky_boundary_loss, # loss
    'ResizeLike': ResizeLike # Adiciona a camada customizada
}


# ==============================================================================
# 3. CONFIGURAÇÕES
# ==============================================================================

NORM_FACTOR   = 10_000.0
PATCH_SIZE    = 256
N_BANDS       = 5
# FEATURE_BANDS = ['blue', 'green', 'red', 'nir', 'pvi', 'iia', 'ri', 'evi']
FEATURE_BANDS = ['blue', 'green', 'red', 'pvi', 'pvpi']

# Feature spec para TFRecords gerados por convert_npy_to_tfrecord_fotovoltaica.py
TFRECORD_FEATURE_SPEC = {
    'patch/data':     tf.io.FixedLenFeature([], tf.string),
    'patch/shape':    tf.io.FixedLenFeature([3], tf.int64),
    'meta/region_id': tf.io.FixedLenFeature([], tf.string),
    'meta/year':      tf.io.FixedLenFeature([1], tf.int64),
    'meta/row':       tf.io.FixedLenFeature([1], tf.int64),
    'meta/col':       tf.io.FixedLenFeature([1], tf.int64),
    'meta/transform': tf.io.FixedLenFeature([6], tf.float32),
    'meta/crs':       tf.io.FixedLenFeature([], tf.string),
}

# Feature spec para TFRecords gerados por download_predict_as_tfrecord_fv.py
# (Export.table.toDrive + neighborhoodToArray — rect(128) → 257×257 por banda)
_GEE_PATCH_FLAT = 257 * 257   # 66 049 valores por banda
GEE_TFRECORD_FEATURE_SPEC = {
    **{b: tf.io.FixedLenFeature([_GEE_PATCH_FLAT], tf.float32) for b in FEATURE_BANDS},
    'region_id': tf.io.FixedLenFeature([], tf.string),
    'year':      tf.io.FixedLenFeature([], tf.float32),
    'latitude':  tf.io.FixedLenFeature([], tf.float32),
    'longitude': tf.io.FixedLenFeature([], tf.float32),
}

# ==============================================================================
# 4. FUNÇÕES — MODELO
# ==============================================================================

def resolve_model_path(model_path: Path) -> Path:
    """Resolve o caminho do modelo: tenta CWD, depois src/models/ ao lado do script."""
    if model_path.exists():
        return model_path.resolve()
    alt = _HERE.parent / model_path          # src/<caminho passado>
    if alt.exists():
        return alt.resolve()
    alt2 = _HERE.parent / 'models' / model_path.name   # src/models/<nome>
    if alt2.exists():
        return alt2.resolve()
    available = '\n  '.join(str(p) for p in sorted((_HERE.parent / 'models').glob('*.keras')))
    raise FileNotFoundError(
        f"Modelo não encontrado: {model_path}\n"
        f"Modelos disponíveis em {_HERE.parent / 'models'}:\n  {available or '(nenhum)'}"
    )


def load_model(model_path: str):
    resolved = resolve_model_path(Path(model_path))
    log.info(f'Carregando modelo: {resolved}')
    try:
        model = tf.keras.models.load_model(str(resolved), custom_objects=CUSTOM_OBJECTS)
        log.info(f'Modelo carregado  |  input={model.input_shape}  output={model.output_shape}')
        return model
    except Exception as exc:
        log.error(f'Falha ao carregar modelo: {exc}')
        raise


def setup_device():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
        log.info(f'GPU(s) disponível(is): {[g.name for g in gpus]}')
    else:
        log.warning('Nenhuma GPU encontrada — executando em CPU (mais lento).')

# ==============================================================================
# 5. FUNÇÕES — SALVAMENTO
# ==============================================================================

def save_prediction(pred_hw: np.ndarray, meta: dict, out_dir: Path,
                    threshold: float, model_path: str):
    """Salva mapa de probabilidade (.npy float32) e metadados (.json)."""
    fname     = f"patch_r{meta['row']:04d}_c{meta['col']:04d}_pred"
    npy_path  = out_dir / f'{fname}.npy'
    json_path = out_dir / f'{fname}.json'

    np.save(npy_path, pred_hw.astype(np.float32))

    json_path.write_text(json.dumps({
        **meta,
        'threshold':  threshold,
        'model_path': str(model_path),
        'bands':      FEATURE_BANDS,
        'dtype':      'float32',
        'shape':      list(pred_hw.shape),
    }, indent=2, ensure_ascii=False))

# ==============================================================================
# 6. MODO NPY
# ==============================================================================

def predict_npy(model, input_dir: Path, output_dir: Path,
                batch_size: int, threshold: float,
                filter_years, filter_regions, model_path: str):
    log.info(f'[NPY] Fonte: {input_dir}')

    total_saved = 0
    batch_arrays, batch_metas, batch_outdirs = [], [], []

    for region_dir in input_dir.iterdir():
        if not region_dir.is_dir():
            continue
        if filter_regions and region_dir.name not in filter_regions:
            continue

        for year_dir in region_dir.iterdir():
            if not year_dir.is_dir():
                continue
            if not year_dir.name.isdigit():
                continue
            if filter_years and int(year_dir.name) not in filter_years:
                continue

            out_dir = output_dir / region_dir.name / year_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)

            for npy_path in year_dir.glob('patch_*.npy'):
                json_path = npy_path.with_suffix('.json')
                pred_path = out_dir / (npy_path.stem + '_pred.npy')
                if pred_path.exists():
                    continue  # resume

                try:
                    arr  = np.load(npy_path).astype(np.float32) / NORM_FACTOR
                    meta = json.loads(json_path.read_text(encoding='utf-8'))
                    meta.setdefault('region_id', region_dir.name)
                except Exception as exc:
                    log.error(f'Erro ao ler {npy_path.name}: {exc}')
                    continue

                batch_arrays.append(arr)
                batch_metas.append(meta)
                batch_outdirs.append(out_dir)

                if len(batch_arrays) == batch_size:
                    preds = model.predict(np.stack(batch_arrays), verbose=0)
                    for pred, m, odir in zip(preds[:, :, :, 0], batch_metas, batch_outdirs):
                        save_prediction(pred, m, odir, threshold, model_path)
                        total_saved += 1
                    log.info(f'  region: {region_dir.name}  <>  year: {year_dir.name}  <>  salvos: {total_saved}')
                    batch_arrays, batch_metas, batch_outdirs = [], [], []

            # flush patches residuais do year_dir (pasta com menos de batch_size imagens)
            if batch_arrays:
                preds = model.predict(np.stack(batch_arrays), verbose=0)
                for pred, m, odir in zip(preds[:, :, :, 0], batch_metas, batch_outdirs):
                    save_prediction(pred, m, odir, threshold, model_path)
                    total_saved += 1
                log.info(f'  region: {region_dir.name}  <>  year: {year_dir.name}  <>  salvos (residual): {total_saved}')
                batch_arrays, batch_metas, batch_outdirs = [], [], []

    log.info(f'[NPY] Predições salvas: {total_saved}')

# ==============================================================================
# 7. MODO TFRECORD
# ==============================================================================

def _decode_tfrecord(proto):
    """Decodifica um Example e retorna (patch_f32 [H,W,C], meta_dict)."""
    parsed = tf.io.parse_single_example(proto, TFRECORD_FEATURE_SPEC)
    patch  = tf.io.decode_raw(parsed['patch/data'], tf.float32)
    patch  = tf.reshape(patch, parsed['patch/shape'])   # (256, 256, 8) float32 [0,1]
    return patch, parsed


def predict_tfrecord(model, input_dir: Path, output_dir: Path,
                     batch_size: int, threshold: float,
                     filter_years, filter_regions, model_path: str):
    log.info(f'[TFRecord] Fonte: {input_dir}')

    # Verificação antecipada: avisa se não há nenhum .tfrecord / .tfrecord.gz no input_dir
    all_tfrecords = [
        p for p in input_dir.rglob('*')
        if p.name.endswith('.tfrecord') or p.name.endswith('.tfrecord.gz')
    ]
    if not all_tfrecords:
        npy_count = sum(1 for _ in input_dir.rglob('patch_*.npy'))
        hint = f' (encontrados {npy_count} arquivos .npy — use --input-format npy)' if npy_count else ''
        log.warning(f'Nenhum arquivo .tfrecord encontrado em {input_dir}{hint}')
        return

    compressed = all_tfrecords[0].name.endswith('.tfrecord.gz')
    log.info(f'[TFRecord] {len(all_tfrecords)} arquivo(s) encontrado(s) | comprimido={compressed}')
    log.info(f'[TFRecord] Exemplo: {all_tfrecords[0].relative_to(input_dir)}')

    # Detecta estrutura: plana (arquivos direto em input_dir) ou aninhada (region/year/)
    flat = any(p.parent == input_dir for p in all_tfrecords)

    if flat:
        # Estrutura plana: predict_fv_{region}_{year}_partNNN.tfrecord[.gz]
        import re
        _RE = re.compile(r'^.+?_([^_]+)_(\d{4})_part\d+\.tfrecord(?:\.gz)?$')
        groups: dict = {}
        for p in sorted(all_tfrecords):
            m = _RE.match(p.name)
            if not m:
                log.warning(f'Nome de arquivo não reconhecido, ignorando: {p.name}')
                continue
            region_id, year = m.group(1), int(m.group(2))
            if filter_regions and region_id not in filter_regions:
                continue
            if filter_years and year not in filter_years:
                continue
            groups.setdefault((region_id, year), []).append(str(p))
        groups_iter = [
            (region_id, str(year), sorted(files))
            for (region_id, year), files in sorted(groups.items())
        ]
    else:
        # Estrutura aninhada: input_dir/region/year/*.tfrecord[.gz]
        groups_iter = []
        for region_dir in sorted(input_dir.iterdir()):
            if not region_dir.is_dir():
                continue
            if filter_regions and region_dir.name not in filter_regions:
                continue
            for year_dir in sorted(region_dir.iterdir()):
                if not year_dir.is_dir():
                    continue
                if filter_years and int(year_dir.name) not in filter_years:
                    continue
                files = sorted(
                    str(p) for p in year_dir.glob('*')
                    if p.name.endswith('.tfrecord') or p.name.endswith('.tfrecord.gz')
                )
                if files:
                    groups_iter.append((region_dir.name, year_dir.name, files))

    total_saved = 0

    for region_id, year_str, tfrecord_files in groups_iter:
        out_dir = output_dir / region_id / year_str
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info(f'  {region_id}/{year_str}  — {len(tfrecord_files)} shard(s)')

        ds = (tf.data.TFRecordDataset(tfrecord_files,
                                      compression_type='GZIP' if compressed else '',
                                      num_parallel_reads=tf.data.AUTOTUNE)
              .map(_decode_tfrecord, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))

        for batch_patches, batch_meta in ds:
            preds = model.predict(batch_patches, verbose=0)   # (B, 256, 256, 1)
            b     = preds.shape[0]

            for i in range(b):
                row = int(batch_meta['meta/row'][i].numpy()[0])
                col = int(batch_meta['meta/col'][i].numpy()[0])

                pred_path = out_dir / f'patch_r{row:04d}_c{col:04d}_pred.npy'
                if pred_path.exists():
                    continue  # resume

                meta = {
                    'region_id': batch_meta['meta/region_id'][i].numpy().decode(),
                    'year':      int(batch_meta['meta/year'][i].numpy()[0]),
                    'row':       row,
                    'col':       col,
                    'transform': batch_meta['meta/transform'][i].numpy().tolist(),
                    'crs':       batch_meta['meta/crs'][i].numpy().decode(),
                }
                save_prediction(preds[i, :, :, 0], meta, out_dir,
                                threshold, model_path)
                total_saved += 1

    log.info(f'[TFRecord] Predições salvas: {total_saved}')

# ==============================================================================
# 7b. MODO GEE-TFRECORD (download_predict_as_tfrecord_fv.py)
# ==============================================================================

def save_prediction_gee(pred_hw: np.ndarray, meta: dict, out_dir: Path,
                        threshold: float, model_path: str):
    """Salva predição com nome baseado em lat/lon (sem row/col disponíveis)."""
    lat = meta.get('latitude', 0.0)
    lon = meta.get('longitude', 0.0)
    fname     = f"patch_lat{lat:.5f}_lon{lon:.5f}_pred"
    npy_path  = out_dir / f'{fname}.npy'
    json_path = out_dir / f'{fname}.json'

    np.save(npy_path, pred_hw.astype(np.float32))
    json_path.write_text(json.dumps({
        **meta,
        'threshold':  threshold,
        'model_path': str(model_path),
        'bands':      FEATURE_BANDS,
        'dtype':      'float32',
        'shape':      list(pred_hw.shape),
    }, indent=2, ensure_ascii=False))


def _decode_gee_tfrecord(proto):
    """Decodifica Example do formato GEE export → (patch_f32 [256,256,8], meta_dict)."""
    parsed = tf.io.parse_single_example(proto, GEE_TFRECORD_FEATURE_SPEC)

    # Bandas já são float32; empilha (257×257) e center-crop para 256×256
    bands = [tf.reshape(parsed[b], [257, 257]) for b in FEATURE_BANDS]
    patch = tf.stack(bands, axis=-1)[:256, :256, :]   # (256, 256, 8)
    patch = patch / NORM_FACTOR

    return patch, parsed


def predict_gee_tfrecord(model, input_dir: Path, output_dir: Path,
                          batch_size: int, threshold: float,
                          filter_years, filter_regions, model_path: str):
    """Inferência sobre TFRecords no formato do download_predict_as_tfrecord_fv.py."""
    import re
    from collections import defaultdict

    log.info(f'[GEE-TFRecord] Fonte: {input_dir}')

    all_files = sorted(
        p for p in input_dir.rglob('*.tfrecord*')
        if p.name.endswith('.tfrecord') or p.name.endswith('.tfrecord.gz')
    )
    if not all_files:
        log.warning('Nenhum arquivo .tfrecord / .tfrecord.gz encontrado.')
        return

    compression = 'GZIP' if all_files[0].name.endswith('.gz') else ''
    log.info(f'Arquivos encontrados: {len(all_files)}  (compressão: {compression or "nenhuma"})')

    # Agrupa shards por (region_id, year) via nome: predict_fv_{region}_{year}_part{N}
    pattern = re.compile(r'predict_fv_([0-9a-f]+)_(\d{4})_part\d+')
    groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    for p in all_files:
        m = pattern.search(p.name)
        if not m:
            log.warning(f'Nome não reconhecido, pulando: {p.name}')
            continue
        region_id, year = m.group(1), int(m.group(2))
        if filter_regions and region_id not in filter_regions:
            continue
        if filter_years and year not in filter_years:
            continue
        groups[(region_id, year)].append(str(p))

    log.info(f'Grupos (região × ano) a processar: {len(groups)}')

    total_saved = 0
    for (region_id, year), files in sorted(groups.items()):
        out_dir = output_dir / region_id / str(year)
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info(f'  {region_id}/{year}  — {len(files)} shard(s)')

        ds = (tf.data.TFRecordDataset(files,
                                       compression_type=compression,
                                       num_parallel_reads=min(4, len(files)))
              .map(_decode_gee_tfrecord, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(2))

        for batch_patches, batch_meta in ds:
            # model(...) direto evita o overhead por chamada do model.predict()
            preds = model(batch_patches, training=False).numpy()  # (B, 256, 256, 1)
            b     = preds.shape[0]

            for i in range(b):
                lat = float(batch_meta['latitude'][i].numpy())
                lon = float(batch_meta['longitude'][i].numpy())

                pred_path = out_dir / f'patch_lat{lat:.5f}_lon{lon:.5f}_pred.npy'
                if pred_path.exists():
                    continue  # resume

                meta = {'region_id': region_id, 'year': year,
                        'latitude': lat, 'longitude': lon}
                save_prediction_gee(preds[i, :, :, 0], meta, out_dir,
                                    threshold, model_path)
                total_saved += 1

        log.info(f'    → salvos acumulado: {total_saved}')

    log.info(f'[GEE-TFRecord] Predições salvas: {total_saved}')

# ==============================================================================
# 7c. MODO TIF — corta GeoTIFF em pedaços, prediz e junta só os pedaços FV
# ==============================================================================

PROGRESS_FIELDS = ['imagem', 'status', 'n_patches', 'n_patches_fv',
                   'pixels_fv', 'area_ha', 'segundos']


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h}h{m:02d}m' if h else f'{m}m{s:02d}s'


def _window_starts(length: int, size: int, stride: int) -> list:
    """Posições iniciais das janelas cobrindo [0, length); última janela encosta na borda."""
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def _bbox_feature(bounds_4326, props: dict) -> dict:
    xmin, ymin, xmax, ymax = bounds_4326
    return {
        'type': 'Feature',
        'properties': props,
        'geometry': {
            'type': 'Polygon',
            'coordinates': [[[xmin, ymin], [xmax, ymin], [xmax, ymax],
                             [xmin, ymax], [xmin, ymin]]],
        },
    }


def _load_geojson_features(path: Path) -> list:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding='utf-8')).get('features', [])
        except Exception as exc:
            log.warning(f'Não foi possível ler {path.name} ({exc}) — recomeçando a grade.')
    return []


def _write_geojson(path: Path, features: list):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'type': 'FeatureCollection', 'features': features},
                              ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)   # escrita atômica — não corrompe se o processo cair


def _write_gpkg(gpkg_path: Path, layers: dict):
    try:
        import geopandas as gpd
    except ImportError:
        log.info('geopandas não instalado — grade salva apenas em GeoJSON.')
        return
    for layer, feats in layers.items():
        if not feats:
            continue
        gdf = gpd.GeoDataFrame.from_features(feats, crs='EPSG:4326')
        gdf.to_file(gpkg_path, layer=layer, driver='GPKG')
    log.info(f'GeoPackage: {gpkg_path}')


def _load_progress(path: Path) -> dict:
    import csv
    done = {}
    if path.exists():
        with open(path, newline='', encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                done[row['imagem']] = row
    return done


def _append_progress(path: Path, row: dict):
    import csv
    new = not path.exists()
    with open(path, 'a', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=PROGRESS_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def predict_one_tif(model, tif_path: Path, out_path: Path, batch_size: int,
                    threshold: float, overlap: int, min_pixels: int,
                    prefix: str):
    """
    Processa um GeoTIFF. Retorna dict com estatísticas e lista de features
    (bounds EPSG:4326) dos pedaços com FV.
    """
    import rasterio
    from rasterio.windows import Window, bounds as win_bounds
    from rasterio.warp import transform_bounds

    stride = PATCH_SIZE - overlap
    with rasterio.open(tif_path) as src:
        if src.count < N_BANDS:
            raise ValueError(f'{src.count} bandas (esperado {N_BANDS})')
        H, W = src.height, src.width
        crs, transform = src.crs, src.transform
        img_bounds = transform_bounds(crs, 'EPSG:4326', *src.bounds)

        rows = _window_starts(H, PATCH_SIZE, stride)
        cols = _window_starts(W, PATCH_SIZE, stride)
        windows = [(r, c) for r in rows for c in cols]
        n_total = len(windows)
        area_km2 = abs(transform.a * transform.e) * H * W / 1e6
        log.info(f'{prefix} imagem: {tif_path.name} | {n_total} pedazinhos '
                 f'({len(rows)}x{len(cols)}) | {W}x{H} px | ~{area_km2:.1f} km²')

        profile = {
            'driver': 'GTiff', 'dtype': 'uint8', 'count': 1,
            'width': W, 'height': H, 'crs': crs, 'transform': transform,
            'compress': 'deflate', 'tiled': True,
            'blockxsize': 256, 'blockysize': 256,
            'sparse_ok': True, 'BIGTIFF': 'IF_SAFER',
        }
        dst = None
        fv_patches = []
        n_empty = 0

        def flush(batch_arr, batch_rc):
            nonlocal dst
            preds = model(np.stack(batch_arr), training=False)
            preds = np.asarray(preds, dtype=np.float32)[..., 0]
            for pred, (r, c) in zip(preds, batch_rc):
                h = min(PATCH_SIZE, H - r)
                w = min(PATCH_SIZE, W - c)
                mask = (pred[:h, :w] >= threshold).astype(np.uint8)
                n_fv = int(mask.sum())
                if n_fv < min_pixels:
                    continue
                if dst is None:   # cria saída só quando aparece o 1º pedaço FV
                    dst = rasterio.open(out_path, 'w+', **profile)
                win = Window(c, r, w, h)
                prev = dst.read(1, window=win)       # sobreposição → máximo
                dst.write(np.maximum(prev, mask), 1, window=win)
                b = transform_bounds(crs, 'EPSG:4326', *win_bounds(win, transform))
                fv_patches.append(_bbox_feature(b, {
                    'imagem': tif_path.name, 'row': r, 'col': c,
                    'pixels_fv': n_fv, 'prob_max': round(float(pred[:h, :w].max()), 4),
                }))

        batch_arr, batch_rc = [], []
        pbar = tqdm(total=n_total, desc=f'     {len(rows)}x{len(cols)} pedazinhos',
                    unit='patch', leave=True, ncols=110)
        for r, c in windows:
            pbar.update(1)
            pbar.set_postfix_str(f'FV {len(fv_patches)}', refresh=False)
            arr = src.read(indexes=list(range(1, N_BANDS + 1)),
                           window=Window(c, r, PATCH_SIZE, PATCH_SIZE),
                           boundless=True, fill_value=0)   # (C,256,256), pad zeros
            if not arr.any():          # pedaço vazio/nodata — pula
                n_empty += 1
                continue
            batch_arr.append(np.transpose(arr, (1, 2, 0)).astype(np.float32) / NORM_FACTOR)
            batch_rc.append((r, c))
            if len(batch_arr) == batch_size:
                flush(batch_arr, batch_rc)
                batch_arr, batch_rc = [], []
        if batch_arr:
            flush(batch_arr, batch_rc)
        pbar.set_postfix_str(f'FV {len(fv_patches)} | vazios {n_empty}')
        pbar.close()

    # Total de pixels FV na imagem juntada (sem contagem dupla da sobreposição)
    pixels_fv = 0
    if dst is not None:
        for _, win in dst.block_windows(1):
            pixels_fv += int(dst.read(1, window=win).sum())
        dst.close()

    # Área real: EPSG:3857 infla área por 1/cos²(lat) — corrige pela latitude central
    lat_c = np.deg2rad((img_bounds[1] + img_bounds[3]) / 2)
    px_area_m2 = abs(transform.a * transform.e)
    if crs and crs.to_epsg() == 3857:
        px_area_m2 *= np.cos(lat_c) ** 2
    area_ha = pixels_fv * px_area_m2 / 1e4

    return {
        'n_patches': n_total, 'n_empty': n_empty,
        'n_patches_fv': len(fv_patches), 'pixels_fv': pixels_fv,
        'area_ha': round(area_ha, 3), 'img_bounds': img_bounds,
        'fv_features': fv_patches,
    }


def _copy_lote(srcs: list, dest_dir: Path) -> list:
    """
    Copia um lote de TIFs (HD → SSD). Verifica espaço livre antes.
    Cópia vai para .part e é renomeada no fim — nunca deixa arquivo pela metade.
    """
    import shutil
    dest_dir.mkdir(parents=True, exist_ok=True)
    need = sum(p.stat().st_size for p in srcs)
    free = shutil.disk_usage(dest_dir).free
    if free < need * 1.2 + 2 * 1024**3:   # lote + 20% + 2 GB de folga
        raise OSError(f'Espaço insuficiente no SSD ({dest_dir}): livre '
                      f'{free / 1024**3:.1f} GB, lote precisa ~{need / 1024**3:.1f} GB')
    out = []
    for src in srcs:
        dst = dest_dir / src.name
        tmp = dst.with_name(dst.name + '.part')
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        out.append(dst)
    return out


def _notify(title: str, msg: str):
    import subprocess
    try:
        subprocess.run(['notify-send', title, msg], timeout=5,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def predict_tif(model, input_dir: Path, output_dir: Path, batch_size: int,
                threshold: float, overlap: int, min_pixels: int,
                pattern: str, staging_dir=None, lote_size: int = 10,
                notify: bool = False):
    """
    Se staging_dir (SSD) for dado: copia lotes de `lote_size` TIFs do HD para
    staging_dir/lote_NNNN/entrada, prediz lá (saída em .../pred), move os
    _pred.tif para output_dir (HD) e apaga o lote. O próximo lote é copiado em
    segundo plano enquanto a GPU processa o atual.
    """
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    tifs = sorted(input_dir.rglob(pattern))
    tifs = [p for p in tifs if not p.name.endswith('_pred.tif')]
    if not tifs:
        log.warning(f'Nenhum TIF encontrado em {input_dir} com padrão "{pattern}"')
        return

    progress_path = output_dir / 'progresso.csv'
    grid_img_path = output_dir / 'grade_imagens.geojson'
    grid_fv_path = output_dir / 'grade_patches_fv.geojson'
    gpkg_path = output_dir / 'grade_predict_fv.gpkg'

    done = _load_progress(progress_path)
    img_feats = _load_geojson_features(grid_img_path)
    fv_feats = _load_geojson_features(grid_fv_path)
    already = {f['properties']['imagem'] for f in img_feats}

    n_total = len(tifs)
    pos = {p.name: k for k, p in enumerate(tifs, 1)}   # posição global [k/n_total]
    width = len(str(n_total))
    stats = {'ok': 0, 'sem_fv': 0, 'erro': 0, 'pulado': 0}
    total_ha = 0.0
    todo = []
    for p in tifs:
        prev = done.get(p.name)
        if prev and prev.get('status') in ('ok', 'sem_fv'):
            stats['pulado'] += 1
            total_ha += float(prev.get('area_ha') or 0)
        else:
            todo.append(p)

    lotes = [todo[k:k + lote_size] for k in range(0, len(todo), lote_size)]
    n_lotes = len(lotes)
    log.info(f'[TIF] {n_total} imagens encontradas | {stats["pulado"]} já processadas (resume) '
             f'| {len(todo)} a processar em {n_lotes} lote(s) de até {lote_size}')

    if staging_dir is not None:
        staging_dir.mkdir(parents=True, exist_ok=True)
        for old in staging_dir.glob('lote_*'):   # sobras de execução interrompida
            shutil.rmtree(old, ignore_errors=True)
        log.info(f'[TIF] Staging SSD: {staging_dir}  (saída final no HD: {output_dir})')

    def lote_dir(k):
        return staging_dir / f'lote_{k:04d}'

    def start_copy(executor, k):
        if staging_dir is None or k >= n_lotes:
            return None
        return executor.submit(_copy_lote, lotes[k], lote_dir(k) / 'entrada')

    n_processed = 0
    t_start = time.time()
    executor = ThreadPoolExecutor(max_workers=1)

    try:
        fut = start_copy(executor, 0)
        for k, lote in enumerate(lotes):
            t_lote = time.time()
            lote_stats = {'ok': 0, 'sem_fv': 0, 'erro': 0, 'ha': 0.0}

            if staging_dir is not None:
                log.info(f'──── Lote {k + 1}/{n_lotes}: aguardando cópia HD → SSD '
                         f'({len(lote)} imagens) ...')
                t_copy = time.time()
                local_paths = fut.result()       # espera cópia deste lote
                log.info(f'     cópia pronta ({time.time() - t_copy:.1f}s de espera)')
                fut = start_copy(executor, k + 1)   # pré-carrega o próximo lote
                pred_dir = lote_dir(k) / 'pred'
                pred_dir.mkdir(parents=True, exist_ok=True)
            else:
                log.info(f'──── Lote {k + 1}/{n_lotes} ({len(lote)} imagens)')
                local_paths = lote
                pred_dir = output_dir

            for src, local in zip(lote, local_paths):
                prefix = f'[{pos[src.name]:>{width}}/{n_total}]'
                out_local = pred_dir / f'{src.stem}_pred.tif'
                out_final = output_dir / out_local.name
                for o in {out_local, out_final}:
                    if o.exists():
                        o.unlink()   # saída parcial de execução interrompida

                t0 = time.time()
                try:
                    res = predict_one_tif(model, local, out_local, batch_size, threshold,
                                          overlap, min_pixels, prefix)
                    if out_local.exists() and out_local != out_final:
                        shutil.move(str(out_local), str(out_final))   # SSD → HD
                except Exception as exc:
                    dt = time.time() - t0
                    log.error(f'     ✗ ERRO em {src.name}: {exc}')
                    stats['erro'] += 1
                    lote_stats['erro'] += 1
                    _append_progress(progress_path, {
                        'imagem': src.name, 'status': 'erro', 'n_patches': '',
                        'n_patches_fv': '', 'pixels_fv': '', 'area_ha': '',
                        'segundos': round(dt, 1)})
                    for o in {out_local, out_final}:
                        if o.exists():
                            o.unlink()
                    continue

                dt = time.time() - t0
                n_processed += 1
                status = 'ok' if res['n_patches_fv'] else 'sem_fv'
                stats[status] += 1
                lote_stats[status] += 1
                lote_stats['ha'] += res['area_ha']
                total_ha += res['area_ha']

                # grade: bounds da imagem + bounds dos pedaços FV
                if src.name in already:
                    img_feats = [f for f in img_feats if f['properties']['imagem'] != src.name]
                    fv_feats = [f for f in fv_feats if f['properties']['imagem'] != src.name]
                img_feats.append(_bbox_feature(res['img_bounds'], {
                    'imagem': src.name, 'status': status,
                    'n_patches': res['n_patches'], 'n_patches_fv': res['n_patches_fv'],
                    'pixels_fv': res['pixels_fv'], 'area_ha': res['area_ha'],
                }))
                fv_feats.extend(res['fv_features'])
                already.add(src.name)
                _write_geojson(grid_img_path, img_feats)
                _write_geojson(grid_fv_path, fv_feats)
                _append_progress(progress_path, {
                    'imagem': src.name, 'status': status,
                    'n_patches': res['n_patches'], 'n_patches_fv': res['n_patches_fv'],
                    'pixels_fv': res['pixels_fv'], 'area_ha': res['area_ha'],
                    'segundos': round(dt, 1)})

                if res['n_patches_fv']:
                    log.info(f'     → FV: {res["n_patches_fv"]} pedazinhos | '
                             f'{res["pixels_fv"]:,} px | {res["area_ha"]:.2f} ha | '
                             f'{dt:.1f}s | {out_final.name}'.replace(',', ' '))
                else:
                    log.info(f'     → sem FV ({res["n_empty"]} pedazinhos vazios) | {dt:.1f}s')

            # fim do lote: limpa SSD e informa
            if staging_dir is not None:
                shutil.rmtree(lote_dir(k), ignore_errors=True)

            feitos = stats['ok'] + stats['sem_fv'] + stats['erro'] + stats['pulado']
            remaining = n_total - feitos
            per_img = (time.time() - t_start) / max(n_processed, 1)   # inclui cópia/espera
            dt_lote = time.time() - t_lote
            msg = (f'{len(lote)} imagens | {lote_stats["ok"]} com FV | '
                   f'{lote_stats["sem_fv"]} sem FV | {lote_stats["erro"]} erro | '
                   f'{lote_stats["ha"]:.2f} ha | {_fmt_time(dt_lote)}')
            log.info('═' * 70)
            log.info(f'  LOTE {k + 1}/{n_lotes} CONCLUÍDO — {msg}')
            log.info(f'  total: {feitos}/{n_total} imagens | com FV {stats["ok"]} | '
                     f'sem FV {stats["sem_fv"]} | erro {stats["erro"]} | '
                     f'área acumulada {total_ha:.2f} ha | faltam {remaining} | '
                     f'ETA ≈ {_fmt_time(per_img * remaining)}')
            log.info('═' * 70)
            if notify:
                _notify(f'FV predict — lote {k + 1}/{n_lotes}',
                        f'{msg}\n{feitos}/{n_total} imagens | ETA ≈ {_fmt_time(per_img * remaining)}')
    except KeyboardInterrupt:
        log.warning('Interrompido pelo usuário — progresso salvo; rode de novo para retomar.')
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        if staging_dir is not None:
            for old in staging_dir.glob('lote_*'):
                shutil.rmtree(old, ignore_errors=True)
        _write_gpkg(gpkg_path, {'imagens': img_feats, 'patches_fv': fv_feats})

    log.info('=' * 60)
    log.info(f'[TIF] Resumo — {n_total} imagens | tempo {_fmt_time(time.time() - t_start)}')
    log.info(f'  com FV: {stats["ok"]} | sem FV: {stats["sem_fv"]} | erro: {stats["erro"]} '
             f'| pulados (resume): {stats["pulado"]}')
    log.info(f'  área FV total (todas as imagens processadas): {total_ha:,.2f} ha'.replace(',', ' '))
    log.info(f'  pedaços FV na grade: {len(fv_feats)}')
    log.info(f'  grade imagens : {grid_img_path}')
    log.info(f'  grade FV      : {grid_fv_path}')
    log.info(f'  progresso     : {progress_path}')
    log.info('=' * 60)

# ==============================================================================
# 8. PARÂMETROS INTERATIVOS
# ==============================================================================

def ask(prompt: str, default=None, cast=str):
    """Pergunta no terminal; Enter aceita o padrão."""
    shown = '' if default is None else f' [{default}]'
    while True:
        raw = input(f'  {prompt}{shown}: ').strip()
        if not raw:
            if default is None:
                print('    → obrigatório')
                continue
            return default
        try:
            return cast(raw)
        except ValueError:
            print(f'    → valor inválido para {cast.__name__}')


def ask_dir(prompt: str, default: str, must_exist: bool = False) -> Path:
    """Pede uma pasta e testa na hora se existe/é gravável; pergunta de novo se falhar."""
    while True:
        d = Path(ask(prompt, default)).expanduser().resolve()
        try:
            if must_exist:
                if not d.is_dir():
                    raise FileNotFoundError(f'pasta não existe: {d}')
            else:
                d.mkdir(parents=True, exist_ok=True)
                probe = d / '.teste_escrita'
                probe.write_text('ok')
                probe.unlink()
            return d
        except Exception as exc:
            print(f'    → não dá para usar {d}: {exc}')
            print('      (dica: use um caminho dentro de /home/superusuario/...)')


def ask_list(prompt: str, cast=str):
    """Lista separada por espaço; Enter = todos (None)."""
    while True:
        raw = input(f'  {prompt} [todos]: ').strip()
        if not raw:
            return None
        try:
            return [cast(x) for x in raw.replace(',', ' ').split()]
        except ValueError:
            print('    → valor inválido')


def ask_choice(prompt: str, options: list, default_idx: int = 0) -> str:
    print(f'  {prompt}')
    for k, opt in enumerate(options, 1):
        mark = ' (padrão)' if k - 1 == default_idx else ''
        print(f'    {k}) {opt}{mark}')
    while True:
        raw = input(f'  escolha [{default_idx + 1}]: ').strip()
        if not raw:
            return options[default_idx]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        print('    → opção inválida')


def collect_params() -> dict:
    models_dir = _HERE.parent / 'models'
    candidates = sorted(models_dir.rglob('*.keras'))
    labels = [str(p.relative_to(models_dir)) for p in candidates]
    default_idx = next((k for k, l in enumerate(labels) if l == DEFAULT_MODEL), 0)

    print('\n' + '=' * 60)
    print(' Inferência UNet fotovoltaica — parâmetros (Enter = padrão)')
    print('=' * 60)
    if labels:
        model_path = models_dir / ask_choice('Modelo:', labels, default_idx)
    else:
        model_path = Path(ask('Caminho do modelo .keras'))

    fmt = ask_choice('Formato de entrada:', ['tif', 'npy', 'tfrecord', 'gee-tfrecord'], 0)
    p = {'model_path': model_path, 'input_format': fmt}

    if fmt == 'tif':
        p['input_dir'] = ask_dir('Pasta dos TIFs', DEFAULT_TIF_DIR, must_exist=True)
        p['pattern'] = ask('Padrão dos arquivos (glob)', '*.tif')
        p['output_dir'] = ask_dir('Pasta de saída', DEFAULT_TIF_OUT)
        p['threshold'] = ask('Threshold (prob ≥ → FV)', 0.5, float)
        p['overlap'] = ask('Sobreposição entre pedaços (px)', 32, int)
        p['min_pixels'] = ask('Mínimo de pixels FV por pedaço', 20, int)
        p['batch_size'] = ask('Batch size', 8, int)
        use_ssd = ask('Copiar lotes para SSD temporário antes do predict? (s/n)', 's')
        if use_ssd.lower().startswith('s'):
            p['staging_dir'] = ask_dir('Pasta temporária no SSD', DEFAULT_STAGING)
            p['lote_size'] = ask('Imagens por lote', 10, int)
        else:
            p['staging_dir'] = None
            p['lote_size'] = ask('Imagens por lote (só para o resumo)', 10, int)
        p['notify'] = ask('Notificação desktop (notify-send) por lote? (s/n)', 'n').lower().startswith('s')
        if not 0 <= p['overlap'] < PATCH_SIZE:
            raise ValueError(f'overlap deve estar em [0, {PATCH_SIZE})')
    else:
        p['input_dir'] = Path(ask('Pasta de entrada')).expanduser()
        p['output_dir'] = Path(ask('Pasta de saída')).expanduser()
        p['threshold'] = ask('Threshold (salvo nos metadados)', 0.5, float)
        p['batch_size'] = ask('Batch size', 8, int)
        p['years'] = ask_list('Anos (ex: 2024 2025)', int)
        p['regions'] = ask_list('IDs de região')
    return p

# ==============================================================================
# 9. PIPELINE PRINCIPAL
# ==============================================================================

DEFAULT_MODEL = 'V_1/best_5L_unet_resnet50_20261127_2149_v4.keras'
DEFAULT_TIF_DIR = '~/almacen/db_images/tif_planet_2025'
DEFAULT_TIF_OUT = '~/almacen/db_images/predict_fv_tif_2025'
DEFAULT_STAGING = '/home/superusuario/Dados/db_image_tmp'


def main():
    p = collect_params()

    log.info('=' * 60)
    for k, v in p.items():
        log.info(f'{k:<13}: {v if v is not None else "todos"}')
    log.info('=' * 60)
    if input('  Confirmar e iniciar? [S/n]: ').strip().lower() in ('n', 'nao', 'não'):
        log.info('Cancelado.')
        return

    setup_device()
    model = load_model(str(p['model_path']))
    p['output_dir'].mkdir(parents=True, exist_ok=True)

    if p['input_format'] == 'tif':
        predict_tif(model, p['input_dir'], p['output_dir'], p['batch_size'],
                    p['threshold'], p['overlap'], p['min_pixels'], p['pattern'],
                    staging_dir=p['staging_dir'], lote_size=p['lote_size'],
                    notify=p['notify'])
    else:
        common = dict(
            model          = model,
            input_dir      = p['input_dir'],
            output_dir     = p['output_dir'],
            batch_size     = p['batch_size'],
            threshold      = p['threshold'],
            filter_years   = p['years'],
            filter_regions = p['regions'],
            model_path     = str(p['model_path']),
        )
        if p['input_format'] == 'npy':
            predict_npy(**common)
        elif p['input_format'] == 'tfrecord':
            predict_tfrecord(**common)
        else:
            predict_gee_tfrecord(**common)

    log.info(f'Concluído. Log: {LOG_FILE.resolve()}')


if __name__ == '__main__':
    main()
