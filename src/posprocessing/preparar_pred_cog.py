#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preparar_pred_cog.py
====================
Copia os predicts rurais (<id>_<ano>_pred.tif) do HD para o SSD como
COG (Cloud Optimized GeoTIFF) com nodata = 0: só os pixels FV (= 1) ficam
válidos, o resto fica mascarado. É o passo 1 de 3:

  1. preparar_pred_cog.py            HD → SSD (COG, nodata 0)
  2. uploadTIF_pred_rural_GCS.py     SSD → bucket GCS
  3. transferTIF_pred_rural_GEE.py   bucket GCS → ImageCollection GEE

Entrada: saída do makePredict_patchinServer_v2.py (modo tif)
  uint8, 1 = FV, 0 = resto, limiar 0,5 já aplicado. Só os blocos com FV
  foram gravados (sparse) — por isso os arquivos são pequenos.

Saída (<saida>):
  <id>_<ano>_pred.tif     COG, deflate, nodata 0, overviews por moda
  inventario_cog.csv      nome, region_id, year, bytes_orig, bytes_cog,
                          pixels_fv_orig, pixels_fv_cog, status

Retoma: arquivos já presentes no inventário com status "ok" são pulados.

Requisitos: rasterio, gdal_translate (pacote gdal).
Parâmetros: pedidos via input() (Enter = valor padrão).
"""

import csv
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PAT = re.compile(r'^(?:pred_)?(?P<rid>[0-9a-f]{20})_(?P<year>\d{4})(?:_pred)?\.tif$', re.I)
CAMPOS = ['nome', 'region_id', 'year', 'bytes_orig', 'bytes_cog',
          'pixels_fv_orig', 'pixels_fv_cog', 'status', 'erro']


def ask(prompt: str, default):
    raw = input(f'{prompt} [{default}]: ').strip()
    if not raw:
        return default
    try:
        return type(default)(raw)
    except ValueError:
        print(f'  valor inválido "{raw}" — usando {default}')
        return default


def ask_bool(prompt: str, default: bool) -> bool:
    raw = input(f'{prompt} (s/n) [{"s" if default else "n"}]: ').strip().lower()
    return default if not raw else raw in ('s', 'sim', 'y', 'yes')


def conta_fv(path: Path) -> int:
    """Soma dos pixels == 1, lendo bloco a bloco (não carrega a imagem inteira)."""
    import numpy as np
    import rasterio
    total = 0
    with rasterio.open(path) as src:
        for _, win in src.block_windows(1):
            arr = src.read(1, window=win, masked=False)
            total += int(np.count_nonzero(arr == 1))
    return total


def converte(src: Path, dst: Path, verificar: bool) -> dict:
    m = PAT.match(src.name)
    row = {'nome': src.name, 'region_id': m['rid'].lower(), 'year': int(m['year']),
           'bytes_orig': src.stat().st_size, 'bytes_cog': '',
           'pixels_fv_orig': '', 'pixels_fv_cog': '', 'status': '', 'erro': ''}
    tmp = dst.with_suffix('.tmp.tif')
    try:
        cmd = ['gdal_translate', '-q', '-of', 'COG', '-a_nodata', '0',
               '-co', 'COMPRESS=DEFLATE', '-co', 'PREDICTOR=2',
               '-co', 'BLOCKSIZE=512', '-co', 'BIGTIFF=IF_SAFER',
               '-co', 'OVERVIEW_RESAMPLING=MODE', '-co', 'NUM_THREADS=2',
               str(src), str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[:300])

        if verificar:
            n_orig = conta_fv(src)
            n_cog = conta_fv(tmp)
            row['pixels_fv_orig'], row['pixels_fv_cog'] = n_orig, n_cog
            if n_orig != n_cog:
                raise RuntimeError(f'pixels FV diferentes: orig={n_orig} cog={n_cog}')
            if n_orig == 0:
                row['status'] = 'sem_fv'

        tmp.replace(dst)
        row['bytes_cog'] = dst.stat().st_size
        row['status'] = row['status'] or 'ok'
    except Exception as exc:  # noqa: BLE001 — registra qualquer falha no inventário
        row['status'], row['erro'] = 'erro', str(exc)
        if tmp.exists():
            tmp.unlink()
    return row


def main():
    print('=' * 60)
    print(' Predict rural → COG com nodata 0 (SSD)')
    print('=' * 60)
    entrada = Path(ask('Pasta dos predicts (HD)',
                       '/srv/almacen/db_images/predict_fv_tif_2025')).expanduser()
    saida = Path(ask('Pasta de saída no SSD',
                     '/home/superusuario/Dados/pred_cog_2025')).expanduser()
    padrao = ask('Padrão dos arquivos (glob)', '*_pred.tif')
    workers = ask('Conversões em paralelo', 4)
    verificar = ask_bool('Conferir contagem de pixels FV (mais lento)?', True)

    if shutil.which('gdal_translate') is None:
        sys.exit('gdal_translate não encontrado — instale: sudo pacman -S gdal')
    if not entrada.is_dir():
        sys.exit(f'Pasta não encontrada (disco montado?): {entrada}')
    saida.mkdir(parents=True, exist_ok=True)

    arquivos = sorted(p for p in entrada.glob(padrao) if PAT.match(p.name))
    fora = [p.name for p in entrada.glob(padrao) if not PAT.match(p.name)]
    inv_path = saida / 'inventario_cog.csv'

    feitos = {}
    if inv_path.exists():
        with open(inv_path, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                feitos[r['nome']] = r
    pular = {n for n, r in feitos.items()
             if r['status'] in ('ok', 'sem_fv') and (saida / n).exists()}
    fila = [p for p in arquivos if p.name not in pular]

    livre_gb = shutil.disk_usage(saida).free / 1e9
    total_gb = sum(p.stat().st_size for p in fila) / 1e9
    print(f'Predicts encontrados : {len(arquivos)}  (fora do padrão: {len(fora)})')
    print(f'Já convertidos       : {len(pular)}')
    print(f'Na fila              : {len(fila)}  (~{total_gb:.1f} GB de origem)')
    print(f'Livre no SSD         : {livre_gb:.1f} GB')
    if total_gb > livre_gb * 0.9:
        if not ask_bool('ATENÇÃO: pode faltar espaço no SSD. Continuar?', False):
            return
    if not fila:
        print('Nada a fazer.')
        return

    t0 = time.time()
    resultados = dict(feitos)
    n_ok = n_err = 0

    def grava_inventario():
        with open(inv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS)
            w.writeheader()
            for nome in sorted(resultados):
                w.writerow({k: resultados[nome].get(k, '') for k in CAMPOS})

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(converte, p, saida / p.name, verificar): p for p in fila}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            resultados[row['nome']] = row
            if row['status'] == 'erro':
                n_err += 1
                info = f'ERRO  {row["erro"][:120]}'
            else:
                n_ok += 1
                mb_o = int(row['bytes_orig']) / 1e6
                mb_c = int(row['bytes_cog']) / 1e6
                info = f'{row["status"]:6s} {mb_o:7.1f} MB → {mb_c:7.1f} MB  fv={row["pixels_fv_cog"]}'
            print(f'[{i:4d}/{len(fila)}] {row["nome"]}  {info}', flush=True)
            if i % 20 == 0:
                grava_inventario()
    grava_inventario()

    print('=' * 60)
    print(f'OK: {n_ok}   ERROS: {n_err}   tempo: {(time.time() - t0) / 60:.1f} min')
    print(f'Inventário: {inv_path}')
    print(f'Total no SSD: {sum(p.stat().st_size for p in saida.glob("*_pred.tif")) / 1e9:.2f} GB')
    if n_err:
        print('Rode de novo para refazer só os que deram erro.')
    print('Próximo passo: python uploadTIF_pred_rural_GCS.py')


if __name__ == '__main__':
    main()
