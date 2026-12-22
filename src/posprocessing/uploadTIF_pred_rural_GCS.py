#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uploadTIF_pred_rural_GCS.py
===========================
Passo 2 de 3: envia os COGs do predict rural (saída de preparar_pred_cog.py)
para um bucket do Google Cloud Storage.

  1. preparar_pred_cog.py            HD → SSD (COG, nodata 0)
  2. uploadTIF_pred_rural_GCS.py     SSD → bucket GCS
  3. transferTIF_pred_rural_GEE.py   bucket GCS → ImageCollection GEE

- Não converte nada: os arquivos já são COG com nodata 0.
- Usa o inventario_cog.csv (se existir) para enviar só status ok.
- Pula o que já está no bucket com o mesmo tamanho (retoma sem reenviar).
- Envia em paralelo e imprime cada arquivo numerado.

Versão para usinas (pred_<id>_<ano>.tif, auditoria_pipeline):
uploadTIF_from_localFolder_GoogleStorage.py — não foi alterada.

Requisitos: google-cloud-storage
Parâmetros: pedidos via input() (Enter = valor padrão).
"""

import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from google.cloud import storage

PAT = re.compile(r'^(?:pred_)?(?P<rid>[0-9a-f]{20})_(?P<year>\d{4})(?:_pred)?\.tif$', re.I)


def ask(prompt: str, default):
    raw = input(f'{prompt} [{default}]: ').strip()
    if not raw:
        return default
    try:
        return type(default)(raw)
    except ValueError:
        print(f'  valor inválido "{raw}" — usando {default}')
        return default


def main():
    print('=' * 60)
    print(' Upload predict rural (COG) → GCS')
    print('=' * 60)
    src_dir  = Path(ask('Pasta dos COGs (SSD)', '/home/superusuario/Dados/pred_cog_2025')).expanduser()
    bucket_n = ask('Bucket', 'mapbiomas-energia')
    prefix   = ask('Pasta no bucket', 'fotovoltaicas_tif/rural_unet_resnet50_v1').strip('/')
    key_json = Path(ask('JSON da service account',
                        '~/Dados/projetos/mykeys/mapbiomas-agua-36521f541610.json')).expanduser()
    project  = ask('Projeto GCP', 'mapbiomas-agua')
    workers  = ask('Envios em paralelo', 8)

    if not src_dir.is_dir():
        sys.exit(f'Pasta não encontrada: {src_dir}')
    if not key_json.exists():
        sys.exit(f'JSON da service account não encontrado: {key_json}')

    arquivos = sorted(p for p in src_dir.glob('*.tif') if PAT.match(p.name))

    # só os convertidos sem erro, se houver inventário
    inv = src_dir / 'inventario_cog.csv'
    if inv.exists():
        with open(inv, newline='', encoding='utf-8') as f:
            status = {r['nome']: r['status'] for r in csv.DictReader(f)}
        antes = len(arquivos)
        arquivos = [p for p in arquivos if status.get(p.name) in ('ok', 'sem_fv')]
        print(f'Inventário: {antes - len(arquivos)} arquivo(s) sem status ok — fora do envio')

    client = storage.Client.from_service_account_json(str(key_json), project=project)
    bucket = client.bucket(bucket_n)

    print(f'Listando gs://{bucket_n}/{prefix}/ ...')
    no_bucket = {b.name.split('/')[-1]: b.size
                 for b in client.list_blobs(bucket_n, prefix=f'{prefix}/')}
    fila = [p for p in arquivos if no_bucket.get(p.name) != p.stat().st_size]

    print(f'COGs locais     : {len(arquivos)}')
    print(f'Já no bucket    : {len(arquivos) - len(fila)}')
    print(f'A enviar        : {len(fila)}  ({sum(p.stat().st_size for p in fila) / 1e9:.2f} GB)')
    print(f'Destino         : gs://{bucket_n}/{prefix}/')
    if not fila:
        print('Nada a enviar.')
        return

    def envia(p: Path):
        blob = bucket.blob(f'{prefix}/{p.name}')
        blob.upload_from_filename(str(p), content_type='image/tiff', timeout=600)
        return p

    t0, n_ok, erros = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(envia, p): p for p in fila}
        for i, fut in enumerate(as_completed(futs), 1):
            p = futs[fut]
            try:
                fut.result()
                n_ok += 1
                print(f'[{i:4d}/{len(fila)}] OK    {p.name}  {p.stat().st_size / 1e6:7.1f} MB', flush=True)
            except Exception as exc:  # noqa: BLE001 — segue com os demais
                erros.append((p.name, str(exc)))
                print(f'[{i:4d}/{len(fila)}] ERRO  {p.name}  {str(exc)[:120]}', flush=True)

    print('=' * 60)
    print(f'Enviados: {n_ok}   Erros: {len(erros)}   tempo: {(time.time() - t0) / 60:.1f} min')
    if erros:
        print('Rode de novo: só os que faltam/erraram serão enviados.')
    print(f'Próximo passo: python transferTIF_pred_rural_GEE.py  (pasta no bucket: {prefix})')


if __name__ == '__main__':
    main()
