#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transferTIF_pred_rural_GEE.py
=============================
Passo 3 de 3: ingere os COGs do predict rural que estão no bucket GCS como
imagens de uma ImageCollection do Earth Engine.

  1. preparar_pred_cog.py            HD → SSD (COG, nodata 0)
  2. uploadTIF_pred_rural_GCS.py     SSD → bucket GCS
  3. transferTIF_pred_rural_GEE.py   bucket GCS → ImageCollection GEE

Usa ingestão direta (ee.data.startIngestion), não Export.image.toAsset:
  - sem reprocessar/reamostrar: resolução nativa (4,77 m, EPSG:3857 do TIF);
  - nodata 0 declarado no manifest → só os pixels FV (= 1) ficam válidos;
  - pirâmides por MODE (máscara binária).

Controle de batches (igual ao export NICFI):
  - Lança até N ingestões e sai.
  - Logs: src/dados/log_gee/ingest_rural_<timestamp>.json (com task_id).
  - Próxima execução: se alguma ingestão lançada por este script ainda estiver
    READY/RUNNING, nada novo é lançado. FAILED volta para a fila.
  - Imagens que já existem na coleção são puladas.

O projeto GEE precisa ter leitura no bucket (a conta do Earth Engine ou a
service account do projeto com "Storage Object Viewer").

Versão para usinas (auditoria_pipeline): transferTIF_fromGCSbucket_toGEEasset.py
— não foi alterada.

Requisitos: earthengine-api, google-cloud-storage
Parâmetros: pedidos via input() (Enter = valor padrão).
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import ee
from google.cloud import storage

PAT = re.compile(r'^(?:pred_)?(?P<rid>[0-9a-f]{20})_(?P<year>\d{4})(?:_pred)?\.tif$', re.I)

_LOG_DIR = Path(__file__).resolve().parents[1] / 'dados' / 'log_gee'
_LOG_DIR.mkdir(parents=True, exist_ok=True)


def ask(prompt: str, default):
    raw = input(f'{prompt} [{default}]: ').strip()
    if not raw:
        return default
    try:
        return type(default)(raw)
    except ValueError:
        print(f'  valor inválido "{raw}" — usando {default}')
        return default


# ── parâmetros ────────────────────────────────────────────────────────────────
print('=' * 60)
print(' Predict rural: bucket GCS → ImageCollection GEE (ingestão)')
print('=' * 60)
BUCKET     = ask('Bucket', 'mapbiomas-energia')
PREFIX     = ask('Pasta no bucket', 'fotovoltaicas_tif/rural_unet_resnet50_v1').strip('/')
KEY_JSON   = Path(ask('JSON da service account (listar o bucket)',
                      '~/Dados/projetos/mykeys/mapbiomas-agua-36521f541610.json')).expanduser()
GCP_PROJ   = ask('Projeto GCP do bucket', 'mapbiomas-agua')
EE_PROJECT = ask('Projeto GEE', 'geo-data-s')
COLLECTION = ask('ImageCollection de destino', 'projects/geo-data-s/assets/fotovoltaica/rural_br')
MODELO     = ask('Modelo', 'unet')
BACKBONE   = ask('Backbone', 'resnet50')
VERSAO     = ask('Versão', 'V_1')
LIMIT      = ask('Máximo de ingestões neste batch', 500)

ee.Initialize(project=EE_PROJECT)
print(f'Earth Engine inicializado (projeto {EE_PROJECT})')


# ── funções ───────────────────────────────────────────────────────────────────

def garante_colecao(path: str):
    try:
        ee.data.getAsset(path)
    except ee.EEException:
        print(f'Criando ImageCollection: {path}')
        ee.data.createAsset({'type': 'IMAGE_COLLECTION'}, path)


def assets_existentes(path: str) -> set:
    nomes, token = set(), None
    while True:
        params = {'parent': path, 'pageSize': 1000}
        if token:
            params['pageToken'] = token
        res = ee.data.listAssets(params)
        nomes |= {a['id'].split('/')[-1] for a in res.get('assets', [])}
        token = res.get('nextPageToken')
        if not token:
            return nomes


def logs_anteriores() -> dict:
    """{asset_name: task_id} da tentativa mais recente."""
    last = {}
    for lf in sorted(_LOG_DIR.glob('ingest_rural_*.json')):
        for e in json.loads(lf.read_text(encoding='utf-8')):
            last[e['asset']] = e['task_id']
    return last


def estados(task_ids: list) -> dict:
    out = {}
    for i in range(0, len(task_ids), 100):
        for st in ee.data.getTaskStatus(task_ids[i:i + 100]):
            out[st['id']] = st.get('state', 'UNKNOWN')
    return out


def manifest(asset_id: str, uri: str, rid: str, year: int) -> dict:
    t0 = datetime(year, 12, 31, tzinfo=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return {
        'name': asset_id,
        'tilesets': [{'id': 'ts', 'sources': [{'uris': [uri]}]}],
        'bands': [{'id': 'fv', 'tileset_id': 'ts', 'tileset_band_index': 0,
                   'pyramiding_policy': 'MODE'}],
        'missing_data': {'values': [0]},
        'start_time': t0,
        'properties': {
            'region': rid, 'year': year, 'modelo': MODELO, 'backbone': BACKBONE,
            'version': VERSAO, 'fonte': 'rural', 'formato': 'tif',
            'threshold': 0.5, 'num_layer': 5, 'semestre': 2,
        },
    }


def salva_log(entries: list, stamp: str):
    (_LOG_DIR / f'ingest_rural_{stamp}.json').write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding='utf-8')


# ── principal ─────────────────────────────────────────────────────────────────

def main():
    garante_colecao(COLLECTION)

    # 1. batch anterior ainda rodando?
    last = logs_anteriores()
    st = estados(list(last.values())) if last else {}
    if last:
        cnt = {}
        for s in st.values():
            cnt[s] = cnt.get(s, 0) + 1
        print(f'Ingestões já lançadas por este script: {len(last)}  →  {cnt}')
    ativas = sorted(a for a, t in last.items() if st.get(t) in ('READY', 'RUNNING'))
    if ativas:
        print(f'O batch anterior ainda tem {len(ativas)} ingestão(ões) ativa(s) — nada novo será lançado.')
        for i, a in enumerate(ativas, 1):
            print(f'  [{i:4d}/{len(ativas)}] {a}  {st[last[a]]}')
        print('Rode de novo quando terminarem.')
        return

    # 2. o que está no bucket e o que já está na coleção
    if not KEY_JSON.exists():
        sys.exit(f'JSON da service account não encontrado: {KEY_JSON}')
    client = storage.Client.from_service_account_json(str(KEY_JSON), project=GCP_PROJ)
    blobs = [b.name for b in client.list_blobs(BUCKET, prefix=f'{PREFIX}/')
             if PAT.match(b.name.split('/')[-1])]
    existentes = assets_existentes(COLLECTION)

    fila = []
    for name in sorted(blobs):
        m = PAT.match(name.split('/')[-1])
        rid, year = m['rid'].lower(), int(m['year'])
        asset = f'{rid}_{year}_{MODELO}_{BACKBONE}_{VERSAO}'
        if asset in existentes:
            continue
        fila.append((asset, f'gs://{BUCKET}/{name}', rid, year))

    print(f'TIFs no bucket     : {len(blobs)}')
    print(f'Já na coleção      : {len(blobs) - len(fila)}')
    print(f'Pendentes          : {len(fila)}')
    batch = fila[:LIMIT]
    if not batch:
        print('Nada a ingerir. Coleção completa.')
        return

    # 3. lança o batch
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    entries = []
    print(f'Lançando {len(batch)} ingestão(ões) → {COLLECTION}')
    print('Acompanhe em: https://code.earthengine.google.com/tasks')
    print('-' * 60)
    for i, (asset, uri, rid, year) in enumerate(batch, 1):
        asset_id = f'{COLLECTION}/{asset}'
        print(f'[{i:4d}/{len(batch)}] {asset} ...', end=' ', flush=True)
        try:
            req_id = ee.data.newTaskId()[0]
            res = ee.data.startIngestion(req_id, manifest(asset_id, uri, rid, year))
            task_id = res.get('id', req_id)
            print(f'OK  task={task_id}', flush=True)
            entries.append({'asset': asset, 'uri': uri, 'task_id': task_id,
                            'submitted_at': datetime.now().isoformat(timespec='seconds')})
            salva_log(entries, stamp)
        except Exception as exc:  # noqa: BLE001 — segue com os demais
            print(f'ERRO  {str(exc)[:150]}', flush=True)

    print('=' * 60)
    print(f'Lançadas: {len(entries)}   restam na fila: {len(fila) - len(entries)}')
    print(f'Log: {_LOG_DIR / f"ingest_rural_{stamp}.json"}')
    print('Rode de novo depois que terminarem para o próximo batch.')


if __name__ == '__main__':
    main()
