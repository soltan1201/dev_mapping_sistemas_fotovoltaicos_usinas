#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_mosaicTIF_GEEtoDrive_rural.py
=====================================
Exporta mosaico Planet NICFI (5 bandas Int16) recortado pelas grades rurais
com FV que ainda faltam no Drive, em batches pequenos (limite de cota do Drive).

Fluxo por batch (conta com permissão no NICFI, ~100 GB de Drive):
  1. Roda este script → submete até N grades da lista de faltantes.
  2. (opcional) aguarda as tasks terminarem e mostra COMPLETED / FAILED.
  3. Transfere os TIFs para a conta de destino
     (/content/drive/MyDrive/DS_FV_TIFs_scaled/PREDICT_V2).
  4. Apaga os TIFs desta conta e esvazia a lixeira do Drive.
  5. Roda de novo → próximo batch.

IDs de grade:
  - Lista de faltantes: src/dados/missing_tifs_real.csv
    (colunas region_id, year, quantidade — ids ORIGINAIS da grade BR).
  - Geometria vem de SHP_grades_BR_35pathces_AllBrV3 filtrada pelo id original.
    NÃO usar shp_grades_BR_fotovoltaic_rural para buscar geometria por id:
    esse asset foi renumerado no export (system:index 0..3214) e o filtro
    pega a grade errada (ou nenhuma → "geometria nula").

Controle de progresso:
  - Cada batch salva src/dados/log_rurais/faltantes_<ano>_<timestamp>.json
    com region_id, task_name e task_id.
  - Na próxima execução o status de cada task_id é consultado no GEE:
    COMPLETED / READY / RUNNING  → pulada
    FAILED / CANCELLED / ausente → volta para a fila

Parâmetros: pedidos via input() (Enter = valor padrão).
"""

import sys
import csv
import json
import time
import logging
from datetime import datetime
from pathlib import Path

import ee

pathparent = str(Path(__file__).resolve().parents[1])
sys.path.append(pathparent)
from configure_account_projects_ee import get_current_account

# ==============================================================================
# 1. LOGGING
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# ==============================================================================
# 2. CAMINHOS
# ==============================================================================
_SCRIPT_DIR = Path(__file__).resolve().parent
_DADOS_DIR  = _SCRIPT_DIR.parent / 'dados'
_LOG_DIR    = _DADOS_DIR / 'log_rurais'
_LOG_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 3. PARÂMETROS (input)
# ==============================================================================

def ask(prompt: str, default, cast=str):
    raw = input(f'{prompt} [{default}]: ').strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        log.warning(f'Valor inválido "{raw}" — usando padrão {default}')
        return default


def ask_bool(prompt: str, default: bool) -> bool:
    d = 's' if default else 'n'
    raw = input(f'{prompt} (s/n) [{d}]: ').strip().lower()
    if not raw:
        return default
    return raw in ('s', 'sim', 'y', 'yes')


print('=' * 60)
print(' Export NICFI → Drive — grades rurais faltantes')
print('=' * 60)
DRIVE_FOLDER     = ask('Pasta no Drive (só o nome, sem subpastas)', 'FV_TRANSFER')
YEAR             = ask('Ano do mosaico NICFI', 2025, int)
IDS_FILE         = Path(ask('CSV com grades faltantes',
                            str(_DADOS_DIR / 'missing_tifs_real.csv'))).expanduser()
LIMIT            = ask('Máximo de grades neste batch', 50, int)
MAX_ACTIVE_TASKS = ask('Máximo de tasks GEE ativas em paralelo', 50, int)
WAIT             = ask_bool('Aguardar as tasks terminarem?', True)
POLL_S           = ask('Intervalo de checagem (s)', 60, int) if WAIT else 60

# ==============================================================================
# 4. CONFIGURAÇÕES GEE
# ==============================================================================
ASSET_GRADE_BR = 'projects/nexgenmap/SAD_MapBiomas/DL/SHP_grades_BR_35pathces_AllBrV3'
ASSET_NICFI    = 'projects/planet-nicfi/assets/basemaps/americas'

SCALE = 4.77
CRS   = 'EPSG:3857'

NICFI_BANDS_SRC = ['B', 'G', 'R', 'N']
NICFI_BANDS_DST = ['blue', 'green', 'red', 'nir']

dict_percentil = {
    'blue':  [100,   800],
    'green': [300,  1200],
    'red':   [176,  1700],
    'nir':   [350,  4000],
}

# ==============================================================================
# 5. INICIALIZAÇÃO EE
# ==============================================================================
projAccount = get_current_account()
log.info(f'Projeto GEE: {projAccount}')

try:
    ee.Initialize(project=projAccount)
    log.info('Earth Engine inicializado com sucesso.')
except Exception as e:
    log.error(f'Erro de inicialização: {e}')
    raise

# ==============================================================================
# 6. LISTA DE FALTANTES + PROGRESSO
# ==============================================================================

def load_ids_file(path: Path, year: int) -> list:
    """Lê CSV region_id,year,quantidade. Mantém a ordem do arquivo."""
    if not path.exists():
        log.error(f'CSV não encontrado: {path}')
        sys.exit(1)
    entries, seen = [], set()
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rid = row['region_id'].strip()
            if row.get('year') and int(row['year']) != year:
                continue
            if rid in seen:
                continue
            seen.add(rid)
            entries.append({'system_index': rid,
                            'quantidade': int(row.get('quantidade') or 0)})
    log.info(f'Faltantes no CSV (ano {year}): {len(entries)} — {path.name}')
    return entries


def load_batch_logs(year: int) -> dict:
    """{region_id: task_id} da tentativa mais recente, a partir dos logs faltantes_<ano>_*.json."""
    last = {}
    for lf in sorted(_LOG_DIR.glob(f'faltantes_{year}_*.json')):
        try:
            for e in json.loads(lf.read_text(encoding='utf-8')):
                if e.get('task_id'):
                    last[e['system_index']] = e['task_id']
        except Exception as exc:
            log.warning(f'Erro ao ler log {lf.name}: {exc}')
    return last


def task_states(task_ids: list) -> dict:
    """{task_id: state} consultando o GEE em blocos."""
    states = {}
    for i in range(0, len(task_ids), 100):
        for st in ee.data.getTaskStatus(task_ids[i:i + 100]):
            states[st['id']] = st
    return states


def load_pending(year: int) -> list:
    faltantes = load_ids_file(IDS_FILE, year)
    last      = load_batch_logs(year)
    if not last:
        log.info('Nenhum batch anterior registrado.')
        return faltantes

    states = task_states(list(last.values()))
    skip, retry = set(), 0
    for rid, tid in last.items():
        st = states.get(tid, {}).get('state', 'UNKNOWN')
        if st in ('COMPLETED', 'READY', 'RUNNING'):
            skip.add(rid)
        else:
            retry += 1
    log.info(f'Batches anteriores: {len(last)} grades — '
             f'concluídas/ativas: {len(skip)}  |  falharam (voltam p/ fila): {retry}')
    pending = [g for g in faltantes if g['system_index'] not in skip]
    log.info(f'Pendentes: {len(pending)} de {len(faltantes)}')
    return pending


# ==============================================================================
# 7. FUNÇÕES DE EXPORTAÇÃO
# ==============================================================================

def build_nicfi_mosaic(year: int, geometry) -> ee.Image:
    """Mosaico mediana jul–dez do NICFI, 5 bandas normalizadas (Int16 [0,10000])."""
    mosaic = (ee.ImageCollection(ASSET_NICFI)
              .filterDate(f'{year}-07-01', f'{year + 1}-01-01')
              .filterBounds(geometry)
              .select(NICFI_BANDS_SRC, NICFI_BANDS_DST)
              .median()
              .toInt16())

    def normaliza(band_name):
        p_low  = ee.Number(dict_percentil[band_name][0])
        p_high = ee.Number(dict_percentil[band_name][1])
        return (mosaic.select(band_name)
                .subtract(p_low)
                .divide(p_high.subtract(p_low))
                .clamp(0, 1)
                .rename(band_name))

    norm_bands = [normaliza(b) for b in NICFI_BANDS_DST]
    scaled = norm_bands[0]
    for img in norm_bands[1:]:
        scaled = scaled.addBands(img)

    pvi = (mosaic.expression(
               'float(BLUE - NIR) / float(BLUE + NIR + 1)',
               {'BLUE': mosaic.select('blue'), 'NIR': mosaic.select('nir')})
           .add(1).divide(2).multiply(10000).toInt16().rename('pvi'))

    pvpi = (mosaic.expression(
                'float((green - blue) / (green + blue))',
                {'green': mosaic.select('green'), 'blue': mosaic.select('blue')})
            .add(1).divide(2).multiply(10000).toInt16().rename('pvpi'))

    return (scaled.multiply(10000).toInt16().select(['blue', 'green', 'red'])
            .addBands(pvi)
            .addBands(pvpi))


def count_active_tasks() -> int:
    tasks = ee.data.getTaskList()
    return sum(1 for t in tasks if t['state'] in ('RUNNING', 'READY'))


def wait_for_task_slot(max_active: int, poll_s: int = 30):
    while True:
        active = count_active_tasks()
        if active < max_active:
            return
        log.info(f'  {active} tarefas ativas — aguardando {poll_s}s…')
        time.sleep(poll_s)


def submit_task(region_id: str, geom, year: int) -> str:
    task_name = f'{region_id}_{year}'
    wait_for_task_slot(MAX_ACTIVE_TASKS)
    image = build_nicfi_mosaic(year, geom)
    task = ee.batch.Export.image.toDrive(
        image          = image,
        description    = task_name,
        folder         = DRIVE_FOLDER,
        fileNamePrefix = task_name,
        region         = geom,
        scale          = SCALE,
        crs            = CRS,
        maxPixels      = 1e10,
        fileFormat     = 'GeoTIFF',
        formatOptions  = {'cloudOptimized': True},
    )
    task.start()
    time.sleep(0.5)
    return task.id


def wait_batch(entries: list, poll_s: int):
    """Bloqueia até todas as tasks do batch saírem de READY/RUNNING."""
    ids = [e['task_id'] for e in entries]
    while True:
        states = task_states(ids)
        cnt = {}
        for st in states.values():
            cnt[st['state']] = cnt.get(st['state'], 0) + 1
        ativos = cnt.get('READY', 0) + cnt.get('RUNNING', 0)
        log.info(f'  status batch: {cnt}')
        if ativos == 0:
            return states
        time.sleep(poll_s)


# ==============================================================================
# 8. PIPELINE PRINCIPAL
# ==============================================================================

def save_log(entries: list, year: int, stamp: str):
    log_path = _LOG_DIR / f'faltantes_{year}_{stamp}.json'
    log_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding='utf-8')
    log.info(f'Log salvo: {log_path}')


def main():
    log.info('=' * 60)
    log.info(f'Ano        : {YEAR}')
    log.info(f'Limit      : {LIMIT} grades')
    log.info(f'Drive      : {DRIVE_FOLDER}')
    log.info(f'CSV ids    : {IDS_FILE}')
    log.info(f'Asset grade: {ASSET_GRADE_BR}')
    log.info('=' * 60)

    pending = load_pending(YEAR)
    batch   = pending[:LIMIT]
    if not batch:
        log.info('Nenhuma grade pendente. Pipeline concluído.')
        return

    grid_br = ee.FeatureCollection(ASSET_GRADE_BR)
    ids     = [g['system_index'] for g in batch]

    # confere de uma vez se todos os ids existem na grade BR
    found = set(grid_br.filter(ee.Filter.inList('system:index', ids))
                       .aggregate_array('system:index').getInfo())
    missing_geom = [i for i in ids if i not in found]
    if missing_geom:
        log.warning(f'{len(missing_geom)} id(s) não existem na grade BR — pulados: {missing_geom}')

    stamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
    entries = []
    n_tasks = len(batch) - len(missing_geom)
    log.info(f'Submetendo {n_tasks} grade(s) — ano {YEAR}')

    for grade in batch:
        region_id = grade['system_index']
        if region_id in missing_geom:
            continue
        geom = grid_br.filter(ee.Filter.eq('system:index', region_id)).first().geometry()
        try:
            task_id = submit_task(region_id, geom, YEAR)
            entries.append({
                'system_index': region_id,
                'quantidade':   grade['quantidade'],
                'year':         YEAR,
                'task_name':    f'{region_id}_{YEAR}',
                'task_id':      task_id,
                'submitted_at': datetime.now().isoformat(timespec='seconds'),
            })
            log.info(f'  ✓ [{len(entries)}/{n_tasks}] {region_id}  qtd_fv={grade["quantidade"]}  task={task_id}')
        except Exception as exc:
            log.error(f'  Erro ao submeter {region_id}: {exc}')
        # salva a cada 10 submissões: se o script cair, o progresso não se perde
        if entries and len(entries) % 10 == 0:
            save_log(entries, YEAR, stamp)

    if not entries:
        log.error('Nenhuma task submetida.')
        return
    save_log(entries, YEAR, stamp)

    restantes = len(pending) - len(entries)
    log.info(f'Submetidas: {len(entries)}  |  restam na fila: {restantes}')

    if WAIT:
        log.info('Aguardando tasks do batch…  (Ctrl+C para sair; o log já está salvo)')
        states = wait_batch(entries, POLL_S)
        for e in entries:
            st = states.get(e['task_id'], {})
            e['state'] = st.get('state')
            if st.get('error_message'):
                e['error_message'] = st['error_message']
        save_log(entries, YEAR, stamp)

        ok   = [e for e in entries if e['state'] == 'COMPLETED']
        fail = [e for e in entries if e['state'] != 'COMPLETED']
        log.info('=' * 60)
        log.info(f'COMPLETED: {len(ok)}   FAILED/CANCELLED: {len(fail)}')
        for e in fail:
            log.info(f'  ✗ {e["task_name"]}  {e["state"]}  {e.get("error_message", "")[:150]}')
        log.info('Falhas voltam para a fila na próxima execução.')
    else:
        log.info('Monitore em: https://code.earthengine.google.com/tasks')

    log.info('=' * 60)
    log.info('Próximos passos:')
    log.info(f'  1. Transferir TIFs de "{DRIVE_FOLDER}" para DS_FV_TIFs_scaled/PREDICT_V2 (outra conta)')
    log.info(f'  2. Apagar os TIFs de "{DRIVE_FOLDER}" nesta conta e ESVAZIAR A LIXEIRA')
    log.info('  3. Rodar este script de novo para o próximo batch')


if __name__ == '__main__':
    main()
