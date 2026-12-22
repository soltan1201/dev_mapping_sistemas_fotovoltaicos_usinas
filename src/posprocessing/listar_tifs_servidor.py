#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
listar_tifs_servidor.py
=======================
Gera um inventário (CSV) dos mosaicos TIF que já estão no servidor.

Esse CSV é usado por limpar_drive_predict_colab.ipynb: só são apagados do Drive
os TIFs que existem no servidor com o MESMO tamanho em bytes.

Saída: <pasta>/inventario_servidor_<timestamp>.csv
       colunas: nome, bytes, region_id, year

Parâmetros: pedidos via input() (Enter = valor padrão).
"""

import csv
import re
from datetime import datetime
from pathlib import Path

PAT = re.compile(r'^(?P<rid>[0-9a-f]{20})_(?P<year>\d{4})(?:-\d{10}-\d{10})?\.tif$', re.I)


def ask(prompt: str, default: str) -> str:
    raw = input(f'{prompt} [{default}]: ').strip()
    return raw or default


def main():
    img_dir = Path(ask('Pasta dos TIFs no servidor',
                       '/srv/almacen/db_images/tif_planet_2025')).expanduser()
    out_dir = Path(ask('Pasta de saída do CSV', str(img_dir))).expanduser()

    if not img_dir.is_dir():
        raise SystemExit(f'Pasta não encontrada: {img_dir}')

    rows, fora_padrao = [], []
    for f in sorted(img_dir.iterdir()):
        if not (f.is_file() and f.suffix.lower() == '.tif'):
            continue
        m = PAT.match(f.name)
        if not m:
            fora_padrao.append(f.name)
            continue
        rows.append({'nome': f.name, 'bytes': f.stat().st_size,
                     'region_id': m['rid'].lower(), 'year': int(m['year'])})

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'inventario_servidor_{datetime.now():%Y%m%d_%H%M%S}.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['nome', 'bytes', 'region_id', 'year'])
        w.writeheader()
        w.writerows(rows)

    total_gb = sum(r['bytes'] for r in rows) / 1e9
    vazios = [r['nome'] for r in rows if r['bytes'] == 0]
    print('=' * 60)
    print(f'  Pasta      : {img_dir}')
    print(f'  TIFs       : {len(rows)}  ({total_gb:.1f} GB)')
    print(f'  Grades     : {len({r["region_id"] for r in rows})}')
    print(f'  Vazios (0B): {len(vazios)}')
    print(f'  Fora padrão: {len(fora_padrao)}')
    print(f'  CSV        : {out}')
    print('=' * 60)
    for n in fora_padrao[:20]:
        print(f'  fora padrão: {n}')
    print('\nSuba este CSV para o Drive (ex.: MyDrive/DS_FV_TIFs_scaled/) e use no '
          'limpar_drive_predict_colab.ipynb.')


if __name__ == '__main__':
    main()
