---
name: run-fotovoltaicas
description: run, start, launch, screenshot, verify, test the fotovoltaicas dashboard or streamlit viewer — Dash predict dashboard and Streamlit NPY patch viewer for the MapBiomas photovoltaic mapping pipeline
---

# run-fotovoltaicas

Dois apps interativos neste projeto:

| App | Script | Porta padrão | Propósito |
|-----|--------|-------------|-----------|
| **Dashboard Dash** | `src/dash/dashboard_predict.py` | 8051 | Visualiza mosaicos NICFI lado a lado com overlay de predição |
| **Viewer Streamlit** | `src/show_colect_data/viewer_patches_npy.py` | 8052 | Navega patches `.npy` por região/ano com visualização multicanal |

O harness de smoke está em `.claude/skills/run-fotovoltaicas/smoke.sh` — lança os dois apps, tira screenshots via Playwright e encerra.

---

## Pré-requisitos

```bash
pip install dash dash-bootstrap-components rasterio scipy pillow playwright \
    --break-system-packages
python3 -m playwright install chromium
# streamlit já instalado
```

Verificar:

```bash
python3 -c "import dash, dash_bootstrap_components, rasterio, scipy, PIL; print('ok')"
```

---

## Dados de teste

O dashboard precisa de um `predict_index.json` e de TIFs de mosaico. Para testar sem dados reais:

```bash
# 1. Cria TIFs sintéticos (256×256, 5 bandas Int16)
python3 - << 'EOF'
import numpy as np, rasterio
from rasterio.transform import from_bounds
from pathlib import Path

mosaic_dir = Path('src/bd_images/mosaicos_tif_teste')
mosaic_dir.mkdir(exist_ok=True)
pairs = [('00000000000000000000',2022),('00000000000000000000',2025),
         ('00000000000000000001',2025),('00000000000000000002',2025),
         ('00000000000000000006',2025),('0000000000000000000a',2025)]
t = from_bounds(0,0,1,1,256,256)
for rid, yr in pairs:
    rng = np.random.default_rng(int(rid,16)+yr)
    data = rng.integers(200,8000,(5,256,256),dtype=np.int16)
    with rasterio.open(mosaic_dir/f'{rid}_{yr}.tif','w',driver='GTiff',
        height=256,width=256,count=5,dtype='int16',crs='EPSG:4326',transform=t) as dst:
        dst.write(data)
print('TIFs sintéticos criados em', mosaic_dir)
EOF

# 2. Cria predict_index.json apontando para os TIFs sintéticos e as predições existentes
cat > src/bd_images/predict_index_test.json << 'JSON'
{
  "mosaicos": "/home/superuser/Dados/mapbiomas/dev_mapping_sistemas_fotovoltaicos_usinas/src/bd_images/mosaicos_tif_teste",
  "saidas": {
    "unet_efficientnetb7": "/home/superuser/Dados/mapbiomas/dev_mapping_sistemas_fotovoltaicos_usinas/src/bd_images/mosaicos_tif_unet_efficientnetb7"
  }
}
JSON
# substituir /home/superuser/Dados/mapbiomas/dev_mapping_sistemas_fotovoltaicos_usinas pelo caminho absoluto do projeto
```

Com dados reais, o `predict_index.json` é gerado automaticamente pelo `makePredict_fromTIF.py`:

```bash
python3 src/processClass/makePredict_fromTIF.py \
    --model-path models/best_5L_unet_efficientnetb7_20260520_2241.keras \
    --input-dir  ~/dados/mosaicos_tif
# → cria ~/dados/predict_index.json automaticamente
```

---

## Run (agent path) — smoke script

```bash
bash .claude/skills/run-fotovoltaicas/smoke.sh
# saída: /tmp/dash_smoke.png  /tmp/streamlit_smoke.png
```

Opções:

```bash
bash .claude/skills/run-fotovoltaicas/smoke.sh 8051 8052   # portas customizadas
```

O script:
1. Sobe o dashboard Dash (`src/dash/dashboard_predict.py`) em background
2. Sobe o viewer Streamlit (`src/show_colect_data/viewer_patches_npy.py`) em background
3. Aguarda 8 s de inicialização
4. Tira screenshots headless via Playwright
5. Encerra ambos os processos

---

## Run (agent path) — manual

### Dashboard Dash

```bash
python3 src/dash/dashboard_predict.py \
    --index-file src/bd_images/predict_index_test.json \
    --port 8051
```

Curl de verificação:

```bash
curl -s -o /dev/null -w "%{http_code}" http://localhost:8051/
# esperado: 200
```

Screenshot manual via Playwright:

```python
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    pg = b.new_page(viewport={"width":1400,"height":900})
    pg.goto("http://localhost:8051/", wait_until="networkidle", timeout=15000)
    pg.wait_for_timeout(2000)
    pg.screenshot(path="/tmp/dash.png")
    b.close()
```

### Viewer Streamlit

```bash
streamlit run src/show_colect_data/viewer_patches_npy.py \
    --server.port 8052 --server.headless true
# apontar base_dir para pasta com estrutura <region>/<year>/patch_*.npy
```

---

## Run (human path — acesso remoto)

```bash
# no servidor
python3 src/dash/dashboard_predict.py --index-file ~/dados/predict_index.json --port 8051

# no notebook local
ssh -L 8051:localhost:8051 user@servidor
# abrir http://localhost:8051
```

---

## Verificar imagens faltantes

```bash
python3 src/posprocessing/check_missing_tifs.py \
    --img-dir /srv/almacen/db_images/dataset_fotovoltaica_TIFreg
```

Saída: lista de `{region_id}_{ano}` ausentes agrupados por região.

---

## Predict em lote a partir de TIFs — `makePredict_patchinServer_v2.py`

Fluxo de inferência para revisão (mosaicos 2025). **Não gera `predict_index.json`**; a saída
é um raster binário por imagem e uma grade de retângulos para inspecionar no GEE.

```bash
cd src/processClass
python makePredict_patchinServer_v2.py     # rodar dentro de tmux/screen
```

Os parâmetros são pedidos com `input()` (Enter aceita o padrão), sem argparse. Por isso o
script **não roda com `nohup` nem em segundo plano sem terminal**.

| Pergunta | Padrão |
|---|---|
| Modelo (lista numerada de `src/models/**/*.keras`) | `V_1/best_5L_unet_resnet50_20261127_2149_v4.keras` |
| Formato de entrada | `tif` (também `npy`, `tfrecord`, `gee-tfrecord`) |
| Pasta dos TIFs (HD) | `~/almacen/db_images/tif_planet_2025` |
| Pasta de saída (HD) | `~/almacen/db_images/predict_fv_tif_2025` |
| Threshold / sobreposição / mínimo de pixels FV por pedaço / batch | 0.5 / 32 px / 20 / 8 |
| Copiar lotes para SSD? / pasta SSD / imagens por lote | s / `/home/superusuario/Dados/db_image_tmp` / 10 |
| Notificação `notify-send` por lote | n |

Por que ResNet50 é o padrão: na rodada V_1 teve val_loss 0.2508 e val_dice 0.7903, contra
0.2571/0.7872 do resnet152 e 0.2623/0.7831 do efficientnetb7. É um empate prático, e o
resnet50 é cerca de 3× menor (188 MB), portanto mais rápido. Os três têm precisão ~0.73 e
recall ~0.97.

O que acontece com cada TIF (5 bandas Int16 ×10000, EPSG:3857, 4.77 m):
1. Janelas de 256 px com passo de 224 px (sobreposição de 32 px), lidas aos pedaços com rasterio.
2. Pedaços vazios são pulados; os outros são divididos por 10000 e vão para o modelo em batch.
3. Só fica o pedaço com pelo menos 20 px de probabilidade ≥ 0.5. Na sobreposição vale o máximo.
4. `<nome>_pred.tif` (uint8 0/1, deflate, sparse) é criado só se a imagem tiver FV.
5. Com staging: os lotes vão para `<ssd>/lote_NNNN/entrada`, o predict roda no SSD, o `_pred.tif`
   é movido para o HD e o lote é apagado. O próximo lote é copiado em segundo plano.

Saída (pasta de saída no HD):
- `grade_imagens.geojson`: limites de cada TIF, com status, pedaços, pixels FV e hectares (EPSG:4326).
- `grade_patches_fv.geojson`: limites de cada pedaço com FV. É a grade para subir como asset no GEE.
- `grade_predict_fv.gpkg`: as duas camadas juntas (só se o geopandas estiver instalado).
- `progresso.csv`: permite retomar. Imagens `ok` ou `sem_fv` são puladas; as de `erro` são refeitas.

Log: `[45/2500] imagem: X.tif | 1600 pedazinhos (40x40)`, depois uma barra de progresso dos
pedaços com o contador de FV (usa tqdm; sem tqdm, cai numa barra própria), e um bloco
`LOTE k/N CONCLUÍDO` com o ETA a cada lote.

---

## Gotchas

- **`predict_index.json` não existe** → `makePredict_fromTIF.py` precisa ter rodado ao menos uma vez. Alternativa: criar manualmente (ver seção Dados de teste).
- **`files().delete(body={'trashed':True})` no Drive** → API errada; `delete` ignora o body e faz deleção permanente. O script correto usa `files().update(fileId=..., body={'trashed':True})`.
- **Conta de serviço sem permissão de escrita no Drive** → o download funciona normalmente; só o step de mover para lixeira falha com 403 — tratado com try/except separado em `read_TIF_from_gdrive.py`.
- **`pip install` bloqueado no Arch Linux** → adicionar `--break-system-packages`.
- **Dash 4.x** — callback `Output`/`Input` vêm de `dash` diretamente (não `dash.dependencies`).
- **`makePredict_patchinServer_v2.py` travado esperando entrada** → ele usa `input()`; rode em tmux/screen, nunca com `nohup`/`&`.
- **Sobras em `<ssd>/lote_*`** → são apagadas sozinhas no início e no fim do script; só pastas `lote_*` são tocadas.
- **Bandas do mosaico**: ordem rasterio é 1=blue, 2=green, 3=red, 4=pvi, 5=pvpi → RGB usa `src.read([3, 2, 1])`.

---

## Troubleshooting

| Sintoma | Causa | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: No module named 'dash'` | dependências não instaladas | `pip install dash dash-bootstrap-components rasterio scipy pillow --break-system-packages` |
| `FileNotFoundError: predict_index.json não encontrado` | index inexistente | rodar `makePredict_fromTIF.py` ou criar manualmente |
| Dashboard abre mas imagens em branco | `dd-year` callback ainda não disparou | aguardar 2 s ou selecionar região/ano manualmente |
| `HttpError 403` ao mover arquivo para lixeira | conta de serviço só tem leitura | comportamento esperado; o download foi bem-sucedido |
