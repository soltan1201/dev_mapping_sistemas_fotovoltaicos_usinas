/**
 * check_grades_nicfi_drive.js — GEE Code Editor
 * =============================================
 * Mostra, sobre a grade que cobre o Brasil, o status dos mosaicos Planet NICFI
 * exportados para o Google Drive:
 *
 *   verde    : grade com FV rural e TIF salvo no Drive
 *   vermelho : grade com FV rural e TIF FALTANDO
 *   cinza    : grade do Brasil sem FV rural (não precisa exportar)
 *
 * O GEE não lê o Drive. A lista de TIFs salvos vem do asset gerado pela última
 * célula de check_missing_tifs_colab.ipynb (ASSET_SALVOS, colunas region_id, year).
 */

// ── CONFIGURAÇÃO ─────────────────────────────────────────────────────────────
var YEAR = 2025;

var ASSET_GRADE_BR = 'projects/nexgenmap/SAD_MapBiomas/DL/SHP_grades_BR_35pathces_AllBrV3';
var ASSET_GRADE_FV = 'projects/mapbiomas-arida/energias/shp_grades_BR_fotovoltaic_rural';
var ASSET_SALVOS   = 'projects/mapbiomas-arida/energias/tifs_salvos_drive';
var ASSET_NICFI    = 'projects/planet-nicfi/assets/basemaps/americas';

var DRIVE_FOLDER_OUT = 'fotovoltaica_rural_mosaicos';

// ── DADOS ────────────────────────────────────────────────────────────────────
var gradeBR = ee.FeatureCollection(ASSET_GRADE_BR);
var gradeFV = ee.FeatureCollection(ASSET_GRADE_FV);
// asset de TIFs salvos é gerado pelo Colab; se ainda não existe, segue com lista vazia
var salvos;
try {
  ee.data.getAsset(ASSET_SALVOS);
  salvos = ee.FeatureCollection(ASSET_SALVOS).filter(ee.Filter.eq('year', YEAR));
} catch (err) {
  print('⚠ Asset de TIFs salvos não encontrado: ' + ASSET_SALVOS,
        'Rode a célula "Exportar lista de TIFs salvos para asset GEE" do ' +
        'check_missing_tifs_colab.ipynb e espere a task terminar. ' +
        'Até lá todas as grades FV aparecem como faltando.');
  salvos = ee.FeatureCollection([]);
}

// copia system:index para propriedade normal (facilita filtros e export)
function withId(f) { return f.set('region_id', f.get('system:index')); }
gradeBR = gradeBR.map(withId);

// O asset FV foi renumerado no export (system:index 0..3214). Os TIFs usam o id
// ORIGINAL da grade BR → cruza o centroide de cada grade FV com a grade BR.
var fvCent = gradeFV.map(function (f) {
  return ee.Feature(f.geometry().centroid(1), {quantidade: f.get('quantidade')});
});
var fvJoin = ee.Join.saveFirst('br').apply(
  fvCent, gradeBR, ee.Filter.intersects({leftField: '.geo', rightField: '.geo'}));
var qtdPorBR = ee.Dictionary.fromLists(
  fvJoin.map(function (f) { return f.set('br_id', ee.Feature(f.get('br')).get('region_id')); })
        .aggregate_array('br_id'),
  fvJoin.aggregate_array('quantidade'));

var idsSalvos = salvos.aggregate_array('region_id').distinct();
var idsFV     = qtdPorBR.keys();

// grade FV com geometria e id da grade BR (mesmo id do nome do TIF)
gradeFV = gradeBR.filter(ee.Filter.inList('region_id', idsFV))
  .map(function (f) { return f.set('quantidade', qtdPorBR.get(f.get('region_id'))); });

var fvSalvas   = gradeFV.filter(ee.Filter.inList('region_id', idsSalvos));
var fvFaltando = gradeFV.filter(ee.Filter.inList('region_id', idsSalvos).not());
var semFV      = gradeBR.filter(ee.Filter.inList('region_id', idsFV).not());

// TIFs no Drive que não pertencem à grade FV (sobras / nomes errados)
var salvosFora = salvos.filter(ee.Filter.inList('region_id', idsFV).not());

// ── RESUMO ───────────────────────────────────────────────────────────────────
print('Ano', YEAR);
print('Grades Brasil (total)', gradeBR.size());
print('Grades com FV rural', gradeFV.size());
print('  TIF salvo no Drive', fvSalvas.size());
print('  TIF faltando', fvFaltando.size());
print('Grades sem FV rural', semFV.size());
print('TIFs salvos fora da grade FV', salvosFora.size());
print('Faltando (ids, ordenado por quantidade FV)',
      fvFaltando.sort('quantidade', false).aggregate_array('region_id'));

// ── MAPA ─────────────────────────────────────────────────────────────────────
function outline(fc, color, width) {
  return ee.Image().byte().paint(fc, 1, width).visualize({palette: [color]});
}
function fill(fc, color) {
  return ee.Image().byte().paint(fc, 1).visualize({palette: [color], opacity: 0.45});
}

var nicfi = ee.ImageCollection(ASSET_NICFI)
  .filterDate(YEAR + '-07-01', (YEAR + 1) + '-01-01')
  .median();

Map.setOptions('SATELLITE');
Map.addLayer(nicfi, {bands: ['R', 'G', 'B'], min: 64, max: 5454, gamma: 1.8},
             'NICFI jul–dez ' + YEAR, false);
Map.addLayer(outline(semFV, '#9e9e9e', 1), {}, 'Sem FV rural');
Map.addLayer(fill(fvSalvas, '#1a9850'), {}, 'FV — TIF salvo');
Map.addLayer(fill(fvFaltando, '#d73027'), {}, 'FV — TIF faltando');
Map.addLayer(outline(gradeFV, '#000000', 1), {}, 'Contorno grade FV');
Map.centerObject(gradeFV, 4);

// clique: mostra id, quantidade e status da grade
Map.onClick(function (coords) {
  var pt = ee.Geometry.Point([coords.lon, coords.lat]);
  var g = gradeBR.filterBounds(pt).first();
  var id = ee.String(g.get('region_id'));
  var fv = gradeFV.filter(ee.Filter.eq('region_id', id));
  var status = ee.Algorithms.If(
    fv.size().eq(0), 'sem FV',
    ee.Algorithms.If(idsSalvos.contains(id), 'TIF salvo', 'TIF FALTANDO'));
  print(ee.Dictionary({
    region_id: id,
    quantidade_fv: ee.Algorithms.If(fv.size().gt(0), fv.first().get('quantidade'), 0),
    status: status
  }));
});

// ── EXPORT (opcional) ────────────────────────────────────────────────────────
Export.table.toDrive({
  collection: fvFaltando.select(['region_id', 'quantidade']),
  description: 'grades_fv_faltando_' + YEAR,
  folder: DRIVE_FOLDER_OUT,
  fileFormat: 'CSV'
});
Export.table.toDrive({
  collection: gradeBR.map(function (f) {
    var id = f.get('region_id');
    var st = ee.Algorithms.If(idsFV.contains(id),
               ee.Algorithms.If(idsSalvos.contains(id), 'salvo', 'faltando'),
               'sem_fv');
    return f.select(['region_id']).set('status', st);
  }),
  description: 'grades_BR_status_' + YEAR,
  folder: DRIVE_FOLDER_OUT,
  fileFormat: 'SHP'
});
