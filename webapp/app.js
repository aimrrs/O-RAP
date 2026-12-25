var paths = {prediction: '/', research: '/research', about: '/about'};
var samples = [];

async function fetchJson(url, options) {
  var controller = typeof AbortController === 'function' ? new AbortController() : null;
  var timeout = controller ? setTimeout(function () { controller.abort(); }, 15000) : null;
  try {
    var response = await fetch(url, controller ? Object.assign({}, options, {signal: controller.signal}) : options);
    var data;
    var text = await response.text();
    try { data = text ? JSON.parse(text) : {}; }
    catch (err) {
      if (!response.ok) throw new Error('Request failed (' + response.status + ').');
      throw new Error('The server returned invalid JSON.');
    }
    if (!response.ok) throw new Error(data.error || 'Request failed (' + response.status + ').');
    return data;
  } catch (err) {
    if (err && err.name === 'AbortError') throw new Error('The request timed out.');
    throw err;
  } finally {
    if (timeout) clearTimeout(timeout);
  }
}

function renderPage(name, push) {
  if (!paths[name]) name = 'prediction';
  if (push && location.pathname !== paths[name]) history.pushState({}, '', paths[name]);
  document.querySelectorAll('.page').forEach(function (el) {
    el.hidden = el.id !== name;
    el.classList.toggle('active', el.id === name);
  });
  document.querySelectorAll('[data-page-link]').forEach(function (el) {
    var active = el.dataset.pageLink === name;
    el.classList.toggle('active', active);
    if (active) el.setAttribute('aria-current', 'page'); else el.removeAttribute('aria-current');
  });
  window.scrollTo({top: 0, behavior: 'smooth'});
}

function pageFromPath() {
  if (location.pathname === '/research') return 'research';
  if (location.pathname === '/about') return 'about';
  return 'prediction';
}

function textElement(tag, cls, value) {
  var el = document.createElement(tag);
  if (cls) el.className = cls;
  el.textContent = value;
  return el;
}

function showError(message) {
  var card = document.getElementById('result-card');
  card.className = 'result-card'; card.replaceChildren();
  card.append(textElement('p','eyebrow','MODEL ESTIMATE'), textElement('h3','','We couldn’t run that estimate'), textElement('p','error-message',message));
  document.getElementById('model-details').hidden = true;
}

function showResult(result) {
  if (!result || typeof result.probability !== 'number' || !Number.isFinite(result.probability) ||
      result.probability < 0 || result.probability > 1 ||
      typeof result.threshold !== 'number' || !Number.isFinite(result.threshold) ||
      result.threshold < 0 || result.threshold > 1 ||
      typeof result.flagged !== 'boolean' ||
      !result.model_details || typeof result.model_details !== 'object' ||
      typeof result.model_details.estimator !== 'string' ||
      typeof result.model_details.calibration !== 'string' ||
      typeof result.model_details.input_features !== 'number' ||
      typeof result.model_details.training_data !== 'string' ||
      typeof result.model_details.label !== 'string') {
    throw new Error('The server returned an invalid prediction result.');
  }
  var card = document.getElementById('result-card');
  card.className = 'result-card has-result';
  var pct = (result.probability * 100).toFixed(1), cutoff = (result.threshold * 100).toFixed(1);
  card.innerHTML = '<p class="eyebrow">MODEL ESTIMATE</p><div class="probability-wrap"><span class="probability-value"></span><span class="probability-sign">estimated chance</span></div><span class="risk-badge"><i></i><span class="risk-text"></span></span><p class="result-explanation"></p><div class="result-foot"><span>Study cutoff ' + cutoff + '%</span><span class="mini-dot"></span><span>Calibrated estimate</span></div>';
  card.querySelector('.probability-value').textContent = pct + '%';
  card.querySelector('.risk-badge').classList.toggle('flagged', result.flagged);
  card.querySelector('.risk-text').textContent = result.flagged ? 'Above study cutoff' : 'Below study cutoff';
  card.querySelector('.result-explanation').textContent = 'Estimated probability that this source TLE is associated with more than 1 km of disagreement in the study comparison.';
  var box = document.getElementById('model-details'); box.hidden = false; box.replaceChildren();
  box.append(textElement('p','panel-kicker','MODEL DETAILS'), textElement('h3','','How this estimate was produced'));
  var rows = [['Estimator',result.model_details.estimator],['Calibration',result.model_details.calibration],['Inputs',result.model_details.input_features + ' orbital features parsed from the TLE set'],['Training setup',result.model_details.training_data],['Cutoff',cutoff + '%; selected to maximize F1 on validation data'],['Study label',result.model_details.label]];
  var dl = document.createElement('dl'); dl.className = 'details-list';
  rows.forEach(function (row) { var wrap=document.createElement('div');wrap.className='details-row';wrap.append(textElement('dt','',row[0]),textElement('dd','',row[1]));dl.append(wrap); });
  box.append(dl,textElement('p','details-caveat','Exploratory research estimate; not a physical orbit error or safety forecast.'));
}

async function loadSamples() {
  var select = document.getElementById('sample-select');
  try {
    var data = await fetchJson('/api/satellites');
    samples = data.satellites;
    if (!Array.isArray(samples)) throw new Error('Could not load example TLE sets.');
    select.replaceChildren(new Option('Choose a project example…',''));
    samples.forEach(function (sample,index) { select.add(new Option(sample.name + ' · ' + sample.epoch,String(index))); });
  } catch (err) { select.replaceChildren(new Option('Project examples unavailable','')); var meta=document.getElementById('record-meta'); if(meta) meta.textContent=err.message; }
}

function n(value,digits) { var x=Number(value);return Number.isFinite(x)?x.toLocaleString(undefined,{minimumFractionDigits:digits,maximumFractionDigits:digits}):'—'; }

function metricGrid(parent, rows) {
  var grid=document.createElement('div');grid.className='metric-grid';
  rows.forEach(function(row){var card=document.createElement('article');card.className='metric-card';card.append(textElement('div','metric-label',row[0]),textElement('div','metric-value',row[1]),textElement('div','metric-note',row[2]));grid.append(card);});
  parent.append(grid);
}

function panel(parent,kicker,title,note) {
  var box=document.createElement('section');box.className='model-panel';
  var header=document.createElement('div');header.className='panel-header';
  var left=document.createElement('div');left.append(textElement('p','panel-kicker',kicker),textElement('h2','panel-title',title));header.append(left);
  if(note)header.append(textElement('p','panel-note',note));box.append(header);parent.append(box);return box;
}

function makeTable(headers, rows) {
  var wrap=document.createElement('div');wrap.className='result-table-wrap';var table=document.createElement('table');table.className='small-table';
  var thead=document.createElement('thead'), tr=document.createElement('tr');headers.forEach(function(h){tr.append(textElement('th','',h));});thead.append(tr);table.append(thead);
  var body=document.createElement('tbody');rows.forEach(function(row){var r=document.createElement('tr');row.forEach(function(v){r.append(textElement('td','',String(v)));});body.append(r);});table.append(body);wrap.append(table);return wrap;
}


function renderResearch(data) {
  var root = document.getElementById('research-content');
  root.replaceChildren();

  // 1. OVERALL FINDINGS
  var overview = document.createElement('section');
  overview.className = 'research-summary research-overview';

  overview.append(
    textElement('p', 'panel-kicker', 'OVERALL FINDINGS'),
    textElement('h2', '', 'Assessing the reliability of satellite orbit predictions'),
    textElement('p', '',
      'O-RAP estimates the likelihood that two SGP4 positions derived from consecutive TLE records will disagree by more than the selected distance threshold. The study evaluates this approach across 14 satellites using chronological and unseen-satellite testing.'
    )
  );
  root.append(overview);

  var t = data.test;

  metricGrid(root, [
    ['Satellites studied', '14', 'Different satellite records'],
    ['TLE pairs analysed', Number(data.dataset.pairs).toLocaleString(), 'After excluding boundary-crossing pairs'],
    ['Orbital-only PR-AUC', n(t.pr_auc, 4), 'Main deployable model'],
    ['Orbital-only ROC-AUC', n(t.roc_auc, 4), 'Later-period test performance'],
    ['Calibrated Brier score', n(t.brier_score, 4), 'Lower is better'],
    ['Calibrated log loss', n(t.log_loss, 4), 'Lower is better']
  ]);

  var findings = panel(root, 'MAIN TAKEAWAYS', 'What the results show');

  findings.append(
    textElement('p', 'subnote',
      'The combined XGBoost model achieved the strongest ranking results in the model comparison (PR-AUC 0.3813; ROC-AUC 0.8621). However, it includes a retrospective time-interval feature that is not available when making a prediction from the source TLE.'
    ),
    textElement('p', 'subnote',
      'The orbital-only XGBoost model uses information available from the source TLE and is therefore the model used by the website. It achieved PR-AUC 0.2990 and ROC-AUC 0.8245 on the chronological test set.'
    ),
    textElement('p', 'subnote',
      'Probability calibration substantially improved the reliability of the orbital-only model’s probability estimates.'
    )
  );

  // 2. DATASET INFORMATION
  var datasetPanel = panel(root, 'DATASET INFORMATION', 'Data used in the study',
    'Historical TLE records from 14 satellites');

  var splits = data.split_table;
  var retained = splits.filter(function (r) {
    return r.Partition !== 'Boundary-excluded pairs';
  });

  var positives = retained.reduce(function (sum, r) {
    return sum + Number(r.Positive);
  }, 0);

  var negatives = retained.reduce(function (sum, r) {
    return sum + Number(r.Samples) - Number(r.Positive);
  }, 0);

  metricGrid(datasetPanel, [
    ['Constructed pairs', '242,575', 'Before boundary exclusions'],
    ['Excluded pairs', Number(data.dataset.boundary_excluded).toLocaleString(), 'Boundary-crossing pairs'],
    ['Retained pairs', Number(data.dataset.pairs).toLocaleString(), 'Used in the dataset'],
    ['Positive labels', positives.toLocaleString(), 'Disagreement greater than 1 km'],
    ['Negative labels', negatives.toLocaleString(), 'Disagreement at or below 1 km'],
    ['Input features', String(data.dataset.features), 'Orbital features from the source TLE']
  ]);

  datasetPanel.append(
    textElement('h3', '', 'Satellites included'),
    textElement('p', 'subnote',
      'AQUA, AURA, COSMO-SKYMED 1, DMSP 5D-3 F16, ISS (ZARYA), LANDSAT 8, METOP-A, NOAA-19, NOAA-20, RADARSAT-2, SENTINEL-2A, SUOMI NPP, TERRA and TERRASAR-X.'
    ),
    textElement('h3', '', 'Dataset split')
  );

  datasetPanel.append(makeTable(
    ['Partition', 'Samples', 'Positive labels', 'Positive rate'],
    splits.map(function (r) {
      var excluded = r.Partition === 'Boundary-excluded pairs';
      return [
        r.Partition,
        Number(r.Samples).toLocaleString(),
        excluded ? '—' : Number(r.Positive).toLocaleString(),
        excluded ? '—' : r['Positive rate']
      ];
    })
  ));

  datasetPanel.append(
    textElement('p', 'subnote',
      'The retained data was divided chronologically into 70% training, 15% validation and 15% testing. This preserves the time order of the records and keeps boundary-crossing pairs out of the evaluation.'
    ),
    textElement('p', 'subnote',
      'A positive label means that the two TLE-derived SGP4 positions disagree by more than 1 km at the newer TLE epoch. It is a study-defined comparison, not an independently measured physical orbit error.'
    )
  );

  // 3. EXPERIMENTS AND RESULTS
  var experiments = panel(root, 'EXPERIMENTS AND RESULTS',
    'What was tested and what was found');
  function experimentCard(title, aim) {
    var card = document.createElement('section');
    card.className = 'experiment-card';
    card.append(
      textElement('h3', '', title),
      textElement('p', 'subnote', aim)
    );
    experiments.append(card);
    return card;
  }

  var modelRows = data.models.map(function (r) {
    return [
      r.Model || r.model,
      n(r['PR-AUC'], 4),
      n(r['ROC-AUC'], 4),
      n(r.F1, 4)
    ];
  });

  var modelComparison = experimentCard(
    'Experiment 1 — Model comparison',
    'Aim: Compare different model configurations and determine whether orbital information improves the identification of large TLE disagreements.'
  );
  modelComparison.append(
    makeTable(['Model', 'PR-AUC', 'ROC-AUC', 'F1'], modelRows),
    textElement('p', 'subnote',
      'Finding: Combined XGBoost achieved the best ranking performance. The orbital-only model was selected for the website because its inputs are available at prediction time.'
    )
  );

  var calibration = experimentCard(
    'Experiment 2 — Probability calibration',
    'Aim: Improve how closely the model’s predicted probabilities match the observed frequency of positive labels.'
  );
  calibration.append(
    makeTable(['Measure', 'Before calibration', 'After calibration'], [
      ['Brier score', '0.3108', '0.0720'],
      ['Log loss', '0.8869', '0.2424']
    ]),
    textElement('p', 'subnote',
      'Finding: Calibration substantially improved probability quality while preserving the ranking performance of the orbital-only model.'
    )
  );

  var loso = data.loso;
  var generalization = experimentCard(
    'Experiment 3 — Unseen-satellite evaluation',
    'Aim: Test whether the model can generalize to a satellite that was not included in its training or validation data.'
  );

  metricGrid(generalization, [
    ['Held-out samples', Number(loso.samples).toLocaleString(), 'Across satellite test folds'],
    ['PR-AUC', n(loso.raw_pr_auc, 4), 'Pooled raw predictions'],
    ['ROC-AUC', n(loso.raw_roc_auc, 4), 'Pooled raw predictions'],
    ['Brier score', n(loso.calibrated_brier_score, 4), 'Fold-calibrated probabilities'],
    ['Log loss', n(loso.calibrated_log_loss, 4), 'Fold-calibrated probabilities']
  ]);

  generalization.append(textElement('p', 'subnote',
    'Finding: Results varied substantially between satellites. This shows that performance on previously unseen satellites remains a challenge.'
  ));

  var thresholds = experimentCard(
    'Experiment 4 — Different disagreement thresholds',
    'Aim: Examine how changing the distance used to define a positive label affects model performance.'
  );
  thresholds.append(
    makeTable(['Threshold', 'Positive samples', 'Prevalence', 'PR-AUC', 'ROC-AUC'],
      data.thresholds.map(function (r) {
        return [
          r['Label threshold'],
          Number(r.Positive).toLocaleString(),
          r.Prevalence,
          r['PR-AUC'],
          r['ROC-AUC']
        ];
      })
    ),
    textElement('p', 'subnote',
      'Finding: PR-AUC decreased as the disagreement threshold increased from 1 km to 5 km and 10 km. The stricter thresholds produced fewer positive samples and were more difficult to identify.'
    )
  );

  // CONCLUSION
  var conclusion = document.createElement('aside');
  conclusion.className = 'caution-panel';

  conclusion.append(
    textElement('h2', '', 'Overall conclusion'),
    textElement('p', '',
      'The results demonstrate that orbital features from TLE records can help estimate the likelihood of large disagreements between SGP4 predictions. Probability calibration improves the quality of these estimates, while unseen-satellite testing highlights challenges in generalization. The study evaluates TLE-derived disagreement, not actual orbit error, collision probability or operational safety.'
    )
  );

  root.append(conclusion);
}


async function loadResearch(){try{var d=await fetchJson('/api/research');renderResearch(d);}catch(e){document.getElementById('research-content').textContent=e.message||'Could not load research files.';}}

document.addEventListener('DOMContentLoaded',function(){
  window.addEventListener('popstate',function(){renderPage(pageFromPath(),false);});
  document.querySelectorAll('[data-page-link],.brand,.page-footer a').forEach(function(link){link.addEventListener('click',function(e){if(e.defaultPrevented||e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;var url=new URL(link.href,location.origin);if(url.origin!==location.origin)return;e.preventDefault();renderPage(url.pathname==='/research'?'research':url.pathname==='/about'?'about':'prediction',true);});});
  renderPage(pageFromPath(),false);loadSamples();loadResearch();
  document.getElementById('sample-select').addEventListener('change',function(e){if(e.target.value===''){document.getElementById('tle-input').value='';var emptyMeta=document.getElementById('record-meta');if(emptyMeta)emptyMeta.textContent='';return;}var index=Number(e.target.value);var sample=Number.isInteger(index)?samples[index]:null;if(!sample)return;document.getElementById('tle-input').value=sample.tle;var meta=document.getElementById('record-meta');if(meta)meta.textContent=sample.name+' · source epoch '+sample.epoch;});
  document.getElementById('prediction-form').addEventListener('submit',async function(e){e.preventDefault();var button=e.currentTarget.querySelector('button[type="submit"]');button.disabled=true;button.querySelector('span').textContent='Estimating…';try{var d=await fetchJson('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tle:document.getElementById('tle-input').value})});showResult(d);}catch(err){showError(err.message||'Prediction failed.');}finally{button.disabled=false;button.querySelector('span').textContent='Estimate disagreement risk';}});
});
