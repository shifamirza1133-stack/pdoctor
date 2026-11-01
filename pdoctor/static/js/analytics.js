/* Charts for the analytics page (Chart.js, loaded locally so the page works offline). */
(function () {
  'use strict';
  var D = JSON.parse(document.getElementById('meta-data').textContent);
  var css = function (v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); };
  var CLS = { 'None': '--brand', 'Insomnia': '--violet', 'Sleep Apnea': '--amber' };
  var charts = {};

  function base() {
    Chart.defaults.font.family = css('--sans'); Chart.defaults.color = css('--muted');
    Chart.defaults.borderColor = css('--line');
  }
  function make(id, cfg) {
    if (charts[id]) charts[id].destroy();
    charts[id] = new Chart(document.getElementById(id), cfg);
  }
  var names = Object.keys(D.models);

  function drawCompare() {
    var cols = [css('--brand'), css('--violet'), css('--amber'), css('--ink')];
    var ms = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1-score']];
    make('cmpChart', { type: 'bar', data: { labels: names, datasets: ms.map(function (m, i) {
      return { label: m[1], data: names.map(function (n) { return D.models[n][m[0]]; }), backgroundColor: cols[i], borderRadius: 4 };
    }) }, options: { maintainAspectRatio: false, scales: { y: { min: .5, max: 1, ticks: { callback: function (v) { return (v * 100).toFixed(0) + '%'; } } }, x: { grid: { display: false } } },
      plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: function (c) { return c.dataset.label + ': ' + (c.parsed.y * 100).toFixed(1) + '%'; } } } } } });
  }

  function drawDetail() {
    var n = document.getElementById('modelPick').value, m = D.models[n], k = D.classes;
    var cm = m.confusion_matrix, mx = Math.max.apply(null, [].concat.apply([], cm));
    var el = document.getElementById('cm');
    el.className = 'cm'; el.style.gridTemplateColumns = 'auto repeat(' + k.length + ', 1fr)';
    var html = '<div></div>' + k.map(function (c) { return '<div class="small muted" style="text-align:center;font-weight:700">' + c + '</div>'; }).join('');
    cm.forEach(function (row, i) {
      html += '<div class="small muted" style="align-self:center;font-weight:700;padding-right:8px">' + k[i] + '</div>';
      row.forEach(function (v, j) {
        var a = (.12 + .78 * v / mx).toFixed(2), diag = i === j;
        html += '<div class="cell num" style="background:color-mix(in srgb,' + (diag ? css('--brand') : css('--amber')) + ' ' + Math.round(a * 100) + '%,transparent);color:var(--ink)" title="Actual ' + k[i] + ', predicted ' + k[j] + '">' + v + '</div>';
      });
    });
    el.innerHTML = html;
    var pc = m.per_class;
    document.getElementById('pcTable').innerHTML = '<thead><tr><th>Class</th><th class="r">Precision</th><th class="r">Recall</th><th class="r">F1</th><th class="r">Specificity</th><th class="r">Support</th></tr></thead><tbody>' +
      k.map(function (c) { var p = pc[c]; return '<tr><td>' + c + '</td><td class="r num">' + p.precision.toFixed(2) + '</td><td class="r num">' + p.recall.toFixed(2) + '</td><td class="r num">' + p.f1.toFixed(2) + '</td><td class="r num">' + p.specificity.toFixed(2) + '</td><td class="r num">' + p.support + '</td></tr>'; }).join('') + '</tbody>';
    var ci = m.accuracy_ci;
    var rows = [['Accuracy', (m.accuracy * 100).toFixed(1) + '%'], ['95% confidence interval', (ci[0] * 100).toFixed(1) + '% to ' + (ci[1] * 100).toFixed(1) + '%'],
      ['Training accuracy', (m.train_accuracy * 100).toFixed(1) + '%'], ['Tuning strategy', m.strategy], ['Settings', JSON.stringify(m.params)]];
    document.getElementById('mSummary').innerHTML = rows.map(function (r) { return '<dt>' + r[0] + '</dt><dd class="small" style="word-break:break-word">' + r[1] + '</dd>'; }).join('');
  }

  var histSel = document.getElementById('histPick');
  Object.keys(D.profile.histograms).forEach(function (f) { var o = document.createElement('option'); o.textContent = f; histSel.appendChild(o); });
  function drawHist() {
    var h = D.profile.histograms[histSel.value], lab = [];
    for (var i = 0; i < h.edges.length - 1; i++) lab.push(+h.edges[i].toFixed(1) + '-' + +h.edges[i + 1].toFixed(1));
    make('histChart', { type: 'bar', data: { labels: lab, datasets: D.classes.map(function (c) { return { label: c, data: h.counts[c], backgroundColor: css(CLS[c]), borderRadius: 3 }; }) },
      options: { maintainAspectRatio: false, scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, title: { display: true, text: 'People' } } }, plugins: { legend: { position: 'bottom' } } } });
  }
  function drawData() {
    make('classChart', { type: 'doughnut', data: { labels: D.classes, datasets: [{ data: D.classes.map(function (c) { return D.counts[c]; }), backgroundColor: D.classes.map(function (c) { return css(CLS[c]); }), borderColor: css('--surface'), borderWidth: 3 }] },
      options: { maintainAspectRatio: false, cutout: '62%', plugins: { legend: { position: 'bottom' } } } });
    var occ = Object.keys(D.profile.occupations);
    make('occChart', { type: 'bar', data: { labels: occ, datasets: D.classes.map(function (c) { return { label: c, data: occ.map(function (o) { return D.profile.occupations[o][c]; }), backgroundColor: css(CLS[c]) }; }) },
      options: { indexAxis: 'y', maintainAspectRatio: false, scales: { x: { stacked: true }, y: { stacked: true, grid: { display: false } } }, plugins: { legend: { position: 'bottom' } } } });
    drawHist();
  }

  var done = {};
  function show(id) {
    base();
    if (id === 'p-over') drawCompare(); else if (id === 'p-detail') drawDetail(); else if (id === 'p-data') drawData();
    done[id] = true;
  }
  document.addEventListener('tabshown', function (e) { show(e.detail); });
  document.addEventListener('themechange', function () { Object.keys(done).forEach(show); });
  document.getElementById('modelPick').addEventListener('change', drawDetail);
  histSel.addEventListener('change', drawHist);
  var vis = document.querySelector('.panel:not([hidden])'); if (vis) show(vis.id);  // app.js announced the first tab before this file loaded
})();
