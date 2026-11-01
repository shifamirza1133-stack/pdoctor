/* Pdoctor UI behaviour: theme, nav, flashes, forms, tabs, sortable tables, drag & drop. No dependencies. */
(function () {
  'use strict';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  // theme
  var tt = $('#themeToggle');
  if (tt) tt.addEventListener('click', function () {
    var cur = document.documentElement.dataset.theme ||
      (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('pdoctor-theme', next); } catch (e) {}
    document.dispatchEvent(new Event('themechange'));
  });

  // mobile nav
  var nt = $('#navToggle'), nl = $('#navLinks');
  if (nt) nt.addEventListener('click', function () {
    var open = nl.classList.toggle('open'); nt.setAttribute('aria-expanded', open);
  });

  // flash messages
  $$('.flash').forEach(function (f, i) {
    $('button', f).addEventListener('click', function () { f.remove(); });
    if (!f.classList.contains('error')) setTimeout(function () { f.remove(); }, 6000 + i * 800);
  });

  // password reveal
  $$('.pw button').forEach(function (b) {
    b.addEventListener('click', function () {
      var i = $('input', b.parentNode), show = i.type === 'password';
      i.type = show ? 'text' : 'password'; b.textContent = show ? 'Hide' : 'Show';
      b.setAttribute('aria-pressed', show);
    });
  });

  // live range values
  $$('input[type=range]').forEach(function (r) {
    var out = $('[data-for="' + r.id + '"]'); if (!out) return;
    var sync = function () { out.textContent = r.value; }; r.addEventListener('input', sync); sync();
  });

  // sample profiles on the prediction form
  $$('[data-sample]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var data = JSON.parse(btn.dataset.sample);
      Object.keys(data).forEach(function (k) {
        var el = document.getElementById('f-' + k); if (!el) return;
        el.value = data[k]; el.dispatchEvent(new Event('input'));
      });
      $$('[data-sample]').forEach(function (b) { b.setAttribute('aria-pressed', b === btn); });
    });
  });

  // confirm destructive actions
  $$('form[data-confirm]').forEach(function (f) {
    f.addEventListener('submit', function (e) { if (!confirm(f.dataset.confirm)) e.preventDefault(); });
  });

  // animate bars once painted
  requestAnimationFrame(function () { requestAnimationFrame(function () {
    $$('.bar > i[data-w]').forEach(function (b) { b.style.setProperty('--w', b.dataset.w); });
  }); });

  // tabs (ARIA)
  $$('[role=tablist]').forEach(function (list) {
    var tabs = $$('[role=tab]', list);
    function select(t, focus) {
      tabs.forEach(function (x) {
        var on = x === t; x.setAttribute('aria-selected', on); x.tabIndex = on ? 0 : -1;
        document.getElementById(x.getAttribute('aria-controls')).hidden = !on;
      });
      if (focus) t.focus();
      document.dispatchEvent(new CustomEvent('tabshown', { detail: t.getAttribute('aria-controls') }));
      if (history.replaceState) history.replaceState(null, '', '#' + t.getAttribute('aria-controls'));
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { select(t); });
      t.addEventListener('keydown', function (e) {
        var k = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!k) return;
        e.preventDefault(); select(tabs[(i + k + tabs.length) % tabs.length], true);
      });
    });
    var h = location.hash.slice(1), start = tabs.filter(function (t) { return t.getAttribute('aria-controls') === h; })[0] || tabs[0];
    select(start);
  });

  // sortable tables
  $$('table[data-sortable]').forEach(function (tbl) {
    $$('th button', tbl).forEach(function (b, idx) {
      var asc = false;
      b.addEventListener('click', function () {
        asc = !asc;
        var rows = $$('tbody tr', tbl);
        var col = b.parentNode.cellIndex;
        rows.sort(function (a, c) {
          var x = a.cells[col].dataset.v || a.cells[col].textContent, y = c.cells[col].dataset.v || c.cells[col].textContent;
          var nx = parseFloat(x), ny = parseFloat(y);
          var r = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : String(x).localeCompare(String(y));
          return asc ? r : -r;
        });
        rows.forEach(function (r) { r.parentNode.appendChild(r); });
        $$('th', tbl).forEach(function (th) { th.removeAttribute('aria-sort'); });
        b.parentNode.setAttribute('aria-sort', asc ? 'ascending' : 'descending');
      });
    });
  });

  // drag & drop file zone
  var dz = $('.dropzone');
  if (dz) {
    var inp = $('input[type=file]', dz), nm = $('#fileName');
    ['dragenter', 'dragover'].forEach(function (ev) { dz.addEventListener(ev, function (e) { e.preventDefault(); dz.classList.add('drag'); }); });
    ['dragleave', 'drop'].forEach(function (ev) { dz.addEventListener(ev, function (e) { e.preventDefault(); dz.classList.remove('drag'); }); });
    dz.addEventListener('drop', function (e) { if (e.dataTransfer.files.length) { inp.files = e.dataTransfer.files; inp.dispatchEvent(new Event('change')); } });
    inp.addEventListener('change', function () { if (nm) nm.textContent = inp.files[0] ? inp.files[0].name : ''; });
  }
})();
