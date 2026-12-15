let META = null;
let MAP = null;
let MARKERS = [];
let charts = {};

async function init() {
  META = await (await fetch('/api/metadata')).json();

  document.getElementById('kpi-panel').textContent = META.metrics.dataset_info.observaciones_panel.toLocaleString();
  document.getElementById('kpi-r2').textContent = META.metrics.temporal_autoregressive_rf.r2.toFixed(3);
  document.getElementById('kpi-lnmo').textContent = META.metrics.lnmo_cv[0].r2_medio.toFixed(3);

  const sc = document.getElementById('sel-cultivo');
  const sp = document.getElementById('sel-provincia');

  META.cultivos.forEach(c => {
    const o = new Option(c, c);
    if (c === 'Papa canchan') o.selected = true;
    sc.add(o);
  });

  META.provincias.forEach(p => {
    const o = new Option(`${p.provincia} (${p.capital})`, p.provincia);
    if (p.provincia === 'Puno') o.selected = true;
    sp.add(o);
  });

  // Buscador rápido en la barra superior
  document.getElementById('quick-filter').addEventListener('input', (e) => {
    const q = e.target.value.toLowerCase().trim();
    if (!q) return;
    const matchCrop = META.cultivos.find(c => c.toLowerCase().includes(q));
    if (matchCrop && sc.value !== matchCrop) {
      sc.value = matchCrop;
      refreshAll();
      return;
    }
    const matchProv = META.provincias.find(p => p.provincia.toLowerCase().includes(q) || p.capital.toLowerCase().includes(q));
    if (matchProv && sp.value !== matchProv.provincia) {
      sp.value = matchProv.provincia;
      refreshAll();
    }
  });

  // Control de pestañas
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).classList.add('active');
      if (btn.dataset.tab === 'tab-mapa' && MAP) {
        setTimeout(() => MAP.invalidateSize(), 150);
      }
    });
  });

  MAP = L.map('map').setView([-15.35, -69.95], 7);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap'
  }).addTo(MAP);

  renderValidationCharts();

  sc.onchange = refreshAll;
  sp.onchange = refreshAll;
  document.getElementById('btn-predecir').onclick = refreshAll;
  document.getElementById('btn-meteo').onclick = fetchMeteo;

  await refreshAll();
}

async function refreshAll() {
  const cultivo = document.getElementById('sel-cultivo').value;
  const provincia = document.getElementById('sel-provincia').value;

  const ticker = cultivo.split(' ')[0].toUpperCase();
  document.getElementById('crumb-pair').textContent = `${ticker}/PEN`;
  document.getElementById('hero-title').innerHTML = `
    Predicción de precio de ${cultivo} en ${provincia} 2026–2027 (${ticker}/PEN)
    <span class="info-icon" title="Modelo Random Forest Autorregresivo Conjunto entrenado con datos SISAP-MIDAGRI 2021-2026">i</span>
  `;
  document.getElementById('chart-pair-title').textContent = `${cultivo.toUpperCase()} / PEN · ${provincia.toUpperCase()}`;

  const [histData, predData] = await Promise.all([
    fetch(`/api/historico?cultivo=${encodeURIComponent(cultivo)}&provincia=${encodeURIComponent(provincia)}`).then(r => r.json()),
    runPredictionRequest(cultivo, provincia),
    loadMap(cultivo)
  ]);

  renderForecastCards(predData);
  renderMainChart(histData, predData, provincia);
}

async function runPredictionRequest(cultivo, provincia) {
  const m = parseInt(document.getElementById('sel-mes').value, 10);
  const res = await fetch('/api/predecir', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      cultivo,
      provincia,
      mes: m,
      anio: m === 12 ? 2026 : 2027,
      tmin_mes: parseFloat(document.getElementById('inp-tmin').value),
      lluvia_lag6_mm: parseFloat(document.getElementById('inp-lluvia').value)
    })
  });
  return await res.json();
}

function renderForecastCards(pred) {
  const actualPrice = pred.lags_usados_nominal[0];
  document.getElementById('current-price').textContent = `S/ ${actualPrice.toFixed(2)}`;
  document.getElementById('ci-pill').textContent = `IC 90%: S/ ${pred.ic_90_nominal[0].toFixed(2)} – S/ ${pred.ic_90_nominal[1].toFixed(2)}`;

  const container = document.getElementById('forecast-cards');
  container.innerHTML = '';

  pred.proyeccion_3m.forEach(item => {
    const diffPct = ((item.precio_nominal - actualPrice) / actualPrice) * 100;
    const isUp = diffPct >= 0;
    const sign = isUp ? '+' : '';
    const card = document.createElement('div');
    card.className = 'f-card';
    card.innerHTML = `
      <div class="f-card-top">
        <span class="f-month">${item.etiqueta.toLowerCase()}</span>
        <span class="f-pct ${isUp ? 'up' : 'down'}">${sign}${diffPct.toFixed(2)}%</span>
      </div>
      <div class="f-card-price">
        <span class="${isUp ? 'arrow-up' : 'arrow-down'}">${isUp ? '↑' : '↓'}</span>
        <span>${item.precio_nominal.toFixed(2)} S/</span>
      </div>
    `;
    container.appendChild(card);
  });
}

function renderMainChart(hist, pred, provincia) {
  document.getElementById('inp-tmin').value = hist.tmin_mes.at(-1);
  document.getElementById('inp-lluvia').value = hist.lluvia_lag6_mm.at(-1);

  const histLabels = hist.meses_etiqueta;
  const futureLabels = pred.proyeccion_3m.map(x => x.etiqueta);
  const allLabels = [...histLabels, ...futureLabels];

  const histSeries = [...hist.precio_local_nominal, ...Array(futureLabels.length).fill(null)];
  const hubSeries = [...hist.precio_puno_nominal, ...Array(futureLabels.length).fill(null)];

  // Serie morada conectando el último punto real con los meses pronosticados
  const forecastSeries = Array(histLabels.length - 1).fill(null);
  forecastSeries.push(hist.precio_local_nominal.at(-1));
  pred.proyeccion_3m.forEach(x => forecastSeries.push(x.precio_nominal));

  if (charts.h) charts.h.destroy();
  charts.h = new Chart(document.getElementById('chart-historico'), {
    type: 'line',
    data: {
      labels: allLabels,
      datasets: [
        {
          label: `Histórico ${provincia}`,
          data: histSeries,
          borderColor: '#1d70f5',
          backgroundColor: 'rgba(29, 112, 245, 0.12)',
          borderWidth: 2.5,
          fill: true,
          tension: 0.25,
          pointRadius: 0
        },
        {
          label: 'Pronosticado (AR-RF)',
          data: forecastSeries,
          borderColor: '#8b5cf6',
          backgroundColor: 'rgba(139, 92, 246, 0.14)',
          borderWidth: 2.8,
          fill: true,
          tension: 0.25,
          pointRadius: 3.5,
          pointBackgroundColor: '#8b5cf6'
        },
        {
          label: 'Hub Puno SISAP',
          data: hubSeries,
          borderColor: '#94a3b8',
          borderDash: [4, 4],
          borderWidth: 1.5,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 14, color: '#6b7280' } },
        y: {
          border: { display: false },
          grid: { color: '#f1f5f9' },
          ticks: {
            color: '#6b7280',
            callback: (val) => `${val.toFixed(2)} S/`
          }
        }
      }
    }
  });
}

async function loadMap(cultivo) {
  const d = await (await fetch(`/api/mapa?cultivo=${encodeURIComponent(cultivo)}`)).json();
  MARKERS.forEach(m => MAP.removeLayer(m));
  MARKERS = [];

  const ps = d.provincias.map(x => x.precio_local_nominal);
  const minP = Math.min(...ps), maxP = Math.max(...ps);

  d.provincias.forEach(p => {
    const r = maxP > minP ? (p.precio_local_nominal - minP) / (maxP - minP) : 0.5;
    const col = r > 0.66 ? '#dc2626' : r > 0.33 ? '#f59e0b' : '#76b82a';
    const mk = L.circleMarker([p.lat, p.lon], {
      radius: 10, fillColor: col, color: '#fff', weight: 2, fillOpacity: 0.9
    }).addTo(MAP);
    mk.bindPopup(`<b>${p.provincia}</b> (${p.capital})<br>Precio Local: <b>S/ ${p.precio_local_nominal.toFixed(2)}/kg</b><br>Hub Puno: S/ ${p.precio_puno_nominal.toFixed(2)}/kg`);
    mk.on('click', () => {
      document.getElementById('sel-provincia').value = p.provincia;
      refreshAll();
    });
    MARKERS.push(mk);
  });

  const s = [...d.provincias].sort((a, b) => b.brecha_vs_hub - a.brecha_vs_hub);
  if (charts.b) charts.b.destroy();
  charts.b = new Chart(document.getElementById('chart-brecha'), {
    type: 'bar',
    data: {
      labels: s.map(x => x.provincia),
      datasets: [{
        data: s.map(x => x.brecha_vs_hub),
        backgroundColor: s.map(x => x.brecha_vs_hub >= 0 ? '#76b82a' : '#8b5cf6'),
        borderRadius: 6
      }]
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });
}

async function fetchMeteo() {
  const p = META.provincias.find(x => x.provincia === document.getElementById('sel-provincia').value);
  const j = await (await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${p.lat}&longitude=${p.lon}&daily=temperature_2m_min&timezone=America%2FLima`)).json();
  if (j.daily) {
    document.getElementById('inp-tmin').value = j.daily.temperature_2m_min[0];
    refreshAll();
  }
}

function renderValidationCharts() {
  const bc = META.metrics.by_crop, imp = META.metrics.feature_importance;
  charts.v = new Chart(document.getElementById('chart-validacion'), {
    type: 'bar',
    data: {
      labels: bc.map(x => x.cultivo),
      datasets: [
        { label: 'Pooled AR-RF (RMSE)', data: bc.map(x => x.rmse_pooled), backgroundColor: '#76b82a', borderRadius: 4 },
        { label: 'Aislado (RMSE)', data: bc.map(x => x.rmse_specific), backgroundColor: '#cbd5e1', borderRadius: 4 }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  charts.i = new Chart(document.getElementById('chart-importancia'), {
    type: 'bar',
    data: {
      labels: imp.map(x => x.feature),
      datasets: [{ data: imp.map(x => x.importance), backgroundColor: '#1d70f5', borderRadius: 4 }]
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });
}

document.addEventListener('DOMContentLoaded', init);