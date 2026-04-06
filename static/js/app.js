async function fetchJSON(url, options) {
  const res = await fetch(url, options)
  if (!res.ok) {
    const contentType = res.headers.get('content-type') || ''
    let message = await res.text()
    if (contentType.includes('application/json')) {
      try {
        const parsed = JSON.parse(message)
        message = parsed.error || parsed.message || message
      } catch (_) {
        // keep raw text
      }
    }
    throw new Error(message)
  }
  return res.json()
}

let overviewData
let chart
let gaugeChart
let contribChart
let compareChart

function setHero(overview) {
  document.getElementById('hero-accuracy').innerHTML = `<div class="label">Target Accuracy</div><div class="value">${overview.hero.accuracy}%</div>`
  document.getElementById('hero-clients').innerHTML = `<div class="label">Clients</div><div class="value">${overview.hero.clients}</div>`
  document.getElementById('hero-privacy').innerHTML = `<div class="label">Privacy Score</div><div class="value">${overview.hero.privacy_score}</div>`
}

function renderOverview(data) {
  overviewData = data
  document.getElementById('total-patients').textContent = data.total_patients.toLocaleString()
  document.getElementById('stroke-rate').textContent = `${data.stroke_rate}%`

  const sourceTable = document.getElementById('source-table')
  sourceTable.innerHTML = '<tr><th>Source</th><th>Patients</th><th>Stroke %</th></tr>' +
    data.by_source.map(row => `<tr><td>${row.source_dataset}</td><td>${row.patients}</td><td>${row.stroke_rate}</td></tr>`).join('')

  const featureRanges = document.getElementById('feature-ranges')
  featureRanges.innerHTML = '<tr><th>Feature</th><th>Min</th><th>Median</th><th>Max</th></tr>' +
    Object.entries(data.feature_ranges).map(([k,v]) => `<tr><td>${k}</td><td>${v.min}</td><td>${v.median}</td><td>${v.max}</td></tr>`).join('')

  const preview = document.getElementById('preview-table')
  if (data.preview && data.preview.length) {
    const cols = Object.keys(data.preview[0])
    preview.innerHTML = `<tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr>` +
      data.preview.map(r => `<tr>${cols.map(c=>`<td>${r[c]}</td>`).join('')}</tr>`).join('')
  }

  setHero(data)
}

function renderHistory(history) {
  if (!history || !history.length) return
  const ctx = document.getElementById('metric-chart').getContext('2d')
  const labels = history.map(h => `Round ${h.round}`)
  const acc = history.map(h => h.accuracy)
  const auc = history.map(h => h.auc)
  if (chart) chart.destroy()
  chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Accuracy', data: acc, borderColor: '#22d1ee', tension: 0.2 },
        { label: 'AUC', data: auc, borderColor: '#ff6f61', tension: 0.2 }
      ]
    },
    options: {
      plugins: { legend: { labels: { color: '#e8f3f5' } } },
      scales: { x: { ticks: { color: '#9fb7c0' } }, y: { ticks: { color: '#9fb7c0' } } },
      backgroundColor: '#fff'
    }
  })
  const final = history[history.length-1]
  document.getElementById('metric-summary').innerHTML = `Final · acc ${final.accuracy.toFixed(3)}, precision ${final.precision.toFixed(3)}, recall ${final.recall.toFixed(3)}, auc ${final.auc.toFixed(3)}`
}

async function startTraining(event) {
  event.preventDefault()
  const form = event.target
  const status = document.getElementById('train-status')
  status.textContent = 'Training...'
  const payload = Object.fromEntries(new FormData(form).entries())
  ;['rounds','local_epochs','batch_size'].forEach(k => payload[k] = Number(payload[k]))
  payload.lr = Number(payload.lr)
  payload.threshold = Number(payload.threshold)
  try {
    const result = await fetchJSON('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    })
    renderHistory(result.history)
    status.textContent = `Done in ${result.duration.toFixed(2)}s · acc ${result.final_metrics.accuracy.toFixed(3)}`
  } catch (err) {
    console.error(err)
    status.textContent = err.message
  }
}

function renderGauge(prob) {
  const ctx = document.getElementById('risk-gauge').getContext('2d')
  if (gaugeChart) gaugeChart.destroy()
  gaugeChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Stroke risk', ''],
      datasets: [{ data: [prob, 1 - prob], backgroundColor: ['#ff6f61', '#12202f'], borderWidth: 0 }]
    },
    options: {
      cutout: '65%',
      plugins: { legend: { display: false } },
      backgroundColor: '#fff'
    }
  })
}

function renderContrib(contrib) {
  const ctx = document.getElementById('contrib-chart').getContext('2d')
  if (contribChart) contribChart.destroy()
  if (!contrib || !contrib.length) return
  const labels = contrib.map(c => c.feature)
  const values = contrib.map(c => c.contribution)
  contribChart = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets: [{ data: values, backgroundColor: '#22d1ee' }] },
    options: {
      indexAxis: 'y',
      plugins: { legend: { display: false } },
      scales: { x: { ticks: { color: '#9fb7c0' } }, y: { ticks: { color: '#9fb7c0' } } },
      backgroundColor: '#fff'
    }
  })
}

function renderCompare(prob) {
  if (!overviewData) return
  const ctx = document.getElementById('compare-chart').getContext('2d')
  if (compareChart) compareChart.destroy()
  const population = overviewData.stroke_rate / 100
  compareChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Patient', 'Population'],
      datasets: [{ data: [prob, population], backgroundColor: ['#ff6f61', '#22d1ee'] }]
    },
    options: {
      plugins: { legend: { display: false } },
      scales: { y: { min: 0, max: 1, ticks: { color: '#9fb7c0', callback: v => `${Math.round(v*100)}%` } }, x: { ticks: { color: '#9fb7c0' } } },
      backgroundColor: '#fff'
    }
  })
}

async function handlePredict(event) {
  event.preventDefault()
  const form = event.target
  const status = document.getElementById('predict-status')
  status.textContent = 'Predicting...'
  const payload = Object.fromEntries(new FormData(form).entries())
  ;['age', 'avg_glucose_level', 'bmi'].forEach(k => payload[k] = Number(payload[k]))
  ;['hypertension', 'heart_disease'].forEach(k => payload[k] = Number(payload[k]))
  try {
    const res = await fetchJSON('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    })
    const prob = res.probability
    const strokeLabel = res.stroke ?? res.prediction
    const predText = strokeLabel === 1 ? 'Stroke risk present (1)' : 'No stroke risk (0)'
    document.getElementById('prediction-result').innerHTML = `Stroke label: <strong>${strokeLabel}</strong> · P(stroke) = ${(prob*100).toFixed(1)}% · ${predText}`
    renderGauge(prob)
    renderContrib(res.contributions)
    renderCompare(prob)
    status.textContent = 'Done'
  } catch (err) {
    console.error(err)
    status.textContent = err.message
  }
}

async function init() {
  try {
    const data = await fetchJSON('/api/overview')
    renderOverview(data)
  } catch (err) {
    console.error(err)
  }
}

document.getElementById('train-form').addEventListener('submit', startTraining)
document.getElementById('predict-form').addEventListener('submit', handlePredict)
init()
