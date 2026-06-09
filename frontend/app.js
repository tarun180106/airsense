const API = 'https://airsense-km78.onrender.com';
let forecastChart = null;

function getStatus(pm25) {
  if (pm25 <= 15) return { label: 'Good',      color: '#34d399' };
  if (pm25 <= 35) return { label: 'Moderate',  color: '#f59e0b' };
  if (pm25 <= 75) return { label: 'Unhealthy', color: '#ef4444' };
  return              { label: 'Dangerous', color: '#a78bfa' };
}

function getDate() {
  return document.getElementById('datePicker').value;
}

async function loadForecast() {
  try {
    const res  = await fetch(`${API}/forecast?date=${getDate()}`);
    const data = await res.json();

    if (data.error) { alert(data.error); return; }

    const labels = data.forecast.map(d => `${String(d.hour).padStart(2,'0')}:00`);
    const values = data.forecast.map(d => d.predicted_pm25);
    const latest = values[values.length - 1];
    const status = getStatus(latest);

    document.getElementById('aqi-value').textContent  = latest.toFixed(1);
    document.getElementById('aqi-value').style.color  = status.color;
    document.getElementById('aqi-status').textContent = status.label;
    document.getElementById('aqi-status').style.color = status.color;

    if (forecastChart) forecastChart.destroy();

    const ctx = document.getElementById('forecastChart').getContext('2d');
    forecastChart = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label: 'Predicted PM2.5',
          data: values,
          borderColor: '#34d399',
          backgroundColor: (ctx) => {
            const g = ctx.chart.ctx.createLinearGradient(0,0,0,280);
            g.addColorStop(0,   'rgba(52,211,153,0.2)');
            g.addColorStop(1,   'rgba(52,211,153,0)');
            return g;
          },
          borderWidth: 2.5,
          pointBackgroundColor: '#34d399',
          pointRadius: 3,
          pointHoverRadius: 6,
          fill: true,
          tension: 0.4
        },{
          label: 'WHO limit (15)',
          data: Array(values.length).fill(15),
          borderColor: 'rgba(239,68,68,0.5)',
          borderWidth: 1,
          borderDash: [5,4],
          pointRadius: 0,
          fill: false
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { intersect: false, mode: 'index' },
        plugins: {
          legend: {
            labels: { color: '#64748b', font: { size: 12 }, boxWidth: 12 }
          },
          tooltip: {
            backgroundColor: '#111c2d',
            borderColor: 'rgba(255,255,255,0.1)',
            borderWidth: 1,
            titleColor: '#e2e8f0',
            bodyColor: '#94a3b8',
            callbacks: {
              label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)} µg/m³`
            }
          }
        },
        scales: {
          x: {
            ticks: { color: '#475569', font: { size: 11 } },
            grid:  { color: 'rgba(255,255,255,0.04)' }
          },
          y: {
            ticks: { color: '#475569', font: { size: 11 } },
            grid:  { color: 'rgba(255,255,255,0.04)' },
            title: { display: true, text: 'PM2.5 µg/m³', color: '#475569', font: { size: 11 } }
          }
        }
      }
    });
  } catch(e) { console.error(e); }
}

async function loadHealthRisk() {
  try {
    const res  = await fetch(`${API}/health-risk?date=${getDate()}`);
    const data = await res.json();
    const grid = document.getElementById('risk-grid');
    grid.innerHTML = '';

    for (const [group, info] of Object.entries(data.risk_by_group)) {
      const card = document.createElement('div');
      card.className = 'risk-card';
      card.style.setProperty('--rc', info.color);
      card.innerHTML = `
        <div class="risk-group">${group}</div>
        <div class="risk-level">${info.level}</div>
        <div class="risk-bar-bg">
          <div class="risk-bar-fill" style="width:0%; background:${info.color}"></div>
        </div>
        <div class="risk-advice">${info.advice}</div>`;
      grid.appendChild(card);
      setTimeout(() => {
        card.querySelector('.risk-bar-fill').style.width = info.score + '%';
      }, 100);
    }
  } catch(e) { console.error(e); }
}

async function loadExplanation() {
  try {
    const res  = await fetch(`${API}/explain`);
    const data = await res.json();
    const box  = document.getElementById('shap-container');
    box.innerHTML = '';

    const maxVal = Math.max(...data.top_factors.map(f => Math.abs(f.shap_value)));

    for (const f of data.top_factors) {
      const pct   = (Math.abs(f.shap_value) / maxVal * 100).toFixed(1);
      const color = f.direction === 'increases' ? '#ef4444' : '#34d399';
      const arrow = f.direction === 'increases' ? '↑' : '↓';
      const row   = document.createElement('div');
      row.className = 'shap-row';
      row.innerHTML = `
        <div class="shap-label" title="${f.feature}">${f.feature}</div>
        <div class="shap-bar-bg">
          <div class="shap-bar-fill" style="width:0%; background:${color}"></div>
        </div>
        <div class="shap-val" style="color:${color}">${arrow}${Math.abs(f.shap_value).toFixed(2)}</div>`;
      box.appendChild(row);
      setTimeout(() => {
        row.querySelector('.shap-bar-fill').style.width = pct + '%';
      }, 100);
    }
  } catch(e) { console.error(e); }
}

function loadAll() {
  loadForecast();
  loadHealthRisk();
  loadExplanation();
}

loadAll();