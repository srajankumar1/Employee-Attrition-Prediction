let globalResults = null;
let currentMetric = 'accuracy';
let samplingChartInstance = null;

document.addEventListener('DOMContentLoaded', () => {
  fetchResults();
  setupPredictorForm();
});

function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

  event.target.classList.add('active');
  document.getElementById(`tab-${tabId}`).classList.add('active');
}

async function fetchResults() {
  try {
    const res = await fetch('/api/results');
    globalResults = await res.json();

    populateSummaryBanner(globalResults.summary);
    populateChi2Table(globalResults.chi2_results);
    renderEDACharts(globalResults);
    renderChi2Chart(globalResults.chi2_results);
    renderSamplingChart('accuracy');
    populateSamplingTable(globalResults.strategies);
    populateHypothesisTables(globalResults.strategies['Stratified K-Fold (k=10)']);
  } catch (err) {
    console.error("Failed to load pipeline results:", err);
  }
}

function populateSummaryBanner(summary) {
  if (!summary) return;
  document.getElementById('stat-total-emp').innerText = summary.total_employees.toLocaleString();
  document.getElementById('stat-attr-rate').innerText = `${summary.attrition_rate_pct}%`;
}

function populateChi2Table(chi2Results) {
  const tbody = document.getElementById('chi2-table-body');
  if (!tbody || !chi2Results) return;

  tbody.innerHTML = '';
  chi2Results.forEach(r => {
    const tr = document.createElement('tr');
    const sigBadge = r.is_significant 
      ? `<span class="badge badge-success">Significant (p < 0.05)</span>`
      : `<span class="badge badge-danger">Not Significant</span>`;

    tr.innerHTML = `
      <td><strong>${r.feature}</strong></td>
      <td>${r.chi2_stat.toFixed(2)}</td>
      <td>${r.dof}</td>
      <td><code>${r.p_value_formatted}</code></td>
      <td><strong style="color: var(--accent-cyan);">${r.cramers_v.toFixed(3)}</strong></td>
      <td>${sigBadge}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderEDACharts(data) {
  // Class distribution pie
  const ctxClass = document.getElementById('chart-class-dist')?.getContext('2d');
  if (ctxClass && data.summary) {
    new Chart(ctxClass, {
      type: 'doughnut',
      data: {
        labels: ['No Attrition (Stayed)', 'Yes Attrition (Left)'],
        datasets: [{
          data: [data.summary.no_attrition_count, data.summary.attrition_count],
          backgroundColor: ['#10b981', '#f43f5e'],
          borderWidth: 0
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1', font: { family: 'Inter' } } }
        }
      }
    });
  }

  // OverTime Chart
  const ctxOT = document.getElementById('chart-overtime')?.getContext('2d');
  if (ctxOT) {
    new Chart(ctxOT, {
      type: 'bar',
      data: {
        labels: ['No OverTime', 'OverTime Required'],
        datasets: [
          { label: 'Stayed (No)', data: [944, 274], backgroundColor: '#10b981' },
          { label: 'Left (Yes)', data: [127, 125], backgroundColor: '#f43f5e' }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { ticks: { color: '#94a3b8' } }
        },
        plugins: { legend: { labels: { color: '#cbd5e1' } } }
      }
    });
  }

  // Department Chart
  const ctxDept = document.getElementById('chart-dept')?.getContext('2d');
  if (ctxDept) {
    new Chart(ctxDept, {
      type: 'bar',
      data: {
        labels: ['Research & Dev', 'Sales', 'Human Resources'],
        datasets: [
          { label: 'Stayed (No)', data: [828, 354, 51], backgroundColor: '#6366f1' },
          { label: 'Left (Yes)', data: [133, 92, 12], backgroundColor: '#f43f5e' }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { ticks: { color: '#94a3b8' } }
        },
        plugins: { legend: { labels: { color: '#cbd5e1' } } }
      }
    });
  }

  // Marital Status Chart
  const ctxMarital = document.getElementById('chart-marital')?.getContext('2d');
  if (ctxMarital) {
    new Chart(ctxMarital, {
      type: 'bar',
      data: {
        labels: ['Single', 'Married', 'Divorced'],
        datasets: [
          { label: 'Stayed (No)', data: [350, 589, 294], backgroundColor: '#8b5cf6' },
          { label: 'Left (Yes)', data: [120, 84, 33], backgroundColor: '#f43f5e' }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { ticks: { color: '#94a3b8' } }
        },
        plugins: { legend: { labels: { color: '#cbd5e1' } } }
      }
    });
  }
}

function renderChi2Chart(chi2Results) {
  const ctx = document.getElementById('chart-cramersv')?.getContext('2d');
  if (!ctx || !chi2Results) return;

  const top10 = chi2Results.slice(0, 8);
  const labels = top10.map(x => x.feature);
  const values = top10.map(x => x.cramers_v);

  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        label: "Cramér's V Effect Size",
        data: values,
        backgroundColor: '#06b6d4',
        borderRadius: 6
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: '#94a3b8' } },
        y: { ticks: { color: '#94a3b8' } }
      },
      plugins: { legend: { labels: { color: '#cbd5e1' } } }
    }
  });
}

function renderSamplingChart(metricKey) {
  currentMetric = metricKey;
  const ctx = document.getElementById('chart-sampling-models')?.getContext('2d');
  if (!ctx || !globalResults) return;

  if (samplingChartInstance) {
    samplingChartInstance.destroy();
  }

  const stratNames = Object.keys(globalResults.strategies);
  const models = ['Logistic Regression', 'Random Forest', 'XGBoost', 'SVM'];
  const colors = ['#6366f1', '#10b981', '#f59e0b', '#f43f5e'];

  const datasets = models.map((m, idx) => {
    const dataVals = stratNames.map(s => {
      const mObj = globalResults.strategies[s].models.find(x => x.model_name === m);
      if (metricKey === 'accuracy') return (mObj.mean_accuracy * 100).toFixed(2);
      if (metricKey === 'f1') return (mObj.mean_f1 * 100).toFixed(2);
      if (metricKey === 'roc') return (mObj.mean_roc * 100).toFixed(2);
      return 0;
    });

    return {
      label: m,
      data: dataVals,
      backgroundColor: colors[idx],
      borderRadius: 6
    };
  });

  samplingChartInstance = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: stratNames,
      datasets: datasets
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: '#94a3b8' } },
        y: { ticks: { color: '#94a3b8' }, min: 40, max: 100 }
      },
      plugins: { legend: { labels: { color: '#cbd5e1' } } }
    }
  });
}

function populateSamplingTable(strategies) {
  const tbody = document.getElementById('sampling-table-body');
  if (!tbody || !strategies) return;

  tbody.innerHTML = '';
  Object.keys(strategies).forEach(strat => {
    strategies[strat].models.forEach(m => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><span class="badge badge-info">${strat}</span></td>
        <td><strong>${m.model_name}</strong></td>
        <td>${(m.mean_accuracy * 100).toFixed(2)}% (± ${(m.std_accuracy * 100).toFixed(2)}%)</td>
        <td>${(m.mean_f1 * 100).toFixed(2)}%</td>
        <td><strong style="color: var(--accent-emerald);">${(m.mean_roc * 100).toFixed(2)}%</strong></td>
      `;
      tbody.appendChild(tr);
    });
  });
}

function populateHypothesisTables(stratData) {
  if (!stratData) return;

  // Shapiro-Wilk Table
  const shapiroTbody = document.getElementById('shapiro-table-body');
  if (shapiroTbody) {
    shapiroTbody.innerHTML = '';
    stratData.shapiro_wilk.forEach(s => {
      const tr = document.createElement('tr');
      const normBadge = s.is_normal 
        ? `<span class="badge badge-success">Passed Normality (p > 0.05)</span>`
        : `<span class="badge badge-warning">Non-Normal</span>`;

      tr.innerHTML = `
        <td><strong>${s.model_name}</strong></td>
        <td>${s.w_stat.toFixed(4)}</td>
        <td><code>${s.p_value.toFixed(4)}</code></td>
        <td>${normBadge}</td>
        <td style="font-size: 0.85rem; color: var(--text-muted);">${s.interpretation}</td>
      `;
      shapiroTbody.appendChild(tr);
    });
  }

  // Paired t-Test Table
  const ttestTbody = document.getElementById('ttest-table-body');
  if (ttestTbody) {
    ttestTbody.innerHTML = '';
    stratData.paired_ttests.forEach(t => {
      const tr = document.createElement('tr');
      const sigBadge = t.is_significant 
        ? `<span class="badge badge-success">Reject H₀ (Significant)</span>`
        : `<span class="badge badge-info">Accept H₀ (Not Significant)</span>`;

      tr.innerHTML = `
        <td><strong>${t.comparison}</strong></td>
        <td>${(t.mean_diff * 100).toFixed(2)}%</td>
        <td>${t.t_stat.toFixed(4)}</td>
        <td><code>${t.p_value.toFixed(4)}</code></td>
        <td>${sigBadge}</td>
      `;
      ttestTbody.appendChild(tr);
    });
  }
}

function setupPredictorForm() {
  const form = document.getElementById('predictor-form');
  if (!form) return;

  form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const formData = {
      Age: parseFloat(document.getElementById('pred-Age').value),
      OverTime: document.getElementById('pred-OverTime').value,
      MaritalStatus: document.getElementById('pred-MaritalStatus').value,
      Department: document.getElementById('pred-Department').value,
      JobRole: document.getElementById('pred-JobRole').value,
      MonthlyIncome: parseFloat(document.getElementById('pred-MonthlyIncome').value),
      StockOptionLevel: parseInt(document.getElementById('pred-StockOptionLevel').value),
      WorkLifeBalance: parseInt(document.getElementById('pred-WorkLifeBalance').value),
      YearsAtCompany: parseFloat(document.getElementById('pred-YearsAtCompany').value)
    };

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData)
      });

      const res = await response.json();

      // Render Score
      const scoreElem = document.getElementById('result-score');
      scoreElem.innerText = `${res.probability_percent}%`;
      scoreElem.style.color = res.risk_color;

      const badgeContainer = document.getElementById('result-badge-container');
      badgeContainer.innerHTML = `<span class="badge" style="background: ${res.risk_color}22; color: ${res.risk_color}; border: 1px solid ${res.risk_color}; font-size: 1.1rem; padding: 8px 20px;">${res.risk_level} Risk Level</span>`;

      // Render Drivers
      const driversContainer = document.getElementById('result-drivers');
      driversContainer.innerHTML = '';
      res.risk_drivers.forEach(d => {
        const item = document.createElement('div');
        item.style.cssText = 'background: rgba(255,255,255,0.03); padding: 10px 14px; border-radius: 8px; font-size: 0.88rem; display: flex; justify-content: space-between;';
        item.innerHTML = `<span>• ${d.factor}</span> <strong style="color: ${res.risk_color};">${d.impact}</strong>`;
        driversContainer.appendChild(item);
      });

      // Render Recommendations
      const recContainer = document.getElementById('result-recommendations');
      recContainer.innerHTML = '';
      res.recommendations.forEach(r => {
        const item = document.createElement('div');
        item.style.cssText = 'background: rgba(16, 185, 129, 0.05); padding: 10px 14px; border-radius: 8px; font-size: 0.88rem; border-left: 3px solid #10b981;';
        item.innerText = r;
        recContainer.appendChild(item);
      });

    } catch (err) {
      console.error("Prediction failed:", err);
    }
  });
}
