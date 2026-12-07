/* Dashboard charts (Chart.js). Data is embedded by the server from the real dataset / PostgreSQL. */
(function () {
  "use strict";
  var dataEl = document.getElementById("dashboard-data");
  if (!dataEl) return;
  var data = JSON.parse(dataEl.textContent);

  if (typeof Chart === "undefined") {
    document.querySelectorAll("[data-chart-fallback]").forEach(function (el) {
      el.textContent = "Charts could not be loaded (Chart.js is fetched from a CDN, so an internet connection is needed).";
    });
    return;
  }

  var FOREST = "#244438", SAGE = "#A8B6A0", TERRACOTTA = "#B9795B", CHARCOAL = "#252722";
  Chart.defaults.font.family = '"DM Sans", system-ui, sans-serif';
  Chart.defaults.font.size = 13;
  Chart.defaults.color = CHARCOAL;
  var grid = { color: "rgba(37,39,34,0.08)" };

  function mount(id, config) {
    var el = document.getElementById(id);
    if (el) new Chart(el, config);
  }

  var stars = Object.keys(data.ratings || {}).sort();
  if (stars.length) {
    mount("chart-ratings", {
      type: "bar",
      data: { labels: stars.map(function (s) { return s + (s === "1" ? " star" : " stars"); }),
              datasets: [{ data: stars.map(function (s) { return data.ratings[s]; }), backgroundColor: FOREST, borderRadius: 6 }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
                 scales: { x: { grid: { display: false } }, y: { grid: grid, ticks: { callback: function (v) { return v >= 1e6 ? (v / 1e6) + "M" : v >= 1e3 ? (v / 1e3) + "k" : v; } } } } }
    });
  }

  if ((data.tags || []).length) {
    mount("chart-tags", {
      type: "bar",
      data: { labels: data.tags.map(function (t) { return t.tag; }),
              datasets: [{ data: data.tags.map(function (t) { return t.books; }), backgroundColor: SAGE, borderRadius: 4 }] },
      options: { indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false } },
                 scales: { x: { grid: grid }, y: { grid: { display: false } } } }
    });
  }

  if ((data.years || []).length) {
    mount("chart-years", {
      type: "line",
      data: { labels: data.years.map(function (y) { return y.label; }),
              datasets: [{ data: data.years.map(function (y) { return y.count; }), borderColor: TERRACOTTA, backgroundColor: "rgba(185,121,91,0.15)", fill: true, tension: 0.3, pointRadius: 4, pointBackgroundColor: TERRACOTTA }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
                 scales: { x: { grid: { display: false } }, y: { grid: grid, beginAtZero: true } } }
    });
  }
})();
