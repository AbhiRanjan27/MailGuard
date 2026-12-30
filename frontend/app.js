(() => {
  "use strict";

  const STORAGE_HISTORY = "mailguard_scan_history_v1";
  const STORAGE_THEME = "mailguard_theme_mode_v1";
  const STORAGE_MODEL = "mailguard_default_model_v1";
  const STORAGE_NAME = "mailguard_display_name_v1";
  const PAGE_SIZE = 8;

  const FEATURE_LABELS = {
    header: {
      sender_domain_mismatch: "Sender / Return-Path Mismatch",
      reply_to_mismatch: "Reply-To Address Mismatch",
      received_hops_count: "Received Mail Server Hops",
      has_auth_results: "Authentication-Results Present",
      spf_result: "SPF Validation (-1 / 0 / 1)",
      dkim_result: "DKIM Verification (-1 / 0 / 1)",
      has_message_id: "Message-ID Header Present",
      has_x_mailer: "X-Mailer / User-Agent Present",
    },
    url: {
      url_count: "Total URL Count",
      unique_domain_count: "Unique Domains Referenced",
      ip_url_count: "IP-Based URLs",
      suspicious_tld_count: "Suspicious TLDs (.tk/.ml/.ga/.xyz…)",
      avg_url_length: "Average URL Length",
      at_symbol_url_count: "URLs Containing '@'",
      excessive_subdomain_url_count: "URLs With >3 Subdomains",
      https_to_http_ratio: "HTTPS-to-HTTP Ratio",
    },
    domain: {
      sender_domain_length: "Sender Domain Length",
      sender_domain_dot_count: "Dots in Sender Domain",
      sender_domain_has_digits: "Numeric Chars in Sender Domain",
      sender_domain_suspicious_kw_count: "Suspicious Keywords in Domain",
      is_known_email_provider: "Well-Known Email Provider",
    },
  };

  const SAMPLE_PHISH = {
    from: "Security Alert <alert@paypa1-verify-secure.com>",
    subject: "Urgent Account Verification Required",
    raw: `From: Security Alert <alert@paypa1-verify-secure.com>
Sender: bounce@evil-mailer.xyz
Return-Path: <bounce@evil-mailer.xyz>
Reply-To: support@attacker-reply.tk
Received: from relay1.bad.example (relay1.bad.example [1.2.3.4]) by mx.company.example
Received: from relay2.bad.example (relay2.bad.example [5.6.7.8]) by relay1.bad.example
Authentication-Results: mx.company.example; spf=fail smtp.mailfrom=evil-mailer.xyz; dkim=fail header.d=paypa1-verify-secure.com
X-Mailer: BulkPhishMailer 2.1
Subject: Urgent Account Verification Required

Dear Customer,
Your account has been suspended due to unusual login activity.
Verify your password immediately at http://192.168.10.20/login or http://a.b.c.d.evil.tk/confirm to prevent permanent closure.`,
  };

  const SAMPLE_SAFE = {
    from: "Alex Smith <alex.smith@gmail.com>",
    subject: "Friday Meeting Notes",
    raw: `From: Alex Smith <alex.smith@gmail.com>
Reply-To: alex.smith@gmail.com
Return-Path: <alex.smith@gmail.com>
Received: from mail-sor.google.com by mx.company.example
Authentication-Results: mx.company.example; spf=pass smtp.mailfrom=gmail.com; dkim=pass header.d=gmail.com
Message-ID: <meeting-20261230@mail.gmail.com>
X-Mailer: Gmail Web
Subject: Friday Meeting Notes

Hi team,
Attached are the notes from Friday's sync. The updated schedule is available at https://docs.google.com/document/d/12345.
Let me know if you have any edits before Wednesday.

Best,
Alex`,
  };

  // App state
  let history = loadJSON(STORAGE_HISTORY, []);
  let currentScan = history[0] || null;
  let healthData = null;
  let activeView = "overview";
  let scannerTab = "manual";
  let selectedFile = null;
  let historyPage = 1;
  let searchQuery = "";
  let toastTimer = null;

  // Helpers
  const $ = (id) => document.getElementById(id);

  function loadJSON(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (_) {
      return fallback;
    }
  }

  function saveJSON(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch (_) {}
  }

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  function showToast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.add("hidden"), 2600);
  }

  function timeAgo(iso) {
    const diff = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 1000));
    if (diff < 60) return "just now";
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
    return `${Math.floor(diff / 86400)}d ago`;
  }

  function formatDate(iso) {
    try {
      return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    } catch (_) {
      return iso;
    }
  }

  // Exact percentage-based classification rules:
  //   < 40%       -> Legitimate (green)
  //   40% - 60%   -> Suspicious (amber)
  //   > 60%       -> Phishing   (red)
  function getUiClass(entry) {
    const pct = Number(entry.phishing_percentage ?? entry.phishing_pct);
    if (Number.isFinite(pct)) {
      if (pct > 60) return "phishing";
      if (pct >= 40) return "suspicious";
      return "safe";
    }
    const c = String(entry.classification || entry.verdict || "").toUpperCase();
    if (c === "PHISHING") return "phishing";
    if (c === "SUSPICIOUS") return "suspicious";
    return "safe";
  }

  function getRiskLevel(entry) {
    const cls = getUiClass(entry);
    if (cls === "phishing") return { label: "Phishing", pill: "pill-red" };
    if (cls === "suspicious") return { label: "Suspicious", pill: "pill-amber" };
    return { label: "Legitimate", pill: "pill-green" };
  }

  // =========================================
  // THEME (dark / light / system)
  // =========================================
  function getThemePref() {
    try { return localStorage.getItem(STORAGE_THEME) || "system"; } catch (_) { return "system"; }
  }

  function resolveTheme(pref) {
    if (pref === "light" || pref === "dark") return pref;
    const prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
    return prefersLight ? "light" : "dark";
  }

  function applyTheme(pref) {
    try { localStorage.setItem(STORAGE_THEME, pref); } catch (_) {}
    const resolved = resolveTheme(pref);
    document.documentElement.setAttribute("data-theme", resolved);
    $("theme-icon-moon").classList.toggle("hidden", resolved === "light");
    $("theme-icon-sun").classList.toggle("hidden", resolved === "dark");
    $("set-theme-dark").classList.toggle("active", pref === "dark");
    $("set-theme-light").classList.toggle("active", pref === "light");
    $("set-theme-system").classList.toggle("active", pref === "system");
  }

  applyTheme(getThemePref());
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => {
      if (getThemePref() === "system") applyTheme("system");
    });
  }

  $("theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });
  $("set-theme-dark").addEventListener("click", () => applyTheme("dark"));
  $("set-theme-light").addEventListener("click", () => applyTheme("light"));
  $("set-theme-system").addEventListener("click", () => applyTheme("system"));

  // Display name
  function applyDisplayName(name) {
    const clean = (name || "Abhishek Ranjan").trim() || "Abhishek Ranjan";
    try { localStorage.setItem(STORAGE_NAME, clean); } catch (_) {}
    $("profile-name").textContent = clean;
    const first = clean.split(/\s+/)[0];
    $("welcome-heading").textContent = `Welcome back, ${first}!`;
    const initials = clean.split(/\s+/).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
    $("profile-initials").textContent = initials || "AR";
    $("set-display-name").value = clean;
  }
  applyDisplayName((() => { try { return localStorage.getItem(STORAGE_NAME); } catch (_) { return ""; } })());
  $("set-display-name").addEventListener("input", (e) => applyDisplayName(e.target.value));

  // Default model
  function applyDefaultModel(mode) {
    const valid = ["super_ensemble", "extended21", "keras_soft_voting", "bert", "roberta"];
    const m = valid.includes(mode) ? mode : "super_ensemble";
    try { localStorage.setItem(STORAGE_MODEL, m); } catch (_) {}
    $("model-select").value = m;
    $("set-default-model").value = m;
    updateModeSummary();
  }

  function updateModeSummary() {
    const mode = $("model-select").value;
    const info = healthData && healthData.modes && healthData.modes[mode];
    if (info) {
      $("mode-summary").textContent = `${info.summary} · Threshold: ${healthData.threshold.toFixed(2)} · Test Acc: ${info.test_acc.toFixed(2)}%`;
    }
  }

  applyDefaultModel((() => { try { return localStorage.getItem(STORAGE_MODEL); } catch (_) { return "super_ensemble"; } })());
  $("model-select").addEventListener("change", updateModeSummary);
  $("set-default-model").addEventListener("change", (e) => {
    applyDefaultModel(e.target.value);
    showToast("Default model updated");
  });

  // =========================================
  // NAVIGATION & MOBILE DRAWER
  // =========================================
  function closeSidebar() {
    $("sidebar").classList.remove("open");
    $("sidebar-backdrop").classList.add("hidden");
  }

  function showView(name) {
    activeView = name;
    document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
    const target = $(`view-${name}`);
    if (target) target.classList.add("active");

    const navKey = (name === "results" || name === "forensics") ? "scanner" : name;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === navKey);
    });

    closeSidebar();
    if (name === "overview") renderOverview();
    if (name === "history") renderHistory();
    if (name === "analytics") renderAnalytics();
    if (name === "reports") renderReports();
    if (name === "results" && currentScan) renderResults(currentScan);
    if (name === "forensics" && currentScan) renderForensics(currentScan);
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  document.querySelectorAll("[data-view]").forEach((el) => {
    el.addEventListener("click", () => showView(el.dataset.view));
  });
  $("menu-toggle").addEventListener("click", () => {
    $("sidebar").classList.add("open");
    $("sidebar-backdrop").classList.remove("hidden");
  });
  $("sidebar-close").addEventListener("click", closeSidebar);
  $("sidebar-backdrop").addEventListener("click", closeSidebar);

  $("back-to-scanner").addEventListener("click", () => showView("scanner"));
  $("open-forensics-btn").addEventListener("click", () => {
    if (currentScan) showView("forensics");
  });
  $("back-to-results").addEventListener("click", () => showView("results"));

  // Global search (Ctrl+K)
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      $("global-search").focus();
    }
    if (e.key === "Escape") {
      $("notif-popover").classList.add("hidden");
      closeSidebar();
    }
  });

  $("global-search").addEventListener("input", (e) => {
    searchQuery = e.target.value.trim().toLowerCase();
    historyPage = 1;
    if (activeView !== "history" && searchQuery.length > 0) {
      showView("history");
    } else if (activeView === "history") {
      renderHistory();
    }
  });

  // Notifications popover
  $("notif-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    const pop = $("notif-popover");
    const open = pop.classList.contains("hidden");
    pop.classList.toggle("hidden", !open);
    $("notif-btn").setAttribute("aria-expanded", String(open));
  });
  $("notif-view-all").addEventListener("click", () => {
    $("notif-popover").classList.add("hidden");
    showView("history");
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".notif-wrap")) $("notif-popover").classList.add("hidden");
  });

  // =========================================
  // SVG CHARTS (No external CDNs, crisp light/dark)
  // =========================================
  function sparklineSVG(values, color) {
    const data = values.length >= 2 ? values : [0, 0, 0, 0, 0, 0];
    const w = 90, h = 34, pad = 3;
    const max = Math.max(...data, 1);
    const step = (w - pad * 2) / Math.max(data.length - 1, 1);
    const pts = data.map((v, i) => [pad + i * step, h - pad - ((v / max) * (h - pad * 2))]);
    const line = pts.map((p) => p.join(",")).join(" ");
    const area = `${pad},${h - pad} ${line} ${pts[pts.length - 1][0]},${h - pad}`;
    return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
      <polygon points="${area}" fill="${color}" opacity="0.14"/>
      <polyline points="${line}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;
  }

  function donutSVG(segments, centerTop, centerSub) {
    const r = 52, cx = 74, cy = 74, stroke = 16;
    const circ = 2 * Math.PI * r;
    const total = segments.reduce((a, s) => a + s.value, 0);
    if (total <= 0) {
      return `<svg viewBox="0 0 148 148" width="148" height="148">
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--bar-track)" stroke-width="${stroke}"/>
        <text x="${cx}" y="${cy - 2}" text-anchor="middle" fill="var(--text)" font-size="18" font-weight="700">0%</text>
        <text x="${cx}" y="${cy + 15}" text-anchor="middle" fill="var(--text-muted)" font-size="11">No scans</text>
      </svg>`;
    }
    let offset = 0;
    const arcs = segments.filter((s) => s.value > 0).map((s) => {
      const len = (s.value / total) * circ;
      const el = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${s.color}" stroke-width="${stroke}"
        stroke-dasharray="${len} ${circ - len}" stroke-dashoffset="${-offset}" transform="rotate(-90 ${cx} ${cy})"/>`;
      offset += len;
      return el;
    }).join("");
    return `<svg viewBox="0 0 148 148" width="148" height="148">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--bar-track)" stroke-width="${stroke}"/>
      ${arcs}
      <text x="${cx}" y="${cy - 2}" text-anchor="middle" fill="var(--text)" font-size="19" font-weight="700">${escapeHtml(centerTop)}</text>
      <text x="${cx}" y="${cy + 15}" text-anchor="middle" fill="var(--text-muted)" font-size="11">${escapeHtml(centerSub)}</text>
    </svg>`;
  }

  function gaugeSVG(pct) {
    const r = 36, cx = 46, cy = 46, stroke = 8;
    const circ = 2 * Math.PI * r;
    const clamped = Math.max(0, Math.min(100, pct));
    const len = (clamped / 100) * circ;
    const color = clamped > 60 ? "var(--red)" : (clamped >= 40 ? "var(--amber)" : "var(--green)");
    return `<svg viewBox="0 0 92 92" width="92" height="92">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--bar-track)" stroke-width="${stroke}"/>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="${stroke}" stroke-linecap="round"
        stroke-dasharray="${len} ${circ - len}" transform="rotate(-90 ${cx} ${cy})"/>
      <text x="${cx}" y="${cy + 2}" text-anchor="middle" fill="var(--text)" font-size="16" font-weight="700">${clamped.toFixed(0)}%</text>
      <text x="${cx}" y="${cy + 14}" text-anchor="middle" fill="var(--text-muted)" font-size="8.5">PHISHING</text>
    </svg>`;
  }

  function activityChartSVG(entries) {
    const days = [];
    for (let i = 6; i >= 0; i--) {
      const d = new Date();
      d.setHours(0, 0, 0, 0);
      d.setDate(d.getDate() - i);
      days.push({
        key: d.toISOString().slice(0, 10),
        label: d.toLocaleDateString(undefined, { weekday: "short" }),
        safe: 0,
        threats: 0,
      });
    }
    const byKey = Object.fromEntries(days.map((d) => [d.key, d]));
    entries.forEach((e) => {
      const k = (e.timestamp || "").slice(0, 10);
      if (byKey[k]) {
        if (getUiClass(e) === "safe") byKey[k].safe += 1;
        else byKey[k].threats += 1;
      }
    });

    const w = 420, h = 170, padL = 28, padR = 12, padT = 12, padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const maxVal = Math.max(4, ...days.map((d) => Math.max(d.safe, d.threats)));
    const xAt = (i) => padL + (i / (days.length - 1)) * plotW;
    const yAt = (v) => padT + plotH - (v / maxVal) * plotH;

    const gridLines = [0, 0.5, 1].map((t) => {
      const y = padT + plotH * (1 - t);
      const val = Math.round(maxVal * t);
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="var(--grid-line)" stroke-width="1"/>
        <text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10">${val}</text>`;
    }).join("");

    const labels = days.map((d, i) =>
      `<text x="${xAt(i)}" y="${h - 6}" text-anchor="middle" fill="var(--text-muted)" font-size="10">${d.label}</text>`
    ).join("");

    const safePts = days.map((d, i) => `${xAt(i)},${yAt(d.safe)}`).join(" ");
    const threatPts = days.map((d, i) => `${xAt(i)},${yAt(d.threats)}`).join(" ");
    const safeDots = days.map((d, i) => `<circle cx="${xAt(i)}" cy="${yAt(d.safe)}" r="3.2" fill="var(--green)"/>`).join("");
    const threatDots = days.map((d, i) => `<circle cx="${xAt(i)}" cy="${yAt(d.threats)}" r="3.2" fill="var(--red)"/>`).join("");

    return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      ${gridLines}
      <polyline points="${safePts}" fill="none" stroke="var(--green)" stroke-width="2.2" stroke-linejoin="round"/>
      <polyline points="${threatPts}" fill="none" stroke="var(--red)" stroke-width="2.2" stroke-linejoin="round"/>
      ${safeDots}
      ${threatDots}
      ${labels}
    </svg>`;
  }

  function renderSparkSeries(predicate) {
    const counts = Array(7).fill(0);
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    history.forEach((e) => {
      const d = new Date(e.timestamp);
      d.setHours(0, 0, 0, 0);
      const diff = Math.round((today - d) / 86400000);
      if (diff >= 0 && diff < 7 && predicate(e)) counts[6 - diff] += 1;
    });
    return counts;
  }

  // =========================================
  // RENDERERS
  // =========================================
  function renderBadges() {
    const badge = $("nav-history-count");
    badge.textContent = String(history.length);
    badge.classList.toggle("hidden", history.length === 0);

    const alertCount = history.filter((e) => getUiClass(e) !== "safe").length;
    const notifDot = $("notif-dot");
    notifDot.textContent = alertCount > 9 ? "9+" : String(alertCount);
    notifDot.classList.toggle("hidden", alertCount === 0);

    const recentAlerts = history.filter((e) => getUiClass(e) !== "safe").slice(0, 5);
    const listEl = $("notif-list");
    if (recentAlerts.length === 0) {
      listEl.innerHTML = `<div class="empty-state">No threat alerts yet. Run a scan to populate alerts.</div>`;
    } else {
      listEl.innerHTML = recentAlerts.map((e) => {
        const cls = getUiClass(e);
        return `<div class="alert-item" data-open-id="${escapeHtml(e.id)}">
          <div class="alert-icon ${cls === "phishing" ? "phish" : "susp"}">${cls === "phishing" ? "!" : "?"}</div>
          <div class="alert-text">
            <div class="alert-subject">${escapeHtml(e.subject || e.sender || "Suspicious email")}</div>
            <div class="alert-time">${escapeHtml(cls.toUpperCase())} · ${timeAgo(e.timestamp)}</div>
          </div>
        </div>`;
      }).join("");
      listEl.querySelectorAll("[data-open-id]").forEach((el) => {
        el.addEventListener("click", () => {
          $("notif-popover").classList.add("hidden");
          openScanById(el.dataset.openId);
        });
      });
    }
  }

  function renderOverview() {
    renderBadges();
    const total = history.length;
    const safe = history.filter((e) => getUiClass(e) === "safe").length;
    const phish = history.filter((e) => getUiClass(e) === "phishing").length;
    const susp = history.filter((e) => getUiClass(e) === "suspicious").length;
    const pct = (n) => (total ? `${((n / total) * 100).toFixed(1)}%` : "0%");

    $("kpi-total").textContent = total.toLocaleString();
    $("kpi-total-sub").textContent = total ? "Saved locally" : "Run a scan";
    $("kpi-safe").textContent = safe.toLocaleString();
    $("kpi-safe-pct").textContent = pct(safe);
    $("kpi-phish").textContent = phish.toLocaleString();
    $("kpi-phish-pct").textContent = pct(phish);
    $("kpi-susp").textContent = susp.toLocaleString();
    $("kpi-susp-pct").textContent = pct(susp);

    $("spark-total").innerHTML = sparklineSVG(renderSparkSeries(() => true), "var(--blue-accent)");
    $("spark-safe").innerHTML = sparklineSVG(renderSparkSeries((e) => getUiClass(e) === "safe"), "var(--green)");
    $("spark-phish").innerHTML = sparklineSVG(renderSparkSeries((e) => getUiClass(e) === "phishing"), "var(--red)");
    $("spark-susp").innerHTML = sparklineSVG(renderSparkSeries((e) => getUiClass(e) === "suspicious"), "var(--amber)");

    const threatPct = total ? `${(((phish + susp) / total) * 100).toFixed(1)}%` : "0%";
    $("overview-donut").innerHTML = donutSVG([
      { value: safe, color: "var(--green)" },
      { value: phish, color: "var(--red)" },
      { value: susp, color: "var(--amber)" },
    ], threatPct, "Threats");

    $("overview-donut-legend").innerHTML = [
      ["dot-green", "Legitimate", pct(safe)],
      ["dot-red", "Phishing", pct(phish)],
      ["dot-amber", "Suspicious", pct(susp)],
    ].map(([d, label, val]) => `
      <div class="legend-row">
        <span class="legend-left"><i class="dot ${d}"></i>${label}</span>
        <span class="legend-val">${val}</span>
      </div>
    `).join("");

    $("overview-activity").innerHTML = activityChartSVG(history);

    const alertsBox = $("overview-alerts");
    const alerts = history.slice(0, 4);
    if (alerts.length === 0) {
      alertsBox.innerHTML = `<div class="empty-state">No scans recorded yet.<br/>Open <strong>Email Scanner</strong> to run your first real ML detection.</div>`;
    } else {
      alertsBox.innerHTML = alerts.map((e) => {
        const cls = getUiClass(e);
        const iconCls = cls === "phishing" ? "phish" : (cls === "suspicious" ? "susp" : "safe");
        const sym = cls === "phishing" ? "▲" : (cls === "suspicious" ? "!" : "✓");
        return `<div class="alert-item" data-open-id="${escapeHtml(e.id)}">
          <div class="alert-icon ${iconCls}">${sym}</div>
          <div class="alert-text">
            <div class="alert-subject">${escapeHtml(e.subject || e.sender || "Scanned email")}</div>
            <div class="alert-time">${escapeHtml(e.verdict)} (${e.phishing_pct.toFixed(1)}%) · ${timeAgo(e.timestamp)}</div>
          </div>
        </div>`;
      }).join("");
      alertsBox.querySelectorAll("[data-open-id]").forEach((el) => {
        el.addEventListener("click", () => openScanById(el.dataset.openId));
      });
    }
  }

  function renderFeatureRows(tbodyId, labels, values) {
    $(tbodyId).innerHTML = Object.entries(labels).map(([key, label]) => {
      const val = values[key];
      let text = String(val);
      let cls = "";
      if (key === "spf_result" || key === "dkim_result") {
        if (val === 1) { text = "1 (PASS)"; cls = "val-good"; }
        else if (val === -1) { text = "-1 (FAIL)"; cls = "val-bad"; }
        else { text = "0 (NONE)"; cls = "muted"; }
      } else if ([
        "sender_domain_mismatch", "reply_to_mismatch", "has_auth_results",
        "has_message_id", "has_x_mailer", "sender_domain_has_digits", "is_known_email_provider",
      ].includes(key)) {
        const bad = ["sender_domain_mismatch", "reply_to_mismatch", "sender_domain_has_digits"].includes(key);
        text = val === 1 ? "1 (Yes)" : "0 (No)";
        cls = val === 1 ? (bad ? "val-bad" : (key === "is_known_email_provider" ? "val-good" : "")) : "muted";
      } else if (["ip_url_count", "suspicious_tld_count", "at_symbol_url_count", "excessive_subdomain_url_count", "sender_domain_suspicious_kw_count"].includes(key)) {
        cls = val > 0 ? "val-bad" : "muted";
      } else if (typeof val === "number" && !Number.isInteger(val)) {
        text = val.toFixed(2);
      } else if (val === 0) {
        cls = "muted";
      }
      return `<tr><td>${escapeHtml(label)}</td><td class="num ${cls}">${escapeHtml(text)}</td></tr>`;
    }).join("");
  }

  function renderResults(data) {
    const cls = getUiClass(data);
    const vc = $("verdict-card");
    vc.className = `verdict-card is-${cls}`;

    const iconMap = {
      phishing: `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><path d="M12 9v4M12 17h.01"/></svg>`,
      suspicious: `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/></svg>`,
      safe: `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L4 5v6c0 5 3.4 9.7 8 11 4.6-1.3 8-6 8-11V5l-8-3z"/><path d="M9 12l2 2 4-4"/></svg>`,
    };
    $("verdict-icon").innerHTML = iconMap[cls];
    $("verdict-heading").textContent = cls === "phishing"
      ? "Phishing Email Detected"
      : (cls === "suspicious" ? "Suspicious Email Detected" : "Legitimate Email Detected");
    $("verdict-sub").textContent = cls === "phishing"
      ? `Phishing probability (${data.phishing_pct.toFixed(2)}%) exceeds 60% — classified as PHISHING by ${data.mode_info.label}.`
      : (cls === "suspicious"
        ? `Phishing probability (${data.phishing_pct.toFixed(2)}%) is within 40%–60% — classified as SUSPICIOUS. Verify manually.`
        : `Phishing probability (${data.phishing_pct.toFixed(2)}%) is below 40% — classified as LEGITIMATE by ${data.mode_info.label}.`);

    const hb = $("verdict-header-badge");
    hb.textContent = data.metadata.had_rfc_headers ? "RFC 5322 Headers Parsed" : "Plain Text Mode";
    hb.className = `pill ${data.metadata.had_rfc_headers ? "pill-green" : "pill-amber"}`;

    $("risk-gauge").innerHTML = gaugeSVG(data.phishing_pct);

    // Sender analysis
    const md = data.metadata;
    $("res-sender-addr").textContent = md.from_address || (data.sender || "No sender header detected");
    const statusPill = $("sender-status-pill");
    if (data.features.header.sender_domain_mismatch || data.features.header.reply_to_mismatch || data.features.domain.sender_domain_suspicious_kw_count > 0) {
      statusPill.textContent = "Suspicious";
      statusPill.className = "pill pill-red";
      $("res-domain-status").textContent = "Domain mismatch or suspicious keywords detected in sender headers.";
    } else if (md.from_domain) {
      statusPill.textContent = data.features.domain.is_known_email_provider ? "Known Provider" : "Parsed";
      statusPill.className = "pill pill-green";
      $("res-domain-status").textContent = `Sender domain: ${md.from_domain} (${data.features.domain.sender_domain_length} chars)`;
    } else {
      statusPill.textContent = "N/A";
      statusPill.className = "pill";
      $("res-domain-status").textContent = "Include From / Reply-To headers or upload a raw .eml file for full sender inspection.";
    }

    const spf = data.features.header.spf_result;
    const dkim = data.features.header.dkim_result;
    const spfEl = $("res-spf-pill");
    spfEl.textContent = spf === 1 ? "SPF: PASS" : (spf === -1 ? "SPF: FAIL" : "SPF: N/A");
    spfEl.className = `auth-pill ${spf === 1 ? "auth-pass" : (spf === -1 ? "auth-fail" : "")}`;
    const dkimEl = $("res-dkim-pill");
    dkimEl.textContent = dkim === 1 ? "DKIM: PASS" : (dkim === -1 ? "DKIM: FAIL" : "DKIM: N/A");
    dkimEl.className = `auth-pill ${dkim === 1 ? "auth-pass" : (dkim === -1 ? "auth-fail" : "")}`;
    const authEl = $("res-auth-pill");
    authEl.textContent = data.features.header.has_auth_results ? "Auth-Results: YES" : "Auth-Results: NO";
    authEl.className = `auth-pill ${data.features.header.has_auth_results ? "auth-pass" : ""}`;

    // Key indicators
    const flags = data.risk_flags || [];
    $("res-flag-count").textContent = `${flags.length} ${flags.length === 1 ? "flag" : "flags"}`;
    $("res-flag-count").className = `pill ${flags.length ? "pill-red" : "pill-green"}`;
    $("res-indicators").innerHTML = flags.length
      ? `<ul class="indicator-list">${flags.map((f) => `<li class="indicator-item"><span class="indicator-dot"></span><span>${escapeHtml(f)}</span></li>`).join("")}</ul>`
      : `<div class="indicator-ok">No header, URL, or sender-domain risk flags triggered.</div>`;

    // Recommendation
    const recCard = document.querySelector(".recommendation-card");
    recCard.classList.toggle("safe", cls === "safe");
    $("res-recommendation").textContent = cls === "phishing"
      ? "Do not click any links, download attachments, or enter credentials. Report and delete this email immediately."
      : (cls === "suspicious"
        ? "Verify the sender via a separate trusted channel before opening links or replying to this email."
        : "No immediate threats were detected, though you should still exercise normal caution with unexpected requests.");

    // Group bars
    const groupRows = [
      ["Super-Ensemble (7)", data.groups.super_ensemble],
      ["Extended 21-Feat CNN+BiLSTM", data.groups.extended21],
      ["Keras Soft Voting (5)", data.groups.keras_soft_voting],
      ["BERT (bert-base-uncased)", data.groups.bert],
      ["RoBERTa (roberta-base)", data.groups.roberta],
    ];
    $("res-group-bars").innerHTML = groupRows.filter((r) => r[1] !== null && r[1] !== undefined).map(([label, pct]) => {
      const fillCls = pct > 60 ? "danger" : (pct >= 40 ? "amber" : "");
      return `<div class="bar-row">
        <div class="bar-label">${escapeHtml(label)}</div>
        <div class="bar-track"><div class="bar-fill ${fillCls}" style="width:${Math.max(0, Math.min(100, pct))}%"></div></div>
        <div class="bar-pct">${pct.toFixed(2)}%</div>
      </div>`;
    }).join("");

    $("res-votes-pill").textContent = `${data.phishing_votes} / ${data.total_models} phishing votes`;
    $("res-mode-pill").textContent = data.mode_info.label;
    const verdictLabel = cls === "phishing" ? "PHISHING" : (cls === "suspicious" ? "SUSPICIOUS" : "LEGITIMATE");
    $("res-ml-verdict").textContent = verdictLabel;
    $("res-ml-verdict").className = cls === "phishing" ? "text-red" : (cls === "suspicious" ? "text-amber" : "text-green");
    $("res-phish-pct").textContent = `${data.phishing_pct.toFixed(2)}%`;
    $("res-safe-pct").textContent = `${data.safe_pct.toFixed(2)}%`;
    $("res-threshold").textContent = "<40 / 40-60 / >60";
    $("res-url-count").textContent = String(md.url_count);

    // Breakdown table
    $("res-breakdown-body").innerHTML = data.breakdown.map((row) => {
      const rc = row.phishing_pct > 60 ? { label: "PHISHING", pill: "pill-red" }
        : (row.phishing_pct >= 40 ? { label: "SUSPICIOUS", pill: "pill-amber" } : { label: "LEGITIMATE", pill: "pill-green" });
      return `
      <tr>
        <td><strong>${escapeHtml(row.model)}</strong></td>
        <td class="mono muted">${escapeHtml(row.family)}</td>
        <td class="muted">${escapeHtml(row.features)}</td>
        <td class="num">${row.phishing_pct.toFixed(2)}%</td>
        <td class="num">${row.safe_pct.toFixed(2)}%</td>
        <td><span class="pill ${rc.pill}">${rc.label}</span></td>
      </tr>
    `;
    }).join("");
  }

  function renderForensics(data) {
    const md = data.metadata;
    const f = data.features;
    const badge = $("forensics-header-badge");
    badge.textContent = md.had_rfc_headers ? "RFC 5322 Headers Parsed" : "Plain Text Mode";
    badge.className = `pill ${md.had_rfc_headers ? "pill-green" : "pill-amber"}`;

    $("forensics-headers").innerHTML = [
      ["From", md.from_address || "N/A"],
      ["Reply-To", md.reply_to_address || "N/A"],
      ["Return-Path Domain", md.return_path_domain || "N/A"],
      ["X-Mailer", md.x_mailer || "N/A"],
      ["Received Hops", String(f.header.received_hops_count)],
      ["Message-ID Present", f.header.has_message_id ? "Yes" : "No"],
    ].map(([k, v]) => `<div class="kv-row"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("");

    const urlsHtml = [
      `<div class="kv-row"><span>Total URLs Found</span><strong class="mono">${md.url_count} (HTTPS: ${md.https_count}, HTTP: ${md.http_count})</strong></div>`,
      `<div class="kv-row"><span>Suspicious TLDs</span><strong class="mono ${f.url.suspicious_tld_count > 0 ? "val-bad" : ""}">${f.url.suspicious_tld_count}</strong></div>`,
      `<div class="kv-row"><span>IP-Based URLs</span><strong class="mono ${f.url.ip_url_count > 0 ? "val-bad" : ""}">${f.url.ip_url_count}</strong></div>`,
    ];
    if (md.unique_domains.length) {
      urlsHtml.push(`<div class="url-chip">${escapeHtml(md.unique_domains.join(", "))}</div>`);
    } else {
      urlsHtml.push(`<div class="muted small" style="margin-top:8px;">No URLs detected in this email.</div>`);
    }
    $("forensics-urls").innerHTML = urlsHtml.join("");

    const authFmt = (v) => v === 1
      ? `<span class="pill pill-green">PASS</span>`
      : (v === -1 ? `<span class="pill pill-red">FAIL</span>` : `<span class="pill">NONE / N/A</span>`);
    $("forensics-auth").innerHTML = `
      <div class="auth-item"><span>SPF Validation</span>${authFmt(f.header.spf_result)}</div>
      <div class="auth-item"><span>DKIM Verification</span>${authFmt(f.header.dkim_result)}</div>
      <div class="auth-item"><span>Authentication-Results Header</span><span class="pill ${f.header.has_auth_results ? "pill-green" : ""}">${f.header.has_auth_results ? "PRESENT" : "MISSING"}</span></div>
    `;

    const isBad = getUiClass(data) !== "safe";
    $("forensics-rec-card").classList.toggle("warn", isBad);
    $("forensics-rec-text").textContent = isBad
      ? "Avoid clicking on links in this message and verify the sender independently before responding or downloading files."
      : "Authentication and URL checks look clean for the available headers. Stay vigilant for unexpected requests.";

    renderFeatureRows("feat-header-body", FEATURE_LABELS.header, f.header);
    renderFeatureRows("feat-url-body", FEATURE_LABELS.url, f.url);
    renderFeatureRows("feat-domain-body", FEATURE_LABELS.domain, f.domain);
  }

  function renderHistory() {
    renderBadges();
    const filter = $("history-filter").value;
    const filtered = history.filter((e) => {
      if (filter !== "all" && getUiClass(e) !== filter) return false;
      if (!searchQuery) return true;
      const hay = `${e.sender || ""} ${e.subject || ""} ${e.verdict} ${e.mode_info?.label || ""}`.toLowerCase();
      return hay.includes(searchQuery);
    });

    const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
    historyPage = Math.min(historyPage, totalPages);
    const start = (historyPage - 1) * PAGE_SIZE;
    const pageRows = filtered.slice(start, start + PAGE_SIZE);

    const tbody = $("history-tbody");
    if (pageRows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-state">${history.length === 0 ? "No scans performed yet. Use Email Scanner to run your first scan." : "No scans match your current filter."}</td></tr>`;
    } else {
      tbody.innerHTML = pageRows.map((e, idx) => {
        const cls = getUiClass(e);
        const classLabel = cls === "phishing" ? "Phishing" : (cls === "suspicious" ? "Suspicious" : "Legitimate");
        const classPill = cls === "phishing" ? "pill-red" : (cls === "suspicious" ? "pill-amber" : "pill-green");
        const rl = getRiskLevel(e);
        return `<tr>
          <td class="mono muted">${String(start + idx + 1).padStart(3, "0")}</td>
          <td class="mono">${escapeHtml(e.sender || e.metadata?.from_address || "—")}</td>
          <td>${escapeHtml(e.subject || e.filename || "Pasted email")}</td>
          <td class="muted small">${escapeHtml(e.mode_info?.label?.split(" (")[0] || e.mode)}</td>
          <td><span class="pill ${classPill}">${classLabel}</span></td>
          <td><span class="pill ${rl.pill}">${rl.label} (${e.phishing_pct.toFixed(0)}%)</span></td>
          <td class="muted small">${formatDate(e.timestamp)}</td>
          <td class="num">
            <span class="tbl-actions">
              <button class="icon-action" title="Inspect result" data-inspect="${escapeHtml(e.id)}" type="button">
                <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7-11-7-11-7z"/><circle cx="12" cy="12" r="3"/></svg>
              </button>
              <button class="icon-action delete" title="Delete scan" data-del="${escapeHtml(e.id)}" type="button">
                <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>
              </button>
            </span>
          </td>
        </tr>`;
      }).join("");

      tbody.querySelectorAll("[data-inspect]").forEach((btn) => {
        btn.addEventListener("click", () => openScanById(btn.dataset.inspect));
      });
      tbody.querySelectorAll("[data-del]").forEach((btn) => {
        btn.addEventListener("click", () => {
          history = history.filter((x) => x.id !== btn.dataset.del);
          saveJSON(STORAGE_HISTORY, history);
          if (currentScan && currentScan.id === btn.dataset.del) currentScan = history[0] || null;
          renderHistory();
          showToast("Scan removed");
        });
      });
    }

    $("history-summary").textContent = filtered.length
      ? `Showing ${start + 1}–${Math.min(start + PAGE_SIZE, filtered.length)} of ${filtered.length} scans`
      : "Showing 0 scans";
    $("page-indicator").textContent = `${historyPage} / ${totalPages}`;
    $("page-prev").disabled = historyPage <= 1;
    $("page-next").disabled = historyPage >= totalPages;
  }

  $("history-filter").addEventListener("change", () => { historyPage = 1; renderHistory(); });
  $("page-prev").addEventListener("click", () => { if (historyPage > 1) { historyPage--; renderHistory(); } });
  $("page-next").addEventListener("click", () => { historyPage++; renderHistory(); });

  function openScanById(id) {
    const found = history.find((e) => e.id === id);
    if (!found) return;
    currentScan = found;
    showView("results");
  }

  function clearAllHistory() {
    if (history.length === 0) return;
    history = [];
    currentScan = null;
    saveJSON(STORAGE_HISTORY, history);
    renderOverview();
    renderHistory();
    renderAnalytics();
    renderReports();
    showToast("Local scan history cleared");
  }

  $("history-clear-btn").addEventListener("click", clearAllHistory);
  $("settings-clear-history").addEventListener("click", clearAllHistory);

  function renderAnalytics() {
    $("analytics-trends").innerHTML = activityChartSVG(history);

    const high = history.filter((e) => getUiClass(e) === "phishing").length;
    const med = history.filter((e) => getUiClass(e) === "suspicious").length;
    const low = history.filter((e) => getUiClass(e) === "safe").length;
    const tot = history.length;
    const pct = (n) => (tot ? `${((n / tot) * 100).toFixed(0)}%` : "0%");

    $("analytics-severity-donut").innerHTML = donutSVG([
      { value: high, color: "var(--red)" },
      { value: med, color: "var(--amber)" },
      { value: low, color: "var(--green)" },
    ], tot ? pct(high) : "0%", "High Risk");

    $("analytics-severity-legend").innerHTML = [
      ["dot-red", "High", pct(high)],
      ["dot-amber", "Medium", pct(med)],
      ["dot-green", "Low", pct(low)],
    ].map(([d, l, v]) => `
      <div class="legend-row">
        <span class="legend-left"><i class="dot ${d}"></i>${l}</span>
        <span class="legend-val">${v}</span>
      </div>
    `).join("");

    // Top triggered risk indicators
    const counts = {};
    history.forEach((e) => (e.risk_flags || []).forEach((f) => { counts[f] = (counts[f] || 0) + 1; }));
    const topFlags = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6);
    if (topFlags.length === 0) {
      $("analytics-indicators").innerHTML = `<div class="empty-state">No risk indicators triggered yet.</div>`;
    } else {
      const mx = topFlags[0][1];
      $("analytics-indicators").innerHTML = topFlags.map(([flag, cnt]) => `
        <div class="bar-row">
          <div class="bar-label" title="${escapeHtml(flag)}">${escapeHtml(flag)}</div>
          <div class="bar-track"><div class="bar-fill danger" style="width:${(cnt / mx) * 100}%"></div></div>
          <div class="bar-pct">${cnt}×</div>
        </div>
      `).join("");
    }

    // Real model benchmarks from /api/health
    const tbody = $("analytics-models-body");
    if (healthData && healthData.modes) {
      tbody.innerHTML = Object.values(healthData.modes).map((m) => `
        <tr>
          <td><strong>${escapeHtml(m.label)}</strong></td>
          <td class="num">${m.test_acc.toFixed(2)}%</td>
          <td class="num">${m.test_f1.toFixed(2)}%</td>
          <td class="num">${m.test_auc.toFixed(2)}%</td>
          <td class="num">${m.ext_v4_acc.toFixed(2)}%</td>
          <td class="num">${m.ext_v4_auc.toFixed(2)}%</td>
        </tr>
      `).join("");
    } else {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-state">Waiting for backend API...</td></tr>`;
    }
  }

  function renderReports() {
    const total = history.length;
    const phish = history.filter((e) => e.verdict === "PHISHING").length;
    const safe = total - phish;
    const avgRisk = total ? (history.reduce((a, b) => a + b.phishing_pct, 0) / total).toFixed(2) : "0.00";
    $("report-snapshot").innerHTML = `
      <div class="kv-stack">
        <div class="kv-row"><span>Total Scans Exportable</span><strong class="mono">${total}</strong></div>
        <div class="kv-row"><span>ML Phishing Detections</span><strong class="mono text-red">${phish}</strong></div>
        <div class="kv-row"><span>ML Safe Detections</span><strong class="mono text-green">${safe}</strong></div>
        <div class="kv-row"><span>Average Phishing Probability</span><strong class="mono">${avgRisk}%</strong></div>
      </div>
    `;
  }

  // Export helpers
  function downloadBlob(content, filename, type) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  $("export-json-btn").addEventListener("click", () => {
    if (!currentScan) return;
    downloadBlob(JSON.stringify(currentScan, null, 2), `mailguard-scan-${currentScan.id}.json`, "application/json");
  });
  $("forensics-export-btn").addEventListener("click", () => {
    if (!currentScan) return;
    downloadBlob(JSON.stringify(currentScan, null, 2), `mailguard-forensics-${currentScan.id}.json`, "application/json");
  });
  $("report-export-json").addEventListener("click", () => {
    if (!history.length) return showToast("No scans to export yet");
    downloadBlob(JSON.stringify(history, null, 2), "mailguard-scan-history.json", "application/json");
  });
  $("report-export-csv").addEventListener("click", () => {
    if (!history.length) return showToast("No scans to export yet");
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = [
      ["Timestamp", "Sender", "Subject", "Model", "ML Verdict", "Phishing (%)", "Safe (%)", "Risk Flags"],
      ...history.map((e) => [
        e.timestamp, e.sender || e.metadata?.from_address || "", e.subject || e.filename || "",
        e.mode_info?.label || e.mode, e.verdict, e.phishing_pct.toFixed(2), e.safe_pct.toFixed(2),
        (e.risk_flags || []).length,
      ]),
    ].map((r) => r.map(esc).join(",")).join("\n");
    downloadBlob(rows, "mailguard-scan-history.csv", "text/csv;charset=utf-8");
  });
  $("report-print-btn").addEventListener("click", () => window.print());

  // =========================================
  // SCANNER INTERACTIONS (exact existing API!)
  // =========================================
  function setScannerTab(tab) {
    scannerTab = tab;
    const isManual = tab === "manual";
    $("tab-manual").classList.toggle("active", isManual);
    $("tab-manual").setAttribute("aria-selected", String(isManual));
    $("tab-upload").classList.toggle("active", !isManual);
    $("tab-upload").setAttribute("aria-selected", String(!isManual));
    $("pane-manual").classList.toggle("hidden", !isManual);
    $("pane-upload").classList.toggle("hidden", isManual);
    hideErr();
  }

  $("tab-manual").addEventListener("click", () => setScannerTab("manual"));
  $("tab-upload").addEventListener("click", () => setScannerTab("upload"));

  function updateCharCount() {
    $("char-count").textContent = `${$("email-input").value.length.toLocaleString()} chars`;
  }
  $("email-input").addEventListener("input", updateCharCount);

  $("load-phish").addEventListener("click", () => {
    setScannerTab("manual");
    $("input-from").value = SAMPLE_PHISH.from;
    $("input-subject").value = SAMPLE_PHISH.subject;
    $("email-input").value = SAMPLE_PHISH.raw;
    updateCharCount();
    hideErr();
  });

  $("load-safe").addEventListener("click", () => {
    setScannerTab("manual");
    $("input-from").value = SAMPLE_SAFE.from;
    $("input-subject").value = SAMPLE_SAFE.subject;
    $("email-input").value = SAMPLE_SAFE.raw;
    updateCharCount();
    hideErr();
  });

  $("clear-btn").addEventListener("click", () => {
    $("input-from").value = "";
    $("input-subject").value = "";
    $("email-input").value = "";
    setSelectedFile(null);
    updateCharCount();
    hideErr();
  });

  function setSelectedFile(file) {
    selectedFile = file;
    const info = $("file-info");
    if (file) {
      info.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      info.classList.remove("hidden");
    } else {
      info.classList.add("hidden");
      $("eml-file").value = "";
    }
  }

  $("eml-file").addEventListener("change", () => {
    const f = $("eml-file").files[0] || null;
    setSelectedFile(f);
    if (f) setScannerTab("upload");
  });

  const dz = $("drop-zone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
      setScannerTab("upload");
    }
  });

  function showErr(msg) {
    $("scanner-error").textContent = msg;
    $("scanner-error").classList.remove("hidden");
  }
  function hideErr() {
    $("scanner-error").textContent = "";
    $("scanner-error").classList.add("hidden");
  }

  // Exact preservation of POST /api/analyze request & response contract
  $("analyze-btn").addEventListener("click", async () => {
    hideErr();
    const mode = $("model-select").value;
    let endpoint = "/api/scanner/analyze/";
    let fetchOpts;
    let displaySender = $("input-from").value.trim();
    let displaySubject = $("input-subject").value.trim();

    const authHeaders = {};
    try {
      const token = localStorage.getItem("mailguard_jwt_access");
      if (token) authHeaders["Authorization"] = `Bearer ${token}`;
    } catch (_) {}

    if (scannerTab === "upload" || (selectedFile && !$("email-input").value.trim())) {
      if (!selectedFile) {
        showErr("Please drop or select a .eml file first.");
        return;
      }
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("mode", mode);
      endpoint = "/api/scanner/upload/";
      fetchOpts = { method: "POST", headers: authHeaders, body: fd };
      displaySubject = selectedFile.name;
    } else {
      const text = $("email-input").value.trim();
      if (!text) {
        showErr("Please paste email content or upload a .eml file.");
        return;
      }
      fetchOpts = {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders },
        body: JSON.stringify({ sender: displaySender, subject: displaySubject, text, mode }),
      };
    }

    $("analyze-btn").disabled = true;
    $("analyze-btn-text").textContent = "Analyzing...";
    try {
      const res = await fetch(endpoint, fetchOpts);
      const data = await res.json();
      if (!res.ok) {
        showErr(data.error || `Server error (${res.status})`);
        return;
      }
      const entry = {
        ...data,
        id: data.scan_id ? String(data.scan_id) : `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: data.timestamp || new Date().toISOString(),
        sender: data.sender || data.metadata?.from_address || displaySender || "",
        subject: data.subject || displaySubject || data.filename || "Analyzed email",
      };
      history.unshift(entry);
      if (history.length > 100) history = history.slice(0, 100);
      saveJSON(STORAGE_HISTORY, history);
      currentScan = entry;
      renderBadges();
      showView("results");
      showToast(`Scan complete — ${entry.verdict} (${entry.phishing_pct.toFixed(1)}%)`);
    } catch (err) {
      showErr(`Request failed: ${err.message}`);
    } finally {
      $("analyze-btn").disabled = false;
      $("analyze-btn-text").textContent = "Analyze Email";
    }
  });

  // =========================================
  // HEALTH CHECK (GET /api/health)
  // =========================================
  async function checkHealth() {
    const card = $("system-status-card");
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      healthData = await res.json();

      const shortDev = (healthData.device || "CPU").replace("NVIDIA GeForce ", "");
      card.className = "status-card status-ok";
      $("system-status-title").textContent = "System Operational";
      $("system-status-sub").textContent = `Running on ${shortDev}`;

      $("set-api-status").textContent = "Online";
      $("set-api-status").className = "text-green";
      $("set-device").textContent = healthData.device || "CPU";
      $("set-ext21").textContent = healthData.extended21_ready ? "Ready" : "Unavailable";
      $("set-ext21").className = healthData.extended21_ready ? "text-green" : "text-amber";
      $("set-threshold").textContent = Number(healthData.threshold ?? 0.5).toFixed(2);
      updateModeSummary();
      renderAnalytics();
    } catch (_) {
      card.className = "status-card status-error";
      $("system-status-title").textContent = "Backend Offline";
      $("system-status-sub").textContent = "Start web_server.py to analyze";
      $("set-api-status").textContent = "Offline";
      $("set-api-status").className = "text-red";
    }
  }

  // Initial render
  renderOverview();
  renderReports();
  checkHealth();
})();
