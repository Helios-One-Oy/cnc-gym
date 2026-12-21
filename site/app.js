// CNC Gym page. Loads board.json; falls back to the sample in sample.js (file:// cannot fetch).
// For local checks, ?board=board.dev.json loads another board file from this folder, and
// ?private=board-private.dev.json another private-set file. The private-set file adds one column:
// the share of private tasks graded A per model. Nothing else from it is shown.
(function () {
  "use strict";

  var TASKS_BASE = document.documentElement.getAttribute("data-tasks-base") || "../tasks/";
  var TIERS = ["easy", "medium", "hard"];
  var TIER_RANK = { easy: 0, medium: 1, hard: 2 };
  var SOURCE_LABEL = { synthetic: "synthetic", catalogue: "catalogue", "public-real": "public real part" };
  var KIND_LABEL = { reference: "human reference", assisted: "CAM-assisted", external: "external" };

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function fmt(v, d) { return isNum(v) ? v.toFixed(d) : null; }
  function pct(v) { return isNum(v) ? Math.round(v * 100) + "%" : null; }
  function tokens(v) {
    if (!isNum(v)) return null;
    if (v >= 1e6) return (v / 1e6).toFixed(1) + "M";
    if (v >= 1e3) return Math.round(v / 1e3) + "k";
    return String(Math.round(v));
  }
  function td(text, cls) {
    var c = el("td", cls);
    if (text === null || text === undefined) { c.textContent = "\u2013"; c.classList.add("na"); }
    else c.textContent = text;
    return c;
  }
  function kindOf(m) { return m.kind || "model"; }
  function nameOf(m) { return m.display || m.model; }
  function notice(msg) { var n = $("notice"); n.textContent = msg; n.hidden = false; }

  function voided(r) { return !!(r.contaminated || r.voided); }
  // Task score of one run as the board counts it: voided runs count 0.
  function runScore(r) { return voided(r) ? 0 : (isNum(r.score) ? r.score : 0); }
  function scoredRuns(board) { return (board.runs || []).filter(function (r) { return isNum(r.score); }); }

  // label -> task -> mean score over attempts
  function scoreTable(board) {
    var acc = {};
    scoredRuns(board).forEach(function (r) {
      var m = acc[r.model] = acc[r.model] || {};
      var t = m[r.task] = m[r.task] || { sum: 0, n: 0 };
      t.sum += runScore(r); t.n += 1;
    });
    var out = {};
    Object.keys(acc).forEach(function (label) {
      out[label] = {};
      Object.keys(acc[label]).forEach(function (task) {
        var t = acc[label][task]; out[label][task] = t.sum / t.n;
      });
    });
    return out;
  }

  // "a" graded A, "s" graded B or C, "f" graded D or failed (gate fail, timeout, no package, voided).
  function outcome(r) {
    if (voided(r) || r.agent_status === "timeout" || r.agent_status === "no_package" || r.gate !== "pass") return "f";
    var L = String(r.grade || "").charAt(0).toUpperCase();
    if (L === "A") return "a";
    if (L === "B" || L === "C") return "s";
    return "f";
  }

  // Shares of tasks per outcome for one label. Attempts of a task are averaged first, like the score.
  // keep(task, tier) picks the tasks; null keeps all.
  function sharesOf(label, board, keep) {
    var per = {};
    scoredRuns(board).forEach(function (r) {
      if (r.model !== label || (keep && !keep(r.task, r.tier))) return;
      var t = per[r.task] = per[r.task] || { a: 0, s: 0, f: 0, n: 0 };
      t[outcome(r)]++; t.n++;
    });
    var out = { a: 0, s: 0, f: 0, n: 0 };
    Object.keys(per).forEach(function (k) {
      var t = per[k];
      out.a += t.a / t.n; out.s += t.s / t.n; out.f += t.f / t.n; out.n++;
    });
    return out;
  }

  // From the model's grade counts, for a board without runs.
  function sharesFromGrades(m) {
    var g = m.grades || {};
    var a = g.A || 0, s = (g.B || 0) + (g.C || 0);
    var f = (g.D || 0) + (g.gate_fail || 0) + (g.no_package || 0) + (g.timeout || 0);
    return { a: a, s: s, f: f, n: a + s + f };
  }

  function sharesFor(m, board) {
    var sh = sharesOf(m.model, board, null);
    return sh.n ? sh : sharesFromGrades(m);
  }

  function share(sh, k) { return sh && sh.n ? sh[k] / sh.n : null; }
  function count(v) { return Math.round(v * 10) / 10 === Math.round(v) ? String(Math.round(v)) : v.toFixed(1); }

  function shareCell(sh, k, cls, ci) {
    var c = td(pct(share(sh, k)), cls);
    if (sh && sh.n) {
      c.appendChild(el("span", "count", count(sh[k]) + "/" + sh.n));
    }
    if (ci) {
      var lo = Math.round(ci[0] * 100), hi = Math.round(ci[1] * 100);
      var s = el("span", "ci", lo + "-" + hi + "%");
      s.title = "95 percent interval";
      c.appendChild(s);
    }
    return c;
  }

  // 95 percent interval of the Graded A share: the board's a_share_ci when it has one
  // ([lo, hi] or {lo, hi}, as fractions or percents), else a Wilson interval from the counts.
  function aShareCi(m, sh) {
    var v = m.a_share_ci, lo = null, hi = null;
    if (Array.isArray(v) && v.length === 2) { lo = v[0]; hi = v[1]; }
    else if (v && typeof v === "object") { lo = isNum(v.lo) ? v.lo : v.low; hi = isNum(v.hi) ? v.hi : v.high; }
    if (isNum(lo) && isNum(hi)) {
      if (hi > 1) { lo /= 100; hi /= 100; }
      return [lo, hi];
    }
    if (!sh || !sh.n) return null;
    var n = sh.n, p = sh.a / n, z = 1.959964, z2 = z * z;
    var c = (p + z2 / (2 * n)) / (1 + z2 / n);
    var h = z * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n);
    return [Math.max(0, c - h), Math.min(1, c + h)];
  }

  // Private set: per model only the Graded A share and its count. Accepts a full board file or the
  // per-model file that tools/readme_board.py --private-out writes ({models: [{model, graded_a, n}]}).
  function privateShares(priv) {
    var out = {};
    if (!priv) return out;
    (priv.models || []).forEach(function (m) {
      if (kindOf(m) !== "model") return;
      var sh = isNum(m.graded_a) && isNum(m.n) ? { a: m.graded_a, s: 0, f: 0, n: m.n } : sharesFor(m, priv);
      if (sh.n) out[m.model] = sh;
    });
    return out;
  }

  function gradeBar(sh) {
    var parts = [["graded A", sh.a, "g-a"], ["graded B or C", sh.s, "g-s"], ["graded D or failed", sh.f, "g-f"]];
    var bar = el("span", "bar");
    var label = parts.map(function (p) { return p[0] + " " + count(p[1] || 0); }).join(", ");
    bar.title = label; bar.setAttribute("role", "img"); bar.setAttribute("aria-label", label);
    if (!sh.n) return bar;
    parts.forEach(function (p) {
      if (!p[1]) return;
      var s = el("span", "seg " + p[2]);
      s.style.width = (100 * p[1] / sh.n) + "%";
      bar.appendChild(s);
    });
    return bar;
  }

  // Models (kind "model") by Graded A share, then score. Shares are cached on the entry as _sh.
  function rankedModels(board) {
    var ms = (board.models || []).filter(function (m) { return kindOf(m) === "model"; });
    ms.forEach(function (m) { m._sh = sharesFor(m, board); });
    return ms.sort(function (x, y) {
      return (share(y._sh, "a") || 0) - (share(x._sh, "a") || 0) || (y.overall || 0) - (x.overall || 0);
    });
  }

  function renderBoard(board, nTasks, priv) {
    var body = $("board-body");
    body.textContent = "";
    var models = rankedModels(board);
    var privSh = privateShares(priv);
    var hasPriv = Object.keys(privSh).length > 0;
    $("priv-h").hidden = !hasPriv;
    $("priv-note").hidden = !hasPriv;
    $("group-lead").colSpan = hasPriv ? 6 : 5;
    if (!models.length) {
      var tr = el("tr"), c = el("td", "l na", "No results yet.");
      c.colSpan = hasPriv ? 12 : 11; tr.appendChild(c); body.appendChild(tr);
      return;
    }
    var anyPartial = false;
    models.forEach(function (m, i) {
      var tr = el("tr");
      var name = el("td", "l model");
      name.appendChild(el("span", "rank", String(i + 1)));
      name.appendChild(document.createTextNode(nameOf(m)));
      var pending = m.n_pending || 0;
      var partial = pending > 0 || (nTasks && (m.n_tasks || 0) < nTasks);
      if (partial) {
        anyPartial = true;
        var tag = el("span", "tag", "partial");
        var why = (m.n_tasks || 0) + " of " + nTasks + " tasks scored";
        if (pending) why += ", " + pending + " waiting for the judge";
        tag.title = why;
        name.appendChild(tag);
      }
      if (m.note) name.title = m.note;
      name.appendChild(gradeBar(m._sh));
      tr.appendChild(name);
      tr.appendChild(shareCell(m._sh, "a", "good", aShareCi(m, m._sh)));
      tr.appendChild(shareCell(m._sh, "s"));
      tr.appendChild(shareCell(m._sh, "f"));
      tr.appendChild(td(fmt(m.overall, 1)));
      if (hasPriv) tr.appendChild(privSh[m.model] ? shareCell(privSh[m.model], "a", "priv") : td(null, "priv"));
      TIERS.forEach(function (t) {
        var sh = sharesOf(m.model, board, function (task, tier) { return tier === t; });
        var c = td(pct(share(sh, "a")), t === "easy" ? "split" : null);
        if (sh.n) c.title = count(sh.a) + " of " + sh.n + " " + t + " tasks graded A";
        tr.appendChild(c);
      });
      tr.appendChild(td(fmt(m.mean_minutes, 1)));
      tr.appendChild(td(tokens(m.mean_output_tokens)));
      tr.appendChild(td(nTasks ? (m.n_tasks || 0) + "/" + nTasks : String(m.n_tasks || 0)));
      body.appendChild(tr);
    });
    $("partial-note").hidden = !anyPartial;
  }

  function mean(xs) { return xs.length ? xs.reduce(function (a, b) { return a + b; }, 0) / xs.length : null; }

  // For one entry: the model (kind "model") that shares most of the entry's tasks, best Graded A
  // share and then best score on ties, with both good-to-run shares on the shared tasks.
  function bestOnSameTasks(entry, board, table) {
    var mine = table[entry.model] || {};
    var tasks = Object.keys(mine);
    var best = null;
    (board.models || []).forEach(function (m) {
      if (kindOf(m) !== "model") return;
      var theirs = table[m.model] || {};
      var shared = tasks.filter(function (t) { return t in theirs; });
      if (!shared.length) return;
      var set = {};
      shared.forEach(function (t) { set[t] = true; });
      var sh = sharesOf(m.model, board, function (task) { return set[task]; });
      var g = share(sh, "a"), s = mean(shared.map(function (t) { return theirs[t]; }));
      if (!best || shared.length > best.shared.length ||
          (shared.length === best.shared.length && (g > best.good || (g === best.good && s > best.score)))) {
        best = { model: m, shared: shared, set: set, good: g, sh: sh, score: s };
      }
    });
    if (best) best.entrySh = sharesOf(entry.model, board, function (task) { return best.set[task]; });
    return { tasks: tasks, best: best };
  }

  function renderRefs(board) {
    var body = $("ref-body");
    body.textContent = "";
    var refs = (board.models || []).filter(function (m) { return kindOf(m) !== "model"; });
    $("refs").hidden = !refs.length;
    $("grid-ref-note").hidden = !refs.length;
    if (!refs.length) return;
    var table = scoreTable(board);
    refs.forEach(function (m) {
      var cmp = bestOnSameTasks(m, board, table);
      var b = cmp.best;
      var sh = sharesFor(m, board);
      var tr = el("tr");
      var name = el("td", "l model");
      name.appendChild(document.createTextNode(nameOf(m)));
      name.appendChild(el("span", "kind", KIND_LABEL[kindOf(m)] || kindOf(m)));
      if (m.note) name.appendChild(el("span", "ref-note", m.note));
      tr.appendChild(name);
      tr.appendChild(shareCell(sh, "a", "good"));
      tr.appendChild(shareCell(sh, "s"));
      tr.appendChild(shareCell(sh, "f"));
      var n = cmp.tasks.length || m.n_tasks || 0;
      var tc = td(b ? (b.shared.length < n ? b.shared.length + " of " + n : String(n)) : null, "split");
      if (b) {
        tc.title = b.shared.length < n
          ? "Compared on the " + b.shared.length + " of its " + n + " tasks that " + nameOf(b.model) + " has also run."
          : "Compared on all " + n + " of its tasks.";
      }
      tr.appendChild(tc);
      tr.appendChild(b ? shareCell(b.entrySh, "a") : td(null));
      tr.appendChild(td(b ? nameOf(b.model) : null, "lt"));
      tr.appendChild(b ? shareCell(b.sh, "a") : td(null));
      body.appendChild(tr);
    });
  }

  function scoreClass(score) {
    if (score >= 100) return "s-a";
    if (score >= 70) return "s-b";
    if (score >= 35) return "s-c";
    return "s-d";
  }

  function cellFor(runs) {
    var span = el("span", "cell");
    if (!runs || !runs.length) { span.className = "cell s-empty"; span.title = "not run"; return span; }
    var r = runs[runs.length - 1];
    var avg = mean(runs.map(runScore));
    var title = runs.map(function (x) {
      var s = runs.length > 1 ? "attempt " + (x.attempt || 1) + ": " : "";
      if (voided(x)) return s + "voided, counts 0";
      if (x.agent_status === "timeout") return s + "timeout";
      if (x.agent_status === "no_package") return s + "no package";
      if (x.gate !== "pass") return s + "gate " + (x.gate || "not run");
      return s + "grade " + x.grade + ", score " + x.score;
    }).join("; ");
    var outside = runs.some(function (x) { return (x.outside_access || 0) > 0; });
    if (outside) title += "; read outside its folder, not voided";
    span.title = title;
    span.setAttribute("aria-label", title);
    if (runs.length > 1) {
      span.className = "cell " + scoreClass(avg);
      span.textContent = Math.round(avg);
    } else if (voided(r)) {
      span.className = "cell s-fail"; span.textContent = "!";
    } else if (r.agent_status === "timeout" || r.agent_status === "no_package") {
      span.className = "cell s-none"; span.textContent = "\u2013";
    } else if (r.gate !== "pass") {
      span.className = "cell s-fail"; span.textContent = "\u00d7";
    } else {
      span.className = "cell " + scoreClass(r.score || 0);
      span.textContent = (r.grade || "").toUpperCase();
    }
    if (outside) {
      var dot = el("span", "oa");
      dot.setAttribute("aria-hidden", "true");
      span.appendChild(dot);
    }
    return span;
  }

  function taskRows(board, catalogue) {
    var byId = {};
    catalogue.forEach(function (t) { byId[t.id] = Object.assign({}, t); });
    (board.tasks || []).forEach(function (t) {
      byId[t.id] = Object.assign({}, t, byId[t.id] || {});
    });
    return Object.keys(byId).map(function (k) { return byId[k]; }).sort(function (a, b) {
      var ta = TIER_RANK[a.tier], tb = TIER_RANK[b.tier];
      return (ta === undefined ? 9 : ta) - (tb === undefined ? 9 : tb) || a.id.localeCompare(b.id);
    });
  }

  function renderGrid(board, tasks) {
    var head = $("grid-head"), body = $("grid-body");
    head.textContent = ""; body.textContent = "";
    var models = rankedModels(board).concat((board.models || []).filter(function (m) { return kindOf(m) !== "model"; }));
    var hr = el("tr");
    var th0 = el("th", "task", "Task"); th0.scope = "col"; hr.appendChild(th0);
    var firstRef = -1;
    models.forEach(function (m, i) {
      var isRef = kindOf(m) !== "model";
      if (isRef && firstRef < 0) firstRef = i;
      var th = el("th", i === firstRef ? "ref-start" : null, nameOf(m));
      th.scope = "col";
      if (isRef) th.title = (KIND_LABEL[kindOf(m)] || kindOf(m)) + (m.note ? ": " + m.note : "");
      hr.appendChild(th);
    });
    head.appendChild(hr);
    if (!models.length) return;
    var runs = {};
    scoredRuns(board).forEach(function (r) {
      var k = r.model + "\u0000" + r.task;
      (runs[k] = runs[k] || []).push(r);
    });
    var lastTier = null;
    tasks.forEach(function (t) {
      var tr = el("tr");
      if (t.tier !== lastTier) { tr.className = "tier-start"; }
      var th = el("th", "task");
      th.scope = "row";
      th.title = t.name ? t.name : t.id;
      if (t.tier !== lastTier) th.appendChild(el("span", "tier-tag", t.tier));
      var mm = /^([a-z]-\d+)(.*)$/.exec(t.id);
      if (mm) {
        th.appendChild(el("span", "code", mm[1]));
        th.appendChild(el("span", "rest", mm[2]));
      } else {
        th.appendChild(document.createTextNode(t.id));
      }
      lastTier = t.tier;
      tr.appendChild(th);
      models.forEach(function (m, i) {
        var c = el("td", i === firstRef ? "ref-start" : null);
        c.appendChild(cellFor(runs[m.model + "\u0000" + t.id]));
        tr.appendChild(c);
      });
      body.appendChild(tr);
    });
  }

  function renderTasks(tasks) {
    var list = $("task-list");
    list.textContent = "";
    var counts = { easy: 0, medium: 0, hard: 0 }, drawings = 0;
    tasks.forEach(function (t) { if (counts[t.tier] !== undefined) counts[t.tier]++; if (t.drawing) drawings++; });
    $("task-count").textContent = tasks.length + " public tasks: " + counts.easy + " easy, " +
      counts.medium + " medium, " + counts.hard + " hard. Each has a STEP model and a task file; " +
      drawings + " have a drawing.";
    tasks.forEach(function (t) {
      var li = el("li", "card");
      var fig = el("figure");
      var box = el("div", "img");
      var img = el("img");
      // Eager on purpose: 37 small PNGs, and lazy loading left blank cards in printouts and screenshots.
      img.width = 1600; img.height = 900;
      img.alt = "Two isometric views of " + (t.name || t.id);
      img.onerror = function () { box.classList.add("missing"); box.textContent = "No preview"; };
      img.src = TASKS_BASE + encodeURIComponent(t.id) + "/preview.png";
      box.appendChild(img);
      fig.appendChild(box);
      var cap = el("figcaption");
      cap.appendChild(el("p", "name", t.name || t.id));
      var idp = el("p", "id", t.id); idp.title = t.id; cap.appendChild(idp);
      var meta = el("p", "meta");
      meta.appendChild(el("span", "pill " + t.tier, t.tier));
      meta.appendChild(document.createTextNode(SOURCE_LABEL[t.source] || t.source || ""));
      if (t.material) meta.appendChild(el("span", "mat", " \u00b7 " + t.material.replace(/ \(.*\)$/, "")));
      if (t.drawing === false) meta.appendChild(el("span", "mat", " \u00b7 no drawing"));
      cap.appendChild(meta);
      fig.appendChild(cap);
      li.appendChild(fig);
      list.appendChild(li);
    });
  }

  function render(board, fromFallback, priv) {
    if (fromFallback) {
      notice("Sample data, not results. The page could not load board.json, so it shows the built-in sample.");
    } else if (board.sample) {
      notice("Sample data, not results. No model has been scored on this page yet.");
    }
    if (board.generated && !board.sample) {
      $("generated").textContent = "Updated " + String(board.generated).slice(0, 10) + ".";
    }
    var tasks = taskRows(board, window.CNCGYM_TASKS || []);
    renderBoard(board, tasks.length, priv);
    renderRefs(board);
    renderGrid(board, tasks);
    renderTasks(tasks);
  }

  function fallback() { render(window.CNCGYM_SAMPLE || { models: [], runs: [], tasks: [] }, true); }

  if (location.protocol === "file:" || !window.fetch) { fallback(); return; }
  function getJson(name) {
    return fetch(name, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); });
  }
  var q = /[?&]board=(board(?:\.[a-z0-9-]+)?\.json)(?:&|$)/.exec(location.search);
  var qp = /[?&]private=(board-private(?:\.[a-z0-9-]+)?\.json)(?:&|$)/.exec(location.search);
  var priv = getJson(qp ? qp[1] : "board-private.json").catch(function () { return null; });
  getJson(q ? q[1] : "board.json")
    .then(function (b) { return priv.then(function (p) { render(b, false, p); }); })
    .catch(fallback);
})();
