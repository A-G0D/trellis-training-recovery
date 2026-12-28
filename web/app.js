"use strict";
const $ = id => document.getElementById(id);
const stages = {split: "Split data", gaussian: "Gaussian NB", softmax: "Softmax", score: "Evaluate"};
const active = r => ["running", "queued"].includes(r.state);
const tag = r => "#" + String(r.id).padStart(3, "0");
const duration = s => s < 1 ? Math.round(s * 1000) + " ms" : s.toFixed(2) + " s";
const percent = v => (v * 100).toFixed(2) + "%";
const attempts = r => Object.values(r.jobs).flatMap(j => j.attempts);
const sum = (arr, key) => arr.reduce((n, item) => n + (item[key] || 0), 0);
const pill = state => '<span class="pill ' + state + '">' + state + '</span>';
let snapshot, selected, lastHistory, previous = null, updating = false, pending = false;

async function request(path, spec) {
  const response = await fetch(path, spec === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(spec)
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Request failed");
  return data;
}

function graph(r) {
  function node(key) {
    const j = r.jobs[key];
    const label = j.state === "running" && key === "softmax"
      ? (j.epoch || 0) + " / " + r.spec.epochs : j.state;
    return `<div class="stage ${j.state}"><b>${stages[key]}</b><small>${label}</small></div>`;
  }
  return `<div class="pipeline">
    ${node("split")}
    <svg viewBox="0 0 60 100" preserveAspectRatio="none"><path d="M0 50H20Q30 50 30 40V35Q30 25 40 25H60 M20 50Q30 50 30 60V65Q30 75 40 75H60"/></svg>
    <div class="branch">${node("gaussian")}${node("softmax")}</div>
    <svg viewBox="0 0 60 100" preserveAspectRatio="none"><path d="M0 25H20Q30 25 30 35V40Q30 50 40 50H60 M0 75H20Q30 75 30 65V60Q30 50 40 50"/></svg>
    ${node("score")}</div>`;
}

function results(r) {
  if (!r.metrics) {
    const error = Object.values(r.jobs).find(j => j.error);
    return `<p class="message">${error ? error.error + ". Review the stage log below." :
      r.state === "cancelled" ? "Run cancelled. Completed artifacts remain available below." :
      "Scores will appear after both models finish training."}</p>`;
  }
  const a = r.metrics.softmax, b = r.metrics.gaussian;
  function delta(k) {
    const diff = a[k] - b[k];
    const loss = k === "log_loss";
    const improved = loss ? diff < 0 : diff > 0;
    const text = diff === 0 ? "Tie" : (diff > 0 ? "+" : "−") +
      (loss ? Math.abs(diff).toFixed(4) : (100 * Math.abs(diff)).toFixed(2) + " pp");
    return `<td class="${diff ? (improved ? "good" : "worse") : ""}">${text}</td>`;
  }
  return `<div class="row"><h2>Held-out comparison</h2><span class="hint">45 samples</span></div>
    <table class="metrics"><thead><tr><th>Metric</th><th>Gaussian NB</th><th>Softmax</th><th>Change</th></tr></thead>
    <tbody><tr><th>Accuracy ↑</th><td>${percent(b.accuracy)}</td><td>${percent(a.accuracy)}</td>${delta("accuracy")}</tr>
    <tr><th>Macro F1 ↑</th><td>${percent(b.macro_f1)}</td><td>${percent(a.macro_f1)}</td>${delta("macro_f1")}</tr>
    <tr><th>Log loss ↓</th><td>${b.log_loss.toFixed(4)}</td><td>${a.log_loss.toFixed(4)}</td>${delta("log_loss")}</tr></tbody></table>
    <small>Change is softmax minus Gaussian NB. Arrows show the preferred direction.</small>`;
}

function detail(r) {
  const {seed, epochs, penalty, cpu} = r.spec;
  const jobs = Object.entries(stages).map(([k, name]) => {
    const j = r.jobs[k];
    const link = j.artifact ? `<a class="hash" download href="/api/artifacts/${j.artifact}" title="${j.artifact}">${j.artifact.slice(0, 9)} ↓</a>` : "—";
    const rows = j.attempts.map(a => `<tr><th>${name}${a.resume ? " · epoch " + a.resume : ""}</th>
      <td>${duration(a.queue)}</td><td>${duration(a.elapsed ?? snapshot.now - a.start)}</td>
      <td>${a.outcome || "running"}</td><td>${a.outcome === "done" ? link : "—"}</td></tr>`);
    return rows.join("") || `<tr><th>${name}</th><td>—</td><td>—</td><td>${j.state}</td><td>—</td></tr>`;
  }).join("");
  const retries = Object.values(r.jobs).reduce((n, j) => n + Math.max(0, j.attempts.length - 1), 0);
  return `<article>
    <div class="row"><div class="runheading"><h2>Run ${tag(r)}</h2>${pill(r.state)}</div>
    <div class="buttons">${active(r) ? '<button class="danger" id="cancel">Cancel run</button>' :
    '<button id="repeat">Rerun</button>'}${r.metrics ? `<a class="button primary" download href="/api/runs/${r.id}.zip">↓ Run ZIP</a>` : ""}</div></div>
    <div class="parameters">Seed ${seed} &nbsp; · &nbsp; ${epochs} epochs &nbsp; · &nbsp; L2 ${penalty} &nbsp; · &nbsp; ${cpu}s CPU / attempt</div>
    ${graph(r)}
    <div class="stats"><div>Wall time<b>${duration((r.end ?? snapshot.now) - r.created)}</b></div>
    <div title="Sum of ready-to-start waits for launched attempts">Total queue wait<b>${duration(sum(attempts(r), "queue"))}</b></div>
    <div>Retries<b>${retries}</b></div></div></article>
    <article>${results(r)}</article>
    <article><div class="row"><h2>Stage log</h2><span class="hint">SHA-256 artifacts</span></div>
    <div class="scroll"><table class="log"><thead><tr><th>Stage</th><th>Queue</th><th>Elapsed</th><th>Outcome</th><th>Artifact</th></tr></thead>
    <tbody>${jobs}</tbody></table></div><small class="hash">Recipe &nbsp; ${r.fingerprint}</small></article>`;
}

function render() {
  const {runs, slots, busy} = snapshot;
  $("workers").textContent = busy + " / " + slots + " workers busy";
  const visible = runs.filter(r => !$("filter").value || r.state === $("filter").value.toLowerCase());
  $("count").textContent = visible.length;
  const current = visible.find(r => r.id === selected) || visible[0];
  selected = current?.id;
  const history = visible.map(r => `<button data-id="${r.id}" aria-pressed="${r.id === selected}">
    <span class="row"><b>Run ${tag(r)}</b>${pill(r.state)}</span>
    <small>Seed ${r.spec.seed} &nbsp; · &nbsp; ${r.spec.epochs} epochs</small>
    <small>${r.metrics ? "Softmax " + percent(r.metrics.softmax.accuracy) : "L2 " + r.spec.penalty}</small></button>`).join("")
    || '<p class="empty">No matching runs</p>';
  if (lastHistory !== history) {
    lastHistory = history;
    const focus = document.activeElement.dataset.id;
    $("history").innerHTML = history;
    if (focus) $("history").querySelector(`[data-id="${focus}"]`)?.focus({preventScroll: true});
  }
  const next = JSON.stringify(current);
  if (next === previous && !active(current || {})) return;
  previous = next;
  const focus = $("detail").contains(document.activeElement) && document.activeElement.id;
  $("detail").innerHTML = current ? detail(current) : `<article class="empty-state">
    <div class="overline">UCI Wine &nbsp; / &nbsp; 178 samples</div><h2>${runs.length ? "No runs in this state" : "Compare two classifiers"}</h2>
    <p>Train a softmax classifier alongside Gaussian naïve Bayes. Both models use the same split of 13 chemical measurements from three wine cultivars.</p>
    ${graph({jobs:Object.fromEntries(Object.keys(stages).map(k => [k, {state: "waiting"}]))})}
    <button id="start" class="primary">Configure a run →</button></article>`;
  if (focus) $(focus)?.focus({preventScroll: true});
}

async function refresh() {
  if (updating) {pending = true; return;}
  updating = true;
  try {
    snapshot = await request("/api/runs");
    $("error").hidden = true;
    render();
  } catch (e) {
    $("workers").textContent = "Disconnected";
    $("error").hidden = false;
    $("error").textContent = "Unable to refresh. Retrying… " + e.message;
  } finally {
    updating = false;
    if (pending) {pending = false; refresh();}
  }
}

function show(spec) {
  $("form").reset();
  for (const [k,v] of Object.entries(spec || {})) $("form").elements[k].value = v;
  $("formError").textContent = "";
  $("dialog").showModal();
  $("form").elements.seed.focus();
}
$("new").onclick = () => show();
$("close").onclick = () => $("dialog").close();
$("filter").onchange = () => {if (snapshot) render();};
$("history").onclick = e => {
  const button = e.target.closest("button");
  if (button) {selected = Number(button.dataset.id); render();}
};
$("detail").onclick = async e => {
  if (e.target.id === "start") show();
  if (e.target.id === "repeat") show(snapshot.runs.find(r => r.id === selected).spec);
  if (e.target.id === "cancel") {
    try {
      await request("/api/runs/" + selected + "/cancel", {});
      await refresh();
    } catch (error) { $("error").textContent = error.message; $("error").hidden = false; }
  }
};
$("form").onsubmit = async e => {
  e.preventDefault();
  $("submit").disabled = true;
  try {
    const spec = Object.fromEntries([...new FormData(e.target)].map(([k,v]) => [k, Number(v)]));
    const run = await request("/api/runs", spec);
    selected = run.id;
    $("filter").value = "";
    $("dialog").close();
    await refresh();
  } catch (error) { $("formError").textContent = error.message; }
  finally { $("submit").disabled = false; }
};
poll();
async function poll() {
  await refresh();
  setTimeout(poll, snapshot?.runs.some(active) ? 300 : 1800);
}
