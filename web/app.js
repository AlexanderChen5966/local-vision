// 記帳頁：選圖 → 一張一張送後端 → 顯示品項（類別可改）→ 各類別總額、下載 CSV。模型與環境頁：狀態與載入／卸載。
"use strict";

const $ = (sel) => document.querySelector(sel);
const COLUMNS = ["日期", "店名", "品名", "數量", "金額", "類別", "信心", "判斷來源"];

let categories = [];
let connected = false;
let running = false;
let seq = 0;
const receipts = []; // {id, name, dataUrl, status: pending|done|error, result, el}

// ---- 小工具：一律用 textContent 放使用者或模型給的文字 ----
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  for (const c of children) if (c != null) el.append(c);
  return el;
}
const money = (n) => n.toLocaleString("zh-TW");

function addLog(text, kind = "info") {
  const li = h("li", { class: kind, text: `${new Date().toLocaleTimeString("zh-TW", { hour12: false })}  ${text}` });
  $("#logs").prepend(li);
}

async function call(method, url, body) {
  const r = await fetch(url, {
    method, headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `${r.status} ${r.statusText}`);
  return data;
}

// ---- 分頁 ----
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
  $("#page-ledger").hidden = b.dataset.page !== "ledger";
  $("#page-env").hidden = b.dataset.page !== "env";
  if (b.dataset.page === "env") loadEnv();
}));

// ---- 狀態（連線、Laya 有沒有裝）----
async function loadEnv() {
  let env;
  try {
    env = await call("GET", "/api/env");
  } catch {
    setConn(false);
    return;
  }
  setConn(true);
  categories = env.categories;
  const laya = env.laya;
  $("#laya").disabled = !laya.installed;
  $("#laya-hint").textContent = !laya.installed ? "（沒安裝：uv sync --extra laya 後用 uv run --extra laya lv-web 啟動）"
    : laya.loaded ? "（已載入）" : "（第一張會先載入並 fit，約半分鐘）";
  if (!laya.installed) $("#laya").checked = false;
  renderEnv(env);
}

function setConn(on) {
  connected = on;
  const el = $("#conn");
  el.textContent = on ? "已連線" : "未連線";
  el.className = `pill ${on ? "on" : "off"}`;
  updateButtons();
}

function renderEnv(env) {
  const o = env.ollama;
  const oc = $("#env-ollama");
  oc.querySelector(".status").replaceChildren(!o.running ? h("span", { class: "bad", text: "Ollama 沒有在跑：請打開 Ollama App 或執行 ollama serve" })
    : !o.has_model ? h("span", { class: "bad", text: `沒有下載 ${o.model}：執行 ollama pull ${o.model}` })
    : h("span", { class: "ok", text: `Ollama 在跑，模型 ${o.model}` }));
  oc.querySelector(".detail").replaceChildren(...(o.running
    ? [h("li", { text: `記憶體裡的模型：${o.loaded.length ? o.loaded.join("、") : "無"}` })] : []));

  const l = env.laya;
  $("#env-laya .status").replaceChildren(!l.installed
    ? h("span", { class: "bad", text: "沒有安裝 Laya（選用）：uv sync --extra laya，再用 uv run --extra laya lv-web 啟動" })
    : l.loaded ? h("span", { class: "ok", text: `已載入並 fit：${l.info.n_fit} 筆訓練、${l.info.n_calibrate} 筆校準（花了 ${l.info.seconds}s）` })
    : h("span", { class: "muted", text: `已安裝、尚未載入（fit 標註 ${l.fit_rows} 筆）` }));
  document.querySelectorAll("#env-laya button").forEach((b) => { b.disabled = !l.installed; });
}

document.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", async () => {
  b.disabled = true;
  $("#env-msg").textContent = "處理中…";
  try {
    const r = await call("POST", `/api/${b.dataset.act}`);
    $("#env-msg").textContent = r.msg;
    addLog(r.msg);
  } catch (e) {
    $("#env-msg").textContent = e.message;
    addLog(e.message, "error");
  }
  b.disabled = false;
  loadEnv();
}));
$("#env-refresh").addEventListener("click", loadEnv);

// ---- 選圖 ----
function addFiles(files) {
  for (const f of files) {
    if (!f.type.startsWith("image/")) {
      addLog(`略過不是圖片的檔案：${f.name}`, "warn");
      continue;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const r = { id: ++seq, name: f.name, dataUrl: reader.result, status: "pending", result: null };
      receipts.push(r);
      renderReceipt(r);
      renderQueue();
    };
    reader.readAsDataURL(f);
  }
}
const drop = $("#drop");
$("#files").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); addFiles(e.dataTransfer.files); });

function renderQueue() {
  const pending = receipts.filter((r) => r.status === "pending");
  $("#queue").replaceChildren(...pending.map((r) => h("img", { src: r.dataUrl, alt: r.name, title: r.name })));
  updateButtons();
}

function updateButtons() {
  const pending = receipts.some((r) => r.status === "pending");
  $("#run").disabled = !connected || running || !pending;
  $("#run").textContent = running ? "記帳中…" : "開始記帳";
  $("#clear").disabled = running;
}

// ---- 記帳 ----
$("#run").addEventListener("click", async () => {
  running = true;
  updateButtons();
  const useLaya = $("#laya").checked;
  const todo = receipts.filter((r) => r.status === "pending");
  for (const [i, r] of todo.entries()) {
    if (!receipts.includes(r)) continue; // 處理中被移除
    $("#state").textContent = `處理第 ${i + 1}/${todo.length} 張：${r.name}${useLaya && i === 0 ? "（Laya 第一次會先載入並 fit）" : ""}`;
    r.el.classList.add("pending");
    try {
      r.result = await call("POST", "/api/ledger", { name: r.name, image: r.dataUrl, laya: useLaya });
      r.status = r.result.ok ? "done" : "error";
      if (r.result.ok) {
        const n = r.result.rows.filter((x) => x["判斷來源"] === "laya").length;
        const items = r.result.rows.filter((x) => x["判斷來源"]).length;
        addLog(`${r.name}：${r.result.store}，${items} 項，${r.result.seconds}s${useLaya ? `（Laya 直接判 ${n} 項）` : ""}`);
      } else addLog(`${r.name}：${r.result.error}`, "error");
    } catch (e) {
      r.status = "error";
      r.result = { ok: false, error: e.message };
      addLog(`${r.name}：${e.message}`, "error");
    }
    renderReceipt(r);
    renderQueue();
    renderSummary();
  }
  running = false;
  $("#state").textContent = "待命";
  updateButtons();
  loadEnv();
});

$("#clear").addEventListener("click", () => {
  receipts.splice(0);
  $("#receipts").replaceChildren();
  renderQueue();
  renderSummary();
});

function sourceBadge(src) {
  if (!src) return "";
  return h("span", { class: `src ${src === "laya" ? "laya" : "vlm"}`, text: src === "laya" ? "Laya" : src });
}

function renderReceipt(r) {
  const img = h("img", { src: r.dataUrl, alt: r.name, onclick: () => zoom(r.dataUrl) });
  const remove = h("button", {
    type: "button", class: "secondary remove", text: "移除", onclick: () => {
      receipts.splice(receipts.indexOf(r), 1);
      r.el.remove();
      renderQueue();
      renderSummary();
    },
  });
  const body = h("div");
  const res = r.result;
  if (r.status === "pending") {
    body.append(h("div", { class: "head" }, h("b", { text: r.name }), h("span", { text: "等待記帳" }), remove));
  } else if (!res.ok) {
    body.append(h("div", { class: "head" }, h("b", { text: r.name }), remove), h("p", { class: "error", text: res.error }));
  } else {
    body.append(h("div", { class: "head" },
      h("b", { text: res.store }), h("span", { text: res.date }), h("span", { text: `合計 $${money(res.total)}` }),
      h("span", { text: `${res.seconds}s` }), remove));
    const tbody = h("tbody");
    for (const row of res.rows) {
      const discount = !row["判斷來源"];
      const cell = discount ? h("td", { text: row["類別"] }) : h("td", {}, categorySelect(row, () => {
        tr.classList.toggle("edited", row["類別"] !== row._orig);
        renderSummary();
      }));
      const tr = h("tr", { class: discount ? "discount" : "" },
        h("td", { text: row["品名"] }), h("td", { class: "num", text: row["數量"] }),
        h("td", { class: "num", text: money(row["金額"]) }), cell,
        h("td", { class: "num", text: row["信心"] === "" ? "" : Number(row["信心"]).toFixed(2) }),
        h("td", {}, sourceBadge(row["判斷來源"])));
      tbody.append(tr);
    }
    body.append(h("table", {},
      h("thead", {}, h("tr", {}, ...["品名", "數量", "金額", "類別", "信心", "判斷來源"].map((t) => h("th", { text: t })))),
      tbody));
    for (const w of res.warnings) body.append(h("p", { class: "warn", text: `⚠ ${w}` }));
  }
  const el = h("article", { class: "receipt" }, img, body);
  if (r.el) r.el.replaceWith(el);
  else $("#receipts").append(el);
  r.el = el;
}

function categorySelect(row, onChange) {
  row._orig ??= row["類別"];
  const sel = h("select", { "aria-label": `${row["品名"]} 的類別` },
    ...categories.map((c) => h("option", { value: c, text: c })));
  sel.value = row["類別"];
  sel.addEventListener("change", () => { row["類別"] = sel.value; onChange(); });
  return sel;
}

// ---- 總額與 CSV ----
function doneRows() {
  return receipts.filter((r) => r.status === "done").flatMap((r) => r.result.rows);
}

function renderSummary() {
  const done = receipts.filter((r) => r.status === "done");
  $("#summary").hidden = done.length === 0;
  if (!done.length) return;
  const rows = doneRows();
  const totals = Object.fromEntries(categories.map((c) => [c, 0]));
  for (const row of rows) totals[row["類別"]] = (totals[row["類別"]] ?? 0) + row["金額"];
  const max = Math.max(1, ...Object.values(totals).map(Math.abs));
  $("#bars").replaceChildren(...Object.entries(totals).map(([c, v]) => h("div", { class: "bar" },
    h("span", { text: c }),
    h("div", { class: "track" }, h("div", { class: "fill", style: `width:${(Math.max(0, v) / max) * 100}%` })),
    h("span", { class: "amt", text: `$${money(v)}` }))));
  const sum = Object.values(totals).reduce((a, b) => a + b, 0);
  const receiptSum = done.reduce((a, r) => a + r.result.total, 0);
  $("#grand").textContent = `合計 $${money(sum)}（${done.length} 張）`;
  $("#check").textContent = sum === receiptSum ? "" : `⚠ 收據合計是 $${money(receiptSum)}`;
  const items = rows.filter((x) => x["判斷來源"]);
  const byLaya = items.filter((x) => x["判斷來源"] === "laya").length;
  const edited = items.filter((x) => x._orig !== undefined && x["類別"] !== x._orig).length;
  $("#sources").textContent = (byLaya ? `Laya 直接判 ${byLaya}/${items.length} 項` : "")
    + (edited ? `${byLaya ? "，" : ""}手動改了 ${edited} 項` : "");
}

$("#csv").addEventListener("click", () => {
  const esc = (v) => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s; };
  const lines = [COLUMNS.join(","), ...doneRows().map((row) => COLUMNS.map((c) => esc(row[c])).join(","))];
  // 開頭加 BOM，Excel 才不會亂碼
  const blob = new Blob(["\ufeff" + lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
  const a = h("a", { href: URL.createObjectURL(blob), download: `記帳_${new Date().toISOString().slice(0, 10)}.csv` });
  a.click();
  URL.revokeObjectURL(a.href);
});

function zoom(src) {
  $("#zoom img").src = src;
  $("#zoom").showModal();
}
$("#zoom").addEventListener("click", () => $("#zoom").close());

loadEnv();
setInterval(loadEnv, 5000);
