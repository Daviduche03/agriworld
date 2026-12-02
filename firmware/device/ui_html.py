# ui_html.py -- production-grade dashboard served by the ESP32-S3 (no external assets).

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgriWorld · World-Model Lab</title>
<style>
:root{
  --bg:#f6f8fb; --surface:#ffffff; --border:#e3e8f0; --border-2:#d5dce8;
  --text:#111827; --text-2:#5b6675; --text-3:#8a94a6;
  --accent:#2563eb; --accent-hover:#1d4ed8; --accent-soft:#eff6ff;
  --ok:#16a34a; --ok-soft:#f0fdf4; --warn:#d97706; --warn-soft:#fffbeb; --bad:#dc2626; --bad-soft:#fef2f2;
  --radius:10px; --radius-s:7px;
  --shadow:0 1px 2px rgba(16,24,40,.05), 0 1px 3px rgba(16,24,40,.08);
  --shadow-lg:0 10px 24px rgba(16,24,40,.10);
  --mono:ui-monospace,SFMono-Regular,Menlo,monospace;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);-webkit-font-smoothing:antialiased}

/* top bar */
.topbar{position:sticky;top:0;z-index:10;background:var(--surface);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:16px;padding:0 24px;height:58px}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.brand-mark{width:34px;height:34px;border-radius:9px;background:linear-gradient(135deg,#2563eb,#38bdf8);display:flex;align-items:center;justify-content:center;flex:none}
.brand-mark svg{width:20px;height:20px}
.brand-name{font-weight:700;font-size:15px;letter-spacing:.2px;white-space:nowrap}
.brand-sub{font-size:11.5px;color:var(--text-3);margin-top:1px;white-space:nowrap}
.chips{display:flex;gap:8px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--text-2);background:var(--bg);border:1px solid var(--border);border-radius:999px;padding:4px 10px;white-space:nowrap}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok)}
.dot.off{background:#cbd5e1}

/* tabs */
.tabs{display:flex;gap:2px;padding:0 24px;max-width:1080px;margin:0 auto;border-bottom:1px solid var(--border)}
.tab{appearance:none;background:none;border:none;cursor:pointer;font:inherit;font-size:13.5px;font-weight:500;color:var(--text-2);padding:14px 14px 12px;position:relative;white-space:nowrap}
.tab:hover{color:var(--text)}
.tab.active{color:var(--text);font-weight:600}
.tab.active::after{content:"";position:absolute;left:10px;right:10px;bottom:-1px;height:2px;border-radius:2px;background:var(--accent)}

/* layout */
main{max-width:1080px;margin:0 auto;padding:24px 24px 56px}
.panel{display:none}
.panel.show{display:block}
.page-head{margin-bottom:22px}
.page-head h1{font-size:20px;margin:0 0 4px;letter-spacing:-.2px}
.page-head p{margin:0;color:var(--text-2);font-size:13.5px;max-width:760px}

/* sections / cards */
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow);padding:20px;margin-bottom:18px}
.card-title{font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.6px;color:var(--text-3);margin:0 0 14px;display:flex;align-items:center;gap:8px}
.card-title .n{display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;background:var(--accent-soft);color:var(--accent);font-size:11px;font-weight:700}
.fields{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}
.field{display:flex;flex-direction:column;gap:5px;font-size:12.5px}
.field-label{font-weight:600;color:var(--text)}
.field-hint{font-size:11px;color:var(--text-3);line-height:1.35}
input,select{width:100%;background:#fff;color:var(--text);border:1px solid var(--border-2);border-radius:var(--radius-s);padding:8px 10px;font-size:13px;font-family:inherit;transition:border-color .12s, box-shadow .12s}
input:focus,select:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(37,99,235,.15)}
input:disabled,select:disabled{background:var(--bg);color:var(--text-3)}

/* action row */
.actions{display:flex;align-items:center;gap:14px;margin-top:18px;flex-wrap:wrap}
.btn{appearance:none;border:none;cursor:pointer;font:inherit;font-size:13.5px;font-weight:600;border-radius:var(--radius-s);padding:9px 18px;background:var(--accent);color:#fff;transition:background .12s, transform .05s;display:inline-flex;align-items:center;gap:8px}
.btn:hover{background:var(--accent-hover)}
.btn:active{transform:translateY(.5px)}
.btn:focus-visible{outline:none;box-shadow:0 0 0 3px rgba(37,99,235,.35)}
.btn:disabled{background:#93c5fd;cursor:wait}
.btn .spinner{display:none;width:13px;height:13px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite}
.btn:disabled .spinner{display:inline-block}
@keyframes spin{to{transform:rotate(360deg)}}
.status{font-size:12.5px;color:var(--text-3)}
.status.done{color:var(--ok)}
.status.err{color:var(--bad)}

/* metric cards */
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin-top:20px}
.metric{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow);padding:14px 16px}
.metric-label{font-size:11.5px;font-weight:600;color:var(--text-3);text-transform:uppercase;letter-spacing:.5px}
.metric-value{font-size:22px;font-weight:700;margin-top:5px;letter-spacing:-.3px;font-variant-numeric:tabular-nums}
.metric-hint{font-size:11px;color:var(--text-3);margin-top:3px}
.metric.ok .metric-value{color:var(--ok)}
.metric.warn .metric-value{color:var(--warn)}
.metric.bad .metric-value{color:var(--bad)}

/* insight callout */
.insight{display:flex;gap:10px;background:var(--accent-soft);border:1px solid #bfdbfe;border-radius:var(--radius);padding:12px 14px;font-size:13px;margin-top:16px}
.insight b{color:var(--accent)}
.insight.hidden{display:none}

/* table */
.tbl-wrap{overflow-x:auto;margin-top:18px}
table{width:100%;border-collapse:collapse;font-size:13px}
thead th{background:var(--bg);color:var(--text-2);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.5px;text-align:left;padding:9px 12px;border-bottom:1px solid var(--border)}
tbody td{padding:10px 12px;border-bottom:1px solid var(--border);font-variant-numeric:tabular-nums}
tbody tr:hover{background:#f8fafc}
td.num,th.num{text-align:right}
.mono{font-family:var(--mono);font-size:12.5px}

/* chart */
.chart-wrap{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow);padding:16px;margin-top:18px}
canvas{width:100%;height:280px;display:block}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:var(--text-2);margin-top:10px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}

/* note / footer */
.note{font-size:12.5px;color:var(--text-2);margin-top:18px;border-left:3px solid var(--border-2);padding:6px 12px;line-height:1.5}
.note b{color:var(--text)}
footer{max-width:1080px;margin:0 auto;padding:0 24px 32px;font-size:11.5px;color:var(--text-3)}
footer .sep{margin:0 6px}
.log{font-family:var(--mono);font-size:12px;color:var(--text-2);margin-top:14px;min-height:16px}
.log .dot-p{color:var(--ok)}
.callout{display:flex;gap:10px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow);padding:14px 16px;font-size:13px;margin:0 0 22px}
.callout svg{flex:none;margin-top:1px}
.callout b{color:var(--text)}
</style>
</head>
<body>

<nav class="topbar">
  <div class="brand">
    <div class="brand-mark"><svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><path d="M12 22V8M12 8C12 4 8 2 4 2c0 4 2 8 8 8zM12 14c0-4 4-6 8-6 0 4-2 8-8 8z" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
    <div><div class="brand-name">AgriWorld</div><div class="brand-sub">World-Model Lab · ESP32-S3</div></div>
  </div>
  <div class="chips">
    <span class="chip"><span class="dot" id="onlineDot"></span><span id="onlineText">Connecting…</span></span>
    <span class="chip">GRU world model</span>
    <span class="chip" id="chipMem">—</span>
  </div>
</nav>

<div class="tabs">
  <button class="tab active" id="tabPredict">Predict tomorrow</button>
  <button class="tab" id="tabScenario">What-if scenario</button>
  <button class="tab" id="tabEvaluate">Season strategies</button>
</div>

<main>
<div class="callout">
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01" stroke-linecap="round"/></svg>
  <span>A trained neural <b>world model</b> of a maize crop runs entirely on this chip.
  Give it today&rsquo;s soil, crop and weather and it predicts tomorrow &mdash; then explore
  what-if watering and whole-season strategies. <b>Note:</b> validated in simulation, not on a farm,
  so treat it as a decision aid.</span>
</div>

<div class="panel show" id="pPredict">
  <div class="page-head">
    <h1>Predict tomorrow</h1>
    <p>Enter today&rsquo;s field state and weather, then run one step of the learned model to see tomorrow&rsquo;s soil water, stress and growth.</p>
  </div>

  <div class="card">
    <h2 class="card-title"><span class="n">1</span> Field state</h2>
    <div class="fields">
      <label class="field"><span class="field-label">Soil water content</span>
        <input id="pSwc" type="number" step="0.01" value="0.18">
        <span class="field-hint">0.12 = wilting point · 0.30 = full (field capacity)</span></label>
      <label class="field"><span class="field-label">Soil water depletion</span>
        <input id="pDep" type="number" value="73">
        <span class="field-hint">mm removed from the soil&rsquo;s water reservoir · 0 = full</span></label>
      <label class="field"><span class="field-label">Heat units (GDD)</span>
        <input id="pGdd" type="number" value="757">
        <span class="field-hint">growing degree days so far · maize silks ~900</span></label>
      <label class="field"><span class="field-label">Growth stage</span>
        <input id="pStage" type="number" step="0.01" value="0.82">
        <span class="field-hint">0 = planted · 1 = vegetative phase complete</span></label>
      <label class="field"><span class="field-label">Biomass</span>
        <input id="pBio" type="number" value="1595">
        <span class="field-hint">above-ground dry matter, kg/ha</span></label>
      <label class="field"><span class="field-label">Water stress</span>
        <input id="pStress" type="number" step="0.01" value="0.68">
        <span class="field-hint">1 = no stress · lower = drought-stressed</span></label>
    </div>
  </div>

  <div class="card">
    <h2 class="card-title"><span class="n">2</span> Weather &amp; irrigation</h2>
    <div class="fields">
      <label class="field"><span class="field-label">Min temperature</span>
        <input id="pTmin" type="number" value="22.1">
        <span class="field-hint">°C</span></label>
      <label class="field"><span class="field-label">Max temperature</span>
        <input id="pTmax" type="number" value="31.5">
        <span class="field-hint">°C</span></label>
      <label class="field"><span class="field-label">Rain today</span>
        <input id="pRain" type="number" value="5">
        <span class="field-hint">mm</span></label>
      <label class="field"><span class="field-label">Evapotranspiration (ET0)</span>
        <input id="pEto" type="number" value="11.7">
        <span class="field-hint">mm · crop + soil water loss rate</span></label>
      <label class="field"><span class="field-label">Irrigate today</span>
        <input id="pIrr" type="number" value="0">
        <span class="field-hint">mm you add · your decision</span></label>
    </div>
  </div>

  <div class="actions">
    <button class="btn" id="pRun"><span class="spinner"></span>Run prediction</button>
    <span class="status" id="pStatus"></span>
  </div>

  <div class="metrics" id="pCards"></div>
  <div class="insight hidden" id="pRead"></div>
  <div class="log" id="log"></div>
</div>

<div class="panel" id="pScenario">
  <div class="page-head">
    <h1>What-if scenario</h1>
    <p>Roll the season forward under a chosen climate and watering plan. Each day is one neural-net step — longer runs take longer.</p>
  </div>

  <div class="card">
    <h2 class="card-title"><span class="n">1</span> Climate</h2>
    <div class="fields">
      <label class="field"><span class="field-label">Days to simulate</span>
        <input id="sDays" type="number" value="10" min="1" max="365">
        <span class="field-hint">more days = more compute time</span></label>
      <label class="field"><span class="field-label">Climate profile</span>
        <select id="sProfile">
          <option value="seasonal">Seasonal · warm, some rain</option>
          <option value="drought">Drought · almost no rain</option>
          <option value="intermittent">Intermittent · wet/dry patches</option>
          <option value="heavy_rain">Heavy rain · large storms</option>
          <option value="normal">Normal · mild</option>
        </select>
        <span class="field-hint">determines the synthetic daily weather</span></label>
      <label class="field"><span class="field-label">Weather seed</span>
        <input id="sSeed" type="number" value="3">
        <span class="field-hint">same seed = same weather series</span></label>
    </div>
  </div>

  <div class="card">
    <h2 class="card-title"><span class="n">2</span> Irrigation plan</h2>
    <div class="fields">
      <label class="field"><span class="field-label">Plan</span>
        <select id="sMode">
          <option value="single">Water once (day 1)</option>
          <option value="fixed">Water every N days</option>
          <option value="policy">Follow a watering rule</option>
        </select></label>
      <label class="field"><span class="field-label">Amount per watering</span>
        <input id="sAmt" type="number" value="30">
        <span class="field-hint">mm</span></label>
      <label class="field"><span class="field-label">Interval (fixed plan)</span>
        <input id="sInt" type="number" value="14">
        <span class="field-hint">water every this many days</span></label>
      <label class="field" style="grid-column:1/-1"><span class="field-label">Watering rule (when plan = &ldquo;Follow a watering rule&rdquo;)</span>
        <select id="sPolicy">
          <option value="rainfed">Rainfed · never water</option>
          <option value="fixed">Fixed · 15 mm every 14 days</option>
          <option value="threshold">Threshold · water when soil water &lt; 40%</option>
          <option value="constant">Constant · 10 mm every day</option>
          <option value="rule">Model rule · water 25 mm only when model predicts depletion &gt; 99 mm</option>
        </select></label>
    </div>
  </div>

  <div class="actions">
    <button class="btn" id="sRun"><span class="spinner"></span>Run rollout</button>
    <span class="status" id="sStatus"></span>
  </div>

  <div class="chart-wrap">
    <canvas id="sChart" height="280"></canvas>
    <div class="legend">
      <span><i style="background:#2563eb"></i>Soil water</span>
      <span><i style="background:#16a34a"></i>Depletion (mm)</span>
      <span><i style="background:#f59e0b"></i>Water stress</span>
    </div>
  </div>

  <div class="metrics" id="sCards"></div>
  <div class="note" id="sNote"></div>
  <div class="log" id="log2"></div>
</div>

<div class="panel" id="pEvaluate">
  <div class="page-head">
    <h1>Season strategies</h1>
    <p>Simulate each watering strategy through an entire season with the same weather, and compare water use, yield and stress. Results appear as each strategy finishes.</p>
  </div>

  <div class="card">
    <h2 class="card-title"><span class="n">1</span> Season</h2>
    <div class="fields">
      <label class="field"><span class="field-label">Climate profile</span>
        <select id="eProfile">
          <option value="seasonal">Seasonal · warm, some rain</option>
          <option value="drought">Drought · almost no rain</option>
          <option value="intermittent">Intermittent · wet/dry patches</option>
          <option value="heavy_rain">Heavy rain · large storms</option>
          <option value="normal">Normal · mild</option>
        </select></label>
      <label class="field"><span class="field-label">Weather seed</span>
        <input id="eSeed" type="number" value="3">
        <span class="field-hint">same seed = same weather</span></label>
      <label class="field"><span class="field-label">Season length</span>
        <input id="eDays" type="number" value="180" min="30" max="300">
        <span class="field-hint">days · shorter = faster</span></label>
    </div>
  </div>

  <div class="card">
    <h2 class="card-title"><span class="n">2</span> Strategies</h2>
    <div style="display:flex;flex-wrap:wrap;gap:10px">
      <label class="strat"><input type="checkbox" id="eRain" checked><span><b>Rainfed</b><small>never waters</small></span></label>
      <label class="strat"><input type="checkbox" id="eFixed"><span><b>Fixed schedule</b><small>15 mm every 14 days</small></span></label>
      <label class="strat"><input type="checkbox" id="eThresh"><span><b>Threshold</b><small>water when soil &lt; 40%</small></span></label>
      <label class="strat"><input type="checkbox" id="eRule" checked><span><b>Model rule</b><small>water only when model says too dry</small></span></label>
    </div>
  </div>

  <div class="actions">
    <button class="btn" id="eRun"><span class="spinner"></span>Evaluate season</button>
    <span class="status" id="eStatus"></span>
  </div>

  <div class="tbl-wrap" id="eWrap" style="display:none">
    <table><thead><tr>
      <th>Strategy</th><th class="num">Water (mm)</th><th class="num">Yield (t/ha)</th>
      <th class="num">Avg stress</th><th class="num">Efficiency (kg/mm)</th>
    </tr></thead><tbody id="eBody"></tbody></table>
  </div>

  <div class="note hidden" id="eNote"></div>
  <div class="log" id="log3"></div>
</div>
</main>

<footer>
  AgriWorld world-model lab · GRU 128·2 · int8 fixed-point inference on ESP32-S3
  <span class="sep">·</span> endpoints <span class="mono">/api/info /api/predict /api/scenario /api/evaluate</span>
</footer>

<script>
const $=id=>document.getElementById(id);
const TONE=document.createElement("div");

function tab(t){
  ["predict","scenario","evaluate"].forEach(function(x){
    const id=x[0].toUpperCase()+x.slice(1);
    $("p"+id).classList.toggle("show",x===t);
    $("tab"+id).classList.toggle("active",x===t);
  });
}
function setStatus(el,msg,state){
  el.textContent=msg||"";
  el.className="status"+(state?" "+state:"");
}
function log(id,msg){ $(id).textContent=(msg||"")?("> "+msg):""; }
function state6(){return [$("pSwc").value,$("pDep").value,$("pGdd").value,$("pStage").value,$("pBio").value,$("pStress").value].map(Number);}
async function jpost(url,data){
  const ctl=new AbortController();
  const to=setTimeout(()=>ctl.abort(),150000);
  try{
    const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data),signal:ctl.signal});
    return await r.json();
  }finally{clearTimeout(to);}
}
function metric(label,value,tone,hint){
  const cls = tone==="ok"?"ok":(tone==="warn"?"warn":(tone==="bad"?"bad":""));
  return '<div class="metric '+cls+'"><div class="metric-label">'+label+'</div><div class="metric-value">'+value+'</div><div class="metric-hint">'+(hint||"")+'</div></div>';
}
function stressTone(s){return s>0.8?"ok":(s>0.6?"warn":"bad");}

async function predict(){
  const st=$("pStatus"),lg="log";
  setStatus(st,"Running the world model…");
  $("pRun").disabled=true;
  try{
    const d=await jpost("/api/predict",{state:state6(),
      weather:[+$("pTmin").value,+$("pTmax").value,+$("pRain").value,+$("pEto").value],
      irrigation:+$("pIrr").value});
    const p=d.prediction;
    $("pCards").innerHTML=
      metric("Soil water tomorrow",p.swc_frac.toFixed(3),p.depletion_mm<99?"ok":"warn","0.12 wilted · 0.30 full")+
      metric("Soil depletion",""+p.depletion_mm.toFixed(0)+" mm",p.depletion_mm<99?"ok":"warn","above ~99 mm = crop can't easily drink")+
      metric("Water stress tomorrow",p.stress_factor.toFixed(2),stressTone(p.stress_factor),"1 = fine · < 0.6 = stressed")+
      metric("Biomass tomorrow",Math.round(p.biomass_kg_ha)+" kg/ha","","predicted plant growth");
    let note="";
    if(p.depletion_mm>99) note="The model predicts soil depletion passes 99 mm (readily available water) tomorrow — watering today is justified.";
    else note="The model predicts soil stays above the readily available water level (99 mm) — no urgent need to water.";
    $("pRead").innerHTML="<b>Verdict:</b> "+note+" <span style='color:#8a94a6'>(model prediction, not field data)</span>";
    $("pRead").classList.remove("hidden");
    setStatus(st,"Complete", "done");
    log(lg,"predicted tomorrow: swc "+p.swc_frac.toFixed(3)+" · stress "+p.stress_factor.toFixed(3));
  }catch(e){ setStatus(st,"Failed: "+e,"err"); log(lg,"error: "+e); }
  $("pRun").disabled=false;
}

function irrigationFor(mode){
  if(mode==="policy") return {irrigation_mode:"policy",policy:$("sPolicy").value};
  if(mode==="fixed"){
    const amt=+$("sAmt").value,intv=+$("sInt").value,days=+$("sDays").value;
    const sch=[]; for(let i=0;i<days;i++) sch.push(i%intv===0?amt:0);
    return {irrigation_mode:"schedule",irrigation:sch};
  }
  return {irrigation_mode:"single",irrigation:+$("sAmt").value};
}
async function scenario(){
  const st=$("sStatus"),lg="log2";
  setStatus(st,"Simulating "+$("sDays").value+" days…");
  $("sRun").disabled=true;
  try{
    const d=await jpost("/api/scenario",Object.assign({
      state:state6(),n_days:+$("sDays").value,
      profile:$("sProfile").value,seed:+$("sSeed").value,
    },irrigationFor($("sMode").value)));
    drawTraj(d.trajectory);
    const s=d.summary;
    $("sCards").innerHTML=
      metric("Water used",s.water_mm+" mm","","total irrigation over the run")+
      metric("Estimated yield",s.yield_t_ha+" t/ha",s.yield_t_ha>8?"ok":(s.yield_t_ha>5?"warn":"bad"),"tonnes per hectare")+
      metric("Average stress",s.mean_stress.toFixed(2),stressTone(s.mean_stress),"1 = no stress · 0 = wilted")+
      metric("Final biomass",Math.round(s.final_biomass)+" kg/ha","","plant dry matter at end");
    $("sNote").innerHTML="<b>How to read this:</b> the blue soil-water line sinking toward 0.12 (wilting point) drives the orange stress line down. "+
      "Depletion (green) above ~99 mm means the crop can no longer easily reach water. "+
      "Yield is estimated from daily stress (FAO-33). <b>These numbers are the learned model&rsquo;s world, not a physics simulator.</b>";
    setStatus(st,"Complete","done");
    log(lg,"rollout done · water "+s.water_mm+" mm · yield "+s.yield_t_ha+" t/ha");
  }catch(e){ setStatus(st,"Failed: "+e,"err"); log(lg,"error: "+e); }
  $("sRun").disabled=false;
}
function drawTraj(t){
  const c=$("sChart"),ctx=c.getContext("2d");
  const W=c.width=Math.max(c.clientWidth,320),H=c.height=280,padL=44,padR=14,padT=16,padB=28;
  ctx.clearRect(0,0,W,H);
  const ranges={swc:[0.1,0.3],dep:[0,200],stress:[0,1]};
  const cols={swc:"#2563eb",dep:"#16a34a",stress:"#f59e0b"};
  const n=t.length, maxD=Math.max(1,n-1);
  const iw=W-padL-padR, ih=H-padT-padB;
  function X(i){return padL+iw*i/maxD;}
  function Y(series,v){return padT+ih*(1-(v-ranges[series][0])/(ranges[series][1]-ranges[series][0]));}
  ctx.font="10px "+"ui-monospace,Menlo,monospace";
  ctx.strokeStyle="#e3e8f0";ctx.fillStyle="#8a94a6";
  for(let g=0;g<=4;g++){
    const gy=padT+ih*g/4;
    ctx.beginPath();ctx.moveTo(padL,gy);ctx.lineTo(W-padR,gy);ctx.stroke();
    ctx.fillText(((0.3-0.1)*(1-g/4)).toFixed(1),6,gy+3); // left ticks (swc scale)
  }
  for(let g=0;g<=4;g++){
    const gx=X(g*maxD/4);
    ctx.beginPath();ctx.moveTo(gx,padT);ctx.lineTo(gx,H-padB);ctx.stroke();
    ctx.fillText(Math.round(g*maxD/4)+" d",gx-8,H-padB+14);
  }
  for(const s in ranges){
    ctx.strokeStyle=cols[s];ctx.lineWidth=2;ctx.beginPath();
    t.forEach(function(p,i){const px=X(i),py=Y(s,p[s]);i?ctx.lineTo(px,py):ctx.moveTo(px,py);});
    ctx.stroke();
  }
  ctx.lineWidth=1;
}
async function evaluate(){
  const st=$("eStatus"),lg="log3";
  const pols=[];
  if($("eRain").checked)pols.push("rainfed");
  if($("eFixed").checked)pols.push("fixed");
  if($("eThresh").checked)pols.push("threshold");
  if($("eRule").checked)pols.push("rule");
  if(!pols.length){setStatus(st,"Select at least one strategy","err");return;}
  $("eBody").innerHTML="";
  $("eWrap").style.display="block";
  $("eNote").classList.add("hidden");
  $("eRun").disabled=true;
  setStatus(st,"Running strategy 1 of "+pols.length+"…");
  try{
    for(let k=0;k<pols.length;k++){
      setStatus(st,"Running "+(k+1)+" of "+pols.length+": "+pols[k]+" (~30 s)…");
      log(lg,"simulating "+$("eDays").value+" days with "+pols[k]+" …");
      const d=await jpost("/api/evaluate",{profile:$("eProfile").value,seed:+$("eSeed").value,n_days:+$("eDays").value,policies:[pols[k]]});
      const r=d.results[0];
      const tr=document.createElement("tr");
      tr.innerHTML="<td><b>"+r.policy+"</b></td><td class=num>"+r.water_mm+"</td><td class=num>"+r.yield_t_ha+"</td><td class=num>"+r.mean_stress+"</td><td class=num>"+r.wue_kg_per_mm+"</td>";
      $("eBody").appendChild(tr);
      log(lg,"done: "+r.policy+" · water "+r.water_mm+" mm · yield "+r.yield_t_ha+" t/ha");
    }
    $("eNote").innerHTML="<b>How to read this:</b> <b>Rainfed</b> spends nothing but usually yields least. "+
      "<b>Threshold</b> waters whenever soil is dry — high yield but can waste thousands of mm. "+
      "<b>Model rule</b> waters only when the model says soil is getting too dry, aiming for most of the yield with far less water. "+
      "Yield is estimated from predicted daily stress (FAO-33); weather is synthetic and seeded for reproducibility. "+
      "<b>The environment here is the learned model itself — simulation only.</b>";
    $("eNote").classList.remove("hidden");
    setStatus(st,"Complete","done");
  }catch(e){ setStatus(st,"Failed: "+e,"err"); log(lg,"error: "+e); }
  $("eRun").disabled=false;
}

(function init(){
  $("tabPredict").onclick=function(){tab("predict");};
  $("tabScenario").onclick=function(){tab("scenario");};
  $("tabEvaluate").onclick=function(){tab("evaluate");};
  $("pRun").onclick=predict;
  $("sRun").onclick=scenario;
  $("eRun").onclick=evaluate;
  fetch("/api/info").then(function(r){return r.json();}).then(function(info){
    $("chipMem").textContent="mem "+Math.round(info.free_mem/1e6)+" MB free";
    $("onlineText").textContent="Online";
  }).catch(function(){
    $("onlineText").textContent="Offline";
    $("onlineDot").classList.add("off");
  });
})();
</script>
</body>
</html>
"""
