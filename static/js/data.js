async function fetchJSON(url){
  const r = await fetch(url);
  if(!r.ok){
    const contentType = r.headers.get('content-type') || '';
    let message = await r.text();
    if(contentType.includes('application/json')){
      try{ const parsed = JSON.parse(message); message = parsed.error || parsed.message || message; }catch(_){ }
    }
    throw new Error(message);
  }
  return r.json();
}

function makeBar(id, labels, data, color){
  const ctx=document.getElementById(id).getContext('2d');
  return new Chart(ctx,{type:'bar',data:{labels,datasets:[{data,backgroundColor:color||'#22d1ee'}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:'#9fb7c0'}},y:{ticks:{color:'#9fb7c0'}}},backgroundColor:'#fff'});}
}
function makePie(id, labels, data, colors){
  const ctx=document.getElementById(id).getContext('2d');
  return new Chart(ctx,{type:'doughnut',data:{labels,datasets:[{data,backgroundColor:colors||['#22d1ee','#ff6f61','#ffb347','#6dd3b5','#8a6eff']}]},options:{plugins:{legend:{labels:{color:'#e8f3f5'}}},backgroundColor:'#fff'}});}
}
function makeLine(id, labels, data){
  const ctx=document.getElementById(id).getContext('2d');
  return new Chart(ctx,{type:'line',data:{labels,datasets:[{data,fill:false,borderColor:'#22d1ee',tension:0.25}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:'#9fb7c0'}},y:{ticks:{color:'#9fb7c0'}}},backgroundColor:'#fff'}});}
}

(async function init(){
  try{
    const [d, overview]=await Promise.all([
      fetchJSON('/api/distributions'),
      fetchJSON('/api/overview')
    ]);

    const hospitals = overview.by_source.map(s=>`<li>${s.source_dataset}: ${s.patients.toLocaleString()} patients, stroke ${s.stroke_rate}%</li>`).join('');
    document.getElementById('hospital-list').innerHTML = hospitals;
    const snapshot = [
      `Total patients: ${overview.total_patients.toLocaleString()}`,
      `Stroke rate: ${overview.stroke_rate}%`,
      `Features: 10`,
      `Clients: ${overview.hero.clients}`
    ].map(x=>`<li>${x}</li>`).join('');
    document.getElementById('data-snapshot').innerHTML = snapshot;

    makePie('chart-label', Object.keys(d.label), Object.values(d.label));
    makePie('chart-source', Object.keys(d.by_source), Object.values(d.by_source));
    makePie('chart-smoking', Object.keys(d.smoking), Object.values(d.smoking));
    makePie('chart-residence', Object.keys(d.residence), Object.values(d.residence));
    makePie('chart-married', Object.keys(d.married), Object.values(d.married));
    makeBar('chart-work', Object.keys(d.work), Object.values(d.work), '#ff6f61');

    const ageLabels=d.age.bins.slice(0,-1).map((v,i)=>`${d.age.bins[i]}-${d.age.bins[i+1]-1}`);
    makeLine('chart-age', ageLabels, d.age.counts);
    const gLabels=d.glucose.bins.slice(0,-1).map((v,i)=>`${d.glucose.bins[i]}-${d.glucose.bins[i+1]-1}`);
    makeLine('chart-glucose', gLabels, d.glucose.counts);
    const bLabels=d.bmi.bins.slice(0,-1).map((v,i)=>`${d.bmi.bins[i]}-${d.bmi.bins[i+1]-1}`);
    makeLine('chart-bmi', bLabels, d.bmi.counts);

    const combLabels=d.comorbidity.map(x=>`HTN:${x.a}/Heart:${x.b}`);
    const combCounts=d.comorbidity.map(x=>x.count);
    makeBar('chart-comorb', combLabels, combCounts, '#8a6eff');
  }catch(e){console.error(e);}
})();
