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

function renderImportance(list){
  if(!list || !list.length) return;
  const labels=list.map(x=>x.feature);
  const data=list.map(x=>Math.abs(x.importance));
  const ctx=document.getElementById('chart-importance').getContext('2d');
  new Chart(ctx,{type:'bar',data:{labels,datasets:[{data,backgroundColor:'#22d1ee'}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:'#9fb7c0', maxRotation:60, minRotation:45}},y:{ticks:{color:'#9fb7c0'}}},backgroundColor:'#fff'}});
}

async function init(){
  try{
    const overview=await fetchJSON('/api/overview');
    const metrics=[`Target accuracy ~0.988`, `Clients: ${overview.hero.clients}`, `Privacy score: ${overview.hero.privacy_score}`];
    document.getElementById('metric-list').innerHTML = metrics.map(m=>`<li>${m}</li>`).join('');
  }catch(e){ console.error(e); }
}

init();
