const $ = id => document.getElementById(id);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const palette = ['#4e7253','#48718d','#b37b43','#a35647','#73734a','#52636e','#b25b76','#5d827c','#8b733f','#596e9b'];
const color = group => palette[(group - 1) % palette.length];
let result = null, page = 0, fileText = null, selectedGroup = null, config = null, busy = false;
const number = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : '—';
function sourceLink(url) {
  try { const parsed = new URL(url); return ['https:','http:'].includes(parsed.protocol) ? `<a class="link" href="${escapeHTML(parsed.href)}" target="_blank" rel="noopener">Дереккөзді ашу</a>` : ''; } catch { return ''; }
}
function message(id, value) { const el = $(id); el.textContent = value; el.hidden = !value; }
async function api(url, body) {
  let response;
  try { response = await fetch(url, body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}); }
  catch { throw Error('Сервермен байланыс жоқ. run.bat файлын іске қосып, бетті жаңартыңыз.'); }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw Error(typeof payload.detail === 'string' ? payload.detail : 'Сұрауды орындау мүмкін болмады. Деректер пішімін тексеріңіз.');
  return payload;
}
function table(headers, rows) {
  return `<table class="data-table"><thead><tr>${headers.map(h=>`<th scope="col">${escapeHTML(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(cell=>`<td>${escapeHTML(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
function articleRow(article, index = 0) {
  return `<details class="article-row"><summary>${escapeHTML(article.title)}</summary><p class="abstract">${escapeHTML(article.abstract)}</p><div class="article-meta"><span class="tag">Топ ${article.cluster}</span>${article.needs_review ? '<span>Қосымша тексеру қажет</span>' : ''}${Number.isFinite(article.similarity) ? `<span>Ұқсастық: ${number(article.similarity)}</span>` : ''}${sourceLink(article.source)}</div></details>`;
}
function keywords(text) { return `<div class="keywords">${text.split(', ').filter(Boolean).map(word=>`<span>${escapeHTML(word)}</span>`).join('')}</div>`; }
function showGroup(group) {
  selectedGroup = group;
  const data = result.groups.find(g=>g.cluster === group);
  $('group-list').querySelectorAll('button').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.dataset.group) === group)));
  const articles = result.articles.filter(a=>a.cluster === group);
  $('group-detail').innerHTML = `<h3>Топ ${group} · ${articles.length} мақала</h3>${keywords(data.keywords)}<div class="representative"><strong>Топқа тән жарияланым</strong>${escapeHTML(data.representative)}</div><div class="article-list">${articles.map(articleRow).join('')}</div>`;
}
function renderArticles() {
  if (!result) return;
  const query = $('search').value.trim().toLocaleLowerCase(), filter = $('group-filter').value;
  const filtered = result.articles.filter(a=>(filter === 'all' || a.cluster === Number(filter)) && (a.title+' '+a.abstract).toLocaleLowerCase().includes(query));
  const totalPages = Math.max(1, Math.ceil(filtered.length / 8)); page = Math.max(0, Math.min(page,totalPages-1));
  $('article-list').innerHTML = filtered.length ? filtered.slice(page*8,(page+1)*8).map(articleRow).join('') : '<p>Сұрауға сәйкес мақала табылмады.</p>';
  $('page-count').textContent = `${page+1} / ${totalPages} · ${filtered.length} мақала`;
  $('prev-page').disabled = page === 0; $('next-page').disabled = page >= totalPages-1;
}
function selectPoint(index) {
  const article = result.articles[index];
  $('scatter-info').innerHTML = `<span class="tag">Топ ${article.cluster}</span><h4>${escapeHTML(article.title)}</h4><p>${escapeHTML(article.abstract.slice(0,600))}${article.abstract.length>600?'…':''}</p>${sourceLink(article.source)}`;
}
function renderMap() {
  const points = result.points, xs = points.map(p=>p.x), ys = points.map(p=>p.y);
  const x0 = Math.min(...xs), dx = Math.max(...xs)-x0 || 1, y0 = Math.min(...ys), dy = Math.max(...ys)-y0 || 1;
  $('scatter-host').innerHTML = `<svg viewBox="0 0 700 500" role="img" aria-label="Мақалалардың SVD картасы"><path d="M40 20V460H680" fill="none" stroke="#c5d2bf"/>${points.map((p,i)=>`<circle class="scatter-dot" cx="${40+(p.x-x0)/dx*620}" cy="${440-(p.y-y0)/dy*400}" r="6" fill="${color(Number(p.cluster))}" tabindex="0" role="button" aria-label="${escapeHTML(p.title)}" data-index="${i}"><title>${escapeHTML(p.title)} · Топ ${p.cluster}</title></circle>`).join('')}</svg>`;
  $('scatter-host').querySelectorAll('[data-index]').forEach(dot=>{
    dot.addEventListener('click',()=>selectPoint(Number(dot.dataset.index)));
    dot.addEventListener('keydown',event=>{if (event.key==='Enter'||event.key===' ') {event.preventDefault();selectPoint(Number(dot.dataset.index));}});
  });
}
function render() {
  $('results').hidden = false; $('empty-workspace').hidden = true; $('stale-warning').hidden = true;
  const m = result.metrics;
  const metrics = [['Мақала саны',m.articles,`${m.removed_rows} бос не қайталанатын жол жойылды`],['Зерттеу топтары',m.clusters,`${m.dimensions} мәтіндік өлшем`],['Эталонмен ARI',number(m.adjusted_rand_index),'Пайыздық дәлдік емес'],['Тұрақтылық ARI',number(m.stability_ari),'Үш қосымша іске қосумен салыстыру']];
  $('metrics').innerHTML = metrics.map(([label,value,note])=>`<div class="metric"><span class="metric-label">${label}</span><span class="metric-value">${value}</span><span class="metric-note">${note}</span></div>`).join('');
  $('group-list').innerHTML = result.groups.map(g=>`<button type="button" class="group-button" aria-pressed="false" data-group="${g.cluster}"><span class="group-name"><span class="group-color" style="background:${color(g.cluster)}"></span>Топ ${g.cluster} · ${g.count} мақала</span><small>${escapeHTML(g.keywords.split(', ').slice(0,3).join(' · '))}</small></button>`).join('');
  $('group-list').querySelectorAll('button').forEach(button=>button.addEventListener('click',()=>showGroup(Number(button.dataset.group))));
  showGroup(result.groups[0].cluster);
  $('group-filter').innerHTML = '<option value="all">Барлық топтар</option>'+result.groups.map(g=>`<option value="${g.cluster}">Топ ${g.cluster} · ${g.count}</option>`).join('');
  page = 0; renderArticles(); renderMap();
  $('export-link').href = `/api/runs/${result.run_id}/export`;
  $('k-scores').innerHTML = table(['k','Silhouette','Ең кіші топ'],result.scores.map(row=>[row.k,number(row.silhouette_cosine),row.smallest_group]));
  $('quality-note').textContent = `Silhouette: ${number(m.silhouette_cosine)}. Қосымша қарауды қажет ететін мақала: ${m.review_articles}. Бұл белгі ұқсастық пен топтар арасындағы айырмаға негізделген эвристика; дәлдік ықтималдығы емес.`;
  $('comparison-table').innerHTML = ''; $('compare-status').textContent = '';
  $('prediction-result').innerHTML = '<p>Жаңа мақаланың атауы мен аңдатпасын енгізіңіз.</p>';
}
async function readFile() {
  const file = $('csv-file').files[0];
  if (!file) {fileText = null; return;}
  if (file.size > 12*1024*1024) {fileText = null; message('training-error','Файл көлемі 12 МБ-тан аспауы керек.'); return;}
  const bytes = await file.arrayBuffer();
  try {fileText = new TextDecoder('utf-8',{fatal:true}).decode(bytes);}
  catch {fileText = new TextDecoder('windows-1251').decode(bytes);}
  $('dataset').value = 'upload'; $('file-name').textContent = `${file.name} · ${(file.size/1024).toFixed(0)} КБ`;
  if (result) $('stale-warning').hidden = false;
  message('training-error','');
}
$('csv-file').addEventListener('change',readFile);
$('upload-area').addEventListener('dragover',event=>event.preventDefault());
$('upload-area').addEventListener('drop',event=>{event.preventDefault();if (event.dataTransfer.files.length) {$('csv-file').files=event.dataTransfer.files;readFile();}});
$('k-mode').addEventListener('change',()=>{$('k-field').hidden = $('k-mode').value !== 'manual';});
$('training-form').addEventListener('change',()=>{if(result) $('stale-warning').hidden = false;});
$('method').addEventListener('change',()=>{
  const hints = {lemma_lsa:'Орыс тіліндегі сөз тұлғаларын біріктіреді. Басқа тілдерде сөздер бастапқы түрінде қалады.',char_lsa:'Сөздердің ортақ бөліктерін салыстырады. Тілдер арасында мағыналық аударма жасамайды.',baseline:'Сөздер мен сөз тіркестерінің сәйкестігі. Салыстыруға арналған бастапқы нұсқа.',semantic:'Қазақша, орысша, ағылшынша және түрікше мәтіндер. MiniLM мәтін мағынасын 384 өлшемде салыстырады.'};
  $('method-hint').textContent = hints[$('method').value];
});
$('training-form').addEventListener('submit',async event=>{
  event.preventDefault(); if(busy) return;
  message('training-error','');
  if ($('dataset').value === 'upload' && fileText === null) {message('training-error','CSV файлын таңдаңыз.');$('csv-file').focus();return;}
  busy = true; $('train-button').disabled = true; $('train-button').textContent = 'Мақалалар өңделуде…';
  $('training-status').textContent = 'Модель оқытылуда. Семантикалық есептеу бірнеше минут алуы мүмкін.';
  try {
    const payload={dataset:$('dataset').value,method:$('method').value,k:$('k-mode').value==='manual'?Number($('k-count').value):null};
    if ($('dataset').value === 'upload') payload.csv_text=fileText;
    const data=await api('/api/train',payload);
    result=data; render(); $('training-status').textContent = `${data.metrics.articles} мақала өңделді · ${data.elapsed_seconds} секунд.`;
    history.replaceState(null,'',`?run=${encodeURIComponent(data.run_id)}#workspace`);
    // Only the opaque run token is stored; no uploaded publication text is written to browser storage.
    sessionStorage.setItem('last-method',$('method').value);
  } catch(error) {message('training-error',error.message);$('training-status').textContent='Есептеу аяқталмады. Деректер мен баптауларды тексеріңіз.';}
  finally {busy=false;$('train-button').disabled=false;$('train-button').textContent='Мақалаларды топтастыру';}
});
$('search').addEventListener('input',()=>{page=0;renderArticles();});$('group-filter').addEventListener('change',()=>{page=0;renderArticles();});
$('prev-page').addEventListener('click',()=>{page--;renderArticles();});$('next-page').addEventListener('click',()=>{page++;renderArticles();});
$('prediction-form').addEventListener('submit',async event=>{
  event.preventDefault(); if(!result) return;
  message('prediction-error','');$('predict-button').disabled=true;
  try {
    const data=await api(`/api/runs/${result.run_id}/predict`,{title:$('article-title').value,abstract:$('article-abstract').value});
    $('prediction-result').innerHTML=`<span class="tag">Топ ${data.cluster}</span><h3>Ұқсастық: ${number(data.similarity)}</h3>${data.needs_review?'<div class="notice">Қосымша тексеру қажет: мәтін топқа әлсіз сәйкес келеді немесе бірнеше топқа жақын. Соңғы шешімді мақала мазмұны бойынша қабылдаңыз.</div>':'<p>Мәтін дайын топтардың біріне жақын. Бұл дұрыс бағыттың кепілдігі емес.</p>'}<p>Топтар арасындағы айырма: ${number(data.margin)}. Топтың салыстыру шегі: ${number(data.threshold)}.</p><h4>Ұқсас жарияланымдар</h4>${data.neighbors.map(articleRow).join('')}`;
  } catch(error) {message('prediction-error',error.message);}
  finally {$('predict-button').disabled=false;}
});
$('compare-button').addEventListener('click',async()=>{
  if(!result) return;
  $('compare-button').disabled=true;$('compare-status').textContent='Модельдер салыстырылуда…';
  try {
    const data=await api(`/api/runs/${result.run_id}/compare`,{});
    $('comparison-table').innerHTML=table(['Модель','ARI','Silhouette'],data.results.map(row=>[config.methods.find(m=>m.id===row.method)?.name||row.method,number(row.adjusted_rand_index),number(row.silhouette_cosine)]));
    $('compare-status').textContent=`Барлық модель үшін k=${data.k}. Бағалау оқыту корпусында орындалды.`;
  } catch(error) {$('compare-status').textContent=error.message;}
  finally {$('compare-button').disabled=false;}
});
// ARIA keyboard navigation for result tabs. Shared kit handles click state and panel visibility.
document.querySelectorAll('[role=tab]').forEach(tab=>{
  tab.addEventListener('click',()=>{document.querySelectorAll('[role=tab]').forEach(t=>t.tabIndex=t===tab?0:-1);});
  tab.addEventListener('keydown',event=>{
    const tabs=[...document.querySelectorAll('[role=tab]')],i=tabs.indexOf(tab);
    let next;
    if(event.key==='ArrowRight') next=(i+1)%tabs.length;
    if(event.key==='ArrowLeft') next=(i-1+tabs.length)%tabs.length;
    if(event.key==='Home') next=0;if(event.key==='End') next=tabs.length-1;
    if(next!==undefined){event.preventDefault();tabs[next].click();tabs[next].focus();}
  });
});
async function initialize() {
  try {
    config=await api('/api/config'); $('connection').textContent='Жергілікті сервер дайын';
    $('method').innerHTML=config.methods.map(m=>`<option value="${m.id}" ${m.available?'':'disabled'}>${escapeHTML(m.name)}${m.available?'':' · орнатылмаған'}</option>`).join('');
    $('method').value=config.methods.find(m=>m.id==='semantic'&&m.available)?'semantic':'lemma_lsa';$('method').dispatchEvent(new Event('change'));
    const benchmark=await api('/api/benchmark');
    const rows=benchmark.results.filter(r=>r.mode==='fixed');
    $('benchmark-table').innerHTML=table(['Модель · k=5','Бөлек деректердегі ARI'],rows.map(row=>[config.methods.find(m=>m.id===row.method)?.name||row.method,number(row.holdout_ari)]));
    const token=new URLSearchParams(location.search).get('run');
    if(token){
      try{result=await api(`/api/runs/${encodeURIComponent(token)}`);render();$('method').value=result.metrics.method;$('k-mode').value='manual';$('k-count').value=result.metrics.clusters;$('k-field').hidden=false;$('training-status').textContent='Алдыңғы нәтиже қалпына келтірілді.';
        const view=new URLSearchParams(location.search).get('view');
        if(['groups','articles','map','new','quality'].includes(view)) $(`tab-${view}`).click();
      }
      catch(error){message('training-error',error.message);}
    }
    document.documentElement.dataset.ready='1';
  } catch(error) {$('connection').textContent='Серверге қосылу қажет';$('training-status').textContent=error.message;$('benchmark-table').innerHTML='<p>Серверді run.bat арқылы іске қосыңыз.</p>';}
}
initialize();
