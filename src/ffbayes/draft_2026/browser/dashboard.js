let leagues=[];let currentPayload=null;let pending=false;let clockDirty=false;let canSaveDraft=false;const $=id=>document.getElementById(id);const fmt=(v,d=1)=>v==null?'—':Number(v).toFixed(d);const esc=v=>String(v==null?'—':v);
function showBlocked(message){$('blocked').classList.remove('hidden');$('ready').classList.add('hidden');$('blocked').textContent='Dashboard blocked: '+message;}
function selectedLeague(){return leagues.find(x=>x.profile_id===$('league').value);}
function labelLeagues(){
  const identified=league=>league.profile_id+' · '+league.league_name;
  for(const league of leagues){
    const shared=leagues.some(other=>other!==league && other.league_name===league.league_name);
    league.label=shared?identified(league):league.league_name;
  }
  // Names and IDs can both contain the separator. Compare complete visible labels.
  const labels=leagues.map(league=>league.label.trim().replace(/\s+/g,' ').normalize());
  if(new Set(labels).size!==leagues.length){
    leagues.forEach((league,index)=>{league.label=(index+1)+'. '+identified(league);});
  }
}
const demo=__DEMO__;
function rememberedLeague(){if(demo)return null;try{return localStorage.getItem('ffbayes-profile')}catch(_){return null;}}
function rememberLeague(profileId){if(demo)return;try{localStorage.setItem('ffbayes-profile',profileId)}catch(_){} }
function setSettings(force=false){const league=selectedLeague();if(!league)return;$('draft-slot').max=league.team_count;$('current-pick').max=league.team_count*(Object.values(league.roster_slots).reduce((a,b)=>a+b,0)+league.bench_slots)+1;$('league-settings').textContent=league.label+' · '+league.team_count+' teams · '+league.draft_format+' · '+league.scoring_label+' · FLEX '+league.roster_slots.FLEX+' · bench '+league.bench_slots+' · IR '+league.ir_slots;if(currentPayload&&(force||!clockDirty)){$('draft-slot').value=currentPayload.runtime_state.draft_slot??'';$('current-pick').value=currentPayload.current_pick??1;}}
function requestClock(){return{profile_id:$('league').value,draft_slot:$('draft-slot').value===''?null:Number($('draft-slot').value),current_pick:Number($('current-pick').value||1)};}
const dashboardMode=demo?'demo':'regular';
class ModeMismatch extends Error {
  constructor(){super('Dashboard mode changed. Reload the page and check the league before continuing.');}
}
async function request(path,body){
  const headers={'X-FFBayes-Mode':dashboardMode};
  const options={headers,cache:'no-store'};
  if(body){
    headers['Content-Type']='application/json';
    options.method='POST';
    options.body=JSON.stringify(body);
  }
  const response=await fetch(path,options);
  // Check before handling even a conflict. Reopen can otherwise adopt another mode's revision.
  if(response.headers.get('X-FFBayes-Mode')!==dashboardMode)throw new ModeMismatch();
  const data=await response.json();
  if(!response.ok)throw Object.assign(new Error(data.error||'Request failed'),{conflict:response.status===409});
  if((path==='/api/board'||path==='/api/action') &&
      !(demo?data.input_mode==='demo':['fresh','offline'].includes(data.input_mode)))throw new ModeMismatch();
  return data;
}
function cell(value){const node=document.createElement('td');node.textContent=esc(value);return node;}
function item(row,extra){const node=document.createElement('div');node.className='list-item';node.textContent=row.name+' · '+row.position+' · score '+fmt(row.vor??row.contextual_score)+' · '+(extra||row.recommendation);return node;}
function metric(label,value){const node=document.createElement('div');node.className='health-metric';const strong=document.createElement('strong');strong.textContent=value;const text=document.createElement('span');text.textContent=label;node.append(strong,text);return node;}
function renderHealth(){const report=currentPayload.coverage_report||{};const provenance=currentPayload.provenance||{};const rows=Number(report.rows||currentPayload.decision_table?.length||0);const market=report.market_coverage==null?'—':fmt(Number(report.market_coverage)*100,0)+'%';const projectionCounts=Object.values(report.projection_counts||{}).map(Number);const projectionRows=projectionCounts.length?projectionCounts.reduce((a,b)=>a+b,0):rows;const date=currentPayload.generated_at?new Date(currentPayload.generated_at).toLocaleTimeString([], {hour:'numeric',minute:'2-digit'}):'—';$('freshness').textContent=(demo?'Synthetic demo · ':currentPayload.input_mode==='offline'?'Offline replay · ':'Fresh ')+rows+'-player board · generated '+date+' · season '+esc(report.season||'__SEASON__');const passed=report.status==='passed';$('freshness-status').textContent=passed?'Validated':'Blocked';$('freshness-status').className='health-badge '+(passed?'':'warn');const metrics=$('freshness-metrics');metrics.replaceChildren(metric('Validated players',rows),metric('Market / ADP coverage',market),metric('Projected player rows',projectionRows),metric('Source season',report.season||'—'));const sources=$('source-list');sources.replaceChildren();const manifests=provenance.source_manifests||[];const defaults=['Player pool','Roster status'];for(const [index,manifest] of manifests.entries()){const chip=document.createElement('span');chip.className='source-chip';const name=String(manifest.source||defaults[index]||'Public input').replaceAll('_',' ');chip.textContent=name+(manifest.cache_mode?' · '+manifest.cache_mode:'');sources.appendChild(chip);}if(!manifests.length){const chip=document.createElement('span');chip.className='source-chip';chip.textContent='Public inputs';sources.appendChild(chip);}$('provenance').textContent=JSON.stringify(provenance,null,2);}
function timingLabel(){
  return {back_to_back:'Back-to-back picks', slot_required:'Draft slot required', last_turn:'Your last turn',
    no_later_pick:'No later pick', draft_complete:'Draft complete', active:'Unavailable'}[currentPayload.timing_status];
}
function availabilityLabel(chance){
  if(chance==null)return timingLabel();
  if(chance>0 && chance<0.005)return '<1%';
  if(chance<1 && chance>=0.995)return '>99%';
  return fmt(chance*100,0)+'%';
}
function laneLabel(lane){return lane==='pick_now'?'Draft now':lane==='wait'?'Can wait':timingLabel();}
function metricCell(label,value,max,kind,formatter,unavailable=false){const cellNode=document.createElement('div');cellNode.className='metric-cell';const caption=document.createElement('span');caption.className='metric-caption';caption.textContent=label;const line=document.createElement('div');line.className='metric-line';const track=document.createElement('div');track.className='metric-track '+kind;const fill=document.createElement('i');if(unavailable){track.classList.add('unavailable');}else{fill.style.width=Math.max(0,Math.min(100,(Number(value)/max)*100))+'%';track.appendChild(fill);}const valueNode=document.createElement('span');valueNode.className='metric-value';valueNode.textContent=unavailable?timingLabel():formatter(Number(value));line.append(track,valueNode);cellNode.append(caption,line);return cellNode;}
function renderTiming(rows){const frontier=$('frontier');frontier.replaceChildren();const visible=rows.slice(0,12);const maxVor=Math.max(1,...visible.map(row=>Number(row.vor)||0));const maxRegret=Math.max(1,...visible.map(row=>Number(row.expected_regret)||0));for(const row of visible){const wrap=document.createElement('div');wrap.className='frontier-row';const player=document.createElement('div');player.className='frontier-player';const name=document.createElement('span');name.className='frontier-name';name.textContent='#'+esc(row.board_rank)+' · '+row.name;const subline=document.createElement('span');subline.className='frontier-subline';const pos=document.createElement('span');pos.textContent=row.position;const badge=document.createElement('span');badge.className='lane-badge '+String(row.lane||'unavailable').replace('_','-');badge.textContent=laneLabel(row.lane);subline.append(pos,badge);player.append(name,subline);
    let survival;
    if(row.lane==='back_to_back'){
      survival=document.createElement('div');
      survival.className='metric-cell muted small';
      survival.textContent='No intervening picks';
    }else{
      survival=metricCell('Next-pick survival',row.availability_next_pick,1,'survival',availabilityLabel,row.availability_next_pick==null);
    }
    wrap.append(player,metricCell('Pick-now value',row.vor,maxVor,'vor',value=>fmt(value),false),survival,metricCell('Projection gap',row.expected_regret,maxRegret,'regret',value=>fmt(value)));frontier.appendChild(wrap);}}
function renderCliffs(rows){const cliffs=$('cliffs');cliffs.replaceChildren();const maxCliff=Math.max(1,...rows.map(row=>Number(row.strongest_cliff)||0));for(const row of rows){const card=document.createElement('article');card.className='cliff-card';const header=document.createElement('header');const position=document.createElement('strong');position.textContent=row.position;const available=document.createElement('span');available.textContent=esc(row.players_available)+' available';header.append(position,available);const bar=document.createElement('div');bar.className='cliff-bar';const fill=document.createElement('i');fill.style.width=Math.max(0,Math.min(100,(Number(row.strongest_cliff||0)/maxCliff)*100))+'%';bar.appendChild(fill);const footer=document.createElement('footer');footer.textContent=fmt(row.strongest_cliff)+' pt drop after '+esc(row.cliff_after_rank);card.append(header,bar,footer);cliffs.appendChild(card);}}
function summaryChip(label,count,kind){const chip=document.createElement('span');chip.className='summary-chip '+kind;const strong=document.createElement('strong');strong.textContent=count;chip.append(strong,document.createTextNode(' '+label));return chip;}
function renderComparative(rows){const comparative=$('comparative');comparative.replaceChildren();const outliers=rows.filter(row=>Math.abs(Number(row.rank_gap))>=3).slice(0,8);const modelEarly=outliers.filter(row=>Number(row.rank_gap)>0).length;const marketEarly=outliers.filter(row=>Number(row.rank_gap)<0).length;const summary=$('comparative-summary');summary.replaceChildren(summaryChip('model-early outliers',modelEarly,'model'),summaryChip('market-early outliers',marketEarly,'market'));const maxRank=Math.max(50,...outliers.flatMap(row=>[Number(row.model_rank)||0,Number(row.market_rank)||0]));for(const row of outliers){const wrap=document.createElement('div');wrap.className='comparative-row';const player=document.createElement('div');player.className='comparative-player';const name=document.createElement('strong');name.textContent=row.name;const info=document.createElement('span');info.textContent=row.position;const gap=document.createElement('span');const gapValue=Number(row.rank_gap);gap.className='gap-badge '+(gapValue<0?'market-early':'');gap.textContent=gapValue>0?'Model '+fmt(gapValue,0)+' earlier':'Market '+fmt(Math.abs(gapValue),0)+' earlier';info.append(document.createTextNode(' · '),gap);player.append(name,info);const visual=document.createElement('div');const track=document.createElement('div');track.className='rank-track';const modelMarker=document.createElement('span');modelMarker.className='rank-marker model';modelMarker.style.left=((Number(row.model_rank)-1)/(maxRank-1)*100)+'%';modelMarker.setAttribute('aria-label','Model '+fmt(row.model_rank,0));modelMarker.title='Model rank '+fmt(row.model_rank,0);const marketMarker=document.createElement('span');marketMarker.className='rank-marker market';marketMarker.style.left=((Number(row.market_rank)-1)/(maxRank-1)*100)+'%';marketMarker.setAttribute('aria-label','Market '+fmt(row.market_rank,0));marketMarker.title='Market rank '+fmt(row.market_rank,0);track.append(modelMarker,marketMarker);const values=document.createElement('div');values.className='rank-values';const modelValue=document.createElement('span');modelValue.className='model-value';const modelStrong=document.createElement('b');modelStrong.textContent=fmt(row.model_rank,0);modelValue.append(document.createTextNode('Model '),modelStrong);const marketValue=document.createElement('span');marketValue.className='market-value';const marketStrong=document.createElement('b');marketStrong.textContent=fmt(row.market_rank,0);marketValue.append(document.createTextNode('Market '),marketStrong);values.append(modelValue,marketValue);visual.append(track,values);wrap.append(player,visual);comparative.appendChild(wrap);}}
function renderAnalytics(){
  const a=currentPayload.analytics;
  const rec=$('recommendation');
  rec.replaceChildren();
  const primary=a.recommendation.primary;
  const fit=primary && currentPayload.decision_table.find(row=>row.espn_id===primary.espn_id);
  const complete=currentPayload.timing_status==='draft_complete';
  const finished=complete || currentPayload.timing_status==='no_later_pick';
  document.querySelector('.recommendation-label').textContent=finished?'Draft status':'Best fit';
  $('fit-name').textContent=fit?fit.name:finished?'Your picks are finished':'No available players';
  $('fit-value').textContent=fit?[fit.position, fit.team, fmt(fit.projected_points)+' projected pts'].filter(Boolean).join(' · '):'';
  $('alternatives').hidden=!primary;
  $('wait-panel').hidden=finished;
  if(primary){
    const chance=primary.availability_next_pick;
    $('wait-value').textContent=availabilityLabel(chance);
    $('wait-label').textContent=currentPayload.timing_status==='back_to_back'
      ? 'You pick again at '+currentPayload.next_pick+' before anyone else.'
      : chance==null?'No later estimate':'Est. chance still available at pick '+currentPayload.next_pick;
    const why=document.createElement('p');
    why.textContent=primary.rationale+' VOR '+fmt(primary.vor)+
      (currentPayload.runtime_state.your_ids.length?' · Roster utility '+fmt(primary.marginal_usable_points):'');
    rec.appendChild(why);
    for(const row of a.recommendation.fallbacks){
      rec.appendChild(item(row,'projection gap '+fmt(row.expected_regret)));
    }
  }else{
    $('wait-value').textContent='—';
    $('wait-label').textContent='';
    rec.textContent=complete?'Draft complete. Review your roster or save a snapshot.':
      finished?'Keep marking the remaining selections as Taken.':'No available players.';
    $('fit-value').textContent=rec.textContent;
  }
  $('roster-label').textContent='My roster ('+a.roster.length+')';
  $('queue-label').textContent='Queue ('+a.queue.length+')';
  $('roster').replaceChildren(...a.roster.map(row=>item(row,'mine')));
  $('roster-counts').textContent=Object.entries(a.roster_position_counts).map(([k,v])=>k+' '+v).join(' · ')||'No players recorded';
  $('queue').replaceChildren(...a.queue.map(row=>item(row,'queued')));
  if(!a.queue.length)$('queue').textContent='Use Queue to watch a player.';
  const slots=$('open-starters');
  slots.replaceChildren();
  for(const [slot,count] of Object.entries(currentPayload.open_starters)){
    const tag=document.createElement('span');
    tag.textContent=slot+' '+count;
    slots.appendChild(tag);
  }
  if(!slots.childElementCount)slots.textContent='All starters covered';
  renderTiming(a.timing_frontier);
  renderCliffs(a.positional_cliffs);
  renderComparative(a.comparative);
}
function normalized(value){
  return String(value).normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase()
    .replace(/['’.\/-]/g,'').replace(/\s+/g,' ').trim();
}
let matches=[];
let searchIndex=[];
const filterCodes=new Set();
function indexPlayers(rows){
  filterCodes.clear();
  searchIndex=rows.map(row=>{
    const codes=[row.position,row.team,...(row.team_aliases||[])].filter(Boolean).map(normalized);
    if(row.position==='DST')codes.push('def','defense');
    for(const code of codes)filterCodes.add(code);
    return {row,codes,name:normalized(row.name)};
  });
}
function renderPlayers(){
  const body=$('board');
  body.replaceChildren();
  if(!currentPayload)return;
  const query=normalized($('player-search').value);
  const terms=query.split(' ');
  const filter=$('player-filter').value;
  const queued=new Set(currentPayload.runtime_state.queue_ids);
  const rows=currentPayload.decision_table;
  matches=searchIndex.filter(({row,codes,name})=>{
    if(filter==='queued'?!queued.has(row.espn_id):filter!=='all' && row.roster_status!==filter)return false;
    if(!query || name===query)return true;
    return terms.every(term=>filterCodes.has(term)?codes.includes(term):name.includes(term));
  }).map(entry=>entry.row);
  $('clear-search').hidden=!$('player-search').value;
  $('no-matches').hidden=matches.length!==0;
  $('match-count').textContent=matches.length+' of '+rows.length+' players';
  const fragment=document.createDocumentFragment();
  const complete=currentPayload.timing_status==='draft_complete';
  const advice={draft_now:'Draft now',can_wait:'Can wait',ineligible:'No roster fit'};
  for(const row of matches){
    const tr=document.createElement('tr');
    tr.dataset.playerId=String(row.espn_id);
    const status=row.roster_status;
    tr.dataset.owned=status;
    const rank=cell(row.board_rank);
    rank.className='rank';
    const player=cell(row.name);
    player.className='player';
    const identity=document.createElement('small');
    identity.textContent=[row.position,row.team].filter(Boolean).join(' · ');
    player.appendChild(identity);
    tr.append(rank,player);
    const survival=currentPayload.timing_status==='back_to_back'?'—':availabilityLabel(row.availability_next_pick);
    const values=[fmt(row.projected_points),fmt(row.vor),fmt(row.adp),survival];
    for(const value of values){
      const metric=cell(value);
      metric.className='figure';
      tr.appendChild(metric);
    }
    const label=row.recommendation===currentPayload.timing_status?timingLabel():Object.hasOwn(advice,row.recommendation)?advice[row.recommendation]:row.recommendation;
    const state=cell((queued.has(row.espn_id)?'queued · ':'')+(status==='available'?label:status));
    state.className='state';
    const mobile=document.createElement('span');
    mobile.className='mobile-metrics';
    mobile.textContent='Proj '+values[0]+' · VOR '+values[1]+' · ADP '+values[2]+(currentPayload.timing_status==='back_to_back'?'':' · Next '+values[3]);
    state.appendChild(mobile);
    const actions=document.createElement('td');
    actions.className='actions';
    for(const [type,label] of [['taken','Taken'],['mine','Mine'],['queue',queued.has(row.espn_id)?'Unqueue':'Queue']]){
      const button=document.createElement('button');
      button.type='button';
      button.dataset.type=type;
      button.dataset.action=type;
      button.dataset.id=String(row.espn_id);
      button.textContent=label;
      button.setAttribute('aria-label',label+' · '+row.name+' · '+identity.textContent);
      button.setAttribute('aria-pressed',String(type==='queue'?queued.has(row.espn_id):status===type));
      button.disabled=!canSaveDraft || (complete && status==='available' && type!=='queue');
      actions.appendChild(button);
    }
    tr.append(state,actions);
    fragment.appendChild(tr);
  }
  body.appendChild(fragment);
}
function renderBoard(){
  if(!currentPayload)return;
  const complete=currentPayload.timing_status==='draft_complete';
  const next=currentPayload.next_pick==null?timingLabel():'next pick '+currentPayload.next_pick;
  const last=currentPayload.runtime_state.actions.at(-1);
  const selected=last && currentPayload.decision_table.find(row=>row.espn_id===last.player_id);
  const recent=selected?'#'+last.pick+' · '+selected.name+' · '+(last.disposition==='mine'?'Mine':'Taken'):'';
  $('last-action').textContent=recent;
  $('status').textContent=(complete?'Draft complete':'Current pick '+currentPayload.current_pick+' · '+next)
    +' · '+currentPayload.decision_table.length+' validated players · '+recent+' '+currentPayload.persistence.message;
  $('status').className='quiet';
  if(currentPayload.persistence.status==='recovered')$('last-action').textContent=recent?'Recovered · '+recent:'Draft recovered';
  $('current-pick-hero').textContent=complete?'Draft complete':'Pick '+currentPayload.current_pick;
  $('set-slot').hidden=!canSaveDraft || currentPayload.timing_status!=='slot_required';
  $('next-pick-hero').textContent=complete || !$('set-slot').hidden?'':
    currentPayload.next_pick==null?timingLabel():'Next pick '+currentPayload.next_pick;
  indexPlayers(currentPayload.decision_table);
  renderPlayers();
  renderHealth();
  renderAnalytics();
}
function clearSearch(){
  $('player-search').value='';
  $('player-filter').value='all';
  document.querySelector('.table-wrap').scrollTop=0;
}
function setSettingsOpen(open){
  $('settings-panel').hidden=!open;
  $('settings-toggle').setAttribute('aria-expanded',String(open));
}
$('settings-toggle').addEventListener('click',()=>setSettingsOpen($('settings-panel').hidden));
$('set-slot').addEventListener('click',()=>{setSettingsOpen(true);$('draft-slot').focus();});
function findPlayers(){
  renderPlayers();
  document.querySelector('.table-wrap').scrollTop=0;
}
$('player-search').addEventListener('input',findPlayers);
$('player-filter').addEventListener('change',findPlayers);
$('clear-search').addEventListener('click',()=>{clearSearch();renderPlayers();$('player-search').focus();});
document.addEventListener('keydown',event=>{
  if(pending || !currentPayload || event.isComposing || event.ctrlKey || event.metaKey || event.altKey)return;
  const search=$('player-search');
  if(event.key==='/' && !event.target.matches('input, select, textarea')){
    event.preventDefault();
    search.focus();
    search.select();
  }else if(event.target===search && event.key==='Escape'){
    event.preventDefault();
    clearSearch();
    renderPlayers();
  }else if(canSaveDraft && event.target===search && event.key==='Enter'){
    event.preventDefault();
    if(event.repeat || !normalized(search.value))return;
    if(matches.length!==1 || matches[0].roster_status!=='available' || currentPayload.timing_status==='draft_complete'){
      $('match-count').textContent='Choose a row to mark a pick';
      return;
    }
    perform({type:'record',player_id:matches[0].espn_id,disposition:event.shiftKey?'mine':'taken'});
  }
});

function notice(message){
  $('status').textContent=message;
  $('status').className='notice';
  $('status').scrollIntoView({block:'nearest'});
}
function showLeagueState(){
  const loaded=Boolean(currentPayload);
  $('ready').dataset.loaded=String(loaded);
  document.querySelector('.clock-hero').hidden=!loaded;
  for(const id of ['draft-slot','current-pick','sync-clock','recalculate','undo','snapshot']){
    $(id).disabled=!canSaveDraft || !loaded;
  }
  $('new-draft').disabled=!canSaveDraft || !$('reopen').hidden || (!loaded && !selectedLeague().persistence.can_reset);
}
async function submit(path, body){
  if(pending || !$('blocked').classList.contains('hidden'))return;
  const read=path==='/api/board' && !('current_pick' in body || 'draft_slot' in body);
  if(!read){
    if(!currentPayload && body.action?.type!=='reset'){
      notice('Load the board before making changes.');
      return;
    }
    if(clockDirty && path!=='/api/board' && body.action?.type!=='reset'){
      setSettingsOpen(true);
      notice('Use Sync clock to confirm your settings before continuing.');
      return;
    }
    body.revision=(currentPayload||selectedLeague()).persistence.revision;
  }
  const picking=body.action?.type==='record';
  const focused=document.activeElement;
  const activeSearch=focused===$('player-search');
  const focusKey=focused?.dataset?.id;
  const focusType=focused?.dataset?.type;

  pending=true;
  const committedSummary=$('last-action').textContent;
  if(picking)$('last-action').textContent='Saving pick…';
  const controls=[...$('ready').querySelectorAll('button:enabled, input:enabled, select:enabled')];
  for(const control of controls)control.disabled=true;
  $('ready').setAttribute('aria-busy','true');
  try{
    const result=await request(path, body);
    if(path==='/api/snapshot'){
      $('status').className='toolbar-note';
      $('status').textContent='Snapshot written to '+result.path;
    }else{
      $('reopen').hidden=true;
      currentPayload=result;
      clockDirty=false;
      if(picking || body.action?.type==='reset')clearSearch();
      if(path==='/api/board' && !read)setSettingsOpen(false);
      setSettings(true);
      renderBoard();
      if(picking || body.action?.type==='undo')window.scrollTo(0,0);
    }

  }catch(error){
    if(error instanceof ModeMismatch){
      canSaveDraft=false;
      $('reopen').hidden=true;
      clearBoard();
      showBlocked(error.message);
      return;
    }
    if(currentPayload && path==='/api/board' && !read){
      clockDirty=false;
      setSettings(true);
    }
    if(picking)$('last-action').textContent=committedSummary;
    if(error.conflict){
      clearBoard();
      $('reopen').hidden=false;
    }
    if(!currentPayload)setSettingsOpen(true);
    notice(error.message);
  }finally{
    for(const control of controls)control.disabled=false;
    showLeagueState();
    $('ready').setAttribute('aria-busy','false');
    pending=false;
    if(!$('reopen').hidden){
      $('reopen').focus();
    }else if(body.reopen || activeSearch || picking){
      $('player-search').focus({preventScroll:true});
    }else if(focusKey){
      const previous=$('board').querySelector('button[data-id="'+focusKey+'"][data-type="'+focusType+'"]');
      (previous || $('player-search')).focus({preventScroll:true});
    }else if(focused?.closest('#settings-panel') && $('settings-panel').hidden){
      $('settings-toggle').focus({preventScroll:true});
    }else if(focused && focused.isConnected && focused!==document.body){
      focused.focus({preventScroll:true});
    }
  }
}
function refresh(body=requestClock()){return submit('/api/board',body);}
function perform(action){return submit('/api/action',{profile_id:$('league').value,action});}
$('draft-slot').addEventListener('input',()=>{clockDirty=true;});
$('current-pick').addEventListener('input',()=>{clockDirty=true;});
function clearBoard(){
  clockDirty=false;
  currentPayload=null;
  searchIndex=[];
  matches=[];
  clearSearch();
  $('last-action').textContent='';
  $('board').replaceChildren();
  $('draft-slot').value='';
  $('current-pick').value='';
  for(const id of ['fit-name','fit-value','wait-value','wait-label','recommendation','frontier','cliffs','comparative']){
    $(id).replaceChildren();
  }
  showLeagueState();
}
function loadLeague(){
  if(canSaveDraft)rememberLeague($('league').value);
  $('reopen').hidden=true;
  clearBoard();
  $('status').className='toolbar-note';
  $('status').textContent='Loading league…';
  setSettings();
  return refresh({profile_id:$('league').value});
}
$('league').addEventListener('change',loadLeague);
$('reopen').addEventListener('click',()=>refresh({profile_id:$('league').value,reopen:true}));
$('sync-clock').addEventListener('click',()=>refresh());
$('recalculate').addEventListener('click',()=>refresh());
$('undo').addEventListener('click',event=>{if(event.detail<=1)perform({type:'undo'});});
$('new-draft').addEventListener('click',()=>{
  if(window.confirm('Start a new draft for '+selectedLeague().label+'? The current saved state will be archived.')){
    perform({type:'reset',confirm:true});
  }
});
$('snapshot').addEventListener('click',()=>submit('/api/snapshot',{profile_id:$('league').value}));
$('board').addEventListener('click',event=>{
  const button=event.target.closest('button[data-type]');
  if(!button || button.disabled || event.detail>1)return;
  const type=button.dataset.type;
  perform({type:type==='queue'?'queue':'record',player_id:Number(button.dataset.id),disposition:type==='mine'?'mine':'taken'});
});
(async()=>{try{const status=await request('/api/status');if(status.status!=='ready'){showBlocked(status.error||'source validation failed');return;}$('adp-summary').textContent=status.adp_summary;canSaveDraft=status.can_save_draft===true;$('preview-note').hidden=canSaveDraft;if(!canSaveDraft)$('search-help').textContent='Press / to search the player board.';leagues=(await request('/api/leagues')).leagues||[];if(!leagues.length){showBlocked('no league profiles are available');return;}labelLeagues();const preferred=rememberedLeague();for(const league of leagues){const option=document.createElement('option');option.value=league.profile_id;option.textContent=league.label;option.selected=preferred===league.profile_id;$('league').appendChild(option);}if(!preferred||!leagues.some(league=>league.profile_id===preferred))$('league').value=leagues[0].profile_id;$('ready').classList.remove('hidden');await loadLeague();}catch(error){showBlocked(error instanceof Error?error.message:String(error));}})();
