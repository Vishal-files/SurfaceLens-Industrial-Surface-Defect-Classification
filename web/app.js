const $=id=>document.getElementById(id);
const pct=n=>typeof n==='number'?(n*100).toFixed(2)+'%':'—';
let chosen=null,previewURL=null,modelList=[],samples=[],generation=0,batchFiles=[],batchResults=[],busy=false,batchBusy=false,ready=false;
const model=()=>$('model').value||'numpy_cnn';
const text=(tag,value,cls='')=>{let e=document.createElement(tag);e.textContent=value;e.className=cls;return e};
function row(target,values){const tr=document.createElement('tr');values.forEach(v=>tr.append(text('td',v??'—')));target.append(tr)}
async function request(url,options){const res=await fetch(url,options);const data=await res.json();if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'Request failed');return data}
function message(s){$('error').textContent=s}
function controls(){
 $('predict').disabled=busy||!chosen||!ready;
 $('batch-run').disabled=batchBusy||!ready||!batchFiles.length;
 $('model').disabled=busy||batchBusy||!modelList.length;
}
function clearOutput(msg){$('prediction').replaceChildren(text('span',msg,'muted'));$('probabilities').replaceChildren();$('explanation').hidden=true;$('latency').textContent='Model output'}
function choose(blob,name,truth=''){
 chosen={blob,name};generation++;
 if(previewURL)URL.revokeObjectURL(previewURL);
 previewURL=URL.createObjectURL(blob);$('preview').src=previewURL;$('preview').hidden=false;$('empty-preview').hidden=true;
 $('filename').textContent=name;$('ground-truth').textContent=truth?'Actual label: '+truth:'';
 clearOutput('Image ready. Run classification.');message('');controls()
}
function chooseFile(file){if(!file)return;if(file.size>10*1024*1024){message('Maximum image size is 10 MB.');return}$('samples').value='';choose(file,file.name)}
$('upload').onchange=e=>chooseFile(e.target.files[0]);
const drop=$('drop');
for(const event of ['dragenter','dragover']) drop.addEventListener(event,e=>{e.preventDefault();drop.classList.add('active')});
for(const event of ['dragleave','drop']) drop.addEventListener(event,e=>{e.preventDefault();drop.classList.remove('active')});
drop.addEventListener('drop',e=>chooseFile(e.dataTransfer.files[0]));
$('samples').onchange=async()=>{const sample=samples[Number($('samples').value)];if($('samples').value===''||!sample)return;
 const ticket=++generation;try{const r=await fetch('/api/sample/'+encodeURIComponent(sample.file));if(!r.ok)throw Error('Sample missing');const blob=await r.blob();if(ticket===generation)choose(blob,sample.file,sample.true_label)}catch(e){message(e.message)}};
function probabilityBars(container,data,labelKey,valueKey){
 container.replaceChildren();
 data.forEach((p,i)=>{const r=text('div','','bar-row'),l=text('div','','bar-label');l.append(text('span',p[labelKey]),text('strong',pct(p[valueKey])));const track=text('div','','track'),bar=text('div','','bar'+(i===0?' top':''));bar.style.width=Math.max(0,Math.min(100,p[valueKey]*100))+'%';track.append(bar);r.append(l,track);container.append(r)})
}
function selectedModel(){
 generation++;const m=modelList.find(r=>r.id===model());ready=!!m?.available;
 $('active-model').textContent=m?.model||'Unavailable';$('model-detail').textContent=m?.pretrained?'ImageNet transfer learning':'Custom CNN';
 $('model-status').textContent=ready?'● Model ready':'Model unavailable';$('model-status').classList.toggle('ready',ready);
 $('accuracy').textContent=pct(m?.accuracy);$('f1').textContent=pct(m?.macro_f1);$('count').textContent=m?.test_images??'—';
 $('model-note').textContent=m?.available?(m.status==='evaluated'?'Evaluated on the fixed 270-image split.':'Trained; test evaluation pending.'):'Train this model or install PyTorch dependencies.';
 clearOutput(chosen?'Image ready. Run classification.':'Select an image to begin.');
 $('metrics-link').href='/api/model-evidence/'+model()+'/test_metrics.json';
 const plots=$('evidence-grid');plots.replaceChildren();
 if(m?.status==='evaluated'){
   for(const [file,title] of [['learning_curves.png','Learning curves'],['confusion_matrix.png','Confusion matrix'],['sample_predictions.png','Sample predictions']]){
    const a=document.createElement('a'),im=document.createElement('img');a.href='/api/model-evidence/'+model()+'/'+file;a.target='_blank';im.src=a.href;im.alt=title;a.append(im,text('strong',title));plots.append(a)
   }
   const a=document.createElement('a'),im=document.createElement('img');a.href='/api/evidence/dataset_split.png';a.target='_blank';im.src=a.href;im.alt='Dataset split';a.append(im,text('strong','Dataset distribution'));plots.append(a)
 }else plots.append(text('p','No evaluated evidence available for this model.','muted'));
 controls();
}
$('model').onchange=selectedModel;
$('predict').onclick=async()=>{
 if(busy||!ready||!chosen)return;busy=true;controls();message('');$('predict').textContent='Classifying…';const ticket=++generation;
 const name=chosen.name,blob=chosen.blob,query=new URLSearchParams({model:model(),explain:String($('explain').checked),filename:name});
 try{
   const data=await request('/api/predict?'+query,{method:'POST',headers:{'Content-Type':blob.type||'application/octet-stream'},body:blob});
   if(ticket!==generation)return;
   $('prediction').replaceChildren(text('span',data.model,'muted'),text('h3',data.predicted_class),text('strong',pct(data.confidence)+(data.low_confidence?' · Review recommended':' confidence'),data.low_confidence?'warn':'conf'),text('p',data.description));
   $('latency').textContent=data.inference_ms.toFixed(1)+' ms'+(data.gradcam?' incl. explanation':'');
   probabilityBars($('probabilities'),data.probabilities,'class','probability');
   if(data.gradcam){$('heatmap').src=data.gradcam;$('explanation').hidden=false;$('cam-note').textContent=(data.gradcam_positive?'Warm colors show positive class evidence. ':'No positive Grad-CAM activations for this prediction. ')+data.gradcam_notice}
   else $('explanation').hidden=true;
 }catch(e){if(ticket===generation)message(e.message)}
 finally{busy=false;$('predict').textContent='Run defect classification';controls();loadHistory()}
};
$('batch-upload').onchange=e=>{
 const fs=Array.from(e.target.files);batchResults=[];$('batch-export').disabled=true;$('batch-body').replaceChildren();
 if(fs.length>10||fs.some(f=>f.size>10*1024*1024)||fs.reduce((a,f)=>a+f.size,0)>50*1024*1024){batchFiles=[];$('batch-files').textContent='Choose 1–10 files, ≤10 MB per file and ≤50 MB total.'}
 else{batchFiles=fs;$('batch-files').textContent=fs.length?fs.length+' images selected.':'No images selected.'} controls()
};
$('batch-run').onclick=async()=>{
 if(batchBusy||!batchFiles.length||!ready)return;batchBusy=true;controls();$('batch-export').disabled=true;$('batch-status').textContent='Classifying batch…';
 const form=new FormData();batchFiles.forEach(f=>form.append('files',f));
 try{const data=await request('/api/batch?'+new URLSearchParams({model:model()}),{method:'POST',body:form});
  batchResults=data.results;$('batch-body').replaceChildren();
  data.results.forEach(r=>row($('batch-body'),[r.filename,r.predicted_class,pct(r.confidence),r.inference_ms!=null?r.inference_ms.toFixed(1)+' ms':'—',r.error|| (r.low_confidence?'Review':'Completed')]));
  $('batch-status').textContent=data.success+' of '+data.total+' classified.';$('batch-export').disabled=false
 }catch(e){$('batch-status').textContent=e.message}finally{batchBusy=false;controls();loadHistory()}
};
$('batch-export').onclick=()=>{
 const escapeCsv=v=>{let s=String(v??'');if(/^[\s]*[=+\-@]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
 const lines=[['filename','model','prediction','confidence','inference_ms','status'],...batchResults.map(r=>[r.filename,r.model,r.predicted_class,r.confidence,r.inference_ms,r.error||(r.low_confidence?'Review':'Completed')])];
 const blob=new Blob([lines.map(l=>l.map(escapeCsv).join(',')).join('\n')],{type:'text/csv'});
 const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='surfacelens_batch.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
};
async function loadHistory(){
 try{const h=await request('/api/history');$('history-total').textContent=h.stats.total;$('history-low').textContent=h.stats.low_confidence;
 $('history-body').replaceChildren();h.records.forEach(r=>row($('history-body'),[r.filename,r.model,r.predicted_class,pct(r.confidence),r.timestamp.replace('T',' ').slice(0,19)]));
 const data=Object.entries(h.stats.distribution).sort((a,b)=>b[1]-a[1]).map(([name,n])=>({name,value:n/Math.max(1,h.stats.total)}));
 probabilityBars($('distribution'),data,'name','value');
 $('history-note').textContent=!h.stats.enabled?'History is disabled for this deployment.':!h.records.length?'No inspections yet.':'Showing the latest '+h.records.length+' predictions; distribution includes all local records.';
 $('clear-history').disabled=!h.stats.enabled||!h.stats.total
 }catch(e){$('history-note').textContent=e.message}
}
$('clear-history').onclick=async()=>{if(!confirm('Clear all local inspection history?'))return;try{await request('/api/history',{method:'DELETE'});await loadHistory()}catch(e){$('history-note').textContent=e.message}};
async function load(){
 try{const data=await request('/api/info');modelList=await request('/api/models');samples=data.samples;
 $('model').replaceChildren();modelList.forEach(r=>{const opt=text('option',r.model+(r.available?'':r.status==='not_trained'?' (not trained)':' (install PyTorch)'));opt.value=r.id;opt.disabled=!r.available;$('model').append(opt)});
 const best=modelList.find(r=>r.id==='numpy_cnn'&&r.available)||modelList.find(r=>r.available);if(best)$('model').value=best.id;
 modelList.forEach(r=>row($('compare-body'),[r.model,r.pretrained?'Yes':'No',pct(r.validation_accuracy),pct(r.accuracy),pct(r.macro_f1),r.training_seconds!=null?r.training_seconds.toFixed(1)+' s':'—']));
 samples.forEach((s,i)=>{const op=text('option','Sample '+(i+1)+' — '+s.true_label);op.value=i;$('samples').append(op)});
 selectedModel();if(samples.length&&!chosen){$('samples').value='0';$('samples').dispatchEvent(new Event('change'))}
 await loadHistory();
 }catch(e){$('model-status').textContent='Connection error';message(e.message)}
}
load();
