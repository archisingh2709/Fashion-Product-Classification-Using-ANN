const input=document.getElementById('imageInput'), drop=document.getElementById('dropzone');
const preview=document.getElementById('preview'), previewWrap=document.getElementById('previewWrap');
const predictBtn=document.getElementById('predictBtn'), statusEl=document.getElementById('status');
let selectedFile=null;
function choose(file){if(!file)return;if(!['image/png','image/jpeg','image/webp'].includes(file.type)){statusEl.textContent='Please choose a PNG, JPG or WEBP image.';return;}
 selectedFile=file;preview.src=URL.createObjectURL(file);previewWrap.hidden=false;drop.hidden=true;predictBtn.disabled=false;statusEl.textContent=file.name;}
input.addEventListener('change',e=>choose(e.target.files[0]));
['dragenter','dragover'].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.style.borderColor='#a65d42'}));
['dragleave','drop'].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.style.borderColor=''}));
drop.addEventListener('drop',e=>choose(e.dataTransfer.files[0]));
document.getElementById('removeBtn').onclick=()=>{selectedFile=null;input.value='';previewWrap.hidden=true;drop.hidden=false;predictBtn.disabled=true;document.getElementById('result').hidden=true;document.getElementById('emptyState').hidden=false;};
predictBtn.onclick=async()=>{if(!selectedFile)return;predictBtn.disabled=true;predictBtn.textContent='Analysing image…';statusEl.textContent='Sending image to ANN model…';
 const data=new FormData();data.append('file',selectedFile);
 try{const res=await fetch('/api/predict',{method:'POST',body:data});const result=await res.json();if(!res.ok)throw new Error(result.detail||'Prediction failed');
 document.getElementById('emptyState').hidden=true;document.getElementById('result').hidden=false;
 document.getElementById('predictionName').textContent=result.prediction;document.getElementById('confidence').textContent=result.confidence+'%';
 document.getElementById('meterFill').style.width=result.confidence+'%';
 document.getElementById('topPredictions').innerHTML=result.top_predictions.map(x=>`<div class="prediction-item"><span>${x.label}</span><b>${x.confidence}%</b></div>`).join('');
 document.getElementById('modelNote').textContent=result.note;statusEl.textContent='Prediction completed successfully.';
 }catch(e){statusEl.textContent=e.message;}finally{predictBtn.disabled=false;predictBtn.innerHTML='Classify image <span>→</span>';}}
async function loadStatus(){try{const r=await fetch('/api/health');const d=await r.json();statusEl.textContent=d.model_loaded?'ANN model ready ✓':'Model not trained yet — run python train.py';}catch{statusEl.textContent='Backend not connected';}}
async function loadMetrics(){try{const r=await fetch('/api/metrics');const d=await r.json();if(!d.available)return;document.getElementById('metrics').innerHTML=`<div class="metric"><span>Linear baseline</span><strong>${d.baseline.accuracy}%</strong></div><div class="metric"><span>Dense ANN</span><strong>${d.ann.accuracy}%</strong></div>`;}catch{}}
loadStatus();loadMetrics();
