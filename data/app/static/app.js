const fileInput=document.getElementById('fileInput'), preview=document.getElementById('preview');
const previewWrap=document.getElementById('previewWrap'), consent=document.getElementById('consent');
const analyzeBtn=document.getElementById('analyzeBtn'), dropzone=document.getElementById('dropzone');
let selectedFile=null;
function updateButton(){analyzeBtn.disabled=!(selectedFile&&consent.checked)}
fileInput.addEventListener('change',()=>{const f=fileInput.files[0];if(!f)return;
 if(!['image/jpeg','image/png','image/webp'].includes(f.type)){alert('Choose a JPG, PNG, or WEBP image.');return}
 selectedFile=f;preview.src=URL.createObjectURL(f);previewWrap.classList.add('show');updateButton();});
consent.addEventListener('change',updateButton);
dropzone.addEventListener('dragover',e=>{e.preventDefault();dropzone.style.borderColor='var(--cyan)'});
dropzone.addEventListener('dragleave',()=>dropzone.style.borderColor='');
dropzone.addEventListener('drop',e=>{e.preventDefault();dropzone.style.borderColor='';const f=e.dataTransfer.files[0];if(!f)return;
 if(!['image/jpeg','image/png','image/webp'].includes(f.type)){alert('Choose a JPG, PNG, or WEBP image.');return}
 selectedFile=f;preview.src=URL.createObjectURL(f);previewWrap.classList.add('show');updateButton();});
async function checkHealth(){try{const r=await fetch('/api/health');const d=await r.json();document.getElementById('apiStatus').textContent=d.custom_model_loaded?'HYBRID MODEL READY':'PRE-TRAINED MODE';}catch{document.getElementById('apiStatus').textContent='API OFFLINE'}}
checkHealth();
analyzeBtn.addEventListener('click',async()=>{
 if(!selectedFile||!consent.checked)return;
 document.getElementById('emptyState').classList.add('hidden');document.getElementById('results').classList.add('hidden');document.getElementById('loading').classList.remove('hidden');analyzeBtn.disabled=true;
 const form=new FormData();form.append('image',selectedFile);form.append('consent','true');
 try{const response=await fetch('/api/analyze',{method:'POST',body:form});const data=await response.json();if(!response.ok)throw new Error(data.detail||'Analysis failed');renderResults(data);}
 catch(err){document.getElementById('emptyState').classList.remove('hidden');document.getElementById('emptyState').querySelector('h3').textContent='Analysis could not complete';document.getElementById('emptyState').querySelector('p').textContent=err.message;}
 finally{document.getElementById('loading').classList.add('hidden');updateButton();}
});
function renderResults(data){const target=document.getElementById('results');target.innerHTML='';
 data.results.forEach((r,i)=>{const el=document.createElement('article');el.className='face-result';
 const range=r.display_range[0]+'–'+r.display_range[1]+' years';
 const diff=r.model_agreement_difference_years===null?'Custom model not loaded':'Model difference: '+r.model_agreement_difference_years+' years';
 el.innerHTML=`<div class="age-line"><div><div class="age-label">FACE ${String(i+1).padStart(2,'0')} / ESTIMATED AGE</div><div class="age-number">${r.estimated_age}<small> yrs</small></div></div><span class="chip">${r.age_group}</span></div><div class="result-meta"><span class="chip">DISPLAY RANGE · ${range}</span><span class="chip">${r.model_mode}</span></div><div class="model-line">Pre-trained: ${r.pretrained_estimate} yrs · Custom: ${r.custom_estimate===null?'—':r.custom_estimate+' yrs'}<br>${diff}</div>`;
 target.appendChild(el);});
 const note=document.createElement('p');note.className='warning';note.textContent=data.disclaimer+' '+data.privacy;target.appendChild(note);target.classList.remove('hidden');
}
