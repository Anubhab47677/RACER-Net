const BASE = (import.meta.env?.VITE_API_BASE_URL || '').replace(/\/+$/, '');
export const MODEL_SEEDS = {racer_full:[42,123,2026],equal:[42]};
export const MODEL_NAMES = {racer_full:'RACER-Net',equal:'Equal Fusion'};
export const MAX_BYTES = 10 * 1024 * 1024;
export function validateInput(file, text, model, seed){
  if(!file || !file.size) return 'Select a nonempty image.';
  if(file.size > MAX_BYTES) return 'Image must be at most 10 MiB.';
  if(file.type && !['image/jpeg','image/png','image/webp'].includes(file.type)) return 'Choose JPEG, PNG or WebP.';
  if(!text.trim() || Array.from(text.trim()).length > 4000) return 'Caption must contain 1–4000 characters.';
  if(!Object.hasOwn(MODEL_SEEDS,model) || !MODEL_SEEDS[model].includes(Number(seed))) return 'Unsupported model or seed.';
  return null;
}
async function request(path, options={}){
  const {signal, ...init}=options;
  const controller=new AbortController();
  const forwardAbort=()=>controller.abort(signal.reason);
  if(signal?.aborted) forwardAbort();
  else signal?.addEventListener('abort',forwardAbort,{once:true});
  const timeoutMs=path==='/api/predict'?300000:path==='/api/health'?10000:60000;
  let timedOut=false;
  const timer=setTimeout(()=>{timedOut=true;controller.abort();},timeoutMs);
  try{
  let response;
  try{response=await fetch(`${BASE}${path}`,{...init,signal:controller.signal});}
  catch(error){
    if(controller.signal.aborted) throw error;
    throw new Error('Cannot reach RACER-Net API. Check the backend server on port 8000.');
  }
  let data;
  try{data=await response.json();}catch{throw new Error(`Invalid server response (HTTP ${response.status}).`);}
  if(!response.ok){
    const detail = data?.detail;
    throw new Error(typeof detail === 'string' ? detail : Array.isArray(detail) ? detail.map(d=>d.msg).join('; ') : `API request failed (HTTP ${response.status}).`);
  }
  return data;
  }catch(error){
    if(timedOut) throw new Error('API request timed out. Check server logs; inference may still be running.');
    if(signal?.aborted) throw signal.reason || error;
    throw error;
  }finally{
    clearTimeout(timer);signal?.removeEventListener('abort',forwardAbort);
  }
}
export function health(signal){return request('/api/health',{signal});}
export function catalog(signal){return request('/api/research/reports',{signal});}
export function report(id,signal){return request(`/api/research/reports/${encodeURIComponent(id)}`,{signal});}
export function predict({file,text,model,seed},signal){
  const error=validateInput(file,text,model,seed);
  if(error) throw new Error(error);
  const body=new FormData(); body.append('image',file); body.append('text',text.trim()); body.append('model',model); body.append('seed',String(seed));
  return request('/api/predict',{method:'POST',body,signal});
}
export const pct = value => typeof value==='number' && Number.isFinite(value) ? `${(value*100).toFixed(1)}%` : 'Unavailable';
export const effect = value => typeof value==='number' && Number.isFinite(value) ? `${value>=0?'+':''}${(value*100).toFixed(1)} pp` : 'Unavailable';
