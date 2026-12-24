import React,{useEffect,useState,useRef} from 'react';
export default function ImageUpload({file,onChange,disabled}){
 const [preview,setPreview]=useState(null), [drag,setDrag]=useState(false), input=useRef(null);
 useEffect(()=>{if(!file){setPreview(null);return;}const url=URL.createObjectURL(file);setPreview(url);return()=>URL.revokeObjectURL(url);},[file]);
 return <div><label className="label" htmlFor="image">Image <span>Required</span></label><div className={`upload ${drag?'drag':''}`} onDragOver={e=>{e.preventDefault();if(!disabled)setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);if(!disabled&&e.dataTransfer.files[0])onChange(e.dataTransfer.files[0]);}}>
 <input ref={input} id="image" type="file" accept="image/jpeg,image/png,image/webp" disabled={disabled} onChange={e=>{if(e.target.files[0])onChange(e.target.files[0]);e.target.value='';}} className="sr-only"/>
 {preview?<img src={preview} alt="Selected image preview"/>:<div className="upload-symbol" aria-hidden="true">↑</div>}
 <button className="secondary" type="button" disabled={disabled} onClick={()=>input.current?.click()}>{file?'Change image':'Choose image'}</button>
 <small>{file?`${file.name} · ${(file.size/1024/1024).toFixed(2)} MiB`:'or drag and drop · JPEG, PNG, WebP · max 10 MiB'}</small>
 {file&&<button type="button" className="text-button" onClick={()=>onChange(null)} disabled={disabled}>Remove image</button>}</div></div>;
}
