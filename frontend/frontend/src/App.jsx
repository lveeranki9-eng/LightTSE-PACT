import { useMemo, useRef, useState } from 'react'
import {
  AudioLines, BookOpen, Check, ChevronDown, CircleHelp, Clock3, Download,
  FileAudio, FlaskConical, LayoutDashboard, Menu, Mic2,
  RefreshCw, Settings2, ShieldCheck, SlidersHorizontal, Sparkles, UploadCloud,
  X, Zap
} from 'lucide-react'

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
const navItems = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'WORKSPACE' },
  { id: 'extract', label: 'Audio extraction', icon: AudioLines, group: 'WORKSPACE' },
  { id: 'architecture', label: 'Architecture', icon: FlaskConical, group: 'RESEARCH' },
]

function cn(...v) { return v.filter(Boolean).join(' ') }
function SectionTitle({ eyebrow, title, description, action }) {
  return <div className="section-title"><div><div className="eyebrow">{eyebrow}</div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</div>
}
function AudioFileCard({ title, subtitle, file, onFile, kind, required = true }) {
  const ref = useRef(null)
  const audioUrl = useMemo(() => file ? URL.createObjectURL(file) : null, [file])
  return <div className="upload-card">
    <div className="upload-head">
      <div className="upload-symbol">
        <FileAudio size={19}/>
      </div>
      <div>
       <h3>{title}</h3>
       <p>{subtitle}</p>
      </div>
      <span className="required-tag">
        {required ? 'Required' : 'Optional'}
      </span>
    </div>
    {!file ? <button className="drop-zone" onClick={() => ref.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => {e.preventDefault(); const f=e.dataTransfer.files?.[0]; if(f) onFile(f)}}>
      <span className="cloud-icon"><UploadCloud size={21}/></span><strong>Choose an audio file</strong><span>or drag and drop here</span><small>WAV recommended · 16 kHz mono</small>
    </button> : <div className="file-ready"><div className="file-info"><span className="file-type">WAV</span><div><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(2)} MB · {kind}</small></div></div><button className="icon-button" aria-label="Remove file" onClick={() => onFile(null)}><X size={16}/></button><audio controls src={audioUrl}/></div>}
    <input ref={ref} type="file" accept="audio/wav,.wav,audio/*" hidden onChange={e => onFile(e.target.files?.[0] || null)}/>
  </div>
}
function Sidebar({ active, setActive, mobileOpen, setMobileOpen }) {
  return <><div className={cn('sidebar-backdrop', mobileOpen && 'show')} onClick={() => setMobileOpen(false)} /><aside className={cn('sidebar', mobileOpen && 'mobile-open')}>
    <div className="brand"><div className="brand-mark"><AudioLines size={22}/></div><div><strong>LightTSE<span>·</span>PECA</strong><small>RESEARCH LAB</small></div><button className="mobile-close" onClick={() => setMobileOpen(false)}><X size={18}/></button></div>
    <div className="workspace-switch"><div className="workspace-avatar">L</div><div><strong>Research workspace</strong><small>Local project</small></div><ChevronDown size={15}/></div>
    {['WORKSPACE','RESEARCH'].map(group => <div className="nav-group" key={group}><div className="nav-label">{group}</div>{navItems.filter(n=>n.group===group).map(item => {const Icon=item.icon; return <button key={item.id} onClick={()=>{setActive(item.id);setMobileOpen(false)}} className={cn('nav-link',active===item.id&&'active')}><Icon size={18}/><span>{item.label}</span>{item.id==='extract'&&<span className="nav-dot"/>}</button>})}</div>)}
    <div className="sidebar-bottom"><div className="status-card"><div className="status-line"><span className="status-dot"/> Target speaker extraction</div><p>Local inference workspace ready.</p><span className="version">LightTSE-PECA · v4</span></div><button className="nav-link muted" onClick={()=>setActive('settings')}><Settings2 size={18}/> <span>Settings & API</span></button><div className="profile"><div className="profile-avatar">RT</div><div><strong>Research workspace</strong><small>Project dashboard</small></div><CircleHelp size={17}/></div></div>
  </aside></>
}
function Overview({ setActive }) {
  return <>
    <div className="welcome-row"><div><div className="eyebrow">RESEARCH OVERVIEW / EXPERIMENT V4</div><h1>Target Speaker Extraction</h1><p className="lead">A lightweight, speaker-conditioned speech extraction model designed for efficient inference.</p></div><button className="primary-button" onClick={()=>setActive('extract')}><Sparkles size={16}/> New extraction</button></div>
    <div className="hero-panel"><div className="hero-copy"><span className="hero-pill"><span/> TARGET SPEAKER EXTRACTION</span><h2>Extract the voice.<br/><em>Keep what matters.</em></h2><p>LightTSE-PECA isolates a target speaker from a two-speaker mixture using a reference utterance and a compact neural architecture.</p><button className="hero-link" onClick={()=>setActive('architecture')}>Explore model architecture <span>→</span></button></div><div className="hero-visual"><div className="orb orb-one"/><div className="orb orb-two"/><div className="wave-card"><div className="wave-label"><span>INPUT MIXTURE</span><span>16 kHz</span></div><div className="wave-bars">{Array.from({length:48},(_,i)=><i key={i} style={{height:`${12+Math.abs(Math.sin(i*.58)*Math.cos(i*.21))*47}%`}}/> )}</div><div className="wave-divider"/><div className="wave-label"><span>EXTRACTED SPEAKER</span><span className="green-text">OUTPUT</span></div><div className="wave-bars output">{Array.from({length:48},(_,i)=><i key={i} style={{height:`${10+Math.abs(Math.sin(i*.58+1.1)*Math.cos(i*.21))*37}%`}}/> )}</div></div><div className="hero-caption"><ShieldCheck size={14}/> Speaker-conditioned separation</div></div></div>
    <div className="panel efficiency-panel"><div className="panel-heading"><div><h3>Efficiency profile</h3><p>CPU inference benchmark</p></div><span className="tiny-icon"><Zap size={16}/></span></div><div className="efficiency-main"><strong>0.083</strong><span>mean RTF</span></div><div className="efficiency-badge"><Check size={13}/> Faster than real-time</div><div className="efficiency-divider"/><div className="eff-row"><span>Measured utterances</span><strong>50</strong></div><div className="eff-row"><span>Inference device</span><strong>CPU · 1 thread</strong></div><div className="eff-row"><span>Real-time speedup</span><strong>12.0×</strong></div><div className="eff-row"><span>Mean audio duration</span><strong>6.18 s</strong></div><p className="footnote">Benchmark values are from the notebook's CPU RTF experiment.</p></div>
    <div className="bottom-grid"><div className="panel mini-panel"><div className="mini-icon blue-bg"><Mic2 size={18}/></div><div><h3>Run an extraction</h3><p>Upload a mixture and a speaker reference to test the model.</p><button className="text-action" onClick={()=>setActive('extract')}>Open extraction workspace <span>→</span></button></div></div><div className="panel mini-panel"><div className="mini-icon violet-bg"><BookOpen size={18}/></div><div><h3>Review the methodology</h3><p>Explore the speaker encoder, PECA gating, separator and FiLM conditioning.</p><button className="text-action" onClick={()=>setActive('architecture')}>View architecture <span>→</span></button></div></div></div>
  </>
}
function Extraction({}) {
const [mix, setMix] = useState(null);
const [ref, setRef] = useState(null);

const [busy, setBusy] = useState(false);
const [result, setResult] = useState(null);
const [error, setError] = useState('');
const [elapsed, setElapsed] = useState(null);
  async function extract() {
    if (!mix || !ref) return;

    setBusy(true);
    setError('');
    setResult(null);
    setElapsed(null);

    const started = performance.now();

    const body = new FormData();

    body.append('mixture', mix);
    body.append('reference', ref);

    try {
      const response=await fetch(`${API}/extract`,{method:'POST',body})
      if(!response.ok) throw new Error(`API returned ${response.status}. Check the FastAPI endpoint and request field names.`)
      const type=response.headers.get('content-type')||''
      if(type.includes('application/json')) {
        const data=await response.json(); setResult({url:data.audio_url ? (data.audio_url.startsWith('http')?data.audio_url:`${API}${data.audio_url}`) : null, filename:data.filename||'extracted_target.wav', processingTime:data.processing_time})
      } else {
        const blob=await response.blob(); setResult({url:URL.createObjectURL(blob),filename:'extracted_target.wav'})
      }
      setElapsed((performance.now()-started)/1000)
    } catch(e) { setError(`${e.message}. Expected POST ${API}/extract.`) }
    finally { setBusy(false) }
  }
  return <><SectionTitle eyebrow="WORKSPACE / INFERENCE" title="Audio extraction" description="Upload a two-speaker mixture and a target speaker reference." action={<span className="subtle-chip"><span className="status-dot"/> API-connected workflow</span>}/>
    <div className="notice"><div className="notice-icon"><AudioLines size={18}/></div><div><strong>How it works</strong><p>The mixture and reference recordings are sent to your FastAPI service. The trained LightTSE-PECA model performs extraction on the backend.</p></div></div>
    <div className="upload-grid">
      <AudioFileCard
        title="Mixture audio"
        subtitle="Recording containing multiple speakers"
        file={mix}
        onFile={setMix}
        kind="Mixture input"
      />

      <AudioFileCard
        title="Target speaker reference"
        subtitle="A clean sample of the speaker to isolate"
        file={ref}
        onFile={setRef}
        kind="Speaker reference"
      />

    </div>
    <div className="extract-controls"><div><strong>Ready to process?</strong><p>Use clear speech samples for more reliable extraction.</p></div><button className="primary-button" disabled={!mix||!ref||busy} onClick={extract}>{busy?<><RefreshCw className="spin" size={16}/> Processing…</>:<><Sparkles size={16}/> Extract target speaker</>}</button></div>
    {error&&<div className="error-box"><X size={17}/><span>{error}</span></div>}
    {busy&&<div className="panel processing"><div className="processing-icon"><AudioLines size={22}/></div><div><strong>Processing audio</strong><p>Uploading recordings and running speaker-conditioned inference…</p><div className="progress-track"><i/></div></div></div>}
    {result&&<div className="panel result-panel"><div className="result-heading"><div className="success-icon"><Check size={18}/></div><div><h3>Extraction complete</h3><p>Your extracted target speaker audio is ready.</p></div><span className="success-label">Completed</span></div>{result.url?<audio controls src={result.url} className="result-audio"/>:<p className="footnote">The API returned a result but no audio URL. Check its response contract.</p>}<div className="result-footer"><span><Clock3 size={14}/> {result.processingTime??elapsed?.toFixed(2)} s processing time</span>{result.url&&<a className="download-button" href={result.url} download={result.filename}><Download size={15}/> Download WAV</a>}</div></div>}
    <div className="helper-row"><ShieldCheck size={16}/><span>Recommended input: WAV, mono, 16 kHz. The backend should handle validation and any required resampling.</span></div>
  </>
}
function Architecture() {
  const blocks=[['01','Mixture encoder','1D convolution · N=64, kernel=32, stride=16','blue'],['02','Reference speaker encoder','Depthwise-separable processing with attention pooling','violet'],['03','PECA conditioning','Speaker-aligned feature gating and learnable mixture','green'],['04','Lightweight separator','14 depthwise-separable residual blocks · 2 stacks × 7 blocks','blue'],['05','FiLM conditioning + mask','Speaker-conditioned affine modulation and sigmoid mask','violet'],['06','Decoder','Transposed 1D convolution reconstructs the target waveform','green']]
  return <><SectionTitle eyebrow="RESEARCH / METHODOLOGY" title="Model architecture" description="LightTSE-PECA v4 combines reference-speaker conditioning with a compact convolutional separator." action={<span className="subtle-chip">289,023 parameters</span>}/>
    <div className="architecture-intro"><div><div className="eyebrow">PROPOSED NETWORK</div><h3>Speaker-aware feature extraction<br/>with efficient temporal separation.</h3><p>The reference utterance is encoded into a speaker representation. PECA uses that representation to gate mixture features before temporal separation, FiLM conditioning and waveform reconstruction.</p></div><div className="param-card"><span>TRAINABLE PARAMETERS</span><strong>289,023</strong><small>Lightweight model configuration</small></div></div>
    <div className="architecture-flow">{blocks.map((b,i)=><div className="flow-wrap" key={b[0]}><div className="flow-node"><div className={`flow-number ${b[3]}`}>{b[0]}</div><div className="flow-text"><strong>{b[1]}</strong><span>{b[2]}</span></div><div className="flow-check"><Check size={15}/></div></div>{i!==blocks.length-1&&<div className="flow-connector"><i/></div>}</div>)}</div>
    <div className="content-grid arch-details"><div className="panel"><div className="panel-heading"><div><h3>Core configuration</h3><p>Model values from the implementation</p></div><SlidersHorizontal size={18} className="muted-icon"/></div><div className="config-grid"><div><small>Feature channels (N)</small><strong>64</strong></div><div><small>Encoder kernel (L)</small><strong>32</strong></div><div><small>Number of stacks</small><strong>2</strong></div><div><small>Blocks per stack</small><strong>7</strong></div><div><small>Total separator blocks</small><strong>14</strong></div><div><small>Chunk duration</small><strong>3 seconds</strong></div><div><small>Overlap</small><strong>50%</strong></div><div><small>Sampling rate</small><strong>16 kHz</strong></div></div></div><div className="panel"><div className="panel-heading"><div><h3>Design principles</h3><p>Why these components are used</p></div></div><div className="principle"><span className="principle-icon blue-bg"><Zap size={16}/></span><div><strong>Depthwise-separable blocks</strong><p>Reduce convolutional computation while retaining temporal feature processing.</p></div></div><div className="principle"><span className="principle-icon violet-bg"><AudioLines size={16}/></span><div><strong>PECA speaker gating</strong><p>Aligns the reference speaker embedding with mixture features to guide selection.</p></div></div><div className="principle"><span className="principle-icon green-bg"><SlidersHorizontal size={16}/></span><div><strong>FiLM conditioning</strong><p>Applies speaker-conditioned scale and shift to separated features.</p></div></div></div></div>
    <div className="notice methodology-note"><div className="notice-icon"><BookOpen size={18}/></div><div><strong>Inference strategy</strong><p>Full-utterance inference uses 3-second chunks with 50% overlap and overlap-add reconstruction to combine chunk-level outputs.</p></div></div>
  </>
}
function Settings() { const [url,setUrl]=useState(API); const [status,setStatus]=useState('Not checked'); const [checking,setChecking]=useState(false); async function check(){setChecking(true);try{const r=await fetch(`${url.replace(/\/$/,'')}/health`);setStatus(r.ok?'Online':'Unavailable')}catch{setStatus('Unavailable')}finally{setChecking(false)}} return <><SectionTitle eyebrow="CONFIGURATION" title="Settings & API" description="Configure the FastAPI service used by the extraction workspace."/><div className="panel settings-panel"><h3>Backend connection</h3><p>Set the base URL for your local or deployed FastAPI service.</p><label>API base URL</label><input value={url} onChange={e=>setUrl(e.target.value)} placeholder="http://localhost:8000"/><div className="settings-actions"><button className="secondary-button" onClick={check} disabled={checking}>{checking?'Checking…':'Test connection'}</button><span className={cn('api-status',status==='Online'?'online':'') }><i/> {status}</span></div><div className="settings-note">Current frontend expects <code>POST /extract</code> with multipart fields: <code>mixture</code> (required) and <code>reference</code> (required). Health check expects <code>GET /health</code>.</div></div><div className="panel settings-panel"><h3>Model configuration</h3><div className="config-grid"><div><small>Model</small><strong>LightTSE-PECA v4</strong></div><div><small>Sample rate</small><strong>16 kHz</strong></div><div><small>Input format</small><strong>WAV / audio</strong></div><div><small>Chunk / overlap</small><strong>3 s / 50%</strong></div></div></div></> }
export default function App(){
  const [active,setActive]=useState('overview'),[mobileOpen,setMobileOpen]=useState(false)
  const pageTitle={overview:'Overview',extract:'Audio extraction',architecture:'Architecture',settings:'Settings'}[active]||'Overview'
  return <div className="app-shell"><Sidebar active={active} setActive={setActive} mobileOpen={mobileOpen} setMobileOpen={setMobileOpen}/><main className="main-area"><header className="topbar"><button className="mobile-menu" onClick={()=>setMobileOpen(true)}><Menu size={20}/></button><div className="breadcrumb">Research workspace <span>/</span> <strong>{pageTitle}</strong></div><div className="topbar-right"><span className="environment"><i/> Research mode</span><div className="top-avatar">LT</div></div></header><div className="page-content">{active==='overview'&&<Overview setActive={setActive}/ >}{active==='extract'&&<Extraction/>}{active==='architecture'&&<Architecture/>}{active==='settings'&&<Settings/>}<footer className="app-footer"><span>LightTSE-PECA · Research dashboard</span><span>Target speaker extraction · 16 kHz</span></footer></div></main></div>
}
