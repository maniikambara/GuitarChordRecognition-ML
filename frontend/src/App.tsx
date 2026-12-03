import { useEffect, useRef, useState } from 'react'
import { setComponentValue } from './streamlit'

/* ---------- Data dari Python (app.py) ---------- */
type Chord = 'C' | 'Am' | 'G' | 'Em' | 'Dm'
type ModelKey = 'auto' | 'KNN' | 'SVM'
type Trained = 'KNN' | 'SVM'
type ErrKey = 'format' | 'rusak' | 'ukuran' | 'pendek' | 'panjang' | 'senyap' | 'kosong' | 'model'

type PerfRow = { sc: string; model: string; feat: string; cv: [number, number] | null; acc: number; prec: number; rec: number; f1: number; ms: number | null }
type HistoryRow = { id: number; time: string; file: string; model: Trained; chord: Chord; score: number }
type Result = { chord: Chord; score: number; model: Trained; scores: Record<Chord, number>; chroma: number[][]; duration: number }
type Sample = { name: string; size: number; duration: number; url: string }
type Pair = { a: Chord; b: Chord; n: number; rho: number | null; p: number | null }
export type Args = {
  ready: boolean
  bestModel: Trained | null
  perf: PerfRow[]
  bestIndex: number
  mcnemarP: number | null
  confusion: Record<Trained, number[][]> | null
  pair: Pair | null
  history: HistoryRow[]
  sample: Sample | null
  limits: { maxBytes: number; minDur: number; maxDur: number; silence: number }
  response: { id: number; ok: boolean; result?: Result; error?: ErrKey } | null
}

const CHORDS: Chord[] = ['C', 'Am', 'G', 'Em', 'Dm']
const CHORD_COLOR: Record<Chord, string> = { C: '#5B5BD6', Am: '#14B8A6', G: '#F59E0B', Em: '#F43F5E', Dm: '#38BDF8' }
const PITCHES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

const ERRORS: Record<ErrKey, { title: string; msg: string }> = {
  format: { title: 'Format bukan .wav', msg: 'Pilih berkas rekaman berformat .wav.' },
  rusak: { title: 'Berkas rusak atau tidak dapat dibaca', msg: 'Rekam ulang atau pilih berkas lain.' },
  ukuran: { title: 'Ukuran melebihi 10 MB', msg: 'Perkecil berkas atau potong rekaman.' },
  pendek: { title: 'Durasi kurang dari 0,5 detik', msg: 'Rekam kunci gitar sedikit lebih lama.' },
  panjang: { title: 'Durasi lebih dari 30 detik', msg: 'Potong rekaman menjadi maksimal 30 detik.' },
  senyap: { title: 'Rekaman senyap', msg: 'Tidak ada bunyi yang terdeteksi pada rekaman.' },
  kosong: { title: 'Berkas tidak dipilih', msg: 'Pilih berkas .wav terlebih dahulu.' },
  model: { title: 'Model belum tersedia', msg: 'Jalankan skrip pelatihan, lalu muat ulang halaman.' },
}

/* ---------- Helpers ---------- */
const fmt = (n: number, d = 1) => n.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d })
const fmtMB = (b: number) => `${fmt(b / (1024 * 1024), b < 100 * 1024 ? 2 : 1)} MB`
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
const mix = (t: number) => {
  const a = [245, 246, 251]
  const b = [91, 91, 214]
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`
}
const toBase64 = (f: File) =>
  new Promise<string>((resolve, reject) => {
    const r = new FileReader()
    r.onload = () => resolve(String(r.result).split(',')[1] ?? '')
    r.onerror = () => reject(r.error)
    r.readAsDataURL(f)
  })

/* ---------- Tooltip ---------- */
type Tip = { x: number; y: number; text: string } | null
let setGlobalTip: (t: Tip) => void = () => {}
function TooltipLayer() {
  const [tip, setTip] = useState<Tip>(null)
  setGlobalTip = setTip
  if (!tip) return null
  return (
    <div className="pointer-events-none fixed z-50 -translate-x-1/2 -translate-y-full rounded-lg bg-[#14162B] px-2.5 py-1.5 text-xs font-medium text-white shadow-lg tnum whitespace-nowrap" style={{ left: tip.x, top: tip.y - 8 }}>
      {tip.text}
    </div>
  )
}
const tipProps = (text: string) => ({
  onMouseEnter: (e: React.MouseEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
    setGlobalTip({ x: r.left + r.width / 2, y: r.top, text })
  },
  onMouseLeave: () => setGlobalTip(null),
})

/* ---------- Primitives ---------- */
function Waveform({ bars = 5, height = 18, animated = true, color = 'var(--accent)', gap = 2, width = 3 }: { bars?: number; height?: number; animated?: boolean; color?: string; gap?: number; width?: number }) {
  return (
    <div className="flex items-center" style={{ height, gap }} aria-hidden>
      {Array.from({ length: bars }).map((_, i) => (
        <span key={i} className={animated ? 'wave-bar rounded-full' : 'rounded-full'} style={{ width, height: `${[55, 100, 70, 90, 45, 80, 60][i % 7]}%`, background: color, animationDelay: `${i * 0.12}s` }} />
      ))}
    </div>
  )
}
const ChordChip = ({ chord }: { chord: Chord }) => (
  <span className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold" style={{ background: CHORD_COLOR[chord] + '1F', color: CHORD_COLOR[chord] }}>
    <span className="h-1.5 w-1.5 rounded-full" style={{ background: CHORD_COLOR[chord] }} />
    {chord}
  </span>
)
function CardHeader({ title }: { title: string }) {
  return (
    <div className="mb-5 flex items-center justify-between gap-3">
      <h2 className="text-[15px] font-semibold tracking-tight">{title}</h2>
    </div>
  )
}
function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: { v: T; l: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex rounded-xl border border-[var(--border)] bg-[var(--subtle)] p-1">
      {options.map((o) => (
        <button key={o.v} role="tab" aria-selected={value === o.v} onClick={() => onChange(o.v)}
          className={`rounded-lg px-3.5 py-1.5 text-[13px] font-medium whitespace-nowrap transition ${value === o.v ? 'bg-[var(--card)] text-[var(--ink)] shadow-sm ring-1 ring-[var(--border)]' : 'text-[var(--muted)] hover:text-[var(--ink)]'}`}>
          {o.l}
        </button>
      ))}
    </div>
  )
}
const PageTitle = ({ title }: { title: string }) => (
  <div className="mb-8 flex flex-wrap items-end justify-between gap-3">
    <h1 className="text-3xl font-bold tracking-[-0.03em] sm:text-[40px] sm:leading-[1.1]">{title}</h1>
  </div>
)
const ErrorIcon = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden><circle cx="12" cy="12" r="10" /><path d="M12 8v4M12 16h.01" /></svg>
)

/* ---------- Screen 1: Klasifikasi ---------- */
type FileInfo = { name: string; size: number; duration: number; url?: string; sample?: boolean; raw?: File }

const MODEL_OPTS: { v: ModelKey; l: string }[] = [
  { v: 'auto', l: 'Model terbaik (otomatis)' },
  { v: 'KNN', l: 'KNN' },
  { v: 'SVM', l: 'SVM' },
]

async function readWav(file: File): Promise<{ duration: number; peak: number } | null> {
  try {
    const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    const ctx = new Ctx()
    const buf = await ctx.decodeAudioData(await file.arrayBuffer())
    ctx.close()
    let peak = 0
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const d = buf.getChannelData(c)
      for (let i = 0; i < d.length; i++) peak = Math.max(peak, Math.abs(d[i]))
    }
    return { duration: buf.duration, peak }
  } catch {
    return null
  }
}

function Dropzone({ onFile, onBrowse, onSample, sample, disabled, invalid }: { onFile: (f: File) => void; onBrowse: () => void; onSample: () => void; sample: Sample | null; disabled: boolean; invalid: boolean }) {
  const [drag, setDrag] = useState(false)
  return (
    <div>
      <button
        type="button"
        disabled={disabled}
        onClick={onBrowse}
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f && !disabled) onFile(f) }}
        className={`flex w-full flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition disabled:cursor-not-allowed disabled:opacity-50 ${drag ? 'scale-[1.01] border-[var(--accent)] bg-[var(--tint)]' : invalid ? 'border-[#F43F5E]/50 bg-[#F43F5E]/5' : 'border-[var(--border)] bg-[var(--subtle)] hover:border-[var(--accent)]/60'}`}
      >
        <div className="mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-[var(--card)] shadow-sm ring-1 ring-[var(--border)]">
          <Waveform bars={7} height={24} animated={drag} gap={3} />
        </div>
        <p className="text-[15px] font-semibold">Seret berkas .wav ke sini atau klik untuk memilih</p>
      </button>
      <p className="mt-2 text-[13px] text-[var(--muted)]">Format .wav, maksimal 10 MB, durasi 0,5 sampai 30 detik</p>
      {sample && (
        <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-2">
          <button type="button" onClick={onSample} disabled={disabled}
            className="flex h-9 items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--card)] px-3.5 text-[13px] font-semibold transition hover:border-[var(--accent)]/60 hover:bg-[var(--subtle)] disabled:cursor-not-allowed disabled:opacity-40">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden><path d="M9 18V5l12-2v13" /><circle cx="6" cy="18" r="3" /><circle cx="18" cy="16" r="3" /></svg>
            Gunakan contoh rekaman
          </button>
          <p className="text-xs text-[var(--muted)]">Untuk demo: memuat rekaman contoh {sample.name} ({fmt(sample.duration, 1)} detik; {fmtMB(sample.size)})</p>
        </div>
      )}
    </div>
  )
}

function AudioPlayer({ url, duration, disabled }: { url?: string; duration: number; disabled: boolean }) {
  const audio = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false)
  const [t, setT] = useState(0)
  useEffect(() => {
    if (!playing) return
    let id = 0
    const tick = () => {
      if (audio.current) setT(audio.current.currentTime)
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [playing])
  useEffect(() => { if (disabled) { audio.current?.pause(); setPlaying(false) } }, [disabled])
  const toggle = () => {
    const a = audio.current
    if (!a) return
    if (a.paused) a.play().then(() => setPlaying(true)).catch(() => setPlaying(false))
    else { a.pause(); setPlaying(false) }
  }
  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    if (disabled || !audio.current) return
    const r = e.currentTarget.getBoundingClientRect()
    const x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * duration
    audio.current.currentTime = x
    setT(x)
  }
  const pct = duration ? Math.min(100, (t / duration) * 100) : 0
  return (
    <div className="flex items-center gap-3 rounded-xl border border-[var(--border)] bg-[var(--subtle)] px-3 py-2.5">
      {url && <audio ref={audio} src={url} preload="metadata" onEnded={() => { setPlaying(false); setT(0) }} />}
      <button type="button" onClick={toggle} disabled={disabled} aria-label={playing ? 'Jeda' : 'Putar'}
        className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-[var(--accent)] text-white transition hover:bg-[var(--accent-h)] disabled:cursor-not-allowed disabled:opacity-40">
        {playing ? (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden><rect x="6" y="5" width="4" height="14" rx="1" /><rect x="14" y="5" width="4" height="14" rx="1" /></svg>
        ) : (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z" /></svg>
        )}
      </button>
      <div onClick={seek} role="progressbar" aria-label="Posisi pemutaran" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}
        className="group relative h-1.5 flex-1 cursor-pointer rounded-full bg-[var(--border)]">
        <div className="h-full rounded-full bg-[var(--accent)]" style={{ width: `${pct}%` }} />
        <span className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[var(--card)] shadow ring-2 ring-[var(--accent)]" style={{ left: `${pct}%` }} />
      </div>
      <span className="w-[76px] text-right text-xs font-medium text-[var(--muted)] tnum">{clock(t)} / {clock(Math.round(duration))}</span>
    </div>
  )
}

function ErrorBox({ k }: { k: ErrKey }) {
  return (
    <div role="alert" className="fade-up flex items-start gap-3 rounded-xl border border-[#F43F5E]/60 bg-[#F43F5E]/[0.06] px-4 py-3 text-[#E11D48]">
      <span className="mt-px shrink-0"><ErrorIcon /></span>
      <div>
        <p className="text-[13px] font-semibold">{ERRORS[k].title}</p>
        <p className="mt-0.5 text-[13px] text-[#E11D48]/80">{ERRORS[k].msg}</p>
      </div>
    </div>
  )
}

function Chromagram({ data, duration }: { data: number[][] | null; duration: number }) {
  const rows = data ?? PITCHES.map(() => Array.from({ length: 48 }, () => -1))
  const frames = rows[0].length
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  return (
    <div className="overflow-x-auto">
      <div className="relative min-w-[640px]">
        <div className="flex">
          <div className="flex w-9 shrink-0 flex-col gap-[2px]">
            {PITCHES.map((p) => <div key={p} className="flex h-[18px] items-center text-[11px] font-medium text-[var(--muted)]">{p}</div>)}
          </div>
          <div className="flex flex-1 flex-col gap-[2px]">
            {rows.map((row, ri) => (
              <div key={ri} className="flex h-[18px] gap-[2px]">
                {row.map((v, ti) =>
                  v < 0 ? (
                    <div key={ti} className="flex-1 rounded-[3px] bg-[var(--subtle)]" />
                  ) : (
                    <div key={ti} className="flex-1 rounded-[3px] transition hover:ring-2 hover:ring-[var(--ink)]" style={{ background: mix(v) }}
                      {...tipProps(`${PITCHES[ri]} · ${fmt((ti / frames) * duration, 2)} dtk · energi ${fmt(v, 2)}`)} />
                  ),
                )}
              </div>
            ))}
          </div>
        </div>
        {!data && (
          <div className="absolute inset-0 ml-9 grid place-items-center">
            <p className="rounded-full bg-[var(--card)] px-4 py-2 text-[13px] font-medium text-[var(--muted)] shadow-sm ring-1 ring-[var(--border)]">Belum ada hasil</p>
          </div>
        )}
        <div className="ml-9 mt-2 flex justify-between text-[11px] text-[var(--muted)] tnum">
          {ticks.map((t) => <span key={t}>{data ? fmt(t * duration, 1) : '–'}</span>)}
        </div>
        <div className="ml-9 mt-3 flex items-center gap-3 text-[11px] text-[var(--muted)]">
          <span>Waktu (detik)</span>
          <span className="ml-auto">Rendah</span>
          <div className="h-2 w-32 rounded-full" style={{ background: `linear-gradient(90deg, ${mix(0)}, ${mix(1)})` }} />
          <span>Tinggi</span>
        </div>
      </div>
    </div>
  )
}

function ClassifyScreen({ args }: { args: Args }) {
  const [file, setFile] = useState<FileInfo | null>(null)
  const [error, setError] = useState<ErrKey | null>(null)
  const [model, setModel] = useState<ModelKey>('auto')
  const [progress, setProgress] = useState<number | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const timer = useRef<number | undefined>(undefined)
  const pending = useRef<number | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const loading = progress !== null
  const { limits } = args

  useEffect(() => () => window.clearInterval(timer.current), [])
  useEffect(() => () => { if (file?.url && !file.sample) URL.revokeObjectURL(file.url) }, [file?.url, file?.sample])

  // jawaban dari Python untuk permintaan yang sedang ditunggu
  useEffect(() => {
    const res = args.response
    if (!res || res.id !== pending.current) return
    pending.current = null
    window.clearInterval(timer.current)
    setProgress(null)
    if (res.ok && res.result) setResult(res.result)
    else setError(res.error ?? 'rusak')
  }, [args.response])

  const fail = (k: ErrKey) => { setError(k); setFile(null) }
  const handleFile = async (f: File) => {
    setResult(null); setError(null); setProgress(null)
    if (!/\.wav$/i.test(f.name)) return fail('format')
    if (f.size > limits.maxBytes) return fail('ukuran')
    const info = await readWav(f)
    if (!info) return fail('rusak')
    if (info.duration < limits.minDur) return fail('pendek')
    if (info.duration > limits.maxDur) return fail('panjang')
    if (info.peak < limits.silence) return fail('senyap')
    setFile({ name: f.name, size: f.size, duration: info.duration, url: URL.createObjectURL(f), raw: f })
  }
  const loadSample = () => {
    if (!args.sample) return
    window.clearInterval(timer.current)
    setError(null); setResult(null); setProgress(null)
    setFile({ ...args.sample, sample: true })
  }
  const classify = async () => {
    if (!file) return setError('kosong')
    if (!args.ready) return setError('model')
    setError(null); setResult(null); setProgress(0)
    const start = performance.now()
    window.clearInterval(timer.current)
    // progres mendekati 95% selama menunggu Python, lalu selesai saat jawaban tiba
    timer.current = window.setInterval(() => {
      const s = (performance.now() - start) / 1000
      setProgress(95 * (1 - Math.exp(-s / 0.6)))
    }, 50)
    const id = Date.now()
    pending.current = id
    try {
      const payload = file.sample ? { sample: true } : { data: await toBase64(file.raw!) }
      setComponentValue({ id, action: 'classify', name: file.name, model, ...payload })
    } catch {
      pending.current = null
      window.clearInterval(timer.current)
      setProgress(null)
      setError('rusak')
    }
  }
  const reset = () => {
    window.clearInterval(timer.current)
    pending.current = null
    setFile(null); setError(null); setResult(null); setProgress(null); setModel('auto')
  }

  const status = loading
    ? { label: 'memproses rekaman', pct: progress! }
    : result ? { label: 'selesai', pct: 100 }
    : error ? { label: 'gagal', pct: 0 }
    : { label: 'siap', pct: 0 }

  return (
    <div>
      <h1 className="sr-only">Klasifikasi</h1>
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Masukan */}
        <section className="card p-6">
          <CardHeader title="Masukan" />
          <input ref={input} type="file" accept=".wav,audio/wav" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); e.target.value = '' }} />
          {file ? (
            <div className="fade-up">
              <div className="mb-2.5 flex items-center justify-between gap-3">
                <p className="text-[13px] text-[var(--muted)]">
                  Rekaman terpilih: <span className="font-semibold text-[var(--ink)]">{file.name}</span> <span className="tnum">({fmt(file.duration, 1)} detik; {fmtMB(file.size)})</span>
                </p>
                <button type="button" onClick={() => input.current?.click()} disabled={loading}
                  className="shrink-0 rounded-lg px-2.5 py-1 text-[13px] font-medium text-[var(--accent)] transition hover:bg-[var(--tint)] disabled:opacity-40">
                  Ganti berkas
                </button>
              </div>
              <AudioPlayer key={file.url ?? file.name} url={file.url} duration={file.duration} disabled={loading} />
            </div>
          ) : (
            <Dropzone onFile={handleFile} onBrowse={() => input.current?.click()} onSample={loadSample} sample={args.sample} disabled={loading} invalid={!!error && error !== 'model' && error !== 'kosong'} />
          )}

          <label htmlFor="model" className="mb-2 mt-6 block text-[13px] font-semibold">Model klasifikasi</label>
          <div className="relative">
            <select id="model" value={model} onChange={(e) => setModel(e.target.value as ModelKey)} disabled={loading}
              className="h-11 w-full appearance-none rounded-xl border border-[var(--border)] bg-[var(--card)] pl-4 pr-10 text-sm font-medium outline-none transition hover:border-[var(--accent)]/60 focus:border-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50">
              {MODEL_OPTS.map((o) => <option key={o.v} value={o.v}>{o.l}</option>)}
            </select>
            <svg className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 text-[var(--muted)]" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden><path d="m6 9 6 6 6-6" /></svg>
          </div>

          <div className="mt-6 flex gap-2">
            <button onClick={classify} disabled={loading}
              className="flex h-11 flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--accent)] text-sm font-semibold text-white shadow-[0_6px_16px_-6px_rgba(91,91,214,0.6)] transition hover:bg-[var(--accent-h)] disabled:cursor-not-allowed disabled:opacity-40 disabled:shadow-none">
              Klasifikasikan
            </button>
            <button onClick={reset} disabled={loading}
              className="h-11 rounded-xl border border-[var(--border)] bg-[var(--card)] px-6 text-sm font-semibold transition hover:bg-[var(--subtle)] disabled:cursor-not-allowed disabled:opacity-40">
              Reset
            </button>
          </div>

          <div className="mt-6 rounded-xl bg-[var(--subtle)] px-4 py-3.5" aria-live="polite">
            <div className="mb-2 flex items-center justify-between text-[13px]">
              <p><span className="text-[var(--muted)]">Status:</span> <span className="font-semibold">{status.label}</span></p>
              <span className="text-xs font-medium text-[var(--muted)] tnum">{Math.round(status.pct)}%</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-[var(--border)]">
              <div className="h-full rounded-full bg-[var(--accent)] transition-[width] duration-100" style={{ width: `${status.pct}%` }} />
            </div>
          </div>

          {error && <div className="mt-4"><ErrorBox k={error} /></div>}
        </section>

        {/* Hasil */}
        <section className="card flex flex-col p-6">
          <CardHeader title="Hasil" />
          {loading ? (
            <div className="grid flex-1 place-items-center py-16 text-center">
              <div>
                <div className="mx-auto mb-5 w-fit"><Waveform bars={9} height={44} gap={5} width={5} /></div>
                <p className="text-base font-semibold">Memproses rekaman</p>
              </div>
            </div>
          ) : result ? (
            <ResultView r={result} />
          ) : (
            <div className="grid flex-1 place-items-center py-16 text-center">
              <div>
                <div className="mx-auto mb-5 flex w-fit gap-2">
                  {CHORDS.map((c) => <span key={c} className="grid h-11 w-11 place-items-center rounded-xl text-sm font-bold" style={{ background: CHORD_COLOR[c] + '1A', color: CHORD_COLOR[c] }}>{c}</span>)}
                </div>
                <p className="text-base font-semibold">Belum ada hasil</p>
              </div>
            </div>
          )}
        </section>
      </div>

      <section className="card mt-6 p-6">
        <CardHeader title="Chromagram (12 kelas nada terhadap waktu)" />
        <Chromagram data={result?.chroma ?? null} duration={result?.duration ?? 0} />
      </section>
    </div>
  )
}

function ResultView({ r }: { r: Result }) {
  const color = CHORD_COLOR[r.chord]
  return (
    <div className="fade-up flex flex-1 flex-col">
      <div className="rounded-2xl border border-[var(--border)] p-6" style={{ background: `radial-gradient(120% 140% at 0% 0%, ${color}22, transparent 60%)` }}>
        <p className="text-[13px] font-medium text-[var(--muted)]">Kunci terprediksi</p>
        <div className="mt-1 flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
          <div className="text-[96px] font-extrabold leading-none tracking-[-0.05em] sm:text-[112px]" style={{ color }}>{r.chord}</div>
          <div className="grid grid-cols-2 gap-3 pb-2">
            <div className="rounded-xl border border-[var(--border)] bg-[var(--card)] px-4 py-3">
              <p className="text-xs text-[var(--muted)]">Skor keyakinan</p>
              <p className="mt-0.5 text-xl font-bold tnum">{fmt(r.score)} %</p>
            </div>
            <div className="rounded-xl border border-[var(--border)] bg-[var(--card)] px-4 py-3">
              <p className="text-xs text-[var(--muted)]">Model</p>
              <p className="mt-0.5 text-xl font-bold">{r.model}</p>
            </div>
          </div>
        </div>
      </div>

      <h3 className="mb-3 mt-6 text-[13px] font-semibold">Skor per kelas</h3>
      <div className="grid gap-1.5">
        {CHORDS.map((c) => {
          const top = c === r.chord
          const v = r.scores[c] * 100
          return (
            <div key={c} className={`grid grid-cols-[36px_1fr_60px] items-center gap-3 rounded-lg px-2 py-1.5 ${top ? 'bg-[var(--tint)]' : ''}`} {...tipProps(`${c}: ${fmt(v)} %`)}>
              <span className={`text-sm ${top ? 'font-bold' : 'font-medium text-[var(--muted)]'}`} style={top ? { color } : undefined}>{c}</span>
              <div className="h-2.5 overflow-hidden rounded-full bg-[var(--card)] ring-1 ring-inset ring-[var(--border)]">
                <div className="h-full rounded-full transition-all duration-700" style={{ width: `${v}%`, background: top ? color : 'var(--muted)', opacity: top ? 1 : 0.3 }} />
              </div>
              <span className={`text-right text-sm tnum ${top ? 'font-bold' : 'text-[var(--muted)]'}`}>{fmt(v)} %</span>
            </div>
          )
        })}
      </div>
      {r.model === 'SVM' && <p className="mt-2 px-2 text-xs text-[var(--muted)]">Skor SVM = jumlah suara / 4</p>}
    </div>
  )
}

/* ---------- Screen 2: Perbandingan Model ---------- */
function ConfusionMatrix({ title, m }: { title: string; m: number[][] }) {
  const max = Math.max(...m.flat())
  return (
    <div className="card p-6">
      <CardHeader title={title} />
      <div className="overflow-x-auto">
        <div className="mx-auto w-fit min-w-[300px]">
          <p className="mb-2 pl-[76px] text-center text-xs font-semibold text-[var(--muted)]">Kelas prediksi</p>
          <div className="flex">
            <div className="flex w-6 items-center justify-center">
              <span className="-rotate-90 whitespace-nowrap text-xs font-semibold text-[var(--muted)]">Kelas aktual</span>
            </div>
            <div>
              <div className="ml-[52px] grid grid-cols-5 gap-1">
                {CHORDS.map((c) => <div key={c} className="w-12 pb-1 text-center text-xs font-semibold sm:w-14">{c}</div>)}
              </div>
              {m.map((row, i) => (
                <div key={i} className="mt-1 flex items-center">
                  <div className="w-[52px] pr-3 text-right text-xs font-semibold">{CHORDS[i]}</div>
                  <div className="grid grid-cols-5 gap-1">
                    {row.map((v, j) => {
                      const diag = i === j
                      const t = diag ? v / max : Math.min(0.35, (v / max) * 1.4)
                      return (
                        <div key={j} {...tipProps(`Aktual ${CHORDS[i]} → Prediksi ${CHORDS[j]}: ${v} kasus`)}
                          className={`grid h-12 w-12 place-items-center rounded-lg text-sm tnum transition hover:scale-105 sm:h-14 sm:w-14 ${diag ? 'font-bold ring-2 ring-inset ring-[var(--accent)]' : ''}`}
                          style={{ background: diag ? mix(0.35 + t * 0.65) : mix(t), color: diag ? '#fff' : v === 0 ? 'var(--muted)' : 'var(--ink)' }}>
                          {v}
                        </div>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function CompareScreen({ args }: { args: Args }) {
  const { perf, bestIndex, confusion, pair, mcnemarP } = args
  const heads = ['Skenario', 'Model', 'Fitur', 'F1 validasi silang (rata-rata ± std)', 'Akurasi uji', 'Precision macro uji', 'Recall macro uji', 'F1 macro uji', 'Waktu prediksi (ms)']
  if (!perf.length) {
    return (
      <div>
        <PageTitle title="Ringkasan kinerja model" />
        <ErrorBox k="model" />
      </div>
    )
  }
  const best = perf[bestIndex]

  return (
    <div>
      <PageTitle title="Ringkasan kinerja model" />

      <div className="card mb-6 p-6">
        <div className="-mx-6 overflow-x-auto px-6">
          <table className="w-full min-w-[1080px] text-left">
            <thead>
              <tr className="border-b border-[var(--border)] align-bottom text-xs text-[var(--muted)]">
                {heads.map((h, i) => <th key={h} className={`px-3 py-3 font-medium leading-snug ${i >= 3 ? 'max-w-[130px] text-right' : ''}`}>{h}</th>)}
              </tr>
            </thead>
            <tbody>
              {perf.map((r, i) => {
                const base = r.sc === 'Dasar'
                const isBest = i === bestIndex
                return (
                  <tr key={r.sc + r.model + r.feat}
                    className={`border-b border-[var(--border)] text-sm last:border-0 ${base ? 'bg-[var(--subtle)] text-[var(--muted)]' : ''} ${isBest ? 'bg-[var(--tint)] shadow-[inset_3px_0_0_var(--accent)]' : ''}`}>
                    <td className="px-3 py-3.5">
                      <span className={`inline-grid h-6 min-w-6 place-items-center rounded-md border px-1.5 text-xs font-semibold ${isBest ? 'border-[var(--accent)] text-[var(--accent)]' : 'border-[var(--border)]'}`}>{r.sc}</span>
                    </td>
                    <td className="px-3 py-3.5">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold">{r.model}</span>
                        {isBest && <span className="rounded-full bg-[var(--accent)] px-2 py-0.5 text-[10px] font-semibold text-white">Terbaik</span>}
                      </div>
                    </td>
                    <td className="px-3 py-3.5 whitespace-nowrap">{r.feat}</td>
                    <td className="px-3 py-3.5 text-right tnum whitespace-nowrap">{r.cv ? `${fmt(r.cv[0])} ± ${fmt(r.cv[1])}` : '-'}</td>
                    {[r.acc, r.prec, r.rec, r.f1].map((v, k) => (
                      <td key={k} className={`px-3 py-3.5 text-right tnum ${isBest ? 'font-bold' : ''}`}>{fmt(v)}</td>
                    ))}
                    <td className={`px-3 py-3.5 text-right tnum ${isBest ? 'font-bold' : ''}`}>{r.ms === null ? '-' : fmt(r.ms, 3)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border)] pt-5">
          <p className="text-[15px]">
            Model terbaik: <span className="font-bold">{best.model}</span> dengan fitur <span className="font-bold">{best.feat}</span>
          </p>
          {mcnemarP !== null && (
            <span className="rounded-full border border-[var(--border)] bg-[var(--subtle)] px-3 py-1 text-xs font-medium tnum">
              Uji McNemar KNN vs SVM: p = {fmt(mcnemarP, 3)}
            </span>
          )}
        </div>
      </div>

      {confusion && (
        <div className="mb-6 grid gap-6 lg:grid-cols-2">
          <ConfusionMatrix title="Confusion matrix KNN (data uji)" m={confusion.KNN} />
          <ConfusionMatrix title="Confusion matrix SVM (data uji)" m={confusion.SVM} />
        </div>
      )}

      {pair && (
        <div className="flex items-start gap-4 rounded-2xl border border-[#F43F5E]/25 bg-[#F43F5E]/[0.06] p-5">
          <div className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-[#F43F5E]/15 text-[#F43F5E]">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden><path d="M7 16V4M7 4 3 8M7 4l4 4M17 8v12M17 20l4-4M17 20l-4-4" /></svg>
          </div>
          <div className="flex-1">
            <p className="text-[15px] font-semibold">Pasangan kunci paling sering tertukar: {pair.a} dan {pair.b} ({pair.n} kasus)</p>
            {pair.rho !== null && pair.p !== null && (
              <p className="mt-1 text-[13px] text-[var(--muted)] tnum">Korelasi Spearman antara jumlah kasus tertukar dan kemiripan not penyusun: ρ = {fmt(pair.rho, 2)}; p = {fmt(pair.p, 3)}</p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

/* ---------- Screen 3: Riwayat ---------- */
function HistoryScreen({ rows }: { rows: HistoryRow[] }) {
  return (
    <div>
      <PageTitle title="Riwayat prediksi" />
      <div className="card p-6">
        {rows.length === 0 ? (
          <div className="grid place-items-center py-16 text-center">
            <svg width="140" height="96" viewBox="0 0 140 96" fill="none" aria-hidden>
              <rect x="20" y="14" width="100" height="68" rx="14" fill="var(--subtle)" stroke="var(--border)" />
              {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => <rect key={i} x={38 + i * 7.5} y={48 - [8, 16, 10, 22, 14, 20, 9, 15, 6][i]} width="3.5" height={[8, 16, 10, 22, 14, 20, 9, 15, 6][i] * 2} rx="1.75" fill="var(--accent)" opacity={0.25 + (i % 3) * 0.2} />)}
              <circle cx="112" cy="20" r="12" fill="var(--tint)" /><path d="M107 20h10" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" />
            </svg>
            <p className="mt-5 text-base font-semibold">Belum ada riwayat prediksi</p>
          </div>
        ) : (
          <>
            <div className="-mx-6 overflow-x-auto px-6">
              <table className="w-full min-w-[720px] text-left">
                <thead>
                  <tr className="border-b border-[var(--border)] text-xs text-[var(--muted)]">
                    {['No', 'Waktu', 'Berkas', 'Model', 'Kunci', 'Skor (%)'].map((h) => <th key={h} className={`py-3 pr-4 font-medium ${h === 'Skor (%)' ? 'text-right' : ''}`}>{h}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r, i) => (
                    <tr key={r.id} className="border-b border-[var(--border)] last:border-0 hover:bg-[var(--subtle)]">
                      <td className="py-3.5 pr-4 text-sm text-[var(--muted)] tnum">{i + 1}</td>
                      <td className="py-3.5 pr-4 text-sm text-[var(--muted)] tnum whitespace-nowrap">{r.time}</td>
                      <td className="py-3.5 pr-4 text-sm font-medium">{r.file}</td>
                      <td className="py-3.5 pr-4"><span className="rounded-md border border-[var(--border)] px-2 py-0.5 text-xs font-semibold">{r.model}</span></td>
                      <td className="py-3.5 pr-4"><ChordChip chord={r.chord} /></td>
                      <td className="py-3.5 text-right text-sm font-semibold tnum">{fmt(r.score)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-4 border-t border-[var(--border)] pt-4 text-xs text-[var(--muted)]">Diurutkan dari prediksi terbaru</p>
          </>
        )}
      </div>
    </div>
  )
}

/* ---------- App ---------- */
type Tab = 'klasifikasi' | 'perbandingan' | 'riwayat'
const TABS: { v: Tab; l: string }[] = [
  { v: 'klasifikasi', l: 'Klasifikasi' },
  { v: 'perbandingan', l: 'Perbandingan Model' },
  { v: 'riwayat', l: 'Riwayat' },
]

export default function App({ args }: { args: Args }) {
  const [tab, setTab] = useState<Tab>('klasifikasi')
  const scrollRef = useRef<HTMLDivElement>(null)

  const handleTabChange = (next: Tab) => {
    setTab(next)
    scrollRef.current?.scrollTo({ top: 0 })
  }

  return (
    <div ref={scrollRef} className="h-full overflow-y-auto text-[var(--ink)]">
      <TooltipLayer />
      <header className="sticky top-0 z-40 border-b border-[var(--border)] bg-[var(--bg)]/80 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[1280px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="grid h-8 w-8 shrink-0 place-items-center rounded-[10px] bg-[var(--accent)]">
              <Waveform bars={4} height={14} color="#fff" width={2} animated={false} />
            </div>
            <span className="hidden text-[15px] font-semibold tracking-tight sm:inline">Klasifikasi Kunci Gitar</span>
          </div>
          <nav className="overflow-x-auto">
            <Segmented label="Navigasi" value={tab} onChange={handleTabChange} options={TABS} />
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-[1280px] px-4 py-10 sm:px-6 sm:py-12">
        {/* Semua halaman tetap ter-mount agar status klasifikasi tidak hilang saat berpindah tab */}
        <div hidden={tab !== 'klasifikasi'} className="fade-up"><ClassifyScreen args={args} /></div>
        <div hidden={tab !== 'perbandingan'} className="fade-up"><CompareScreen args={args} /></div>
        <div hidden={tab !== 'riwayat'} className="fade-up"><HistoryScreen rows={args.history} /></div>
      </main>
    </div>
  )
}
