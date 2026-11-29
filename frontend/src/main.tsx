import React, { useEffect, useState } from 'react'
import ReactDOM from 'react-dom/client'
import App, { type Args } from './App'
import { componentReady, onRender, setFrameHeight } from './streamlit'
import './index.css'

function Root() {
  const [args, setArgs] = useState<Args | null>(null)
  useEffect(() => {
    const off = onRender<Args>(setArgs)
    componentReady()
    // tinggi iframe diatur CSS di app.py (100vh); nilai ini hanya cadangan
    setFrameHeight(900)
    return off
  }, [])
  return args ? <App args={args} /> : null
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>,
)
