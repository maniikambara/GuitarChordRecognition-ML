// Protokol komponen Streamlit (v1) lewat postMessage, tanpa streamlit-component-lib.
const send = (type: string, data: Record<string, unknown> = {}) =>
  window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, '*')

export function onRender<T>(cb: (args: T) => void) {
  const handler = (e: MessageEvent) => {
    if (e.data?.type === 'streamlit:render') cb(e.data.args as T)
  }
  window.addEventListener('message', handler)
  return () => window.removeEventListener('message', handler)
}

export const componentReady = () => send('streamlit:componentReady', { apiVersion: 1 })
export const setComponentValue = (value: unknown) => send('streamlit:setComponentValue', { value, dataType: 'json' })
export const setFrameHeight = (height: number) => send('streamlit:setFrameHeight', { height })
