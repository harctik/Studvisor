import { useEffect } from 'react'
import ChatBox from './ChatBox'
import useAssistantStore from '../stores/assistantStore'

/**
 * Right-hand panel on wide screens (the page makes room for it), bottom sheet on narrow ones.
 * Once opened it stays mounted, so the conversation survives closing and changing screen.
 */
export default function AssistantDock() {
  const { open, everOpened, context, close } = useAssistantStore()

  useEffect(() => {
    if (!open) return undefined
    const onKey = (event) => event.key === 'Escape' && close()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, close])

  if (!everOpened) return null
  return (
    <>
      <div className={`dock-scrim ${open ? 'is-open' : ''}`} onClick={close} aria-hidden="true" />
      <aside id="assistant" className={`dock ${open ? 'is-open' : ''}`} aria-label="Study assistant" inert={!open}>
        <ChatBox contextPage={context} onClose={close} />
      </aside>
    </>
  )
}
