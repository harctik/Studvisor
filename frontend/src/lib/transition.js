import { flushSync } from 'react-dom'
import { preload } from './pages'

const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/**
 * Change screen like turning a ledger page. With the View Transitions API the old page leaves and
 * the new one prints in, while anything sharing a view-transition-name (the 75% line) travels
 * between them. Without it, the old page plays its own exit first. With reduced motion, neither.
 */
export async function go(navigate, to, options) {
  const path = typeof to === 'string' ? to.split(/[?#]/)[0] : to?.pathname
  const run = () => navigate(to, options)
  try {
    await preload(path)
  } catch {
    return run() // the route shows its own error state
  }
  if (reduced()) return run()
  if (document.startViewTransition) {
    document.startViewTransition(() => flushSync(run))
    return undefined
  }
  const page = document.querySelector('.page')
  if (!page) return run()
  page.classList.add('is-leaving')
  window.setTimeout(run, 180)
  return undefined
}
