import { Link, NavLink, useNavigate } from 'react-router-dom'
import { go } from '../lib/transition'
import { preload } from '../lib/pages'

/** Router links that change screen with the page-turn transition. */
function useTurn(onClick) {
  const navigate = useNavigate()
  return (to) => (event) => {
    onClick?.(event)
    const plain = event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey
    if (event.defaultPrevented || !plain || typeof to !== 'string' || !to.startsWith('/')) return
    event.preventDefault()
    go(navigate, to)
  }
}

const warm = (to) => () => typeof to === 'string' && preload(to.split(/[?#]/)[0]).catch(() => {})

export function TLink({ to, onClick, ...props }) {
  const turn = useTurn(onClick)
  return <Link to={to} onClick={turn(to)} onMouseEnter={warm(to)} onFocus={warm(to)} {...props} />
}

export function TNavLink({ to, onClick, ...props }) {
  const turn = useTurn(onClick)
  return <NavLink to={to} onClick={turn(to)} onMouseEnter={warm(to)} onFocus={warm(to)} {...props} />
}

export function useGo() {
  const navigate = useNavigate()
  return (to, options) => go(navigate, to, options)
}
