import { useEffect, useRef, useState } from 'react'

/** A number that rolls toward its target instead of jumping. With reduced motion it just jumps. */
export default function useRolling(target, duration = 420) {
  const [shown, setShown] = useState(target)
  const from = useRef(target)

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      from.current = target
      setShown(target)
      return undefined
    }
    const start = performance.now()
    const origin = from.current
    let frame
    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration)
      const value = origin + (target - origin) * (1 - (1 - progress) ** 3)
      from.current = value
      setShown(value)
      if (progress < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [target, duration])

  return shown
}
