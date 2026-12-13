import { useLayoutEffect } from 'react'

const BLOCKS = '.hero, .stats, .panel, .card, .tabs, .toolbar'

/**
 * Plays each block's entrance (motion.css) the first time it scrolls into view, including blocks
 * that appear after data loads. Blocks are only ever hidden from here, so without this hook, or
 * with reduced motion, everything is simply visible.
 */
export default function useReveal(ref) {
  useLayoutEffect(() => {
    const root = ref.current
    if (!root || !window.IntersectionObserver || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      return undefined
    }

    const seen = new IntersectionObserver((entries) => {
      entries.filter((entry) => entry.isIntersecting).forEach(({ target }, index) => {
        target.style.setProperty('--d', `${Math.min(index, 6) * 70}ms`)
        target.dataset.reveal = 'in'
        seen.unobserve(target)
      })
    })

    const scan = () => {
      root.querySelectorAll(BLOCKS).forEach((block) => {
        // A block inside another block, or inside a dialog, moves with its parent.
        if (block.dataset.reveal || block.parentElement.closest('[data-reveal], dialog')) return
        block.dataset.reveal = 'wait'
        seen.observe(block)
      })
    }

    scan()
    const added = new MutationObserver(scan)
    added.observe(root, { childList: true, subtree: true })

    return () => {
      added.disconnect()
      seen.disconnect()
      root.querySelectorAll('[data-reveal="wait"]').forEach((block) => delete block.dataset.reveal)
    }
  }, [ref])
}
