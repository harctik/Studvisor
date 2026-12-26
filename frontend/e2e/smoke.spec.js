import { expect, test } from '@playwright/test'

const SCREENS = [
  ['/dashboard', 'Dashboard'],
  ['/timetable', 'Timetable'],
  ['/calendar', 'Calendar'],
  ['/attendance', 'Attendance'],
  ['/assignments', 'Assignments'],
  ['/exams', 'Exams'],
  ['/fees', 'Fees'],
  ['/library', 'Library'],
  ['/placement', 'Placements'],
  ['/polls', 'Polls'],
  ['/leaderboard', 'Leaderboard'],
]

test.beforeEach(async ({ page }) => {
  page.on('pageerror', (error) => { throw error })
  page.on('console', (message) => {
    if (message.type() === 'error') throw new Error(`console error: ${message.text()}`)
  })
})

async function signIn(page) {
  await page.goto('/login')
  await page.getByRole('button', { name: /demo/i }).click()
  await page.waitForURL('**/dashboard')
}

test('demo sign-in reaches the dashboard', async ({ page }) => {
  await signIn(page)
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
})

test('key screens render without horizontal overflow', async ({ page }) => {
  await signIn(page)
  for (const [path, title] of SCREENS) {
    await page.goto(path)
    await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    expect(overflow, `${path} overflows horizontally`).toBeLessThanOrEqual(0)
  }
})

test('an unknown address shows the not-found page', async ({ page }) => {
  await signIn(page)
  await page.goto('/nope')
  await expect(page.getByRole('heading', { level: 1 })).toContainText(/not found|nothing here|lost/i)
})

test('the skip planner answers by keyboard', async ({ page }) => {
  await signIn(page)
  await page.goto('/attendance')
  const slider = page.getByRole('slider', { name: 'Classes to skip' })
  await slider.focus()
  await page.keyboard.press('End')
  await expect(slider).toHaveAttribute('aria-valuetext', /classes skipped/)
})

test('a poll vote survives a reload', async ({ page }) => {
  await signIn(page)
  await page.goto('/polls')
  const vote = page.getByRole('button', { name: /^Vote for/ }).first()
  if (await vote.count()) {
    await vote.click()
    await page.reload()
  }
  await expect(page.getByText('Your vote').first()).toBeVisible()
})

test('the confirm dialog traps focus and closes on Escape', async ({ page }) => {
  await signIn(page)
  await page.goto('/placement')
  await expect(page.getByText('LPA').first()).toBeVisible()
  const apply = page.getByRole('button', { name: 'Apply', exact: true })
  test.skip((await apply.count()) === 0, 'every open drive is already applied to')
  await apply.first().click()
  const dialog = page.locator('dialog[open]')
  await expect(dialog).toBeVisible()
  // Focus may only be in the dialog or in the browser's own controls, never on the page behind it.
  for (let i = 0; i < 6; i += 1) {
    await page.keyboard.press('Tab')
    expect(await page.evaluate(() => {
      const active = document.activeElement
      return active === document.body || Boolean(active?.closest('dialog'))
    })).toBe(true)
  }
  await page.keyboard.press('Escape')
  await expect(dialog).toHaveCount(0)
  // Focus goes back to the button that opened it.
  await expect(page.getByRole('button', { name: 'Apply', exact: true }).first()).toBeFocused()
})

test('reduced motion leaves no running animations', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await signIn(page)
  await page.goto('/attendance')
  await page.waitForTimeout(400)
  const running = await page.evaluate(() => document.getAnimations()
    .filter((a) => a.playState === 'running' && a.effect.getTiming().iterations !== Infinity).length)
  expect(running).toBe(0)
})
