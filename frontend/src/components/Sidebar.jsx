import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router-dom'
import {
  Award, Banknote, BarChart3, BookMarked, BookOpen, Briefcase, CalendarCheck, CalendarDays,
  ClipboardList, Clock, FileText, GraduationCap, LayoutGrid, LogOut, Megaphone, MessageSquare,
  MessagesSquare, PencilRuler, PieChart, Search, Sigma, Trophy, UserRound, Vote, X, Ticket, ChevronDown,
} from 'lucide-react'
import Mark from './Mark'
import { TLink, TNavLink, useGo } from './Nav'
import useAuthStore from '../stores/authStore'

export const NAV = [
  ['Today', [
    ['/dashboard', 'Dashboard', LayoutGrid],
    ['/timetable', 'Timetable', Clock],
    ['/calendar', 'Calendar', CalendarDays],
    ['/announcements', 'Announcements', Megaphone],
  ]],
  ['Academics', [
    ['/attendance', 'Attendance', CalendarCheck],
    ['/leave', 'Leave and OD', FileText],
    ['/assignments', 'Assignments', ClipboardList],
    ['/exams', 'Exams', PencilRuler],
    ['/results', 'Marks', BarChart3],
    ['/gpa', 'GPA', Sigma],
    ['/analytics', 'Analytics', PieChart],
    ['/syllabus', 'Syllabus', BookOpen],
    ['/notes', 'Notes', BookMarked],
  ]],
  ['Services', [
    ['/fees', 'Fees', Banknote],
    ['/library', 'Library', GraduationCap],
    ['/placement', 'Placements', Briefcase],
    ['/faculty', 'Faculty', UserRound],
    ['/complaints', 'Complaints', MessageSquare],
    ['/lost-found', 'Lost and found', Search],
  ]],
  ['Campus', [
    ['/campus-wall', 'Campus wall', MessagesSquare],
    ['/events', 'Events', Ticket],
    ['/polls', 'Polls', Vote],
    ['/leaderboard', 'Leaderboard', Trophy],
    ['/achievements', 'Achievements', Award],
  ]],
]

const KEY = 'sv_nav_closed'

function readClosed() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || '[]')
    return Array.isArray(saved) ? saved : []
  } catch {
    return []
  }
}

export default function Sidebar({ open, onClose }) {
  const go = useGo()
  const { pathname } = useLocation()
  const logout = useAuthStore((state) => state.logout)
  const [closed, setClosed] = useState(readClosed)
  const navRef = useRef(null)
  const [ink, setInk] = useState(null)
  const [fresh, setFresh] = useState(true)

  const activeGroup = NAV.find(([, items]) => items.some(([to]) => to === pathname))?.[0]

  // The group holding the current screen is always open, so you can see where you are.
  const isClosed = (group) => closed.includes(group) && group !== activeGroup

  function toggle(group) {
    const next = closed.includes(group) ? closed.filter((name) => name !== group) : [...closed, group]
    setClosed(next)
    try {
      localStorage.setItem(KEY, JSON.stringify(next))
    } catch {
      /* private mode: the choice just won't persist */
    }
  }

  const place = useCallback(() => {
    const link = navRef.current?.querySelector('a[aria-current="page"]')
    setInk(link ? { top: link.offsetTop, height: link.offsetHeight } : null)
  }, [])

  useLayoutEffect(place, [place, pathname, closed])
  // The very first placement should not slide in from the top.
  useEffect(() => {
    const frame = requestAnimationFrame(() => setFresh(false))
    return () => cancelAnimationFrame(frame)
  }, [])
  useEffect(() => {
    const nav = navRef.current
    if (!nav || !window.ResizeObserver) return undefined
    const watcher = new ResizeObserver(place)
    watcher.observe(nav)
    return () => watcher.disconnect()
  }, [place])

  // Keep the current link in view when the list is long.
  useEffect(() => {
    navRef.current?.querySelector('a[aria-current="page"]')?.scrollIntoView({ block: 'nearest' })
  }, [pathname])

  function signOut() {
    logout()
    go('/login')
  }

  return (
    <aside id="sidebar" className={`sidebar ${open ? 'is-open' : ''}`}>
      <div className="sidebar-top">
        <TLink to="/dashboard" className="brand" onClick={onClose}>
          <span className="brand-tile"><Mark size={27} /></span>
          Studvisor
        </TLink>
        <button type="button" className="icon-btn sidebar-close" onClick={onClose} aria-label="Close menu">
          <X size={20} />
        </button>
      </div>

      <nav aria-label="Main" ref={navRef}>
        <span className="nav-ink" data-fresh={fresh ? '' : undefined} aria-hidden="true" style={ink ? { transform: `translateY(${ink.top}px)`, height: ink.height, opacity: 1 } : undefined} />
        {NAV.map(([group, items]) => {
          const shut = isClosed(group)
          return (
            <div key={group} className={`nav-group ${shut ? 'is-shut' : ''}`}>
              <button type="button" className="nav-title" aria-expanded={!shut} aria-controls={`nav-${group}`} onClick={() => toggle(group)}>
                {group}
                <ChevronDown size={14} aria-hidden="true" />
              </button>
              <div className="nav-items" id={`nav-${group}`} inert={shut}>
                <div>
                  {items.map(([to, label, Icon]) => (
                    <TNavLink key={to} to={to} onClick={onClose}>
                      <Icon size={17} aria-hidden="true" />
                      {label}
                    </TNavLink>
                  ))}
                </div>
              </div>
            </div>
          )
        })}
      </nav>

      <button type="button" className="sign-out" onClick={signOut}>
        <LogOut size={17} aria-hidden="true" />
        Sign out
      </button>
    </aside>
  )
}
