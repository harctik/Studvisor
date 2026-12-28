import { use } from 'react'

/**
 * Screens load on demand. A page remembers its component once loaded, so rendering it again is
 * synchronous; `preload` lets a link fetch it before the route change starts.
 */
function lazyPage(loader) {
  let Loaded = null
  let pending = null
  const load = () => {
    pending ||= loader().then((module) => {
      Loaded = module.default
      return Loaded
    })
    return pending
  }
  function Page(props) {
    const Component = Loaded || use(load())
    return <Component {...props} />
  }
  Page.preload = load
  return Page
}

// [path, page, context sent to the study assistant]
export const PAGES = [
  ['/dashboard', lazyPage(() => import('../pages/DashboardPage'))],
  ['/timetable', lazyPage(() => import('../pages/TimetablePage')), 'timetable'],
  ['/calendar', lazyPage(() => import('../pages/CalendarPage')), 'calendar'],
  ['/announcements', lazyPage(() => import('../pages/AnnouncementsPage'))],
  ['/attendance', lazyPage(() => import('../pages/AttendancePage')), 'attendance'],
  ['/leave', lazyPage(() => import('../pages/LeavePage')), 'od'],
  ['/assignments', lazyPage(() => import('../pages/AssignmentsPage'))],
  ['/exams', lazyPage(() => import('../pages/ExamsPage'))],
  ['/results', lazyPage(() => import('../pages/ResultsPage')), 'results'],
  ['/gpa', lazyPage(() => import('../pages/GPAPage'))],
  ['/analytics', lazyPage(() => import('../pages/AnalyticsPage')), 'analytics'],
  ['/syllabus', lazyPage(() => import('../pages/SyllabusPage'))],
  ['/notes', lazyPage(() => import('../pages/NotesPage'))],
  ['/fees', lazyPage(() => import('../pages/FeesPage'))],
  ['/library', lazyPage(() => import('../pages/LibraryPage'))],
  ['/placement', lazyPage(() => import('../pages/PlacementPage'))],
  ['/faculty', lazyPage(() => import('../pages/FacultyPage'))],
  ['/complaints', lazyPage(() => import('../pages/ComplaintsPage'))],
  ['/lost-found', lazyPage(() => import('../pages/LostFoundPage'))],
  ['/campus-wall', lazyPage(() => import('../pages/AnonChatPage')), 'campus'],
  ['/events', lazyPage(() => import('../pages/EventsPage'))],
  ['/polls', lazyPage(() => import('../pages/PollsPage'))],
  ['/leaderboard', lazyPage(() => import('../pages/LeaderboardPage'))],
  ['/achievements', lazyPage(() => import('../pages/AchievementsPage'))],
]

export function preload(path) {
  const entry = PAGES.find(([route]) => route === path)
  return entry ? entry[1].preload() : Promise.resolve()
}
