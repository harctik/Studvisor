import { create } from 'zustand'

/** Whether the study assistant is open, and which screen it should answer about. */
const useAssistantStore = create((set) => ({
  open: false,
  everOpened: false,
  context: 'dashboard',
  toggle: () => set((state) => ({ open: !state.open, everOpened: true })),
  close: () => set({ open: false }),
  setContext: (context) => set({ context }),
}))

export default useAssistantStore
