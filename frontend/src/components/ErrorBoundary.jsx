import { Component } from 'react'

export default class ErrorBoundary extends Component {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error, info) {
    console.error(error, info)
  }

  render() {
    if (!this.state.failed) return this.props.children
    if (typeof navigator !== 'undefined' && navigator.onLine === false) {
      return (
        <div className="standalone" role="alert">
          <h1>This screen could not load</h1>
          <p>You are offline. Reconnect, then reload the page.</p>
          <button type="button" className="btn btn-primary" onClick={() => window.location.reload()}>Reload</button>
        </div>
      )
    }
    return (
      <div className="standalone" role="alert">
        <h1>This screen stopped working</h1>
        <p>Reload the page to try again.</p>
        <button type="button" className="btn btn-primary" onClick={() => window.location.reload()}>Reload</button>
      </div>
    )
  }
}
