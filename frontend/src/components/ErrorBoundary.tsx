import { Component, type ErrorInfo, type ReactNode } from "react";

// Keeps a rendering bug on one screen from blanking the whole console.
export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Parallax console error", error, info.componentStack);
  }

  componentDidUpdate(prev: { resetKey?: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }

  render() {
    if (this.state.error) {
      return (
        <div className="crash">
          <h1>This screen failed to render.</h1>
          <p>{this.state.error.message}</p>
          <p className="muted">Open another screen from the sidebar, or reload the page.</p>
        </div>
      );
    }
    return this.props.children;
  }
}
