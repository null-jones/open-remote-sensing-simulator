import { Component, type ReactNode } from 'react';

import { Link } from './ui';

interface Props {
  children: ReactNode;
  /** Going somewhere else clears the fault. */
  resetKey?: string;
}
interface State {
  error?: Error;
}

/** A fault in one page must not leave a blank window with no way out. */
export class ErrorBoundary extends Component<Props, State> {
  override state: State = {};

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  override componentDidUpdate(before: Props) {
    if (before.resetKey !== this.props.resetKey && this.state.error)
      this.setState({ error: undefined });
  }

  override render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="page">
        <div className="notice error" role="alert">
          <strong>This page could not be shown.</strong>
          <p>{this.state.error.message}</p>
          <p>Unsaved edits are kept in this browser.</p>
          <p>
            <Link to="/">Go to the projects</Link>
          </p>
        </div>
      </div>
    );
  }
}
