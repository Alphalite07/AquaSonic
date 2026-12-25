import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface PanelErrorBoundaryProps {
  panelName: string;
  onErrorLog?: (panel: string, message: string) => void;
  children: React.ReactNode;
}

interface PanelErrorBoundaryState {
  hasError: boolean;
  errorMsg: string;
}

export class PanelErrorBoundary extends React.Component<
  PanelErrorBoundaryProps,
  PanelErrorBoundaryState
> {
  constructor(props: PanelErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMsg: '' };
  }

  static getDerivedStateFromError(error: Error): PanelErrorBoundaryState {
    return {
      hasError: true,
      errorMsg: error?.message || String(error),
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    const stack = info.componentStack?.trim().split('\n').slice(0, 4).join(' ') ?? '';
    const detail = `${error?.message || String(error)}${stack ? ` | ${stack}` : ''}`;
    console.error(`[Soniclet:ErrorBoundary:${this.props.panelName}]`, error, info);
    this.props.onErrorLog?.(this.props.panelName, detail);
  }

  private handleRetry = (): void => {
    this.setState({ hasError: false, errorMsg: '' });
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-3"
        >
          <div className="p-3 rounded-full bg-[var(--err-soft)] border border-[var(--err)]/40">
            <AlertTriangle className="w-6 h-6 text-[var(--err)]" />
          </div>
          <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
            {this.props.panelName} encountered an unexpected error
          </h2>
          <p className="text-[11.5px] font-mono-num text-[var(--text-secondary)] max-w-lg bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-3 py-2 m-0 break-words">
            {this.state.errorMsg}
          </p>
          <p className="text-[11px] text-[var(--text-muted)] max-w-md m-0">
            Your audio session, selections, and settings are preserved. Full error details were
            logged to the Diagnostics Console.
          </p>
          <button
            type="button"
            onClick={this.handleRetry}
            className="px-3.5 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[12px] font-semibold flex items-center gap-1.5"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Retry {this.props.panelName}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
