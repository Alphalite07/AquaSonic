import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { PanelErrorBoundary } from './components/ErrorBoundary';
import './index.css';

ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(
  <React.StrictMode>
    <PanelErrorBoundary panelName="Soniclet Studio">
      <App />
    </PanelErrorBoundary>
  </React.StrictMode>,
);
