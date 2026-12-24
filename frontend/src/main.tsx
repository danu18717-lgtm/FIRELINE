import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import Analysis from './App.tsx'
import Command from './Command.tsx'
const App = location.search === '?workspace=analysis' ? Analysis : Command

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
