import React from "react";
import type { WeatherInput } from "../types/fireline";

interface WeatherCompassProps {
  weather: WeatherInput | null;
  step: number;
}

export const WeatherCompass: React.FC<WeatherCompassProps> = ({ weather, step }) => {
  if (!weather) {
    return <div className="panel-card">No weather data loaded.</div>;
  }

  return (
    <div className="panel-card">
      <div className="panel-header">
        <h3>Weather & Wind (Step {step} • {step * 10} min)</h3>
      </div>
      <div className="weather-grid">
        <div className="compass-box">
          <svg width="88" height="88" viewBox="0 0 100 100">
            <circle cx="50" cy="50" r="44" fill="#0f172a" stroke="#334155" strokeWidth="2" />
            <text x="50" y="14" textAnchor="middle" fill="#94a3b8" fontSize="10">N</text>
            <text x="50" y="94" textAnchor="middle" fill="#94a3b8" fontSize="10">S</text>
            <text x="10" y="53" textAnchor="middle" fill="#94a3b8" fontSize="10">W</text>
            <text x="90" y="53" textAnchor="middle" fill="#94a3b8" fontSize="10">E</text>
            <g transform={`rotate(${weather.wind_direction_deg} 50 50)`}>
              <line x1="50" y1="50" x2="50" y2="18" stroke="#f97316" strokeWidth="3" />
              <polygon points="50,12 45,22 55,22" fill="#f97316" />
            </g>
          </svg>
          <span className="muted">From {weather.wind_direction_deg.toFixed(0)}°</span>
        </div>
        <div className="weather-metrics">
          <div><span className="label">Temp:</span> {weather.temperature_c.toFixed(1)} °C</div>
          <div><span className="label">Humidity:</span> {weather.humidity_pct.toFixed(1)} %</div>
          <div><span className="label">Wind:</span> {weather.wind_speed_mps.toFixed(1)} m/s</div>
          <div><span className="label">Precip:</span> {weather.precipitation_mm.toFixed(2)} mm</div>
        </div>
      </div>
    </div>
  );
};
