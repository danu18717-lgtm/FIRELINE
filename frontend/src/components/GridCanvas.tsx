import React, { useEffect, useRef, useState } from "react";
import type { FirefightingUnit, MapLayer } from "../types/fireline";

interface GridCanvasProps {
  grid: number[][] | null;
  fireGrid?: number[][] | null;
  units?: FirefightingUnit[];
  layer: MapLayer;
}

function getCellColor(val: number, min: number, max: number, layer: MapLayer): string {
  const norm = max > min ? (val - min) / (max - min) : 0;
  if (layer === "water") return val > 0 ? "#0284c7" : "#0f172a";
  if (layer === "roads") return val > 0 ? "#94a3b8" : "#0f172a";
  if (layer === "settlements") return val > 0 ? "#f59e0b" : "#0f172a";
  if (layer === "elevation") {
    const g = Math.round(40 + norm * 160);
    return `rgb(${Math.round(30 + norm * 60)}, ${g}, ${Math.round(45 + norm * 40)})`;
  }
  if (layer === "vegetation") {
    const g = Math.round(35 + norm * 175);
    return `rgb(15, ${g}, 45)`;
  }
  // Heatmaps: ignition, propagation, vulnerability
  if (val <= 0) return "#0f172a";
  const r = Math.round(80 + Math.min(1, norm) * 175);
  const g = Math.round(20 + (1 - Math.min(1, norm)) * 140);
  return `rgb(${r}, ${g}, 24)`;
}

export const GridCanvas: React.FC<GridCanvasProps> = ({
  grid,
  fireGrid,
  units = [],
  layer,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ r: number; c: number; val: number } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid || grid.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const size = 512;
    const cellPx = size / 64;

    let min = Infinity;
    let max = -Infinity;
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        const v = grid[r][c];
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }

    ctx.clearRect(0, 0, size, size);
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        ctx.fillStyle = getCellColor(grid[r][c], min, max, layer);
        ctx.fillRect(c * cellPx, r * cellPx, cellPx, cellPx);

        if (fireGrid && fireGrid[r]?.[c] === 1) {
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(c * cellPx + 1, r * cellPx + 1, cellPx - 2, cellPx - 2);
        } else if (fireGrid && fireGrid[r]?.[c] === 2) {
          ctx.fillStyle = "#7c2d12";
          ctx.fillRect(c * cellPx + 1, r * cellPx + 1, cellPx - 2, cellPx - 2);
        } else if (fireGrid && fireGrid[r]?.[c] === 3) {
          ctx.fillStyle = "#475569";
          ctx.fillRect(c * cellPx + 1, r * cellPx + 1, cellPx - 2, cellPx - 2);
        }
      }
    }

    // Draw firefighting unit markers
    for (const u of units) {
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(u.col * cellPx + cellPx / 2, u.row * cellPx + cellPx / 2, cellPx * 0.45, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [grid, fireGrid, units, layer]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!grid || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const c = Math.floor(((e.clientX - rect.left) / rect.width) * 64);
    const r = Math.floor(((e.clientY - rect.top) / rect.height) * 64);
    if (r >= 0 && r < 64 && c >= 0 && c < 64) {
      setHoverInfo({ r, c, val: grid[r][c] });
    }
  };

  return (
    <div className="canvas-wrapper">
      <canvas
        ref={canvasRef}
        width={512}
        height={512}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverInfo(null)}
        className="grid-canvas"
      />
      <div className="canvas-footer">
        <span>64 × 64 Grid (100 m/cell) • Origin: Top-Left (NW)</span>
        <span>
          {hoverInfo
            ? `Cell (${hoverInfo.r}, ${hoverInfo.c}): ${hoverInfo.val.toFixed(4)}`
            : "Hover over grid to inspect cell"}
        </span>
      </div>
    </div>
  );
};
