import React from "react";

interface TopRiskTableProps {
  grid: number[][] | null;
  title: string;
  isCalibrated: boolean;
}

export const TopRiskTable: React.FC<TopRiskTableProps> = ({
  grid,
  title,
  isCalibrated,
}) => {
  const topCells: { r: number; c: number; val: number }[] = [];
  if (grid) {
    for (let r = 0; r < grid.length; r++) {
      for (let c = 0; c < grid[r].length; c++) {
        if (grid[r][c] > 0) {
          topCells.push({ r, c, val: grid[r][c] });
        }
      }
    }
    topCells.sort((a, b) => b.val - a.val);
  }
  const top10 = topCells.slice(0, 10);

  return (
    <div className="panel-card">
      <div className="panel-header">
        <h3>{title}</h3>
        <span className={isCalibrated ? "badge badge-blue" : "badge badge-amber"}>
          {isCalibrated ? "Calibrated Prob [0,1]" : "Heuristic Score"}
        </span>
      </div>
      {top10.length === 0 ? (
        <p className="muted">No nonzero cells for this layer.</p>
      ) : (
        <table className="risk-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Coords (row, col)</th>
              <th>{isCalibrated ? "Probability" : "Score"}</th>
            </tr>
          </thead>
          <tbody>
            {top10.map((cell, idx) => (
              <tr key={`${cell.r}-${cell.c}`}>
                <td>{idx + 1}</td>
                <td>({cell.r}, {cell.c})</td>
                <td>{cell.val.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
