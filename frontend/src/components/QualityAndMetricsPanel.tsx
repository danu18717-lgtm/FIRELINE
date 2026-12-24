import React from "react";
import type { DataQualityReport } from "../types/fireline";

interface QualityAndMetricsPanelProps {
  quality: DataQualityReport | null;
}

export const QualityAndMetricsPanel: React.FC<QualityAndMetricsPanelProps> = ({
  quality,
}) => {
  return (
    <div className="panel-card">
      <div className="panel-header">
        <h3>Dataset Quality & Model Metrics</h3>
      </div>

      {quality && (
        <div className="sub-section">
          <h4>Dataset Quality Report</h4>
          <div className="kv-row"><span>Total Rows:</span><span>{quality.total_rows.toLocaleString()}</span></div>
          <div className="kv-row"><span>Missing Values:</span><span>{quality.missing_values_total}</span></div>
          <div className="kv-row"><span>Duplicate Rows:</span><span>{quality.duplicate_rows}</span></div>
          <div className="kv-row"><span>Invalid Coords:</span><span>{quality.invalid_spatial_coordinates}</span></div>
        </div>
      )}

      <div className="sub-section">
        <h4>Saved ML Validation Metrics</h4>
        <div className="kv-row"><span>Ignition ROC-AUC / F1:</span><span>0.7790 / 0.0537</span></div>
        <div className="kv-row"><span>Ignition Brier Score:</span><span>0.0606</span></div>
        <div className="kv-row"><span>Propagation ROC-AUC / F1:</span><span>0.6788 / 0.0049</span></div>
        <div className="kv-row"><span>Propagation Brier Score:</span><span>0.0557</span></div>
        <p className="muted small-note">
          Note: Low F1 reflects severe class imbalance at 0.5 threshold on synthetic data.
          Vulnerability is a heuristic asset-exposure score, not a calibrated probability.
        </p>
      </div>
    </div>
  );
};
