"""Spatial integration: convert tabular cell records into aligned 64x64 grids."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from app.config import settings
from app.core.exceptions import ContractValidationError, DatasetValidationError
from app.schemas.contracts import StaticTerrainGrids


class SpatialService:
    """Builds and validates 64x64 spatial grids from tabular records."""

    INT_LAYERS = {"water_barriers", "road_barriers", "settlement_locations"}
    FLOAT_LAYERS = {
        "elevation",
        "slope",
        "aspect",
        "vegetation_density",
        "fuel_type",
        "fuel_load",
        "moisture",
        "asset_values",
    }

    def validate_coordinates(
        self,
        df: pd.DataFrame,
        row_col: str = "row",
        col_col: str = "col",
        require_complete: bool = True,
    ) -> Tuple[int, int]:
        """Validate coordinate bounds, uniqueness, and optional 64x64 completeness.

        Returns (invalid_coord_count, duplicate_coord_count).
        """
        if row_col not in df.columns or col_col not in df.columns:
            raise DatasetValidationError(
                f"Missing spatial coordinate columns '{row_col}' and/or '{col_col}'."
            )

        rows = pd.to_numeric(df[row_col], errors="coerce")
        cols = pd.to_numeric(df[col_col], errors="coerce")

        invalid_mask = (
            rows.isna()
            | cols.isna()
            | (rows < 0)
            | (rows >= settings.grid_rows)
            | (cols < 0)
            | (cols >= settings.grid_cols)
        )
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            raise ContractValidationError(
                f"Found {invalid_count} out-of-bounds or non-numeric spatial coordinates.",
                details={"invalid_coordinates": invalid_count},
            )

        coords = list(zip(rows.astype(int), cols.astype(int)))
        dup_count = len(coords) - len(set(coords))
        if dup_count > 0:
            raise ContractValidationError(
                f"Found {dup_count} duplicate (row, col) coordinates.",
                details={"duplicate_coordinates": dup_count},
            )

        expected_cells = settings.grid_rows * settings.grid_cols
        if require_complete and len(coords) != expected_cells:
            raise ContractValidationError(
                f"Incomplete spatial grid: expected {expected_cells} cells, got {len(coords)}.",
                details={"expected_cells": expected_cells, "actual_cells": len(coords)},
            )

        return invalid_count, dup_count

    DEFAULT_COLUMN_ALIASES = {
        "elevation_m": "elevation",
        "slope_deg": "slope",
        "aspect_deg": "aspect",
        "fuel_type_code": "fuel_type",
        "fuel_load_kg_m2": "fuel_load",
        "base_moisture_pct": "moisture",
        "is_water": "water_barriers",
        "is_road": "road_barriers",
        "is_settlement": "settlement_locations",
        "asset_value": "asset_values",
    }

    def dataframe_to_static_grids(
        self,
        df: pd.DataFrame,
        column_mapping: Optional[Dict[str, str]] = None,
        row_col: str = "row",
        col_col: str = "col",
        require_complete: bool = True,
    ) -> StaticTerrainGrids:
        """Convert tabular cell records into aligned 64x64 StaticTerrainGrids.

        Does NOT assume dataframe row order represents spatial order.
        """
        work_df = df.copy()
        if column_mapping:
            work_df = work_df.rename(columns=column_mapping)
        # If both string 'fuel_type' and numeric 'fuel_type_code' exist, prefer numeric fuel_type_code
        if "fuel_type_code" in work_df.columns and "fuel_type" in work_df.columns:
            work_df = work_df.drop(columns=["fuel_type"])
        # Apply default aliases only for target columns not already present
        aliases_to_apply = {
            src: dst
            for src, dst in self.DEFAULT_COLUMN_ALIASES.items()
            if src in work_df.columns and dst not in work_df.columns
        }
        if aliases_to_apply:
            work_df = work_df.rename(columns=aliases_to_apply)

        self.validate_coordinates(
            work_df, row_col=row_col, col_col=col_col, require_complete=require_complete
        )

        r_idx = work_df[row_col].astype(int).to_numpy()
        c_idx = work_df[col_col].astype(int).to_numpy()

        grids: Dict[str, List[List[float]] | List[List[int]]] = {}
        all_layers = self.FLOAT_LAYERS | self.INT_LAYERS

        for layer in all_layers:
            if layer not in work_df.columns:
                continue
            if layer in self.INT_LAYERS:
                arr = np.zeros((settings.grid_rows, settings.grid_cols), dtype=int)
                vals = pd.to_numeric(work_df[layer], errors="raise").astype(int).to_numpy()
                arr[r_idx, c_idx] = vals
                grids[layer] = arr.tolist()
            else:
                arr = np.zeros((settings.grid_rows, settings.grid_cols), dtype=float)
                vals = pd.to_numeric(work_df[layer], errors="raise").astype(float).to_numpy()
                arr[r_idx, c_idx] = vals
                grids[layer] = arr.tolist()

        return StaticTerrainGrids(**grids)  # type: ignore[arg-type]
