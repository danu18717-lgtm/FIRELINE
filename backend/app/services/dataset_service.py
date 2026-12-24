"""Dataset upload, directory registration, quality intelligence, and ScenarioContext builder."""

import io
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from app.config import settings
from app.core.exceptions import DatasetValidationError
from app.core.logging import get_logger
from app.schemas.contracts import (
    DataQualityReport,
    DatasetColumnInfo,
    DatasetDetailResponse,
    DatasetInspectionResponse,
    DatasetMappingConfig,
    DatasetMappingResponse,
    DatasetSummary,
    FireEventSummary,
    FirefightingUnitRecord,
    ScenarioContext,
    StaticTerrainGrids,
    WeatherStepRecord,
)
from app.services.spatial_service import SpatialService
from app.services.temporal_service import TemporalService

logger = get_logger("fireline.dataset_service")


class DatasetRecord:
    """Internal registry entry keeping raw and cleaned data separate."""

    def __init__(
        self,
        dataset_id: str,
        name: str,
        source_type: str,
        root_path: Path,
        raw_tables: Dict[str, pd.DataFrame],
        npz_arrays: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.name = name
        self.source_type = source_type
        self.root_path = root_path
        self.raw_tables = raw_tables
        self.cleaned_tables: Dict[str, pd.DataFrame] = {
            k: v.copy() for k, v in raw_tables.items()
        }
        self.npz_arrays = npz_arrays or {}


class DatasetService:
    """Manages uploaded datasets and local dataset directories without assuming a fixed schema."""

    SUPPORTED_EXTENSIONS = {".csv", ".json", ".npz"}

    def __init__(
        self,
        data_dir: Path,
        spatial_service: Optional[SpatialService] = None,
        temporal_service: Optional[TemporalService] = None,
    ) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.spatial_service = spatial_service or SpatialService()
        self.temporal_service = temporal_service or TemporalService()
        self._datasets: Dict[str, DatasetRecord] = {}
        self._mappings: Dict[str, DatasetMappingConfig] = {}

    def ingest_file(self, filename: str, content: bytes) -> DatasetInspectionResponse:
        """Save uploaded CSV or JSON dataset, parse it, and return schema + quality report."""
        ext = Path(filename).suffix.lower()
        if ext not in {".csv", ".json", ".npz", ".zip"}:
            raise DatasetValidationError(
                f"Unsupported file format '{ext}'. Supported: ['.csv', '.json', '.npz', '.zip']"
            )

        dataset_id = str(uuid.uuid4())[:8]
        target_path = self.data_dir / f"{dataset_id}_{Path(filename).name}"
        target_path.write_bytes(content)

        if ext == ".zip":
            import zipfile
            from app.services.organizer_dataset_service import detect_dataset_profile

            extract_dir = self.data_dir / f"{dataset_id}_extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            try:
                with zipfile.ZipFile(target_path, "r") as zf:
                    members = zf.infolist()
                    if len(members) > 500:
                        raise DatasetValidationError("ZIP archive exceeds maximum allowed file count (500).")
                    total_uncompressed = sum(m.file_size for m in members)
                    if total_uncompressed > 500 * 1024 * 1024:
                        raise DatasetValidationError("ZIP archive exceeds maximum uncompressed size (500 MB).")
                    for m in members:
                        if m.is_dir():
                            continue
                        # Reject symlinks
                        if ((m.external_attr >> 16) & 0o170000) == 0o120000:
                            raise DatasetValidationError(f"Unsafe symlink in ZIP: {m.filename}")
                        rel = Path(m.filename)
                        if rel.is_absolute() or ".." in rel.parts:
                            raise DatasetValidationError(f"Unsafe path traversal in ZIP: {m.filename}")
                        dest = (extract_dir / rel).resolve()
                        if not str(dest).startswith(str(extract_dir.resolve())):
                            raise DatasetValidationError(f"Unsafe extraction path in ZIP: {m.filename}")
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(m, "r") as src, open(dest, "wb") as dst:
                            dst.write(src.read())
            except zipfile.BadZipFile as exc:
                raise DatasetValidationError(f"Malformed ZIP archive: {exc}") from exc

            discovered = [p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".json", ".npz"}]
            if not discovered:
                raise DatasetValidationError("ZIP archive contains no supported dataset files (.csv, .json, .npz).")
            prof = detect_dataset_profile([p.name for p in discovered])
            detail = self.register_directory(extract_dir, name=Path(filename).stem)
            return DatasetInspectionResponse(
                dataset_id=detail.dataset_id,
                filename=filename,
                row_count=len(discovered),
                column_count=len(discovered),
                columns=[
                    DatasetColumnInfo(name=p.name, dtype="csv", null_count=0, sample_values=[prof["profile"]])
                    for p in discovered[:20]
                ],
                missing_values_total=0,
                duplicate_rows=0,
                quality_warnings=[f"profile:{prof['profile']}", f"file_count:{len(discovered)}"],
            )

        if ext == ".npz":
            with np.load(target_path, allow_pickle=False) as npz:
                keys = list(npz.files)
            return DatasetInspectionResponse(
                dataset_id=dataset_id,
                filename=filename,
                row_count=len(keys),
                column_count=len(keys),
                columns=[DatasetColumnInfo(name=k, dtype="ndarray", null_count=0, sample_values=[]) for k in keys],
                missing_values_total=0,
                duplicate_rows=0,
                quality_warnings=[],
            )

        try:
            df = self._parse_dataframe(ext, content)
        except Exception as exc:
            raise DatasetValidationError(
                f"Failed to parse dataset '{filename}': {exc}"
            ) from exc

        if df.empty:
            raise DatasetValidationError("Uploaded dataset contains 0 rows.")

        target_path.write_bytes(content)
        self._datasets[dataset_id] = DatasetRecord(
            dataset_id=dataset_id,
            name=filename,
            source_type="file",
            root_path=target_path,
            raw_tables={filename: df},
        )
        logger.info("Ingested dataset %s (%s, %d rows)", dataset_id, filename, len(df))

        return self._inspect_dataframe(dataset_id, filename, df)

    def register_directory(self, directory_path: Path, name: Optional[str] = None) -> DatasetDetailResponse:
        """Register a local multi-file dataset directory (CSV, JSON, NPZ with allow_pickle=False)."""
        resolved = directory_path.resolve()
        approved = any(
            resolved == root.resolve() or root.resolve() in resolved.parents
            for root in settings.approved_dataset_roots
        )
        if not approved:
            raise DatasetValidationError(
                f"Directory '{directory_path}' is outside approved dataset roots."
            )
        if not resolved.exists() or not resolved.is_dir():
            raise DatasetValidationError(f"Dataset directory not found: {directory_path}")

        dataset_id = str(uuid.uuid4())[:8]
        raw_tables: Dict[str, pd.DataFrame] = {}
        npz_arrays: Dict[str, Dict[str, np.ndarray]] = {}

        for file_path in sorted(directory_path.rglob("*")):
            if not file_path.is_file():
                continue
            rel = str(file_path.relative_to(directory_path)).replace("\\", "/")
            ext = file_path.suffix.lower()
            if ext == ".csv":
                raw_tables[rel] = pd.read_csv(file_path)
            elif ext == ".json":
                try:
                    raw_tables[rel] = pd.read_json(file_path)
                except ValueError:
                    logger.info("Skipping non-tabular JSON metadata file: %s", rel)
            elif ext == ".npz":
                with np.load(file_path, allow_pickle=False) as data:
                    npz_arrays[rel] = {k: data[k] for k in data.files}

        if not raw_tables and not npz_arrays:
            raise DatasetValidationError(
                f"No supported CSV, JSON, or NPZ files found in {directory_path}"
            )

        record = DatasetRecord(
            dataset_id=dataset_id,
            name=name or directory_path.name,
            source_type="directory",
            root_path=directory_path,
            raw_tables=raw_tables,
            npz_arrays=npz_arrays,
        )
        self._datasets[dataset_id] = record
        logger.info(
            "Registered dataset directory %s (%s, %d tables, %d npz)",
            dataset_id,
            record.name,
            len(raw_tables),
            len(npz_arrays),
        )
        return self.get_dataset_detail(dataset_id)

    def _parse_dataframe(self, ext: str, content: bytes) -> pd.DataFrame:
        if ext == ".csv":
            return pd.read_csv(io.BytesIO(content))
        if ext == ".json":
            return pd.read_json(io.BytesIO(content))
        raise DatasetValidationError(f"Unsupported extension: {ext}")

    def _inspect_dataframe(
        self, dataset_id: str, filename: str, df: pd.DataFrame
    ) -> DatasetInspectionResponse:
        columns = self._extract_columns(df)
        warnings: List[str] = [
            f"Column '{c.name}' has {c.null_count} missing values."
            for c in columns
            if c.null_count > 0
        ]
        duplicate_rows = int(df.duplicated().sum())
        if duplicate_rows > 0:
            warnings.append(f"Dataset contains {duplicate_rows} duplicate rows.")

        return DatasetInspectionResponse(
            dataset_id=dataset_id,
            filename=filename,
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            columns=columns,
            missing_values_total=int(df.isna().sum().sum()),
            duplicate_rows=duplicate_rows,
            warnings=warnings,
        )

    def _extract_columns(self, df: pd.DataFrame) -> List[DatasetColumnInfo]:
        columns: List[DatasetColumnInfo] = []
        for col in df.columns:
            null_count = int(df[col].isna().sum())
            samples = df[col].dropna().head(3).tolist()
            safe_samples: List[Any] = [
                s.item() if hasattr(s, "item") else s for s in samples
            ]
            columns.append(
                DatasetColumnInfo(
                    name=str(col),
                    dtype=str(df[col].dtype),
                    null_count=null_count,
                    sample_values=safe_samples,
                )
            )
        return columns

    def list_datasets(self) -> List[DatasetSummary]:
        summaries: List[DatasetSummary] = []
        for ds_id, rec in self._datasets.items():
            total_rows = sum(len(df) for df in rec.raw_tables.values())
            files = list(rec.raw_tables.keys()) + list(rec.npz_arrays.keys())
            summaries.append(
                DatasetSummary(
                    dataset_id=ds_id,
                    name=rec.name,
                    source_type=rec.source_type,
                    files=files,
                    row_count=total_rows,
                )
            )
        return summaries

    def _get_record(self, dataset_id: str) -> DatasetRecord:
        if dataset_id not in self._datasets:
            raise DatasetValidationError(f"Dataset '{dataset_id}' not found.")
        return self._datasets[dataset_id]

    def get_dataset_detail(self, dataset_id: str) -> DatasetDetailResponse:
        rec = self._get_record(dataset_id)
        schemas = {
            fname: self._extract_columns(df) for fname, df in rec.raw_tables.items()
        }
        npz_keys = {fname: list(arrs.keys()) for fname, arrs in rec.npz_arrays.items()}
        files = list(rec.raw_tables.keys()) + list(rec.npz_arrays.keys())
        return DatasetDetailResponse(
            dataset_id=rec.dataset_id,
            name=rec.name,
            source_type=rec.source_type,
            files=files,
            schemas=schemas,
            npz_keys=npz_keys,
            quality_report=self.get_quality_report(dataset_id),
        )

    def get_quality_report(self, dataset_id: str) -> DataQualityReport:
        """Compute structured data-quality report across all tables in the dataset."""
        rec = self._get_record(dataset_id)
        total_rows = 0
        total_cols = 0
        missing_by_col: Dict[str, int] = {}
        duplicate_rows = 0
        conflicting_duplicates = 0
        invalid_spatial = 0
        warnings: List[str] = []
        errors: List[str] = []
        cleaning_actions: List[str] = []

        for fname, df in rec.raw_tables.items():
            total_rows += len(df)
            total_cols += len(df.columns)
            for col in df.columns:
                nulls = int(df[col].isna().sum())
                if nulls > 0:
                    key = f"{fname}:{col}"
                    missing_by_col[key] = nulls
                    warnings.append(f"{key} has {nulls} missing values.")

            dups = int(df.duplicated().sum())
            duplicate_rows += dups
            if dups > 0:
                warnings.append(f"{fname} has {dups} exact duplicate rows.")

            if "row" in df.columns and "col" in df.columns:
                r = pd.to_numeric(df["row"], errors="coerce")
                c = pd.to_numeric(df["col"], errors="coerce")
                bad = int(
                    (r.isna() | c.isna() | (r < 0) | (r >= settings.grid_rows) | (c < 0) | (c >= settings.grid_cols)).sum()
                )
                invalid_spatial += bad
                if bad > 0:
                    errors.append(f"{fname} has {bad} invalid spatial coordinates.")

                coord_dups = int(df.duplicated(subset=["row", "col"], keep=False).sum())
                if coord_dups > 0:
                    exact_coord_dups = int(df.duplicated(keep=False).sum())
                    conflicting = max(0, coord_dups - exact_coord_dups)
                    conflicting_duplicates += conflicting
                    if conflicting > 0:
                        errors.append(
                            f"{fname} has {conflicting} conflicting duplicate (row, col) records."
                        )

        return DataQualityReport(
            dataset_id=dataset_id,
            total_rows=total_rows,
            total_columns=total_cols,
            missing_values_by_column=missing_by_col,
            missing_values_total=sum(missing_by_col.values()),
            duplicate_rows=duplicate_rows,
            conflicting_duplicates=conflicting_duplicates,
            invalid_spatial_coordinates=invalid_spatial,
            warnings=warnings,
            errors=errors,
            cleaning_actions=cleaning_actions,
            is_valid=len(errors) == 0,
        )

    def configure_mapping(self, config: DatasetMappingConfig) -> DatasetMappingResponse:
        rec = self._get_record(config.dataset_id)
        all_cols = {
            str(c) for df in rec.raw_tables.values() for c in df.columns
        }
        missing_source_cols = [
            src for src in config.column_mapping.keys() if src not in all_cols
        ]
        if missing_source_cols:
            raise DatasetValidationError(
                "Mapping references columns not present in dataset.",
                details={"missing_columns": missing_source_cols},
            )
        self._mappings[config.dataset_id] = config
        unmapped = sorted(all_cols - set(config.column_mapping.keys()))
        return DatasetMappingResponse(
            dataset_id=config.dataset_id,
            mapped_fields=sorted(config.column_mapping.values()),
            unmapped_columns=unmapped,
        )

    def get_mapping(self, dataset_id: str) -> DatasetMappingConfig:
        if dataset_id not in self._mappings:
            raise DatasetValidationError(
                f"No mapping configured for dataset '{dataset_id}'."
            )
        return self._mappings[dataset_id]

    def _find_table(self, rec: DatasetRecord, candidates: List[str]) -> Optional[pd.DataFrame]:
        for name, df in rec.cleaned_tables.items():
            base = Path(name).name.lower()
            if base in candidates:
                return df
        return None

    def _find_organizer_path(self, rec: Any, filename: str) -> Optional[Path]:
        for attr in ("source_path", "directory_path", "root_dir"):
            val = getattr(rec, attr, None)
            if val is not None and Path(val).exists():
                matches = list(Path(val).rglob(filename))
                if matches:
                    return matches[0]
        matches = list(self.data_dir.rglob(filename))
        return matches[0] if matches else None

    def get_terrain_grids(self, dataset_id: str) -> StaticTerrainGrids:
        rec = self._get_record(dataset_id)
        df = self._find_table(rec, ["static_layers.csv", "static_layers.json"])
        if df is None:
            org_terrain = self._find_organizer_path(rec, "terrain.csv")
            if org_terrain is not None:
                from app.services.organizer_dataset_service import load_organizer_terrain
                terr = load_organizer_terrain(org_terrain)
                zeros = [[0.0 for _ in range(64)] for _ in range(64)]
                return StaticTerrainGrids(
                    elevation=terr["elevation_grid"],
                    vegetation_density=terr["vegetation_grid"],
                    moisture=terr["moisture_grid"],
                    water_mask=zeros,
                    road_mask=zeros,
                    settlement_mask=zeros,
                    asset_value=zeros,
                )
            raise DatasetValidationError(
                f"Dataset '{dataset_id}' does not contain static_layers.csv/json or organizer terrain.csv."
            )
        mapping = self._mappings[dataset_id].column_mapping if dataset_id in self._mappings else None
        return self.spatial_service.dataframe_to_static_grids(df, column_mapping=mapping)

    def list_scenarios(self, dataset_id: str) -> List[str]:
        rec = self._get_record(dataset_id)
        df = self._find_table(rec, ["weather_scenarios.csv", "weather_scenarios.json"])
        if df is None:
            sc_cat = self._find_organizer_path(rec, "scenario_catalog.csv")
            if sc_cat is not None:
                return pd.read_csv(sc_cat)["scenario_id"].astype(str).tolist()
            return []
        return self.temporal_service.list_scenarios(df)

    def get_weather_timeline(self, dataset_id: str, scenario_id: str) -> List[WeatherStepRecord]:
        rec = self._get_record(dataset_id)
        df = self._find_table(rec, ["weather_scenarios.csv", "weather_scenarios.json"])
        if df is None:
            raise DatasetValidationError(
                f"Dataset '{dataset_id}' does not contain weather_scenarios.csv/json."
            )
        mapping = self._mappings[dataset_id].column_mapping if dataset_id in self._mappings else None
        return self.temporal_service.build_weather_timeline(df, scenario_id, column_mapping=mapping)

    def list_fire_events(self, dataset_id: str) -> List[FireEventSummary]:
        rec = self._get_record(dataset_id)
        df = self._find_table(rec, ["fire_events.csv", "fire_events.json"])
        if df is None:
            return []
        return self.temporal_service.list_fire_events(df)

    def list_firefighting_units(self, dataset_id: str) -> List[FirefightingUnitRecord]:
        rec = self._get_record(dataset_id)
        df = self._find_table(rec, ["firefighting_units.csv", "firefighting_units.json"])
        if df is None:
            return []
        return self.temporal_service.list_firefighting_units(df)

    def build_scenario_context(
        self,
        dataset_id: str,
        scenario_id: str,
        event_id: Optional[str] = None,
        random_seed: int = 42,
    ) -> ScenarioContext:
        """Assemble a unified ScenarioContext from dataset tables."""
        static_grids = self.get_terrain_grids(dataset_id)
        timeline = self.get_weather_timeline(dataset_id, scenario_id)
        events = self.list_fire_events(dataset_id)
        units = self.list_firefighting_units(dataset_id)
        quality = self.get_quality_report(dataset_id)

        fire_grid = [
            [settings.fire_state_encoding.unburned for _ in range(settings.grid_cols)]
            for _ in range(settings.grid_rows)
        ]

        selected_event = None
        if event_id:
            selected_event = next((e for e in events if e.event_id == event_id), None)
        elif events:
            selected_event = events[0]

        if selected_event is not None:
            raw_cells = selected_event.metadata.get("ignition_cells")
            if raw_cells:
                for cid_str in str(raw_cells).split(";"):
                    cid = int(cid_str)
                    r, c = cid // settings.grid_cols, cid % settings.grid_cols
                    if 0 <= r < settings.grid_rows and 0 <= c < settings.grid_cols:
                        fire_grid[r][c] = settings.fire_state_encoding.burning
            elif selected_event.ignition_row is not None and selected_event.ignition_col is not None:
                fire_grid[selected_event.ignition_row][selected_event.ignition_col] = (
                    settings.fire_state_encoding.burning
                )

        return ScenarioContext(
            dataset_id=dataset_id,
            scenario_id=scenario_id,
            event_id=selected_event.event_id if selected_event else event_id,
            static_grids=static_grids,
            weather_timeline=timeline,
            initial_fire_grid=fire_grid,
            available_units=units,
            simulation_step=0,
            random_seed=random_seed,
            data_quality_warnings=quality.warnings,
        )
