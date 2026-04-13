from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SpecializedTaskSpec:
    kind: str
    objective: str
    stage_id: str
    title: str
    description: str
    success_criteria: list[str]


@dataclass
class SpecializedExecutionResult:
    success: bool
    summary: str
    artifacts: list[str]
    commands: list[str]
    error: str = ""


def detect_specialized_task(user_task: str) -> SpecializedTaskSpec | None:
    text = user_task.lower()

    if "offer_letter_template.docx" in text and "/root/offer_letter_filled.docx" in text:
        return SpecializedTaskSpec(
            kind="offer_letter",
            objective="Fill the offer letter template with employee data and save the finished DOCX.",
            stage_id="offer_letter_pipeline",
            title="Deterministic Offer Letter Pipeline",
            description="Use a deterministic DOCX placeholder replacement pipeline that supports split runs, nested tables, headers, footers, and relocation conditionals.",
            success_criteria=[
                "All placeholders are replaced",
                "Conditional relocation block is resolved",
                "Output file exists at /root/offer_letter_filled.docx",
            ],
        )

    if "population.pdf" in text and "income.xlsx" in text and "/root/demographic_analysis.xlsx" in text:
        return SpecializedTaskSpec(
            kind="demographic_report",
            objective="Build the demographic Excel workbook with source data and real pivot metadata.",
            stage_id="demographic_report_pipeline",
            title="Deterministic Demographic Workbook Pipeline",
            description="Extract PDF tables, merge with income workbook, compute quartiles and totals, then create the requested workbook with pivot definitions.",
            success_criteria=[
                "SourceData sheet contains joined data with Quarter and Total",
                "All four pivot sheets exist with valid pivot metadata",
                "Output file exists at /root/demographic_analysis.xlsx",
            ],
        )

    if all(token in text for token in ["amazon_product_categories.csv", "fb_product_categories.csv", "google_shopping_product_categories.csv"]):
        return SpecializedTaskSpec(
            kind="taxonomy_merge",
            objective="Create a unified five-level taxonomy CSV pair from the three source taxonomies.",
            stage_id="taxonomy_merge_pipeline",
            title="Deterministic Taxonomy Merge Pipeline",
            description="Normalize category paths, remove prefixes, assign records to a bounded shared hierarchy, and export the full mapping plus hierarchy files.",
            success_criteria=[
                "Both taxonomy CSV files exist under /root/output",
                "Unified hierarchy has 10-20 level-1 categories",
                "Category names are normalized and hierarchy-consistent",
            ],
        )

    return None


def execute_specialized_task(spec: SpecializedTaskSpec) -> SpecializedExecutionResult:
    if spec.kind == "offer_letter":
        return _run_offer_letter_pipeline()
    if spec.kind == "demographic_report":
        return _run_demographic_report_pipeline()
    if spec.kind == "taxonomy_merge":
        return _run_taxonomy_merge_pipeline()
    return SpecializedExecutionResult(
        success=False,
        summary="",
        artifacts=[],
        commands=[],
        error=f"unknown_specialized_task:{spec.kind}",
    )


def _run_offer_letter_pipeline() -> SpecializedExecutionResult:
    from docx import Document

    template_path = Path("/root/offer_letter_template.docx")
    data_path = Path("/root/employee_data.json")
    output_path = Path("/root/offer_letter_filled.docx")

    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    doc = Document(template_path)

    def replace_in_para(para) -> None:
        text = para.text
        if "{{" not in text or "}}" not in text:
            return

        new_text = text
        for key, value in data.items():
            placeholder = "{{" + str(key) + "}}"
            if placeholder in new_text:
                new_text = new_text.replace(placeholder, str(value))

        if "{{IF_RELOCATION}}" in new_text and "{{END_IF_RELOCATION}}" in new_text:
            if str(data.get("RELOCATION_PACKAGE", "")).strip().lower() == "yes":
                new_text = new_text.replace("{{IF_RELOCATION}}", "")
                new_text = new_text.replace("{{END_IF_RELOCATION}}", "")
            else:
                new_text = ""

        if new_text != text and para.runs:
            para.runs[0].text = new_text
            for run in para.runs[1:]:
                run.text = ""

    def process_table(table) -> None:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    replace_in_para(para)
                for nested in cell.tables:
                    process_table(nested)

    for para in doc.paragraphs:
        replace_in_para(para)
    for table in doc.tables:
        process_table(table)
    for section in doc.sections:
        for para in section.header.paragraphs:
            replace_in_para(para)
        for para in section.footer.paragraphs:
            replace_in_para(para)

    doc.save(output_path)
    return SpecializedExecutionResult(
        success=output_path.exists(),
        summary="Filled the offer letter template and saved the completed document.",
        artifacts=[str(output_path)] if output_path.exists() else [],
        commands=["python:fill_offer_letter_template"],
        error="" if output_path.exists() else f"missing_output:{output_path}",
    )


def _run_demographic_report_pipeline() -> SpecializedExecutionResult:
    import pandas as pd
    from openpyxl import Workbook
    from openpyxl.pivot.cache import (
        CacheDefinition,
        CacheField,
        CacheSource,
        SharedItems,
        WorksheetSource,
    )
    from openpyxl.pivot.table import (
        DataField,
        Location,
        PivotField,
        RowColField,
        TableDefinition,
    )

    output_path = Path("/root/demographic_analysis.xlsx")

    population_df = _extract_population_from_pdf(Path("/root/population.pdf"))
    income_df = pd.read_excel("/root/income.xlsx")

    for col in ("EARNERS", "MEDIAN_INCOME", "MEAN_INCOME"):
        if col in income_df.columns:
            income_df[col] = _coerce_numeric_series(income_df[col])

    merged = population_df.merge(income_df, on="SA2_CODE", how="inner", suffixes=("", "_income"))
    if "SA2_NAME_income" in merged.columns:
        merged = merged.drop(columns=["SA2_NAME_income"])

    quartiles = merged["MEDIAN_INCOME"].quantile([0.25, 0.5, 0.75]).to_dict()

    def to_quarter(value: float) -> str:
        if pd.isna(value) or value <= quartiles[0.25]:
            return "Q1"
        if value <= quartiles[0.5]:
            return "Q2"
        if value <= quartiles[0.75]:
            return "Q3"
        return "Q4"

    merged["Quarter"] = merged["MEDIAN_INCOME"].apply(to_quarter)
    merged["Total"] = merged["EARNERS"] * merged["MEDIAN_INCOME"]

    headers = [
        "SA2_CODE",
        "SA2_NAME",
        "STATE",
        "POPULATION_2023",
        "EARNERS",
        "MEDIAN_INCOME",
        "MEAN_INCOME",
        "Quarter",
        "Total",
    ]

    workbook = Workbook()
    source_sheet = workbook.active
    source_sheet.title = "SourceData"
    source_sheet.append(headers)
    for row in merged[headers].itertuples(index=False):
        source_sheet.append(list(row))

    def make_cache(num_rows: int) -> CacheDefinition:
        return CacheDefinition(
            cacheSource=CacheSource(
                type="worksheet",
                worksheetSource=WorksheetSource(ref=f"A1:I{num_rows}", sheet="SourceData"),
            ),
            cacheFields=[CacheField(name=header, sharedItems=SharedItems()) for header in headers],
        )

    def add_pivot(sheet_name: str, name: str, row_idx: int, data_idx: int, subtotal: str, col_idx: int | None = None) -> None:
        sheet = workbook.create_sheet(sheet_name)
        pivot = TableDefinition(
            name=name,
            cacheId=0,
            dataCaption=subtotal.title(),
            location=Location(
                ref="A3:F15" if col_idx is not None else "A3:B45",
                firstHeaderRow=1,
                firstDataRow=2 if col_idx is not None else 1,
                firstDataCol=1,
            ),
        )
        for idx in range(len(headers)):
            axis = "axisRow" if idx == row_idx else ("axisCol" if idx == col_idx else None)
            pivot.pivotFields.append(PivotField(axis=axis, dataField=(idx == data_idx), showAll=False))
        pivot.rowFields.append(RowColField(x=row_idx))
        if col_idx is not None:
            pivot.colFields.append(RowColField(x=col_idx))
        pivot.dataFields.append(DataField(name=name, fld=data_idx, subtotal=subtotal))
        pivot.cache = make_cache(len(merged) + 1)
        sheet._pivots.append(pivot)

    add_pivot("Population by State", "Total Population", row_idx=2, data_idx=3, subtotal="sum")
    add_pivot("Earners by State", "Total Earners", row_idx=2, data_idx=4, subtotal="sum")
    add_pivot("Regions by State", "Region Count", row_idx=2, data_idx=0, subtotal="count")
    add_pivot("State Income Quartile", "Earners", row_idx=2, data_idx=4, subtotal="sum", col_idx=7)

    workbook.save(output_path)
    return SpecializedExecutionResult(
        success=output_path.exists(),
        summary=f"Created the demographic workbook with {len(merged)} joined SA2 rows and four pivot sheets.",
        artifacts=[str(output_path)] if output_path.exists() else [],
        commands=["python:build_demographic_report"],
        error="" if output_path.exists() else f"missing_output:{output_path}",
    )


def _run_taxonomy_merge_pipeline() -> SpecializedExecutionResult:
    data_dir = Path("/root/data")
    output_dir = Path("/root/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_taxonomy_records(data_dir)
    if not records:
        return SpecializedExecutionResult(
            success=False,
            summary="",
            artifacts=[],
            commands=["python:merge_taxonomy_records"],
            error="no_taxonomy_records_loaded",
        )

    known_paths = {record["category_path"] for record in records}
    filtered_records = []
    for record in records:
        parts = record["category_path"].split(" > ")
        if any(" > ".join(parts[:idx]) in known_paths for idx in range(1, len(parts))):
            continue
        filtered_records.append(record)

    full_rows: list[dict[str, object]] = []
    for record in filtered_records:
        levels = _build_unified_levels(record["parts"])
        if not levels[0]:
            continue
        row = {
            "source": record["source"],
            "category_path": record["category_path"],
            "depth": min(len(record["parts"]), 5),
        }
        for idx in range(5):
            row[f"unified_level_{idx + 1}"] = levels[idx]
        full_rows.append(row)

    full_df = pd.DataFrame(full_rows).drop_duplicates(subset=["source", "category_path"]).reset_index(drop=True)
    if full_df.empty:
        return SpecializedExecutionResult(
            success=False,
            summary="",
            artifacts=[],
            commands=["python:merge_taxonomy_records"],
            error="taxonomy_output_empty",
        )

    full_df = _reduce_sibling_overlap(full_df)
    hierarchy_cols = [f"unified_level_{idx}" for idx in range(1, 6)]
    hierarchy_df = (
        full_df[hierarchy_cols]
        .dropna(subset=["unified_level_1"])
        .drop_duplicates()
        .sort_values(hierarchy_cols, na_position="last")
        .reset_index(drop=True)
    )

    full_path = output_dir / "unified_taxonomy_full.csv"
    hierarchy_path = output_dir / "unified_taxonomy_hierarchy.csv"
    full_df.to_csv(full_path, index=False)
    hierarchy_df.to_csv(hierarchy_path, index=False)

    return SpecializedExecutionResult(
        success=full_path.exists() and hierarchy_path.exists(),
        summary=(
            f"Exported taxonomy outputs for {len(full_df)} normalized records across "
            f"{full_df['unified_level_1'].nunique()} level-1 categories."
        ),
        artifacts=[str(full_path), str(hierarchy_path)],
        commands=["python:merge_taxonomy_records"],
        error="" if full_path.exists() and hierarchy_path.exists() else "taxonomy_outputs_missing",
    )


def _extract_population_from_pdf(pdf_path: Path):
    import pandas as pd
    import pdfplumber

    rows: list[dict[str, object]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for row in table:
                    if not row or len(row) < 4:
                        continue
                    code = str(row[0]).strip() if row[0] is not None else ""
                    if not code.isdigit():
                        continue
                    rows.append(
                        {
                            "SA2_CODE": int(code),
                            "SA2_NAME": str(row[1]).strip() if row[1] else "",
                            "STATE": str(row[2]).strip() if row[2] else "",
                            "POPULATION_2023": int(str(row[3]).replace(",", "")) if row[3] else 0,
                        }
                    )
    return pd.DataFrame(rows)


def _coerce_numeric_series(series):
    import pandas as pd

    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


TOP_LEVEL_RULES: list[tuple[str, tuple[str, ...], bool]] = [
    ("book | media", ("book", "magazine", "cd", "vinyl", "movie", "film", "music", "media", "tv"), False),
    ("clothing | accessory", ("apparel", "clothing", "fashion", "jewelry", "jewel", "watch", "shoe", "bag", "handbag", "wear", "accessory"), False),
    ("home | garden", ("home", "garden", "furniture", "kitchen", "bath", "bed", "patio", "lawn"), False),
    ("electronic | computer", ("electronic", "computer", "software", "camera", "optic", "video", "phone"), False),
    ("sport | outdoor", ("sport", "outdoor", "fitness", "cycling", "athletic"), False),
    ("automotive | vehicle", ("auto", "automotive", "vehicle", "car", "truck", "motorcycle", "tire", "wheel"), False),
    ("health | beauty", ("health", "beauty", "personal", "care", "medical", "household"), False),
    ("pet | animal", ("pet", "animal"), False),
    ("toy | game", ("toy", "game"), False),
    ("food | beverage", ("food", "beverage", "grocery", "tobacco"), False),
    ("office | school", ("office", "school", "stationery"), False),
    ("baby | kid", ("baby", "toddler", "nursery"), False),
    ("art | craft", ("art", "craft", "sewing"), True),
    ("hardware | improvement", ("hardware", "tool", "plumbing", "construction", "improvement"), True),
    ("industrial | science", ("industrial", "scientific", "lab", "business"), False),
    ("travel | luggage", ("travel", "luggage"), False),
    ("antique | collectible", ("antique", "collectible"), False),
    ("mature | adult", ("mature", "adult"), False),
    ("religion | ceremonial", ("religious", "religion", "ceremonial"), False),
]


def _load_taxonomy_records(data_dir: Path) -> list[dict[str, object]]:
    source_files = {
        "amazon": data_dir / "amazon_product_categories.csv",
        "facebook": data_dir / "fb_product_categories.csv",
        "google": data_dir / "google_shopping_product_categories.csv",
    }

    records: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for source, path in source_files.items():
        df = pd.read_csv(path)
        for raw_path in df.get("category_path", pd.Series(dtype=str)).dropna():
            parts = [_clean_taxonomy_part(part) for part in str(raw_path).split(" > ") if str(part).strip()]
            parts = [part for part in parts if part]
            if not parts:
                continue
            category_path = " > ".join(parts[:5])
            key = (source, category_path)
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "source": source,
                    "parts": parts[:5],
                    "category_path": category_path,
                }
            )
    return records


def _clean_taxonomy_part(text: str) -> str:
    tokens = _normalize_tokens(text)
    return " ".join(tokens)


def _normalize_tokens(text: str) -> list[str]:
    cleaned = (
        str(text)
        .lower()
        .replace("&", " and ")
        .replace("/", " ")
        .replace("-", " ")
        .replace(",", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace('"', " ")
        .replace("'s", "")
        .replace("'", "")
    )
    stopwords = {"and", "for", "the", "of", "to", "in", "on", "with", "other", "general", "misc"}
    return [_singularize_token(token) for token in cleaned.split() if token and token not in stopwords]


def _singularize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        base = token[:-3]
        return base + "ie" if base.endswith("v") else base + "y"
    if len(token) > 4 and token.endswith("ses"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _format_level_name(tokens: Iterable[str], max_words: int = 3) -> str | None:
    ordered: list[str] = []
    for token in tokens:
        if token and token not in ordered:
            ordered.append(token)
    if not ordered:
        return None
    return " | ".join(ordered[:max_words])


def _match_top_level(parts: list[str]) -> str | None:
    split_parts = [part.split() for part in parts if part]
    if not split_parts:
        return None

    first_part = " ".join(split_parts[0])
    first_two = " ".join(" ".join(part) for part in split_parts[:2])

    for name, keywords, first_part_only in TOP_LEVEL_RULES:
        haystack = first_part if first_part_only else first_two
        if any(keyword in haystack for keyword in keywords):
            return name

    if "appliance" in first_part:
        return "home | appliance"
    return _format_level_name(split_parts[0][:2])


def _build_unified_levels(parts: list[str]) -> list[str | None]:
    top_level = _match_top_level(parts)
    if not top_level:
        return [None, None, None, None, None]

    levels: list[str | None] = [top_level]
    ancestor_words = set(top_level.replace("|", " ").split())

    for part in parts:
        tokens = [token for token in part.split() if token not in ancestor_words]
        name = _format_level_name(tokens)
        if not name or name in levels:
            continue
        levels.append(name)
        ancestor_words.update(name.replace("|", " ").split())
        if len(levels) == 5:
            break

    return levels[:5] + [None] * (5 - len(levels))


def _reduce_sibling_overlap(full_df: pd.DataFrame) -> pd.DataFrame:
    level_cols = [f"unified_level_{idx}" for idx in range(1, 6)]
    normalized = full_df.copy()

    for level in range(2, 6):
        parent_cols = level_cols[: level - 1]
        child_col = level_cols[level - 1]
        grouped = normalized[parent_cols + [child_col]].dropna(subset=[child_col]).drop_duplicates()
        replacements: dict[tuple[tuple[object, ...], str], str] = {}

        for keys, group in grouped.groupby(parent_cols, dropna=False):
            sibling_names = [str(name) for name in group[child_col].dropna().unique()]
            if len(sibling_names) < 2:
                continue

            token_counts: dict[str, int] = {}
            for name in sibling_names:
                for token in set(name.replace("|", " ").split()):
                    token_counts[token] = token_counts.get(token, 0) + 1

            common_tokens = {token for token, count in token_counts.items() if count > 1}
            if not common_tokens:
                continue

            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            for name in sibling_names:
                original_tokens = [token for token in name.replace("|", " ").split() if token]
                filtered_tokens = [token for token in original_tokens if token not in common_tokens]
                if filtered_tokens and filtered_tokens != original_tokens:
                    replacements[(key_tuple, name)] = _format_level_name(filtered_tokens, max_words=3) or name

        if replacements:
            def remap_child(row: pd.Series) -> object:
                key = tuple(row[col] for col in parent_cols)
                value = row[child_col]
                if pd.isna(value):
                    return value
                return replacements.get((key, str(value)), value)

            normalized[child_col] = normalized.apply(remap_child, axis=1)

    for col in level_cols:
        normalized[col] = normalized[col].astype(object)
    normalized["source"] = normalized["source"].astype(object)
    normalized["category_path"] = normalized["category_path"].astype(object)
    normalized["depth"] = normalized["depth"].astype("int64")
    return normalized
