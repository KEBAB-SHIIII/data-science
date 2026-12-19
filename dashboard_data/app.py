from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILES = (
    "absensi_gabungan.csv",
    "absensi_clean.csv",
    "fs_makasih.csv",
    "fs_pertumbuhan_murid_bulanan.csv",
)
DATA_FOLDER_NAMES = ("Data", "Data - Copy", "data")


def resolve_project_data() -> tuple[Path, Path]:
    app_dir = Path(__file__).resolve().parent
    ancestor_dirs = [app_dir, *app_dir.parents]
    folder_candidates = [
        directory / folder_name
        for directory in ancestor_dirs
        for folder_name in DATA_FOLDER_NAMES
        if (directory / folder_name).is_dir()
    ]
    for candidate in folder_candidates:
        if all((candidate / filename).is_file() for filename in DATA_FILES):
            return candidate.parent, candidate
    if folder_candidates:
        # Keep a partial folder as the diagnostic target so missing files are named accurately.
        return folder_candidates[0].parent, folder_candidates[0]
    project_dir = app_dir.parent if app_dir.name.casefold() == "dashboard" else app_dir
    return project_dir, project_dir / "Data"


PROJECT_DIR, DATA_DIR = resolve_project_data()
RAW_PATH = DATA_DIR / "absensi_gabungan.csv"
CLEAN_PATH = DATA_DIR / "absensi_clean.csv"
FS_PATH = DATA_DIR / "fs_makasih.csv"
GROWTH_PATH = DATA_DIR / "fs_pertumbuhan_murid_bulanan.csv"
NOTES_PATH = DATA_DIR / "catatan_pertemuan_labeled.csv"
NOTE_COLUMNS = {"id_catatan", "id_murid", "id_tutor", "tanggal", "sentimen"}
MONTH_NAMES_ID = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]
KNOWN_PARTIAL_MONTHS = {"2026-10"}  # October 2026 source ends on day 21.
# Okabe-Ito inspired palette for clearer color-vision-deficiency contrast.
COLORS = {
    "gross": "#D55E00", "admin": "#0072B2", "net": "#009E73",
    "purple": "#CC79A7", "blue": "#0072B2", "green": "#009E73",
    "orange": "#E69F00", "pink": "#CC79A7", "teal": "#56B4E9",
}
CATEGORICAL_COLORS = ["#E69F00", "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


@st.cache_data(show_spinner=False)
def load_csv(path_text: str, modified_at: float) -> pd.DataFrame:
    path = Path(path_text)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def format_int(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{int(value):,}".replace(",", ".")


def format_rupiah(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    return "Rp " + f"{float(value):,.0f}".replace(",", ".")


def format_month(period_text: str) -> str:
    year_text, month_text = str(period_text).split("-")
    return f"{MONTH_NAMES_ID[int(month_text) - 1]} {year_text}"


def show_insight(text: str, success: bool = False) -> None:
    class_name = "success-note" if success else "note"
    st.markdown(
        f'<div class="{class_name}"><b>Insight:</b> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def normalized_text(values: pd.Series) -> pd.Series:
    return (
        values.astype("string").fillna("").str.casefold().str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def education_band(value: object) -> str:
    text = str(value).strip().casefold()
    if text in {"paud", "belum sekolah", "tk a", "tk b", "tk"}:
        return "PAUD–TK"
    match = re.search(r"(\d{1,2})", text)
    if not match:
        return "Lainnya"
    grade = int(match.group(1))
    if 1 <= grade <= 3:
        return "SD 1–3"
    if 4 <= grade <= 6:
        return "SD 4–6"
    if 7 <= grade <= 9:
        return "SMP"
    if 10 <= grade <= 12:
        return "SMA"
    return "Lainnya"


def parse_subject_names(value: object) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [value.strip()]
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [str(parsed).strip()] if str(parsed).strip() else []


def show_chart(fig: go.Figure) -> None:
    # Streamlit handles the active theme in the browser, including live changes.
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True, theme="streamlit",
                    config={"displayModeBar": False})


NAVIGATION = {
    "Ikhtisar": [
        ("dataset", "Informasi dataset"),
        ("periode", "Periode & ringkasan"),
    ],
    "Analisis": [
        ("honor", "Honor & jenjang"),
        ("aktivitas", "Tutor & pendaftaran"),
        ("pertumbuhan", "Pertumbuhan murid"),
        ("sentimen", "Sentimen pertemuan"),
        ("kelas", "Kelas & mata pelajaran"),
    ],
    "Pemodelan": [
        ("regresi", "Regresi durasi"),
        ("forecast", "Forecast sesi"),
        ("cluster", "Clustering tutor"),
        ("profil", "Profil dataset"),
    ],
}


def sidebar_navigation() -> None:
    sections = []
    for group, links in NAVIGATION.items():
        sections.append(f'<div class="nav-group">{group}</div>')
        for anchor, label in links:
            sections.append(f'<a href="#{anchor}" target="_self">{html.escape(label)}</a>')
    st.sidebar.markdown(
        '<div class="brand">Bimbel Mumtaz</div>'
        '<nav class="mum-nav" aria-label="Navigasi analisis">'
        + "".join(sections) + "</nav>", unsafe_allow_html=True,
    )


def section(anchor: str, title: str) -> None:
    st.markdown(
        f'<div id="{anchor}" class="section-title" role="heading" aria-level="2">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def load_uploaded_tables(uploaded_files: list[object]) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    aliases = {
        NOTES_PATH.name: (NOTES_PATH.name, "catatan_pertemuan.csv"),
        "absensi_gabungan.csv": ("absensi_gabungan.csv", "absensi_raw.csv", "raw.csv"),
        "absensi_clean.csv": ("absensi_clean.csv", "clean.csv"),
        "fs_makasih.csv": ("fs_makasih.csv", "fs_babi.csv", "fs.csv"),
        "fs_pertumbuhan_murid_bulanan.csv": ("fs_pertumbuhan_murid_bulanan.csv", "pertumbuhan_murid.csv"),
    }
    required_columns = {
        NOTES_PATH.name: NOTE_COLUMNS,
        "absensi_gabungan.csv": {
            "id", "submitted_at", "nama_tutor", "tutor_id", "nama_murid", "student_id",
            "kelas", "asal_sekolah", "sumber_pendaftaran", "mata_pelajaran", "subject_id",
            "tanggal_les", "durasi_les",
        },
        "absensi_clean.csv": {
            "id", "tutor_id", "nama_tutor", "student_id", "nama_murid", "asal_sekolah",
            "sumber_pendaftaran", "nama_mata_pelajaran", "lesson_date", "start_time",
            "day_of_week", "duration_minutes", "duration_normalized", "duration_hours",
            "education_level", "subject_count", "gross_pay_idr", "admin_fee_idr", "net_pay_idr",
        },
        "fs_makasih.csv": set(),
        "fs_pertumbuhan_murid_bulanan.csv": {
            "bulan_les", "jumlah_sesi_tercatat", "jumlah_murid_aktif_bulanan",
            "pertumbuhan_murid_vs_bulan_lalu", "status_data",
        },
    }
    lookup = {alias.casefold(): canonical for canonical, names in aliases.items() for alias in names}
    frames: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for uploaded in uploaded_files:
        original_name = str(getattr(uploaded, "name", ""))
        canonical = lookup.get(Path(original_name).name.casefold())
        if canonical is None:
            unknown.append(original_name or "file tanpa nama")
            continue
        if canonical in seen:
            errors.append(f"Unggah satu file saja untuk {canonical}.")
            continue
        seen.add(canonical)
        try:
            uploaded.seek(0)
            frame = pd.read_csv(uploaded, encoding="utf-8-sig", low_memory=False)
        except Exception as exc:
            errors.append(f"{original_name}: CSV tidak bisa dibaca ({exc}).")
            continue
        missing = sorted(required_columns[canonical] - set(frame.columns))
        if missing:
            errors.append(f"{original_name}: kolom wajib tidak ada: {', '.join(missing)}.")
        elif frame.empty:
            errors.append(f"{original_name}: file tidak berisi baris data.")
        else:
            frames[canonical] = frame
    return frames, errors, unknown


def add_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding: 4.6rem 3.4vw 3rem; max-width: 1440px}
        .hero-title, .brand {font-weight: 800; letter-spacing: -.035em; line-height: 1.24}
        .hero-title {font-size: clamp(1.7rem, 3vw, 2.5rem); margin: 0 0 .25rem}
        .hero-subtitle, .section-subtitle {font-size: .95rem; line-height: 1.55; opacity: .88}
        .brand {font-size: 1.4rem; padding-left: .6rem; border-left: 4px solid #008782}
        .mum-nav .nav-group {
            font-size: .72rem; font-weight: 750; letter-spacing: .11em;
            text-transform: uppercase; margin: 1.2rem .65rem .32rem; opacity: .82;
        }
        .mum-nav a[href] {
            display: block; color: inherit; text-decoration: none; font-weight: 520;
            padding: .4rem .65rem; border-radius: .45rem; font-size: .94rem;
        }
        .mum-nav a:hover, .mum-nav a:focus-visible {background: rgba(0,133,160,.14); text-decoration: underline}
        .mum-nav a:focus-visible {outline: 2px solid currentColor}
        .section-title {
            padding: 0 0 0 .72rem; margin: 1.8rem 0 .35rem; line-height: 1.3;
            font-size: 1.32rem; font-weight: 750; border-left: 4px solid #008782;
            scroll-margin-top: 5rem;
        }
        .note, .success-note {
            background: rgba(0,128,152,.08); border-left: 3px solid #008782;
            border-radius: .55rem; padding: .85rem 1rem; line-height: 1.55;
            font-size: .93rem; margin: .35rem 0 .8rem;
        }
        [data-testid="stMetric"] {
            background: rgba(72,130,170,.075); border: 1px solid rgba(95,136,164,.26);
            border-radius: 14px; padding: .9rem 1rem; min-height: 106px;
        }
        [data-testid="stMetricValue"] div {
            font-size: clamp(1.18rem,1.95vw,1.85rem); font-weight: 750;
            white-space: normal; overflow-wrap: anywhere; line-height: 1.3;
        }
        .period-pill {padding: .52rem .8rem; background: rgba(0,133,160,.1);
                      margin-top: 1.7rem; border-radius: .5rem; font-weight: 600}
        @media(max-width: 700px) {
            .block-container {padding-inline: 1rem}
            .period-pill {margin-top: 0}
        }
        </style>
        """, unsafe_allow_html=True,
    )


SOURCE_CLOCK_RE = r"(?:\d{3,4}|\d{1,2}\s*[:.,]\s*\d{2}|\d{1,2}\s+\d{2})"
SOURCE_RANGE_RE = re.compile(rf"^\s*({SOURCE_CLOCK_RE})\s*(?:-|\u2013|\u2014|s/d|sd|sampai|')\s*({SOURCE_CLOCK_RE})\s*[\"'.,;/ ]*\s*$", re.I)
SOURCE_HOUR_RE = re.compile(r"^\s*(\d{1,2})\s*-\s*(\d{1,2})\s*[\"' ]*\s*$")
SOURCE_ADJACENT_RE = re.compile(r"^\s*(\d{1,2}[:.]\d{2})(\d{1,2}[:.]\d{2})\s*$")
SOURCE_SPACE_RE = re.compile(r"^\s*(\d{1,2}[:.]\d{2})\s+(\d{1,2}[:.]\d{2})\s*$")
SOURCE_COLON_RE = re.compile(r"^\s*(\d{1,2}[:.]\d{2})[:.](\d{1,2}[:.]\d{2})\s*$")
SOURCE_SPLIT_RE = re.compile(r"\s*(?:,?\s*lanjut\b|\bdan\b|;|&|[,/](?=\s*\d{1,2}\s*[:.]\s*\d{2}\s*-))\s*", re.I)


def _source_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _source_clock(value: object) -> int | None:
    text = _source_text(value).replace(",", ".")
    if re.fullmatch(r"\d{3,4}", text):
        text = text[:-2] + ":" + text[-2:]
    match = re.fullmatch(r"(\d{1,2})\s*[:.]\s*(\d{2})", text)
    if not match:
        match = re.fullmatch(r"(\d{1,2})\s+(\d{2})", text)
    if not match:
        return None
    hour, minute = map(int, match.groups())
    return hour * 60 + minute if hour <= 23 and minute <= 59 else None


def _parse_source_interval(text: str) -> tuple[int | None, int | None, str]:
    value = _source_text(text)
    match = SOURCE_RANGE_RE.fullmatch(value)
    if not match:
        for pattern in (SOURCE_ADJACENT_RE, SOURCE_SPACE_RE, SOURCE_COLON_RE):
            match = pattern.fullmatch(value)
            if match:
                break
    if match:
        start, end = _source_clock(match.group(1)), _source_clock(match.group(2))
    else:
        match = SOURCE_HOUR_RE.fullmatch(value)
        if not match:
            return None, None, "unparsed_duration"
        start, end = int(match.group(1)) * 60, int(match.group(2)) * 60
    if start is None or end is None:
        return None, None, "invalid_clock"
    if end <= start:
        return None, None, "reversed_or_zero_range"
    return start, end, "parsed"


def parse_source_duration(value: object) -> tuple[str | None, float, str, str]:
    text = re.sub(r"\s*wib\s*$", "", _source_text(value), flags=re.I).strip()
    if not text:
        return None, np.nan, "", "missing_duration"
    intervals = []
    for part in SOURCE_SPLIT_RE.split(text):
        start, end, status = _parse_source_interval(part)
        if status != "parsed":
            return None, np.nan, "", status
        intervals.append((start, end))
    intervals.sort()
    merged: list[list[int]] = []
    for start, end in intervals:
        if not merged or start >= merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    total = sum(end - start for start, end in merged)
    first = min(start for start, _ in merged)
    normalized = ";".join(
        f"{a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for a, b in merged
    )
    return f"{first // 60:02d}:{first % 60:02d}", float(total), normalized, "parsed"


def parse_source_lesson_date(value: object) -> pd.Timestamp:
    text = _source_text(value)
    iso = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", text)
    if iso:
        year, month, day = map(int, iso.groups())
    else:
        local = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", text)
        if not local:
            return pd.NaT
        first, second, year = map(int, local.groups())
        if year < 2000:
            return pd.NaT
        if first > 12 and second <= 12:
            day, month = first, second
        elif second > 12 and first <= 12:
            month, day = first, second
        else:
            return pd.NaT
    if year < 2000:
        return pd.NaT
    try:
        return pd.Timestamp(year=year, month=month, day=day)
    except ValueError:
        return pd.NaT


def _canonical_subject_ids(value: object, fallback: object = None) -> tuple[str, ...]:
    text = _source_text(value)
    if text:
        try:
            parsed = json.loads(text)
            values = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            values = [text]
    else:
        values = parse_subject_names(_source_text(fallback)) if fallback is not None else []
    keys = [re.sub(r"[^0-9a-f]", "", str(item).casefold()) or str(item).casefold().strip()
            for item in values]
    return tuple(sorted(key for key in keys if key))


def _compact_identifier(value: object) -> str:
    return re.sub(r"[^0-9a-f]", "", _source_text(value).casefold())


@st.cache_data(show_spinner=False)
def prepare_attendance_sessions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    source = raw.copy().reset_index(drop=True)
    source["_source_order"] = np.arange(len(source), dtype=int)
    source["lesson_date"] = source["tanggal_les"].map(parse_source_lesson_date)
    parsed = source["durasi_les"].map(parse_source_duration)
    source["start_time"] = parsed.map(lambda item: item[0])
    source["duration_minutes"] = parsed.map(lambda item: item[1])
    source["duration_normalized"] = parsed.map(lambda item: item[2])
    source["duration_parse_status"] = parsed.map(lambda item: item[3])
    source["subject_count"] = source.apply(
        lambda row: len(_canonical_subject_ids(row.get("subject_id"), row.get("mata_pelajaran"))), axis=1
    )
    source["education_level"] = source["kelas"].map(_source_text)
    source["nama_tutor"] = source["nama_tutor"].map(_source_text)
    source["sumber_pendaftaran"] = source["sumber_pendaftaran"].map(_source_text)
    source["month"] = source["lesson_date"].dt.month
    weekdays = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    source["day_of_week"] = source["lesson_date"].map(
        lambda d: weekdays[d.weekday()] if pd.notna(d) else None
    )
    source["_subject_key"] = source.apply(
        lambda row: _canonical_subject_ids(row.get("subject_id"), row.get("mata_pelajaran")), axis=1
    )
    source["_student_key"] = source["student_id"].map(_compact_identifier)
    source["_tutor_key"] = source["tutor_id"].map(_compact_identifier)
    source["_submitted_order"] = pd.to_datetime(source["submitted_at"], errors="coerce", utc=True)
    source["_session_key"] = source.apply(
        lambda row: (
            "session", row["_tutor_key"], row["_student_key"], row["_subject_key"],
            row["lesson_date"].strftime("%Y-%m-%d"), row["start_time"], int(row["duration_minutes"])
        ) if (
            row["_tutor_key"] and row["_student_key"] and pd.notna(row["lesson_date"])
            and pd.notna(row["duration_minutes"]) and row["start_time"]
        ) else ("row", _compact_identifier(row.get("id")) or str(row["_source_order"])),
        axis=1,
    )
    valid_date = source["lesson_date"].notna()
    valid_duration = source["duration_minutes"].notna() & source["duration_minutes"].gt(0)
    valid = source.loc[valid_date & valid_duration].copy().sort_values(
        ["_submitted_order", "_source_order"], kind="stable", na_position="last"
    )
    valid["duplicate_candidate"] = valid.duplicated("_session_key", keep="first")
    duplicates = int(valid["duplicate_candidate"].sum())
    sessions = valid.loc[~valid["duplicate_candidate"]].copy().reset_index(drop=True)
    audit = {
        "source_rows": int(len(source)),
        "invalid_date_rows": int((~valid_date).sum()),
        "invalid_interval_rows": int((~valid_duration).sum()),
        "valid_interval_date_rows": int(len(valid)),
        "duplicate_candidate_rows": duplicates,
        "sessions_after_dedup": int(len(sessions)),
        "shorter_than_60_rows": int(sessions["duration_minutes"].lt(60).sum()),
        "missing_student_id_rows": int(sessions["student_id"].isna().sum()),
    }
    return sessions, audit


def exact_duration_minutes(value: object) -> float:
    if not isinstance(value, str) or not value.strip():
        return np.nan
    total = 0
    for part in value.split(";"):
        match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})\s*", part)
        if not match:
            return np.nan
        sh, sm, eh, em = map(int, match.groups())
        start, end = sh * 60 + sm, eh * 60 + em
        if end <= start:
            return np.nan
        total += end - start
    return float(total)

@st.cache_data(show_spinner=False)
def build_regression(
    attendance: pd.DataFrame,
    clean_reference: pd.DataFrame,
) -> dict[str, object] | None:
    frame = attendance.copy().sort_values(["lesson_date", "id"]).reset_index(drop=True)
    numeric_features = ["month", "subject_count"]
    categorical_features = ["nama_tutor", "education_level", "sumber_pendaftaran", "day_of_week"]
    feature_columns = numeric_features + categorical_features
    target_column = "duration_minutes"
    usable = frame.dropna(subset=feature_columns + [target_column, "lesson_date"]).copy()
    if len(usable) < 100:
        return None

    # Keep the original chronological holdout boundary; only correct the modeling population.
    split_date = pd.Timestamp("2026-07-06")
    train = usable.loc[usable["lesson_date"] < split_date].copy()
    test = usable.loc[usable["lesson_date"] >= split_date].copy()
    if len(train) < 50 or len(test) < 20:
        return None
    train_dates = pd.Index(train["lesson_date"].drop_duplicates().sort_values())
    if len(train_dates) < 5:
        return None
    validation_date = train_dates[min(int(len(train_dates) * 0.8), len(train_dates) - 1)]
    inner_train = train.loc[train["lesson_date"] < validation_date].copy()
    validation = train.loc[train["lesson_date"] >= validation_date].copy()
    if len(inner_train) < 30 or validation.empty:
        return None

    def make_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), numeric_features),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ],
            sparse_threshold=0.0,
        )

    def candidate_specs() -> list[tuple[str, object]]:
        return [
            ("Ridge alpha=1", Ridge(alpha=1.0)),
            ("Ridge alpha=10", Ridge(alpha=10.0)),
            ("Ridge alpha=50", Ridge(alpha=50.0)),
            ("Extra Trees leaf=3", ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=3, max_features=0.8,
                random_state=42, n_jobs=1,
            )),
            ("Extra Trees leaf=5", ExtraTreesRegressor(
                n_estimators=100, min_samples_leaf=5, max_features=0.8,
                random_state=42, n_jobs=1,
            )),
            ("Boosting absolute-error leaf=10", HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=120, max_leaf_nodes=7,
                min_samples_leaf=10, l2_regularization=1.0, random_state=42,
            )),
            ("Boosting absolute-error leaf=20", HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=120, max_leaf_nodes=15,
                min_samples_leaf=20, l2_regularization=2.0, random_state=42,
            )),
            ("Boosting squared-error leaf=10", HistGradientBoostingRegressor(
                loss="squared_error", max_iter=120, learning_rate=0.05,
                max_leaf_nodes=7, min_samples_leaf=10, l2_regularization=1.0,
                random_state=42,
            )),
            ("Boosting squared-error leaf=20", HistGradientBoostingRegressor(
                loss="squared_error", max_iter=120, learning_rate=0.05,
                max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0,
                random_state=42,
            )),
        ]

    validation_actual = validation[target_column].astype(float).to_numpy()
    validation_baseline = DummyRegressor(strategy="median")
    validation_baseline.fit(np.zeros((len(inner_train), 1)), inner_train[target_column].astype(float))
    validation_predictions: dict[str, np.ndarray] = {
        "Baseline median": validation_baseline.predict(np.zeros((len(validation), 1)))
    }
    validation_models: dict[str, Pipeline] = {}
    for name, estimator in candidate_specs():
        model = Pipeline([("preprocess", make_preprocessor()), ("regression", estimator)])
        model.fit(inner_train[feature_columns], inner_train[target_column])
        validation_models[name] = model
        validation_predictions[name] = model.predict(validation[feature_columns])

    validation_scores = pd.DataFrame([
        {
            "Model": name,
            "MAE validation (menit)": float(mean_absolute_error(validation_actual, pred)),
        }
        for name, pred in validation_predictions.items()
    ]).sort_values("MAE validation (menit)", kind="stable").reset_index(drop=True)
    selected_model = min(
        validation_predictions,
        key=lambda name: (
            mean_absolute_error(validation_actual, validation_predictions[name]),
            name != "Baseline median",
        ),
    )

    actual = test[target_column].astype(float).to_numpy()
    baseline = DummyRegressor(strategy="median")
    baseline.fit(np.zeros((len(train), 1)), train[target_column].astype(float))
    predictions: dict[str, np.ndarray] = {
        "Baseline median": baseline.predict(np.zeros((len(test), 1)))
    }
    validation_mae = validation_scores.set_index("Model")["MAE validation (menit)"].to_dict()
    score_rows = [{
        "Model": "Baseline median",
        "MAE validation (menit)": float(validation_mae["Baseline median"]),
        "MAE test (menit)": float(mean_absolute_error(actual, predictions["Baseline median"])),
        "RMSE test (menit)": float(np.sqrt(mean_squared_error(actual, predictions["Baseline median"]))),
        "R2 test": float(r2_score(actual, predictions["Baseline median"])),
    }]
    for name, estimator in candidate_specs():
        model = Pipeline([("preprocess", make_preprocessor()), ("regression", estimator)])
        model.fit(train[feature_columns], train[target_column])
        predictions[name] = model.predict(test[feature_columns])
        score_rows.append({
            "Model": name,
            "MAE validation (menit)": float(validation_mae[name]),
            "MAE test (menit)": float(mean_absolute_error(actual, predictions[name])),
            "RMSE test (menit)": float(np.sqrt(mean_squared_error(actual, predictions[name]))),
            "R2 test": float(r2_score(actual, predictions[name])),
        })
    model_scores = pd.DataFrame(score_rows).sort_values(
        "MAE validation (menit)", kind="stable"
    ).reset_index(drop=True)

    baseline_prediction = predictions["Baseline median"]
    baseline_value = float(baseline_prediction[0])
    diagnostics = pd.DataFrame([
        {
            "Model": name,
            "Jumlah nilai prediksi unik": int(len(np.unique(np.round(pred, 8)))),
            "Simpangan baku prediksi": float(np.std(pred)),
            "Prediksi minimum": float(np.min(pred)),
            "Prediksi maksimum": float(np.max(pred)),
            "Identik dengan baseline": bool(np.allclose(pred, baseline_prediction)),
        }
        for name, pred in predictions.items()
    ])

    groups = [
        ("Tepat 60 menit", np.isclose(actual, 60)),
        ("Non-60 menit", ~np.isclose(actual, 60)),
        ("Di bawah 60 menit", actual < 60),
        ("61-89 menit", (actual > 60) & (actual < 90)),
        ("90 menit ke atas", actual >= 90),
        ("120 menit ke atas", actual >= 120),
    ]
    group_rows = []
    for name, pred in predictions.items():
        residual = actual - pred
        for group_name, mask in groups:
            if mask.any():
                group_rows.append({
                    "Model": name,
                    "Kelompok target": group_name,
                    "Jumlah sesi": int(mask.sum()),
                    "MAE (menit)": float(mean_absolute_error(actual[mask], pred[mask])),
                    "Rata-rata residual (menit)": float(np.mean(residual[mask])),
                })
    group_scores = pd.DataFrame(group_rows)

    importance_rows = []
    importance_families = ["Ridge", "Extra Trees", "Boosting squared-error"]
    for family in importance_families:
        family_models = [name for name in validation_models if name.startswith(family)]
        if not family_models:
            continue
        name = min(family_models, key=lambda model_name: validation_mae[model_name])
        importance = permutation_importance(
            validation_models[name], validation[feature_columns], validation_actual,
            scoring="neg_mean_absolute_error", n_repeats=5, random_state=42, n_jobs=1,
        )
        for feature, mean_value, std_value in zip(
            feature_columns, importance.importances_mean, importance.importances_std
        ):
            importance_rows.append({
                "Model": name,
                "Fitur": feature,
                "Kenaikan MAE jika diacak (menit)": float(mean_value),
                "Simpangan baku": float(std_value),
            })
    feature_importance = pd.DataFrame(importance_rows).sort_values(
        ["Model", "Kenaikan MAE jika diacak (menit)"],
        ascending=[True, False], kind="stable",
    ).reset_index(drop=True)

    ref = clean_reference[["id", "duration_minutes"]].copy()
    ref["id_key"] = ref["id"].astype("string").fillna("").str.replace("-", "", regex=False).str.lower()
    ref["duration_minutes"] = pd.to_numeric(ref["duration_minutes"], errors="coerce")
    ref = ref.drop_duplicates("id_key").set_index("id_key")["duration_minutes"]
    frame["id_key"] = frame["id"].astype("string").fillna("").str.replace("-", "", regex=False).str.lower()
    known = frame["id_key"].map(ref)
    comparable = known.notna()
    target_match_rate = (
        float(np.isclose(frame.loc[comparable, target_column].astype(float), known.loc[comparable].astype(float)).mean())
        if comparable.any() else np.nan
    )

    feature_dictionary = pd.DataFrame([
        {"Fitur": "nama_tutor", "Alasan": "Identitas tutor yang ditetapkan sebelum sesi."},
        {"Fitur": "education_level", "Alasan": "Kelas murid dari catatan sesi; tidak memakai hasil durasi."},
        {"Fitur": "sumber_pendaftaran", "Alasan": "Kanal pendaftaran yang tersedia sebelum sesi."},
        {"Fitur": "subject_count", "Alasan": "Jumlah mata pelajaran yang ditetapkan pada sesi."},
        {"Fitur": "month", "Alasan": "Bulan tanggal sesi; diasumsikan berasal dari jadwal."},
        {"Fitur": "day_of_week", "Alasan": "Hari tanggal sesi; diasumsikan berasal dari jadwal."},
    ])
    test_output = test[["lesson_date", target_column]].rename(
        columns={"lesson_date": "Tanggal sesi", target_column: "Durasi aktual (menit)"}
    ).reset_index(drop=True)
    for name, pred in predictions.items():
        test_output[name] = pred

    return {
        "model_scores": model_scores,
        "validation_scores": validation_scores,
        "validation_predictions": validation_predictions,
        "selected_model": selected_model,
        "predictions": test_output,
        "prediction_diagnostics": diagnostics,
        "group_scores": group_scores,
        "feature_importance": feature_importance,
        "feature_dictionary": feature_dictionary,
        "target_match_rate": target_match_rate,
        "target_match_rows": int(comparable.sum()),
        "baseline_value": baseline_value,
        "train_mode_share": float(train[target_column].eq(baseline_value).mean()),
        "test_baseline_value_share": float(test[target_column].eq(baseline_value).mean()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_end": train["lesson_date"].max(),
        "test_start": test["lesson_date"].min(),
        "validation_start": validation["lesson_date"].min(),
        "validation_rows": int(len(validation)),
        "split_date": split_date,
        "source_sessions": int(len(frame)),
        "test_non60_rows": int((~np.isclose(actual, 60)).sum()),
        "test_sixty_rows": int(np.isclose(actual, 60).sum()),
    }

def forecast_methods(history: pd.Series, target_period: pd.Period) -> dict[str, float]:
    observed = history.dropna().astype(float)
    if len(observed) < 3:
        return {}
    forecasts = {
        "Naive": float(observed.iloc[-1]),
        "Rata-rata 3 bulan": float(observed.iloc[-3:].mean()),
    }
    ordinals = np.asarray([period.ordinal for period in observed.index], dtype=float)
    slope, intercept = np.polyfit(ordinals, observed.to_numpy(dtype=float), 1)
    forecasts["Tren linear"] = float(intercept + slope * target_period.ordinal)
    return {name: max(0.0, value) for name, value in forecasts.items()}


@st.cache_data(show_spinner=False)
def build_forecast(data: pd.DataFrame) -> dict[str, object] | None:
    if data.empty:
        return None
    monthly = data.groupby(data["lesson_date"].dt.to_period("M")).agg(
        sessions=("id", "nunique"),
        active_tutors=("tutor_id", "nunique"),
        active_students=("student_id", "nunique"),
    ).sort_index()
    if monthly.empty:
        return None

    current_period = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None).to_period("M")
    last_observed_period = monthly.index.max()
    last_observed_date = data["lesson_date"].max()
    partial_periods = {
        pd.Period(value, freq="M")
        for value in KNOWN_PARTIAL_MONTHS
        if pd.Period(value, freq="M") in monthly.index
    }
    if last_observed_period == current_period and last_observed_date.day < last_observed_date.days_in_month:
        partial_periods.add(last_observed_period)

    complete_monthly = monthly["sessions"].astype(float).copy()
    if partial_periods:
        complete_monthly.loc[list(partial_periods)] = np.nan
    complete_months = complete_monthly.dropna()
    if complete_months.empty:
        return None
    history_end = complete_months.index.max()
    target_period = max(last_observed_period + 1, current_period)
    calendar_periods = pd.period_range(monthly.index.min(), target_period, freq="M")
    calendar_history = complete_monthly.reindex(calendar_periods)
    history = calendar_history.loc[calendar_history.index <= history_end]

    backtest_rows = []
    for target in calendar_periods:
        if target > history_end or target.ordinal - calendar_periods[0].ordinal < 3:
            continue
        actual = complete_monthly.get(target, np.nan)
        prior = calendar_history.loc[calendar_history.index < target]
        if pd.isna(actual) or prior.dropna().shape[0] < 3:
            continue
        predictions = forecast_methods(prior, target)
        if len(predictions) != 3:
            continue
        row = {"Bulan uji": str(target), "Aktual (sesi)": float(actual)}
        for method, value in predictions.items():
            row[f"Prediksi {method}"] = float(value)
            row[f"Error absolut {method}"] = abs(float(actual) - float(value))
        backtest_rows.append(row)
    backtest_table = pd.DataFrame(backtest_rows)
    if backtest_table.empty:
        return None

    recent_periods = set(backtest_table["Bulan uji"].tail(3))
    score_rows = []
    for method in ["Naive", "Rata-rata 3 bulan", "Tren linear"]:
        actual_all = backtest_table["Aktual (sesi)"].astype(float)
        error_all = backtest_table[f"Error absolut {method}"].astype(float)
        recent = backtest_table.loc[backtest_table["Bulan uji"].isin(recent_periods)]
        recent_actual = recent["Aktual (sesi)"].astype(float)
        recent_error = recent[f"Error absolut {method}"].astype(float)
        score_rows.append({
            "Metode": method,
            "Bulan uji": int(len(backtest_table)),
            "MAE seluruh uji (sesi)": float(error_all.mean()),
            "WAPE seluruh uji (%)": float(error_all.sum() / actual_all.sum() * 100) if actual_all.sum() else np.nan,
            "MAE 3 bulan terbaru (sesi)": float(recent_error.mean()),
            "WAPE 3 bulan terbaru (%)": float(recent_error.sum() / recent_actual.sum() * 100) if recent_actual.sum() else np.nan,
        })
    score_table = pd.DataFrame(score_rows).sort_values(
        "MAE seluruh uji (sesi)", kind="stable"
    ).reset_index(drop=True)

    forecast_history = calendar_history.loc[calendar_history.index <= history_end]
    forecasts = forecast_methods(forecast_history, target_period)
    if "Naive" not in forecasts:
        return None
    prediction = float(forecasts["Naive"])
    unavailable_periods = []
    for period in pd.period_range(history_end + 1, target_period - 1, freq="M"):
        if period not in complete_monthly.index or pd.isna(complete_monthly.get(period, np.nan)):
            unavailable_periods.append(period)

    monthly_rows = []
    for period in calendar_periods:
        observed = period in monthly.index
        actual_row = monthly.loc[period] if observed else None
        if period == target_period:
            status = "Forecast sementara" if unavailable_periods else "Forecast"
            actual_count = tutor_count = student_count = np.nan
            forecast_count = prediction
        elif observed:
            status = "Aktual parsial" if period in partial_periods else "Aktual lengkap"
            actual_count = int(actual_row["sessions"])
            tutor_count = int(actual_row["active_tutors"])
            student_count = int(actual_row["active_students"])
            forecast_count = np.nan
        else:
            status = "Data aktual belum tersedia (tidak diisi nol)"
            actual_count = tutor_count = student_count = forecast_count = np.nan
        monthly_rows.append({
            "Bulan": str(period),
            "Sesi aktual": actual_count,
            "Tutor aktif": tutor_count,
            "Murid aktif": student_count,
            "Status": status,
            "Forecast Naive": forecast_count,
        })
    monthly_table = pd.DataFrame(monthly_rows)
    early_history = complete_monthly.dropna().head(4)

    return {
        "monthly_actuals": monthly,
        "monthly_table": monthly_table,
        "history": history,
        "backtest_table": backtest_table,
        "scores": score_table,
        "method": "Naive",
        "prediction": prediction,
        "target_period": target_period,
        "current_period": current_period,
        "history_end": history_end,
        "last_observed_period": last_observed_period,
        "last_observed_date": last_observed_date,
        "partial_periods": sorted(partial_periods),
        "partial_values": monthly.loc[list(partial_periods), "sessions"].to_dict() if partial_periods else {},
        "latest_is_partial": last_observed_period in partial_periods,
        "partial_value": float(monthly.loc[last_observed_period, "sessions"])
        if last_observed_period in partial_periods else np.nan,
        "unavailable_periods": unavailable_periods,
        "backtest_month_count": int(backtest_table["Bulan uji"].nunique()),
        "backtest_start": backtest_table["Bulan uji"].iloc[0],
        "early_history": early_history,
        "complete_month_count": int(complete_months.shape[0]),
    }

@st.cache_data(show_spinner=False)
def build_tutor_clusters(data: pd.DataFrame) -> dict[str, object] | None:
    tutor_summary = (
        data.groupby(["tutor_id", "nama_tutor"], as_index=False)
        .agg(
            jumlah_sesi=("id", "nunique"),
            total_jam=("duration_hours", "sum"),
            murid_aktif=("student_id", "nunique"),
            bulan_aktif=("month_year", "nunique"),
        )
    )
    feature_columns = ["jumlah_sesi", "murid_aktif", "bulan_aktif"]
    if len(tutor_summary) < 4:
        return None
    scaled = StandardScaler().fit_transform(tutor_summary[feature_columns])
    candidate_scores: list[tuple[int, float]] = []
    stability_rows: list[dict[str, object]] = []
    seed_count = 10

    for k in range(2, min(4, len(tutor_summary) - 1) + 1):
        seed_labels: list[np.ndarray] = []
        seed_silhouettes: list[float] = []
        for seed in range(seed_count):
            labels = KMeans(
                n_clusters=k, random_state=seed, n_init=20
            ).fit_predict(scaled)
            seed_labels.append(labels)
            seed_silhouettes.append(float(silhouette_score(scaled, labels)))

        pairwise_ari = [
            adjusted_rand_score(seed_labels[left], seed_labels[right])
            for left in range(seed_count)
            for right in range(left + 1, seed_count)
        ]
        mean_silhouette = float(np.mean(seed_silhouettes))
        candidate_scores.append((k, mean_silhouette))
        stability_rows.append({
            "Jumlah cluster (k)": k,
            "Silhouette rata-rata": mean_silhouette,
            "Simpangan baku silhouette": float(np.std(seed_silhouettes, ddof=1)),
            "ARI rata-rata antar-seed": float(np.mean(pairwise_ari)),
            "ARI minimum antar-seed": float(np.min(pairwise_ari)),
        })

    if not candidate_scores:
        return None
    best_k, best_score = max(candidate_scores, key=lambda item: item[1])
    tutor_summary["cluster"] = KMeans(
        n_clusters=best_k, random_state=42, n_init=20
    ).fit_predict(scaled).astype(str)
    summary = (
        tutor_summary.groupby("cluster", as_index=False)
        .agg(
            jumlah_tutor=("tutor_id", "nunique"),
            rata_sesi=("jumlah_sesi", "mean"),
            rata_jam=("total_jam", "mean"),
            rata_murid_aktif=("murid_aktif", "mean"),
            rata_bulan_aktif=("bulan_aktif", "mean"),
        )
    )
    return {
        "tutors": tutor_summary,
        "summary": summary,
        "stability": pd.DataFrame(stability_rows),
        "seed_count": seed_count,
        "k": best_k,
        "silhouette": best_score,
    }

def format_share(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def note_summary(notes: pd.DataFrame, clean: pd.DataFrame, role: str) -> pd.DataFrame:
    student = role == "Murid"
    column = "id_murid" if student else "id_tutor"
    reference = "student_id" if student else "tutor_id"
    name = "nama_murid" if student else "nama_tutor"

    # One observation per note. Look up names only after counting by ID.
    summary = notes.groupby(column).agg(
        Positif=("positive", "sum"), Total=("id_catatan", "size")
    )
    summary["Persentase"] = summary["Positif"] / summary["Total"]
    lookup = clean.sort_values("lesson_date").copy()
    lookup.index = normalized_text(lookup[reference]).str.replace("-", "", regex=False)
    lookup = lookup.loc[~lookup.index.duplicated(keep="last")]
    labels = lookup[name].reindex(summary.index).astype("string").fillna("").str.strip()
    codes = summary.index.to_series().str[:8]
    labels = labels.where(labels.ne(""), role + " " + codes)
    if student:
        grade = lookup["education_level"].reindex(summary.index).astype("string").fillna("")
        same_name = labels.duplicated(keep=False) & grade.ne("")
        labels.loc[same_name] = labels[same_name] + " · " + grade[same_name]
    repeated = labels.duplicated(keep=False)
    labels.loc[repeated] = labels[repeated] + " · " + codes[repeated]
    summary[role] = labels
    return summary.sort_values(["Positif", "Total", role], ascending=[False, False, True])


def sentiment_bars(positive: int, total: int, group: str) -> None:
    counts = [positive, total - positive]
    labels = [f"{format_int(n)}  ({format_share(n / total)})" for n in counts]
    fig = go.Figure(go.Bar(
        name=group, x=counts, y=["Positif", "Negatif"], orientation="h",
        marker_color=[COLORS["blue"], COLORS["orange"]],
        text=labels, textposition="outside", cliponaxis=False,
        hovertemplate="%{y} · %{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(counts) * 1.08], tickformat="d",
                     dtick=1 if max(counts) <= 6 else None, title="Jumlah catatan")
    fig.update_layout(height=225, bargap=.42, margin=dict(l=0, r=100, t=10, b=0))
    show_chart(fig)


@st.fragment
def render_sentiment(notes: pd.DataFrame, clean: pd.DataFrame) -> None:
    section("sentimen", "Sentimen catatan pertemuan")
    if notes.empty:
        st.info("Belum ada catatan. Unggah catatan_pertemuan_labeled.csv lewat sidebar.")
        return
    missing = NOTE_COLUMNS.difference(notes.columns)
    if missing:
        st.warning("Kolom catatan yang belum tersedia: " + ", ".join(sorted(missing)))
        return

    data = notes.copy()
    for col in ("id_murid", "id_tutor"):
        data[col] = normalized_text(data[col]).str.replace("-", "", regex=False)
    data["id_catatan"] = normalized_text(data["id_catatan"])
    data["tanggal"] = pd.to_datetime(data["tanggal"], errors="coerce")
    data["sentimen"] = normalized_text(data["sentimen"])
    valid = (
        data["id_catatan"].ne("") & data["tanggal"].notna()
        & data["sentimen"].isin(["positif", "negatif"])
    )
    data = data.loc[valid].drop_duplicates("id_catatan").copy()
    if len(data) < len(notes):
        st.warning(f"{len(notes) - len(data)} baris dilewati karena ID berulang, ID kosong, tanggal tidak valid, atau label tidak dikenali.")
    if data.empty:
        st.info("Tidak ada catatan dengan tanggal dan label yang bisa dihitung.")
        return

    data["positive"] = data["sentimen"].eq("positif").astype(int)
    months = data["tanggal"].dt.strftime("%Y-%m")
    st.caption(
        f"Catatan tersedia dari {data['tanggal'].min():%d/%m/%Y} sampai {data['tanggal'].max():%d/%m/%Y}. "
        "Filter di bagian ini berlaku khusus untuk catatan pertemuan."
    )
    filters = st.columns([1.1, .85, 1.55])
    period = filters[0].selectbox(
        "Periode catatan", ["all", *sorted(months.unique())],
        format_func=lambda m: "Semua catatan" if m == "all" else format_month(m),
    )
    if period != "all":
        data = data.loc[months.eq(period)]
    role = filters[1].selectbox("Lihat per", ["Murid", "Tutor"])
    grouped = note_summary(data, clean, role)
    available = grouped.drop(index="", errors="ignore")
    names = available.sort_values(role)[role].to_dict()
    selected = filters[2].selectbox(
        f"Pilih {role.lower()}", ["", *names],
        format_func=lambda key: names.get(key, "Lihat peringkat"),
    )
    count, total = int(data["positive"].sum()), len(data)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Total sentimen")
        sentiment_bars(count, total, "Total")
        show_insight(
            f"{format_int(count)} dari {format_int(total)} catatan berlabel positif "
            f"({format_share(count / total)})."
        )
    with right:
        if selected in names:
            row = available.loc[selected]
            st.markdown(f"#### Sentimen per {role.lower()}")
            sentiment_bars(int(row["Positif"]), int(row["Total"]), role)
            show_insight(
                f"{row[role]} · {row['Positif']} dari {row['Total']} catatan positif "
                f"({format_share(row['Persentase'])})."
            )
        elif not available.empty:
            top = available.head(5)
            st.markdown(f"#### Catatan positif per {role.lower()}")
            fig = go.Figure(go.Bar(
                x=top["Positif"], y=top[role], orientation="h", marker_color=COLORS["blue"],
                text=[f"{p} dari {t}" for p, t in zip(top["Positif"], top["Total"])],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>Positif · %{text}<extra></extra>",
            ))
            fig.update_layout(height=225, margin=dict(l=0, r=90, t=10, b=0))
            fig.update_yaxes(autorange="reversed", type="category")
            fig.update_xaxes(range=[0, max(1, top["Positif"].max() * 1.09)],
                             title="Catatan positif", dtick=1 if top["Positif"].max() <= 6 else None)
            show_chart(fig)
            with_positive = int(available["Positif"].gt(0).sum())
            show_insight(
                f"{with_positive} dari {len(available)} ID {role.lower()} memiliki setidaknya "
                f"satu catatan positif. Grafik menampilkan {len(top)} teratas."
            )
        else:
            st.info("ID individu belum tersedia.")
    if "" in grouped.index:
        st.caption(f"{grouped.at['', 'Total']} catatan tanpa ID {role.lower()} hanya masuk hitungan total.")
    st.caption(
        "Setiap catatan dihitung sekali, termasuk yang terkait absensi berstatus perlu revisi. "
        "Label menunjukkan sentimen isi catatan. Jumlahnya dipengaruhi frekuensi pertemuan."
    )
    with st.expander(f"Rincian semua {role.lower()} ({len(available)})"):
        table = available[[role, "Positif", "Total"]].copy()
        table["Negatif"] = table["Total"] - table["Positif"]
        table["Positif (%)"] = (100 * available["Persentase"]).round(1)
        st.dataframe(table[[role, "Positif", "Negatif", "Total", "Positif (%)"]],
                     hide_index=True, use_container_width=True)


def page() -> None:
    st.set_page_config(
        page_title="Bimbel Mumtaz | Analisis absensi",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    add_style()
    sidebar_navigation()

    raw = load_csv(str(RAW_PATH), mtime(RAW_PATH)) if RAW_PATH.is_file() else pd.DataFrame()
    clean = load_csv(str(CLEAN_PATH), mtime(CLEAN_PATH)) if CLEAN_PATH.is_file() else pd.DataFrame()
    fs = load_csv(str(FS_PATH), mtime(FS_PATH)) if FS_PATH.is_file() else pd.DataFrame()
    growth = load_csv(str(GROWTH_PATH), mtime(GROWTH_PATH)) if GROWTH_PATH.is_file() else pd.DataFrame()

    notes = pd.DataFrame()
    notes_error = False
    if NOTES_PATH.is_file():
        try:
            notes = load_csv(str(NOTES_PATH), mtime(NOTES_PATH))
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            notes_error = True

    with st.sidebar.expander("Unggah data terbaru", expanded=False):
        st.caption(
            "Unggah CSV untuk memperbarui data absensi, data bersih, "
            "ringkasan dashboard, pertumbuhan murid, atau sentimen pertemuan."
        )
        uploaded_files = st.file_uploader(
            "File CSV", type=["csv"], accept_multiple_files=True,
            help="File menggantikan data dashboard hanya selama sesi ini. Tidak menimpa file project.",
            key="updated_dashboard_csv",
        )
        st.caption("Untuk sentimen, gunakan catatan_pertemuan_labeled.csv. Unggahan hanya berlaku di sesi ini.")

    uploaded_tables, upload_errors, unknown_uploads = load_uploaded_tables(uploaded_files or [])
    dataset_by_name = {
        NOTES_PATH.name: "notes",
        "absensi_gabungan.csv": "raw",
        "absensi_clean.csv": "clean",
        "fs_makasih.csv": "fs",
        "fs_pertumbuhan_murid_bulanan.csv": "growth",
    }
    current_tables = {"raw": raw, "clean": clean, "fs": fs, "growth": growth, "notes": notes}
    for filename, frame in uploaded_tables.items():
        current_tables[dataset_by_name[filename]] = frame
    raw, clean, fs, growth = (
        current_tables["raw"], current_tables["clean"], current_tables["fs"], current_tables["growth"]
    )
    notes = current_tables["notes"]
    if notes_error and NOTES_PATH.name not in uploaded_tables:
        st.sidebar.warning("CSV catatan pertemuan tidak dapat dibaca. Unggah ulang dalam format UTF-8.")
    if uploaded_tables:
        st.sidebar.success(
            "Data sementara dimuat: " + ", ".join(uploaded_tables.keys())
            + ". Unggahan tidak mengubah file project."
        )
        raw_updated = "absensi_gabungan.csv" in uploaded_tables
        clean_updated = "absensi_clean.csv" in uploaded_tables
        if raw_updated and clean_updated:
            st.sidebar.success("Raw dan clean diperbarui bersama.")
        elif raw_updated or clean_updated:
            st.sidebar.warning(
                "Hanya satu file absensi diperbarui. Untuk hasil konsisten, unggah raw dan clean terbaru bersama-sama."
            )
    for message in upload_errors:
        st.sidebar.error(message)
    if unknown_uploads:
        st.sidebar.warning("Nama file tidak dikenali: " + ", ".join(unknown_uploads))

    missing_datasets = [
        name for name, frame in [
            ("absensi_gabungan.csv", raw),
            ("absensi_clean.csv", clean),
            ("fs_pertumbuhan_murid_bulanan.csv", growth),
        ] if frame.empty
    ]
    if missing_datasets:
        st.error("Unggah dataset yang belum tersedia agar dashboard bisa dibuka:")
        for name in missing_datasets:
            st.code(name)
        st.stop()

    required = {
        "id", "tutor_id", "nama_tutor", "student_id", "nama_murid", "asal_sekolah",
        "sumber_pendaftaran", "nama_mata_pelajaran", "lesson_date", "start_time",
        "day_of_week", "duration_minutes", "duration_normalized", "duration_hours", "education_level",
        "subject_count", "gross_pay_idr", "admin_fee_idr", "net_pay_idr",
    }
    missing_columns = sorted(required - set(clean.columns))
    if missing_columns:
        st.error(f"Kolom wajib tidak ada di absensi_clean.csv: {', '.join(missing_columns)}")
        st.stop()

    clean_csv = clean
    clean = clean.copy()
    clean["lesson_date"] = pd.to_datetime(clean["lesson_date"], errors="coerce")
    clean = clean.dropna(subset=["lesson_date"]).copy()
    clean["month_year"] = clean["lesson_date"].dt.strftime("%Y-%m")
    clean["year"] = clean["lesson_date"].dt.year.astype(int)
    clean["_person_key"] = normalized_text(clean["nama_murid"]) + "|" + normalized_text(clean["asal_sekolah"])
    for column in [
        "duration_minutes", "duration_hours", "subject_count",
        "gross_pay_idr", "admin_fee_idr", "net_pay_idr",
    ]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    growth["bulan_les"] = growth["bulan_les"].astype(str)
    growth["jumlah_murid_aktif_bulanan"] = pd.to_numeric(
        growth["jumlah_murid_aktif_bulanan"], errors="coerce"
    )
    growth["pertumbuhan_murid_vs_bulan_lalu"] = pd.to_numeric(
        growth["pertumbuhan_murid_vs_bulan_lalu"], errors="coerce"
    )

    attendance_sessions, attendance_audit = prepare_attendance_sessions(raw)

    years = sorted(clean["year"].dropna().unique().astype(int).tolist())
    if not years:
        st.error("Tidak ada tanggal sesi yang dapat dianalisis.")
        st.stop()
    default_year = years[-1]

    st.markdown('<div class="hero-title">Analisis absensi Bimbel Mumtaz</div>', unsafe_allow_html=True)
    st.caption(f"Data sesi {clean['lesson_date'].min():%d/%m/%Y} – {clean['lesson_date'].max():%d/%m/%Y}")

    section("dataset", "Informasi dataset")
    raw_card, clean_card, columns_card, null_card = st.columns(4)
    raw_card.metric("Baris mentah", format_int(len(raw)))
    clean_card.metric("Baris bersih", format_int(len(clean_csv)))
    columns_card.metric("Kolom data bersih", format_int(len(clean_csv.columns)))
    null_card.metric("Sel kosong", format_int(int(clean_csv.isna().sum().sum())))

    section("periode", "Filter periode")
    with st.container(border=True):
        year_col, scope_col, month_col = st.columns([1, 1.25, 1.7], gap="large")
        with year_col:
            selected_year = st.selectbox(
                "Tahun", years, index=years.index(default_year), format_func=str
            )
        with scope_col:
            period_type = st.selectbox("Cakupan", ["Bulanan", "Setahun penuh"])
        available_months = sorted(
            clean.loc[clean["year"].eq(selected_year), "month_year"].unique().tolist()
        )
        with month_col:
            if period_type == "Bulanan":
                selected_month = st.selectbox(
                    "Periode", available_months, index=len(available_months) - 1,
                    format_func=format_month,
                )
                selected_period_label = format_month(selected_month)
            else:
                selected_month = None
                selected_period_label = f"Setahun penuh {selected_year}"
                st.markdown(
                    f'<div class="period-pill">Januari – Desember {selected_year}</div>',
                    unsafe_allow_html=True,
                )

    if period_type == "Bulanan":
        selected_sessions = clean.loc[clean["month_year"].eq(selected_month)].copy()
        growth_selected = growth.loc[growth["bulan_les"].eq(selected_month)]
        active_students_value = (
            growth_selected["jumlah_murid_aktif_bulanan"].iloc[0]
            if not growth_selected.empty else np.nan
        )
    else:
        selected_sessions = clean.loc[clean["year"].eq(selected_year)].copy()
        active_students_value = selected_sessions["_person_key"].nunique()
    active_tutors_value = selected_sessions["tutor_id"].nunique()
    sessions_value = selected_sessions["id"].nunique()
    gross_value = selected_sessions["gross_pay_idr"].sum(min_count=1)

    st.markdown("#### Ringkasan periode")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tutor aktif pada periode", format_int(active_tutors_value))
    k2.metric("Murid aktif pada periode", format_int(active_students_value))
    k3.metric("Total sesi periode", format_int(sessions_value))
    k4.metric("Honor kotor tutor", format_rupiah(gross_value))
    st.caption(
        f"Periode terpilih: {selected_period_label}. Murid aktif dihitung dari pasangan nama dan sekolah unik."
    )

    section("honor", "Honor tutor dan komposisi murid")
    monthly_pay = (
        clean.loc[clean["year"].eq(selected_year)]
        .groupby("month_year", as_index=False)[["gross_pay_idr", "admin_fee_idr", "net_pay_idr"]]
        .sum(min_count=1)
        .set_index("month_year")
    )
    month_axis = [f"{selected_year}-{month:02d}" for month in range(1, 13)]
    monthly_pay = monthly_pay.reindex(month_axis)
    month_labels = [MONTH_NAMES_ID[month - 1][:3] for month in range(1, 13)]
    fig_pay = go.Figure()
    for column, label, color, dash, symbol in [
        ("gross_pay_idr", "Honor kotor tutor", COLORS["gross"], "solid", "circle"),
        ("admin_fee_idr", "Biaya admin", COLORS["admin"], "dash", "square"),
        ("net_pay_idr", "Honor bersih tutor", COLORS["net"], "dot", "diamond"),
    ]:
        fig_pay.add_trace(go.Scatter(
            x=month_labels, y=monthly_pay[column] / 1_000_000, name=label,
            customdata=monthly_pay[column].map(format_rupiah).tolist(),
            mode="lines+markers", line={"color": color, "width": 3, "dash": dash},
            marker={"symbol": symbol, "size": 8},
            connectgaps=False,
            hovertemplate=f"%{{x}}<br>{label} · %{{customdata}}<extra></extra>",
        ))
    fig_pay.update_layout(
        height=420, hovermode="x unified",
        margin={"l": 10, "r": 10, "t": 18, "b": 10},
        legend={"orientation": "h", "y": -0.22},
        yaxis={"title": "Juta rupiah", "rangemode": "tozero"},
        xaxis={"title": "Bulan"},
    )
    pay_left, pay_right = st.columns([1.65, 1.2], gap="large")
    with pay_left:
        st.markdown("#### Honor tutor per bulan")
        st.caption(f"Tahun {selected_year} · Dalam juta rupiah")
        show_chart(fig_pay)
        observed_pay = monthly_pay.dropna(subset=["gross_pay_idr"])
        if not observed_pay.empty:
            peak_month = str(observed_pay["gross_pay_idr"].idxmax())
            peak_value = observed_pay["gross_pay_idr"].max()
            total_admin = observed_pay["admin_fee_idr"].sum()
            show_insight(
                f"Pada {selected_year}, honor kotor tutor tertinggi tercatat pada {format_month(peak_month)} "
                f"sebesar {format_rupiah(peak_value)}. Total biaya admin pada bulan yang tercatat "
                f"{format_rupiah(total_admin)}. Dataset tidak berisi tagihan murid, jadi grafik ini bukan omzet bimbel."
            )
        else:
            show_insight("Belum ada sesi dengan nilai honor yang tercatat pada tahun ini.")

    with pay_right:
        st.markdown("#### Komposisi murid per jenjang")
        st.caption(selected_period_label)
        students = selected_sessions.drop_duplicates("student_id").copy()
        students["jenjang"] = students["education_level"].map(education_band)
        composition = (
            students.groupby("jenjang")["student_id"].nunique()
            .sort_values(ascending=False).rename("jumlah").reset_index()
        )
        if composition.empty:
            st.info("Tidak ada identitas murid pada periode ini.")
        else:
            fig_comp = px.pie(
                composition, names="jenjang", values="jumlah", hole=0.58,
                color="jenjang",
                color_discrete_map=dict(zip(
                    ["PAUD–TK", "SD 1–3", "SD 4–6", "SMP", "SMA", "Lainnya"],
                    CATEGORICAL_COLORS,
                )),
            )
            fig_comp.update_traces(
                textposition="outside", textinfo="label+percent", automargin=True,
                marker={"line": {"color": "#FFFFFF", "width": 1.5}},
                hovertemplate="%{label}<br>%{value} identitas<extra></extra>",
            )
            fig_comp.update_layout(
                height=420, showlegend=False, margin=dict(l=62, r=62, t=35, b=35),
                uniformtext={"minsize": 10, "mode": "hide"},
            )
            show_chart(fig_comp)
            leading_band = composition.iloc[0]
            show_insight(
                f"Jenjang dengan identitas murid aktif terbanyak pada {selected_period_label} "
                f"adalah {leading_band['jenjang']} ({format_int(leading_band['jumlah'])} ID murid)."
            )

    section("aktivitas", "Aktivitas tutor dan sumber pendaftaran")
    row_tutor, row_source = st.columns(2, gap="large")
    with row_tutor:
        st.markdown("#### Tutor dengan sesi terbanyak")
        st.caption(selected_period_label)
        tutor_rank = (
            selected_sessions.groupby(["tutor_id", "nama_tutor"])["id"].nunique()
            .sort_values(ascending=False).head(6).sort_values()
            .rename("jumlah_sesi").reset_index()
        )
        if tutor_rank.empty:
            st.info("Tidak ada sesi pada periode ini.")
        else:
            fig_tutor = px.bar(
                tutor_rank, x="jumlah_sesi", y="nama_tutor", orientation="h",
                labels={"jumlah_sesi": "Jumlah sesi", "nama_tutor": "Tutor"},
                color_discrete_sequence=[COLORS["blue"]],
            )
            fig_tutor.update_traces(texttemplate="%{x}", textposition="outside", cliponaxis=False)
            fig_tutor.update_layout(
                height=440,
                margin={"l": 5, "r": 42, "t": 5, "b": 5}, showlegend=False,
            )
            show_chart(fig_tutor)
            top_tutor = tutor_rank.iloc[-1]
            show_insight(
                f"Tutor dengan sesi terbanyak pada {selected_period_label} adalah "
                f"{top_tutor['nama_tutor']} dengan {format_int(top_tutor['jumlah_sesi'])} sesi."
            )

    with row_source:
        st.markdown("#### Sumber pendaftaran murid")
        st.caption("Seluruh periode · Satu kanal per ID murid")
        source_students = (
            clean.drop_duplicates("student_id")
            .groupby("sumber_pendaftaran")["student_id"].nunique()
            .sort_values(ascending=False).rename("jumlah_murid").reset_index()
            .sort_values("jumlah_murid")
        )
        if source_students.empty:
            st.info("Kolom sumber pendaftaran belum memiliki data.")
        else:
            fig_source = px.bar(
                source_students, x="jumlah_murid", y="sumber_pendaftaran", orientation="h",
                labels={"jumlah_murid": "Identitas murid", "sumber_pendaftaran": "Kanal"},
                color_discrete_sequence=[COLORS["purple"]],
            )
            fig_source.update_traces(texttemplate="%{x}", textposition="outside", cliponaxis=False)
            fig_source.update_layout(
                height=440,
                margin={"l": 5, "r": 42, "t": 5, "b": 5}, showlegend=False,
            )
            show_chart(fig_source)
            top_source = source_students.iloc[-1]
            show_insight(
                f"Kanal dengan identitas murid terbanyak adalah {top_source['sumber_pendaftaran']} "
                f"({format_int(top_source['jumlah_murid'])} student_id unik). Hitungan mengikuti ID murid di master."
            )

    with st.container():
        section("pertumbuhan", "Pertumbuhan murid")
        st.markdown('<div class="section-subtitle">Murid aktif per bulan · Seluruh periode</div>', unsafe_allow_html=True)
        growth_chart = growth.copy()
        growth_chart["tanggal_bulan"] = pd.to_datetime(growth_chart["bulan_les"] + "-01", errors="coerce")
        growth_chart = growth_chart.sort_values("tanggal_bulan")
        fig_growth = go.Figure()
        fig_growth.add_trace(go.Scatter(
            x=growth_chart["tanggal_bulan"],
            y=growth_chart["jumlah_murid_aktif_bulanan"],
            mode="lines+markers", name="Murid aktif",
            line={"color": COLORS["green"], "width": 3, "dash": "solid"},
            marker={"symbol": "circle", "size": 7}, fill="tozeroy",
            fillcolor="rgba(0,158,115,0.18)",
            connectgaps=False,
            customdata=growth_chart[["status_data", "jumlah_sesi_tercatat"]].to_numpy(),
            hovertemplate="%{x|%b %Y}<br>Murid aktif: %{y}<br>Status: %{customdata[0]}<br>Sesi: %{customdata[1]}<extra></extra>",
        ))
        fig_growth.update_layout(
            height=460,
            margin={"l": 5, "r": 5, "t": 5, "b": 5}, showlegend=False,
            xaxis={"title": "Bulan", "dtick": "M2", "tickformat": "%b<br>%Y"},
            yaxis={"title": "Murid aktif", "rangemode": "tozero"},
        )
        show_chart(fig_growth)
        observed_growth = growth_chart.dropna(subset=["jumlah_murid_aktif_bulanan"])
        if observed_growth.empty:
            show_insight("Belum ada data absensi untuk menyusun pertumbuhan murid bulanan.")
        else:
            peak_growth = observed_growth.loc[observed_growth["jumlah_murid_aktif_bulanan"].idxmax()]
            last_growth = observed_growth.iloc[-1]
            latest_day = clean["lesson_date"].max()
            partial_note = " Bulan terakhir masih parsial." if latest_day.day < latest_day.days_in_month else ""
            show_insight(
                f"Jumlah identitas murid aktif tertinggi tercatat pada {format_month(str(peak_growth['bulan_les']))} "
                f"({format_int(peak_growth['jumlah_murid_aktif_bulanan'])}). Data terakhir ada pada "
                f"{format_month(str(last_growth['bulan_les']))} ({format_int(last_growth['jumlah_murid_aktif_bulanan'])} "
                f"murid aktif; data sesi sampai {latest_day:%d %b %Y}).{partial_note}"
            )

    render_sentiment(notes, clean)

    section("kelas", "Kelas dan mata pelajaran")
    class_col, subject_col = st.columns(2)
    with class_col:
        st.markdown("#### Murid aktif per kelas")
        st.caption(selected_period_label)
        class_counts = (
            selected_sessions.drop_duplicates("student_id")
            .groupby("education_level")["student_id"].nunique()
            .sort_values(ascending=False).head(12).sort_values()
            .rename("jumlah_identitas").reset_index()
        )
        if class_counts.empty:
            st.info("Tidak ada kelas tercatat pada periode ini.")
        else:
            fig_class = px.bar(
                class_counts, x="jumlah_identitas", y="education_level", orientation="h",
                labels={"jumlah_identitas": "Jumlah ID murid unik", "education_level": "Kelas"},
                color_discrete_sequence=[COLORS["teal"]],
            )
            fig_class.update_traces(texttemplate="%{x}", textposition="outside", cliponaxis=False)
            fig_class.update_layout(
                height=440,
                margin={"l": 5, "r": 42, "t": 5, "b": 5}, showlegend=False,
            )
            show_chart(fig_class)
            top_class = class_counts.iloc[-1]
            show_insight(
                f"Kelas dengan identitas murid aktif terbanyak pada {selected_period_label} "
                f"adalah {top_class['education_level']} ({format_int(top_class['jumlah_identitas'])} ID)."
            )
    with subject_col:
        st.markdown("#### Mata pelajaran paling sering diajarkan")
        st.caption(f"Tahun {selected_year}")
        subject_rows: list[dict[str, object]] = []
        year_sessions = clean.loc[clean["year"].eq(selected_year)]
        for _, row in year_sessions.iterrows():
            for subject_name in set(parse_subject_names(row["nama_mata_pelajaran"])):
                subject_rows.append({"id": row["id"], "nama_mata_pelajaran": subject_name})
        subject_activity = pd.DataFrame(subject_rows)
        if subject_activity.empty:
            st.info("Nama mata pelajaran tidak tersedia pada tahun ini.")
        else:
            subject_counts = (
                subject_activity.groupby("nama_mata_pelajaran")["id"].nunique()
                .sort_values(ascending=False).head(10).sort_values()
                .rename("jumlah_sesi").reset_index()
            )
            fig_subject = px.bar(
                subject_counts, x="jumlah_sesi", y="nama_mata_pelajaran", orientation="h",
                labels={"jumlah_sesi": "Jumlah sesi", "nama_mata_pelajaran": "Mata pelajaran"},
                color_discrete_sequence=[COLORS["orange"]],
            )
            fig_subject.update_traces(texttemplate="%{x}", textposition="outside", cliponaxis=False)
            fig_subject.update_layout(
                height=440,
                margin={"l": 5, "r": 42, "t": 5, "b": 5}, showlegend=False,
            )
            show_chart(fig_subject)
            top_subject = subject_counts.iloc[-1]
            show_insight(
                f"Mata pelajaran dengan sesi terbanyak pada {selected_year} adalah "
                f"{top_subject['nama_mata_pelajaran']} ({format_int(top_subject['jumlah_sesi'])} sesi-mapel)."
            )

    section("regresi", "Regresi durasi sesi")
    st.markdown(
        '<div class="section-subtitle">Target dibentuk ulang dari interval absensi mentah. Split kronologis, praproses fit hanya di train, dan pemilihan model memakai validation.</div>',
        unsafe_allow_html=True,
    )
    regression_result = build_regression(attendance_sessions, clean)
    if regression_result is None:
        st.info("Data valid belum cukup untuk split waktu train-validation-test.")
    else:
        reg_cards = st.columns(4)
        reg_cards[0].metric("Sesi valid", format_int(regression_result["source_sessions"]))
        reg_cards[1].metric("Target cocok", f'{regression_result["target_match_rate"]:.1%}')
        reg_cards[2].metric("Sesi uji", format_int(regression_result["test_rows"]))
        reg_cards[3].metric("Pilihan model", regression_result["selected_model"])
        st.caption(
            f"Dari {format_int(attendance_audit['source_rows'])} baris raw: "
            f"{format_int(attendance_audit['invalid_date_rows'])} tanggal dan "
            f"{format_int(attendance_audit['invalid_interval_rows'])} interval tidak valid dikeluarkan; "
            f"{format_int(attendance_audit['duplicate_candidate_rows'])} baris duplikat kandidat dikeluarkan "
            f"berdasarkan tutor, murid, mapel, tanggal, jam mulai, dan durasi. Aturan ini heuristik; "
            "sumber tidak memiliki status pembatalan/perubahan jadwal untuk mengonfirmasi kandidat. "
            f"{format_int(attendance_audit['shorter_than_60_rows'])} sesi valid di bawah 60 menit tetap dipakai."
        )
        st.markdown("**Perbandingan model pada baris test yang sama**")
        st.dataframe(regression_result["model_scores"].round(3), use_container_width=True, hide_index=True)
        st.caption(
            "Model dipilih memakai MAE validation (bagian akhir train). MAE, RMSE, dan R² test ditampilkan "
            "sebagai evaluasi final; test tidak dipakai untuk memilih model."
        )

        selected_name = regression_result["selected_model"]
        score_idx = regression_result["model_scores"].set_index("Model")
        variable_models = [
            name for name, pred in regression_result["validation_predictions"].items()
            if name != "Baseline median"
            and not np.allclose(pred, regression_result["validation_predictions"]["Baseline median"])
        ]
        learned_scores = regression_result["model_scores"].loc[
            regression_result["model_scores"]["Model"].isin(variable_models)
        ].sort_values("MAE validation (menit)", kind="stable")
        challenger_name = learned_scores.iloc[0]["Model"] if not learned_scores.empty else "Baseline median"
        challenger_score = score_idx.loc[challenger_name]
        baseline_score = score_idx.loc["Baseline median"]

        def short_model_name(model_name: str) -> str:
            if model_name == "Baseline median":
                return "Baseline"
            if model_name.startswith("Boosting absolute-error"):
                return "Boosting abs."
            if model_name.startswith("Boosting squared-error"):
                return "Boosting squared"
            if model_name.startswith("Extra Trees"):
                return "Extra Trees"
            if model_name.startswith("Ridge"):
                return "Ridge"
            return model_name

        metric_cols = st.columns(4)
        metric_cols[0].metric("Pilihan", short_model_name(selected_name))
        metric_cols[1].metric("Model ML", short_model_name(challenger_name))
        metric_cols[2].metric("MAE test", f'{challenger_score["MAE test (menit)"]:.2f} menit')
        metric_cols[3].metric("RMSE test", f'{challenger_score["RMSE test (menit)"]:.2f} menit')

        st.markdown("**Pemeriksaan prediksi konstan dan baseline**")
        st.dataframe(regression_result["prediction_diagnostics"].round(3), use_container_width=True, hide_index=True)
        st.caption(
            "Jika simpangan baku prediksi = 0 atau kolom identik dengan baseline bernilai Ya, "
            "model memberi angka yang sama untuk semua sesi uji. Ini biasanya akibat target 60 menit sangat dominan "
            "dan fitur belum cukup membedakan sesi."
        )

        st.markdown("**Kinerja menurut kelompok durasi aktual**")
        group_view = regression_result["group_scores"].copy()
        validation_rank = regression_result["model_scores"].sort_values(
            "MAE validation (menit)", kind="stable"
        )
        best_boost_names = []
        for family in ["Boosting absolute-error", "Boosting squared-error"]:
            family_rows = validation_rank.loc[
                validation_rank["Model"].str.startswith(family)
            ]
            if not family_rows.empty:
                best_boost_names.append(family_rows.iloc[0]["Model"])
        compare_names = list(dict.fromkeys(
            ["Baseline median", selected_name, challenger_name] + best_boost_names
        ))
        group_view = group_view.loc[group_view["Model"].isin(compare_names)]
        st.dataframe(group_view.round(2), use_container_width=True, hide_index=True)
        st.caption(
            "Residual = durasi aktual dikurangi prediksi; residual positif berarti model meremehkan durasi. "
            "Kelompok non-60 dan durasi panjang memperlihatkan apakah model membantu sesi yang jarang."
        )

        prediction_frame = regression_result["predictions"].copy()
        fig_regression = go.Figure()
        fig_regression.add_trace(go.Scatter(
            x=prediction_frame["Durasi aktual (menit)"],
            y=prediction_frame[challenger_name],
            mode="markers", name=f"Model fitur: {short_model_name(challenger_name)}",
            marker={"color": COLORS["blue"], "opacity": 0.72, "size": 8,
                    "line": {"color": "#16324F", "width": 0.7}},
            hovertemplate="Aktual: %{x:.0f} menit<br>Prediksi: %{y:.1f} menit<extra></extra>",
        ))
        min_axis = float(min(prediction_frame["Durasi aktual (menit)"].min(), prediction_frame[challenger_name].min()))
        max_axis = float(max(prediction_frame["Durasi aktual (menit)"].max(), prediction_frame[challenger_name].max()))
        fig_regression.add_trace(go.Scatter(
            x=[min_axis, max_axis], y=[min_axis, max_axis], mode="lines",
            name="Prediksi ideal", line={"color": "#74869b", "dash": "dash"},
        ))
        baseline_value = float(regression_result["baseline_value"])
        fig_regression.add_hline(
            y=baseline_value, line_dash="dot", line_color=COLORS["orange"],
            annotation_text=f"Baseline median {baseline_value:.0f} menit",
        )
        fig_regression.update_layout(
            height=440,
            xaxis_title="Durasi aktual (menit)", yaxis_title="Durasi prediksi (menit)",
            margin={"l": 10, "r": 10, "t": 25, "b": 10},
        )
        show_chart(fig_regression)

        selected_prediction = prediction_frame[challenger_name].astype(float)
        residuals = prediction_frame["Durasi aktual (menit)"].astype(float) - selected_prediction
        residual_frame = pd.DataFrame({
            "Durasi aktual (menit)": prediction_frame["Durasi aktual (menit)"],
            "Residual (menit)": residuals,
        })
        fig_residual = px.scatter(
            residual_frame, x="Durasi aktual (menit)", y="Residual (menit)",
            labels={"Durasi aktual (menit)": "Durasi aktual (menit)", "Residual (menit)": "Residual (menit)"},
            color_discrete_sequence=[COLORS["purple"]],
        )
        fig_residual.add_hline(y=0, line_dash="dash", line_color="#65758b")
        fig_residual.update_layout(
            height=380,
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
        )
        show_chart(fig_residual)

        available_importance_models = regression_result["feature_importance"]["Model"].drop_duplicates().tolist()
        if available_importance_models:
            default_importance = challenger_name if challenger_name in available_importance_models else available_importance_models[0]
            importance_model = st.selectbox(
                "Model untuk interpretasi fitur", available_importance_models,
                index=available_importance_models.index(default_importance),
            )
            importance_view = (
                regression_result["feature_importance"]
                .loc[lambda data: data["Model"].eq(importance_model)]
                .sort_values("Kenaikan MAE jika diacak (menit)")
            )
            fig_importance = px.bar(
                importance_view, x="Kenaikan MAE jika diacak (menit)", y="Fitur",
                orientation="h", error_x="Simpangan baku",
                labels={"Kenaikan MAE jika diacak (menit)": "Kenaikan MAE saat fitur diacak (menit)", "Fitur": "Fitur"},
                color_discrete_sequence=[COLORS["teal"]],
            )
            fig_importance.update_layout(
                height=360,
                margin={"l": 10, "r": 15, "t": 10, "b": 10},
            )
            show_chart(fig_importance)
            st.caption(
                "Permutation importance dihitung hanya pada validation. Nilai positif berarti pengacakan fitur "
                "menaikkan MAE; nilai sekitar nol atau negatif menunjukkan kontribusi prediksi belum jelas."
            )
        with st.expander("Definisi fitur regresi"):
            st.dataframe(regression_result["feature_dictionary"], use_container_width=True, hide_index=True)
        if challenger_score["MAE test (menit)"] >= baseline_score["MAE test (menit)"]:
            comparison = (
                f"Kandidat berbasis fitur terbaik menurut validation, {challenger_name}, "
                f"belum mengalahkan baseline MAE pada test "
                f"({challenger_score['MAE test (menit)']:.2f} vs {baseline_score['MAE test (menit)']:.2f} menit)."
            )
        else:
            comparison = (
                f"Kandidat berbasis fitur terbaik menurut validation, {challenger_name}, "
                "mengungguli baseline MAE pada test."
            )
        show_insight(
            f"Target mentah cocok {regression_result['target_match_rate']:.1%} dengan duration_minutes pada "
            f"{format_int(regression_result['target_match_rows'])} ID yang dapat dibandingkan. "
            f"Durasi 60 menit mencakup {regression_result['train_mode_share']:.1%} data train dan "
            f"{regression_result['test_baseline_value_share']:.1%} data test. Validation memilih "
            f"{selected_name}; {comparison} "
            "Dominasi 60 menit membuat baseline sangat kuat untuk MAE keseluruhan, sehingga kinerja juga "
            "ditampilkan per kelompok non-60 dan sesi panjang."
        )
        st.caption(
            f"Split outer kronologis: train sampai {regression_result['train_end']:%d %b %Y} "
            f"({format_int(regression_result['train_rows'])} sesi), test mulai "
            f"{regression_result['test_start']:%d %b %Y} ({format_int(regression_result['test_rows'])} sesi). "
            f"Validation dimulai {regression_result['validation_start']:%d %b %Y}; tanggal tidak dicampur antar split."
        )

    section("forecast", "Forecast jumlah sesi")
    st.markdown(
        '<div class="section-subtitle">Evaluasi walk-forward pada bulan lengkap: Naive, rata-rata tiga bulan, dan tren linear. Bulan parsial atau tanpa data tidak diperlakukan sebagai nol.</div>',
        unsafe_allow_html=True,
    )
    forecast_result = build_forecast(attendance_sessions)
    if forecast_result is None:
        st.info("Histori bulan lengkap belum cukup untuk evaluasi forecast.")
    else:
        method = forecast_result["method"]
        forecast_value = forecast_result["prediction"]
        score_table = forecast_result["scores"]
        naive_row = score_table.loc[score_table["Metode"].eq("Naive")].iloc[0]
        fm = st.columns(4)
        fm[0].metric("Periode estimasi", format_month(str(forecast_result["target_period"])))
        fm[1].metric("Estimasi sesi", format_int(round(forecast_value)))
        fm[2].metric("MAE Naive (seluruh backtest)", f'{naive_row["MAE seluruh uji (sesi)"]:.1f} sesi')
        fm[3].metric("MAE Naive (3 uji terbaru)", f'{naive_row["MAE 3 bulan terbaru (sesi)"]:.1f} sesi')

        history = forecast_result["history"]
        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(
            x=[period.to_timestamp() for period in history.index],
            y=history.values, mode="lines+markers", name="Aktual bulan lengkap",
            line={"color": COLORS["blue"], "width": 3},
            hovertemplate="%{x|%b %Y}<br>Aktual: %{y:.0f} sesi<extra></extra>",
        ))
        if forecast_result["latest_is_partial"]:
            partial_period = forecast_result["last_observed_period"]
            fig_forecast.add_trace(go.Scatter(
                x=[partial_period.to_timestamp()],
                y=[forecast_result["partial_value"]],
                mode="markers", name="Data terakhir (parsial)",
                marker={"color": COLORS["orange"], "size": 11, "symbol": "diamond"},
                hovertemplate="%{x|%b %Y}<br>Data parsial: %{y:.0f} sesi<extra></extra>",
            ))
        fig_forecast.add_trace(go.Scatter(
            x=[history.index[-1].to_timestamp(), forecast_result["target_period"].to_timestamp()],
            y=[history.iloc[-1], forecast_value],
            mode="lines+markers", name=f"Forecast {method}",
            line={"color": COLORS["purple"], "width": 3, "dash": "dash"},
            marker={"size": 9},
            hovertemplate="%{x|%b %Y}<br>Estimasi: %{y:.1f} sesi<extra></extra>",
        ))
        fig_forecast.update_layout(
            height=460,
            hovermode="x unified", xaxis_title="Bulan", yaxis_title="Jumlah sesi",
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
            legend={"orientation": "h", "y": -0.22},
        )
        show_chart(fig_forecast)

        st.markdown("**Perbandingan metode pada bulan uji yang sama**")
        st.dataframe(score_table.round(2), use_container_width=True, hide_index=True)
        recent_best = score_table.sort_values("MAE 3 bulan terbaru (sesi)", kind="stable").iloc[0]
        long_best = score_table.iloc[0]
        if recent_best["Metode"] == "Naive":
            recent_text = "Naive juga memiliki MAE terendah pada tiga bulan backtest terbaru."
        else:
            recent_text = (
                f"{recent_best['Metode']} memiliki MAE terendah pada tiga bulan terbaru "
                f"({recent_best['MAE 3 bulan terbaru (sesi)']:.1f} sesi); Naive tetap dipertahankan "
                "sebagai baseline sederhana dan mudah dijelaskan."
            )
        if long_best["Metode"] == "Naive":
            full_text = "Naive juga memiliki MAE terendah untuk seluruh periode backtest."
        else:
            full_text = (
                f"{long_best['Metode']} sedikit lebih baik secara MAE di seluruh backtest "
                f"({long_best['MAE seluruh uji (sesi)']:.1f} vs "
                f"{naive_row['MAE seluruh uji (sesi)']:.1f} sesi)."
            )
        show_insight(
            f"Naive membawa jumlah sesi dari bulan lengkap terakhir, yaitu "
            f"{format_month(str(forecast_result['history_end']))} dengan "
            f"{format_int(history.iloc[-1])} sesi. Metode ini tidak mengekstrapolasi lonjakan tren. "
            f"{full_text} {recent_text} Estimasi untuk "
            f"{format_month(str(forecast_result['target_period']))} adalah "
            f"{format_int(round(forecast_value))} sesi."
        )

        monthly_actuals = forecast_result["monthly_actuals"]
        april = pd.Period("2025-04", freq="M")
        may = pd.Period("2025-05", freq="M")
        if april in monthly_actuals.index and may in monthly_actuals.index:
            apr_row = monthly_actuals.loc[april]
            may_row = monthly_actuals.loc[may]
            delta = int(may_row["sessions"] - apr_row["sessions"])
            pct = (delta / apr_row["sessions"] * 100) if apr_row["sessions"] else np.nan

        st.caption(
            f"Walk-forward mencakup {forecast_result['backtest_month_count']} bulan uji yang sama untuk tiap metode, "
            f"mulai {format_month(forecast_result['backtest_start'])}. WAPE disertakan untuk membaca total error "
            "relatif terhadap volume; MAPE tidak dipakai karena tidak stabil saat aktual kecil atau nol. "
            "MASE tidak ditampilkan karena skala naive pada awal seri sangat kecil dan membuat nilainya tidak stabil. "
            "Sumber juga tidak memiliki penanda sesi batal atau jadwal ulang, jadi jumlah sesi mengikuti catatan absensi valid."
        )
        if forecast_result["unavailable_periods"]:
            missing_months = ", ".join(
                format_month(str(period)) for period in forecast_result["unavailable_periods"]
            )

        with st.expander("Rincian seri bulanan dan backtest"):
            st.markdown("**Seri aktual dan status kelengkapan**")
            st.dataframe(forecast_result["monthly_table"], use_container_width=True, hide_index=True)
            st.markdown("**Aktual dan prediksi per bulan uji**")
            st.dataframe(forecast_result["backtest_table"].round(2), use_container_width=True, hide_index=True)

    section("cluster", "Clustering aktivitas tutor")
    st.markdown(
        '<div class="section-subtitle">K-Means dengan fitur yang diskalakan: jumlah sesi, murid aktif, dan bulan aktif. Total jam ditampilkan sebagai konteks.</div>',
        unsafe_allow_html=True,
    )
    cluster_result = build_tutor_clusters(clean)
    if cluster_result is None:
        st.info("Jumlah tutor belum cukup untuk clustering.")
    else:
        fig_cluster = px.scatter(
            cluster_result["tutors"], x="jumlah_sesi", y="bulan_aktif", color="cluster",
            size="murid_aktif", hover_name="nama_tutor",
            hover_data={
                "jumlah_sesi": True, "total_jam": ":.1f", "murid_aktif": True,
                "bulan_aktif": True, "cluster": True,
            },
            labels={
                "jumlah_sesi": "Jumlah sesi", "total_jam": "Total jam mengajar",
                "murid_aktif": "Identitas murid aktif", "bulan_aktif": "Bulan aktif",
                "cluster": "Cluster",
            },
            color_discrete_sequence=CATEGORICAL_COLORS[:4],
            symbol="cluster",
        )
        fig_cluster.update_layout(
            height=500,
            xaxis={"title": "Jumlah sesi"}, yaxis={"title": "Bulan aktif"},
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
        )
        show_chart(fig_cluster)
        cluster_summary = cluster_result["summary"].copy()
        for column in ["rata_sesi", "rata_jam", "rata_murid_aktif", "rata_bulan_aktif"]:
            cluster_summary[column] = cluster_summary[column].round(1)
        cluster_summary = cluster_summary.rename(columns={
            "cluster": "Cluster", "jumlah_tutor": "Jumlah tutor",
            "rata_sesi": "Rata-rata sesi", "rata_jam": "Rata-rata jam",
            "rata_murid_aktif": "Rata-rata identitas murid aktif",
            "rata_bulan_aktif": "Rata-rata bulan aktif",
        })
        st.dataframe(cluster_summary, use_container_width=True, hide_index=True)
        st.markdown("**Evaluasi jumlah cluster dan kestabilan**")
        stability_display = cluster_result["stability"].copy()
        for column in stability_display.columns[1:]:
            stability_display[column] = stability_display[column].round(3)
        st.dataframe(stability_display, use_container_width=True, hide_index=True)
        st.caption(
            f"Setiap nilai diuji dengan {cluster_result['seed_count']} seed dan n_init=20. "
            "Silhouette yang lebih tinggi menunjukkan pemisahan lebih jelas; ARI mendekati 1 "
            "berarti hasil keanggotaan cluster konsisten antar-seed."
        )
        top_cluster = cluster_result["summary"].sort_values("rata_sesi", ascending=False).iloc[0]
        selected_stability = cluster_result["stability"].loc[
            cluster_result["stability"]["Jumlah cluster (k)"].eq(cluster_result["k"])
        ].iloc[0]
        show_insight(
            f"K-Means memilih k={cluster_result['k']} dengan rata-rata silhouette "
            f"{cluster_result['silhouette']:.3f} dari {cluster_result['seed_count']} seed; "
            f"ARI rata-rata antar-seed {selected_stability['ARI rata-rata antar-seed']:.3f} "
            "menunjukkan hasil stabil. Cluster dengan sesi terbanyak adalah "
            f"{top_cluster['cluster']} (rata-rata {top_cluster['rata_sesi']:.1f} sesi, aktif "
            f"{top_cluster['rata_bulan_aktif']:.1f} bulan). Cluster menggambarkan pola aktivitas, "
            "bukan kualitas tutor."
        )

    section("profil", "Profil dataset")
    with st.expander("Lihat profil dan contoh dataset"):
        profile = pd.DataFrame([
            {"Dataset": "Absensi mentah", "Baris": len(raw), "Kolom": len(raw.columns), "Sel kosong": int(raw.isna().sum().sum())},
            {"Dataset": "Absensi bersih", "Baris": len(clean_csv), "Kolom": len(clean_csv.columns), "Sel kosong": int(clean_csv.isna().sum().sum())},
            {"Dataset": "Catatan pertemuan", "Baris": len(notes), "Kolom": len(notes.columns), "Sel kosong": int(notes.isna().sum().sum())},
            {"Dataset": "Pertumbuhan murid", "Baris": len(growth), "Kolom": len(growth.columns), "Sel kosong": int(growth.isna().sum().sum())},
            {"Dataset": "Ringkasan dashboard", "Baris": len(fs), "Kolom": len(fs.columns), "Sel kosong": int(fs.isna().sum().sum())},
        ])
        st.dataframe(profile, use_container_width=True, hide_index=True)
        raw_tab, clean_tab, growth_tab = st.tabs(["Raw", "Clean", "Pertumbuhan bulanan"])
        with raw_tab:
            st.dataframe(raw.head(10), use_container_width=True, hide_index=True)
            st.caption("Sepuluh baris pertama dari absensi_gabungan.csv.")
        with clean_tab:
            st.dataframe(clean_csv.head(10), use_container_width=True, hide_index=True)
            st.caption("Sepuluh baris pertama dari absensi_clean.csv.")
        with growth_tab:
            st.dataframe(growth, use_container_width=True, hide_index=True)
            st.caption("Bulan tanpa sesi tercatat kosong, bukan jumlah murid aktual nol.")

    st.markdown(
        '<div class="note"><b>Catatan pembacaan:</b> jumlah murid aktif bulanan menggabungkan nama dan sekolah agar perubahan ID saat naik kelas tidak menggandakan hitungan. Sumber pendaftaran dihitung berdasarkan student_id karena kanal melekat pada ID tersebut. Dataset belum memuat nominal tagihan murid, sehingga omzet bimbel tidak dihitung.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    page()
