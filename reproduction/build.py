import pathlib

import numpy as np
import pandas as pd

from source_io import fetch

SOURCE_URL = (
    'https://assets.publishing.service.gov.uk/media/'
    '6afb1e079be17c68c69ca925/'
    'regulated-qualifications-dataset-Jan-2012-to-present-England.csv'
)
SOURCE_NAME = 'ofqual-regulated-qualifications-england.csv'

ID_COLUMN = 'qualification_number'
TIME_COLUMN = 'start_date'
TARGET_COLUMN = 'target'
TARGET_THRESHOLD = 5
HORIZON_QUARTERS = 8

FEATURE_COLUMNS = [
    'qualification_type',
    'qualification_level',
    'sector_subject_area',
    'sub_sector_subject_area',
    'awarding_organisation',
]

COL_RECOGNITION = 'Recognition Number'
COL_ACRONYM = 'Acronym'
COL_NAME = 'Name'
COL_QUALIFICATION_NUMBER = 'Qualification Number'
COL_QUALIFICATION_TYPE = 'Qualification Type'
COL_QUALIFICATION_LEVEL = 'Qualification Level'
COL_SECTOR = 'Sector Subject Area Code With Description'
COL_SUBSECTOR = 'Sub Sector Subject Area Code With Description'
COL_START = 'Operational Start Date'

REQUIRED_BASE_COLUMNS = [
    COL_RECOGNITION,
    COL_ACRONYM,
    COL_NAME,
    COL_QUALIFICATION_NUMBER,
    COL_QUALIFICATION_TYPE,
    COL_QUALIFICATION_LEVEL,
    COL_SECTOR,
    COL_SUBSECTOR,
    COL_START,
]

SPLIT_WINDOWS = {
    'train': {'start': '2012-01-01T00:00:00.000', 'end': '2016-01-01T00:00:00.000'},
    'eval': {'start': '2018-01-01T00:00:00.000', 'end': '2020-01-01T00:00:00.000'},
    'holdout': {'start': '2022-01-01T00:00:00.000', 'end': '2024-10-01T00:00:00.000'},
}

OUTPUT_PATHS = (
    ('train', 'public/train.csv'),
    ('eval', 'public/eval.csv'),
    ('holdout', 'private/holdout.csv'),
)

CANDIDATE_START_YEARS = {
    '2012', '2013', '2014', '2015',
    '2018', '2019',
    '2022', '2023', '2024',
}


def _add_check(checks, name, observed, expected, passed, kind=None):
    item = {
        'check': name,
        'observed': str(observed)[:3600],
        'expected': str(expected)[:3600],
        'passed': bool(passed),
    }
    if kind is not None:
        item['kind'] = kind
    checks.append(item)
    if not item['passed']:
        message = name + '. Observed: ' + item['observed'] + '. Expected: ' + item['expected']
        raise AssertionError(message[:4000])
    return item


def _header_diag(headers, limit=2000):
    return ' | '.join(str(name) for name in headers)[:limit]


def _clean_text(series):
    out = series.astype('string').str.strip()
    blank = out.fillna('').eq('')
    not_set = out.str.casefold().fillna('').eq('not set')
    return out.mask(blank | not_set, pd.NA)


def _is_quarter_column(name):
    parts = str(name).split('.')
    return (
        len(parts) == 2
        and len(parts[0]) == 4
        and parts[0].isdigit()
        and parts[1] in {'1', '2', '3', '4'}
    )


def _quarter_sort_key(name):
    year, quarter = str(name).split('.')
    return (int(year), int(quarter))


def _expected_quarters():
    return [
        str(year) + '.' + str(quarter)
        for year in range(2012, 2027)
        for quarter in (1, 2, 3, 4)
        if not (year == 2026 and quarter > 3)
    ]


def _next_quarters(abs_quarter, horizon=HORIZON_QUARTERS):
    names = []
    for offset in range(1, horizon + 1):
        total = int(abs_quarter) + offset
        year = (total - 1) // 4
        quarter = (total - 1) % 4 + 1
        names.append(str(year) + '.' + str(quarter))
    return names


def _trim_fraction(value):
    if not isinstance(value, str):
        return value
    head, separator, tail = value.partition('.')
    if not separator:
        return value
    if tail.isdigit() and len(tail) > 6:
        return head + '.' + tail[:6]
    return value


def _parse_start_dates(series):
    try:
        return pd.to_datetime(series, errors='coerce', format='mixed')
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors='coerce')


def _awarding_organisation(recognition_number, acronym, name):
    parts = []
    for value in (recognition_number, acronym, name):
        if value is None:
            continue
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            parts.append(text)
    return ' | '.join(parts)


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)

    checks = []

    source_path = pathlib.Path(fetch(SOURCE_URL, cache, SOURCE_NAME))
    size_bytes = source_path.stat().st_size if source_path.exists() else 0
    _add_check(
        checks,
        'publisher download is a nonempty CSV file',
        'selected archive member ' + source_path.name + '; bytes ' + str(size_bytes),
        'a nonempty local file returned by source_io.fetch from the published Ofqual dataset URL',
        size_bytes > 0,
    )

    header_frame = pd.read_csv(source_path, nrows=0, dtype=str, encoding='utf-8-sig')
    headers = [str(column) for column in header_frame.columns]
    header_diag = _header_diag(headers)

    missing_base = [name for name in REQUIRED_BASE_COLUMNS if name not in headers]
    _add_check(
        checks,
        'required publisher columns are present under their exact names',
        'selected archive member ' + source_path.name
        + '; observed headers ' + header_diag
        + '; missing names ' + str(missing_base),
        'all required publisher fields present: ' + str(REQUIRED_BASE_COLUMNS),
        not missing_base,
    )

    quarter_columns = sorted(
        [name for name in headers if _is_quarter_column(name)],
        key=_quarter_sort_key,
    )
    expected_quarters = _expected_quarters()
    missing_quarters = [name for name in expected_quarters if name not in headers]
    _add_check(
        checks,
        'quarterly certificate columns cover 2012.1 through 2026.3',
        'selected archive member ' + source_path.name
        + '; quarterly column count ' + str(len(quarter_columns))
        + '; first quarterly name ' + str(quarter_columns[0] if quarter_columns else None)
        + '; last quarterly name ' + str(quarter_columns[-1] if quarter_columns else None)
        + '; missing quarterly names ' + str(missing_quarters[:30]),
        'every calendar quarter column from 2012.1 through 2026.3 is present in the header',
        not missing_quarters,
    )

    use_columns = REQUIRED_BASE_COLUMNS + quarter_columns
    df = pd.read_csv(
        source_path,
        dtype=str,
        keep_default_na=False,
        na_values=[],
        usecols=use_columns,
        low_memory=False,
        encoding='utf-8-sig',
    )

    start_raw = df[COL_START].astype('string').str.strip()
    start_raw = start_raw.mask(
        start_raw.fillna('').eq('') | start_raw.str.casefold().fillna('').eq('not set'),
        pd.NA,
    )
    start_trimmed = start_raw.map(_trim_fraction)
    start_dt = _parse_start_dates(start_trimmed).dt.normalize()

    start_year_prefix = start_raw.str.slice(0, 4).fillna('')
    unresolved = start_raw.notna() & start_dt.isna()
    unresolved_relevant = unresolved & start_year_prefix.isin(CANDIDATE_START_YEARS)
    unresolved_samples = start_raw[unresolved_relevant].head(5).tolist()
    _add_check(
        checks,
        'operational start dates in candidate frozen years parse to calendar dates',
        'selected archive member ' + source_path.name
        + '; unparsed start dates in candidate years ' + str(int(unresolved_relevant.sum()))
        + '; unparsed start dates overall ' + str(int(unresolved.sum()))
        + '; samples ' + str(unresolved_samples),
        'every nonblank Operational Start Date whose first four characters are a frozen candidate year parses as a date',
        int(unresolved_relevant.sum()) == 0,
    )

    work = pd.DataFrame(index=df.index)
    work['qualification_number'] = _clean_text(df[COL_QUALIFICATION_NUMBER])
    work['recognition_number'] = _clean_text(df[COL_RECOGNITION])
    work['acronym'] = _clean_text(df[COL_ACRONYM])
    work['name'] = _clean_text(df[COL_NAME])
    work['qualification_type'] = _clean_text(df[COL_QUALIFICATION_TYPE])
    work['qualification_level'] = _clean_text(df[COL_QUALIFICATION_LEVEL])
    work['sector_subject_area'] = _clean_text(df[COL_SECTOR])
    work['sub_sector_subject_area'] = _clean_text(df[COL_SUBSECTOR])
    work['start_date'] = start_dt
    work['split'] = pd.Series(pd.NA, index=df.index, dtype='string')

    for split_name, window in SPLIT_WINDOWS.items():
        window_start = pd.Timestamp(window['start'])
        window_end = pd.Timestamp(window['end'])
        inside = (start_dt >= window_start) & (start_dt < window_end)
        work.loc[inside, 'split'] = split_name

    in_window = work['split'].notna()
    required_for_rows = [
        'qualification_number',
        'qualification_type',
        'qualification_level',
        'sector_subject_area',
        'sub_sector_subject_area',
        'recognition_number',
    ]
    metadata_complete = work[required_for_rows].notna().all(axis=1)
    base_mask = in_window & metadata_complete
    n_base = int(base_mask.sum())
    missing_in_window = {
        field: int((in_window & work[field].isna()).sum()) for field in required_for_rows
    }
    _add_check(
        checks,
        'launch metadata and recognition identity are complete on retained rows',
        'rows inside the frozen windows ' + str(int(in_window.sum()))
        + '; retained recognition rows ' + str(n_base)
        + '; missing values inside the windows by field ' + str(missing_in_window),
        'at least one recognition row inside the frozen windows carries Qualification Number, Qualification Type, Qualification Level, Sector Subject Area Code With Description, Sub Sector Subject Area Code With Description and Recognition Number',
        n_base > 0,
    )

    base_index = np.flatnonzero(base_mask.to_numpy())
    base_start = work.loc[base_mask, 'start_date']
    base_years = base_start.dt.year.to_numpy().astype('int64')
    base_months = base_start.dt.month.to_numpy().astype('int64')
    base_abs_quarter = base_years * 4 + ((base_months - 1) // 3 + 1)

    quarter_position = {name: index for index, name in enumerate(quarter_columns)}
    horizon_by_quarter = {}
    missing_horizon_names = set()
    for abs_quarter in sorted({int(value) for value in base_abs_quarter}):
        positions = []
        for name in _next_quarters(abs_quarter):
            position = quarter_position.get(name)
            if position is None:
                missing_horizon_names.add(name)
                positions.append(-1)
            else:
                positions.append(position)
        horizon_by_quarter[abs_quarter] = positions

    missing_horizon_list = sorted(missing_horizon_names)
    _add_check(
        checks,
        'every retained start quarter has all eight post-start quarter columns',
        'selected archive member ' + source_path.name
        + '; missing horizon quarter names ' + str(missing_horizon_list[:30])
        + '; observed headers ' + header_diag,
        'the eight complete quarters after each retained start quarter all exist in the header',
        not missing_horizon_list,
    )

    horizon_positions = np.array(
        [horizon_by_quarter[int(value)] for value in base_abs_quarter], dtype=np.int64
    )
    quarter_matrix = df[quarter_columns].to_numpy(dtype=object)
    cells = quarter_matrix[base_index[:, None], horizon_positions]

    flat_cells = pd.Series(cells.reshape(-1), dtype='object').astype('string')
    normalised = flat_cells.str.replace(chr(160), ' ', regex=False).str.strip()
    blank_cell = normalised.fillna('').eq('')
    not_set_cell = normalised.str.casefold().fillna('').eq('not set')
    censored_cell = normalised.str.casefold().fillna('').eq('fewer than 5')
    missing_flag = (blank_cell | not_set_cell).to_numpy()
    censored_flag = censored_cell.to_numpy()
    numeric = pd.to_numeric(
        normalised.fillna('').str.replace(',', '', regex=False), errors='coerce'
    ).to_numpy(dtype='float64')
    with np.errstate(invalid='ignore'):
        numeric_finite = np.isfinite(numeric)
        numeric_flag = numeric_finite & (numeric >= 0.0) & (numeric == np.floor(numeric))
    invalid_flag = ~(missing_flag | censored_flag | numeric_flag)

    cell_shape = (int(base_abs_quarter.shape[0]), HORIZON_QUARTERS)
    missing_matrix = missing_flag.reshape(cell_shape)
    censored_matrix = censored_flag.reshape(cell_shape)
    numeric_matrix = numeric.reshape(cell_shape)
    numeric_ok_matrix = numeric_flag.reshape(cell_shape)
    invalid_matrix = invalid_flag.reshape(cell_shape)

    dropped_blank = missing_matrix.any(axis=1)
    keep = ~dropped_blank
    _add_check(
        checks,
        'retained recognition rows have a complete eight-quarter outcome window',
        'candidate recognition rows ' + str(cell_shape[0])
        + '; kept recognition rows ' + str(int(keep.sum()))
        + '; dropped for a blank or Not set outcome cell ' + str(int(dropped_blank.sum())),
        'at least one recognition row inside the frozen windows has all eight post-start quarterly cells populated',
        int(keep.sum()) > 0,
    )

    kept_cells = cells[keep]
    kept_numeric = numeric_matrix[keep]
    kept_numeric_ok = numeric_ok_matrix[keep]
    kept_censored = censored_matrix[keep]
    kept_ids = work.loc[base_mask, 'qualification_number'].to_numpy()[keep]
    kept_horizon_positions = horizon_positions[keep]

    invalid_kept = int(invalid_matrix[keep].sum())
    bad_positions = np.argwhere(invalid_matrix[keep])
    bad_samples = []
    for row_index, cell_index in bad_positions[:5]:
        column_name = quarter_columns[kept_horizon_positions[row_index, cell_index]]
        bad_samples.append(
            str(kept_ids[row_index])
            + ' quarter ' + str(column_name)
            + ' value ' + repr(kept_cells[row_index, cell_index])
        )
    _add_check(
        checks,
        'populated outcome cells of retained rows use the published certificate-count forms',
        'invalid populated cells ' + str(invalid_kept) + '; samples ' + str(bad_samples),
        'each populated cell is a nonnegative whole certificate count, or the published censored token Fewer than 5',
        invalid_kept == 0,
    )

    zero_count = int(np.sum(kept_numeric_ok & (kept_numeric == 0)))
    censored_count = int(np.sum(kept_censored))
    at_least_five_count = int(np.sum(kept_numeric_ok & (kept_numeric >= TARGET_THRESHOLD)))
    below_five_count = int(
        np.sum(kept_numeric_ok & (kept_numeric > 0) & (kept_numeric < TARGET_THRESHOLD))
    )
    numeric_examples = [
        str(value)
        for value in kept_cells[kept_numeric_ok & (kept_numeric >= TARGET_THRESHOLD)][:5]
    ]
    censored_examples = [str(value) for value in kept_cells[kept_censored][:5]]
    _add_check(
        checks,
        'certificate-count unit and five-certificate threshold frame',
        'retained cells ' + str(int(keep.sum()) * HORIZON_QUARTERS)
        + '; zero counts ' + str(zero_count)
        + '; censored Fewer than 5 cells ' + str(censored_count)
        + '; counts at or above five ' + str(at_least_five_count)
        + '; whole counts from one to four ' + str(below_five_count)
        + '; count examples ' + str(numeric_examples)
        + '; censored examples ' + str(censored_examples),
        'published quarterly values are certificate counts rounded to the nearest five, where 0 is a true zero, Fewer than 5 covers one to four certificates, and any whole count of at least five certificates per quarter meets the frozen threshold',
        int(keep.sum()) > 0 and invalid_kept == 0,
        kind='unit',
    )

    positive_matrix = kept_numeric_ok & (kept_numeric >= TARGET_THRESHOLD)
    row_positive = positive_matrix.any(axis=1)

    base_frame = work.loc[base_mask]
    kept = pd.DataFrame({
        'qualification_number': base_frame['qualification_number'].to_numpy()[keep],
        'recognition_number': base_frame['recognition_number'].to_numpy()[keep],
        'acronym': base_frame['acronym'].to_numpy()[keep],
        'name': base_frame['name'].to_numpy()[keep],
        'qualification_type': base_frame['qualification_type'].to_numpy()[keep],
        'qualification_level': base_frame['qualification_level'].to_numpy()[keep],
        'sector_subject_area': base_frame['sector_subject_area'].to_numpy()[keep],
        'sub_sector_subject_area': base_frame['sub_sector_subject_area'].to_numpy()[keep],
        'start_date': base_start.to_numpy()[keep],
        'split': base_frame['split'].to_numpy()[keep],
        'row_positive': row_positive,
    })

    anchor_positions = kept.groupby('qualification_number', sort=False)['start_date'].idxmin()
    anchor_split = kept.loc[anchor_positions].set_index('qualification_number')['split']
    kept['anchor_split'] = kept['qualification_number'].map(anchor_split)
    same_window = (
        kept['split'].astype('string').fillna('')
        == kept['anchor_split'].astype('string').fillna('')
    )
    same_window_values = same_window.to_numpy(dtype=bool)
    rows_in_other_windows = int((~same_window_values).sum())
    kept = kept.loc[same_window_values].copy()

    split_per_qualification = kept.groupby('qualification_number')['split'].nunique()
    multi_split = int((split_per_qualification > 1).sum())
    _add_check(
        checks,
        'each qualification number is assigned to exactly one frozen split window',
        'retained qualification numbers ' + str(int(kept['qualification_number'].nunique()))
        + '; recognition rows dropped because their start fell in a different frozen window than the qualification anchor '
        + str(rows_in_other_windows)
        + '; qualifications with more than one window ' + str(multi_split),
        'after anchoring on the earliest retained start date, every remaining recognition row lies in the same frozen split window as its qualification number',
        multi_split == 0,
    )

    kept['sort_recognition'] = kept['recognition_number'].astype('string').fillna('').astype(str)
    kept['sort_acronym'] = kept['acronym'].astype('string').fillna('').astype(str)
    kept['sort_name'] = kept['name'].astype('string').fillna('').astype(str)
    kept = kept.sort_values(
        ['qualification_number', 'sort_recognition', 'sort_acronym', 'sort_name'],
        kind='mergesort',
    )

    first_rows = kept.drop_duplicates('qualification_number', keep='first').set_index(
        'qualification_number'
    )
    any_positive = kept.groupby('qualification_number', sort=False)['row_positive'].any()

    out = pd.DataFrame({'qualification_number': first_rows.index.astype(str)})
    out['qualification_type'] = first_rows['qualification_type'].to_numpy()
    out['qualification_level'] = first_rows['qualification_level'].to_numpy()
    out['sector_subject_area'] = first_rows['sector_subject_area'].to_numpy()
    out['sub_sector_subject_area'] = first_rows['sub_sector_subject_area'].to_numpy()
    out['awarding_organisation'] = [
        _awarding_organisation(recognition, acronym, name)
        for recognition, acronym, name in zip(
            first_rows['recognition_number'].to_numpy(),
            first_rows['acronym'].to_numpy(),
            first_rows['name'].to_numpy(),
        )
    ]
    out['start_date'] = first_rows['start_date'].dt.strftime('%Y-%m-%d').to_numpy()
    out['target'] = (
        any_positive.reindex(first_rows.index).fillna(False).astype(int).to_numpy()
    )
    out['split'] = first_rows['split'].to_numpy()

    duplicate_ids = int(out['qualification_number'].duplicated().sum())
    _add_check(
        checks,
        'qualification number is a unique stable row identifier',
        'constructed rows ' + str(len(out)) + '; duplicate qualification numbers ' + str(duplicate_ids),
        'zero duplicate qualification_number values after collapsing recognition rows',
        duplicate_ids == 0,
    )

    missing_features = {name: int(out[name].isna().sum()) for name in FEATURE_COLUMNS}
    empty_features = {
        name: int(out[name].astype('string').fillna('').str.strip().eq('').sum())
        for name in FEATURE_COLUMNS
    }
    _add_check(
        checks,
        'declared feature columns are populated on every constructed row',
        'missing value counts ' + str(missing_features) + '; empty string counts ' + str(empty_features),
        'each of the five declared features has a non-empty value on every constructed row',
        all(value == 0 for value in missing_features.values())
        and all(value == 0 for value in empty_features.values()),
    )

    target_counts = {
        int(key): int(value) for key, value in out['target'].value_counts().sort_index().items()
    }
    target_values = sorted(target_counts)
    _add_check(
        checks,
        'target column is binary and never an unknown outcome',
        'target values ' + str(target_values) + '; target counts ' + str(target_counts)
        + '; rows ' + str(len(out)),
        'only the values 0 and 1 appear and every constructed row carries one of them',
        set(target_values).issubset({0, 1}) and out['target'].notna().all(),
    )

    expected_columns = [ID_COLUMN] + FEATURE_COLUMNS + [TIME_COLUMN, TARGET_COLUMN]
    final = out[expected_columns].copy()
    final[TARGET_COLUMN] = final[TARGET_COLUMN].astype(int)
    _add_check(
        checks,
        'constructed table carries exactly the declared columns',
        'constructed columns ' + str(list(final.columns)),
        'exact declared column order ' + str(expected_columns),
        list(final.columns) == expected_columns,
    )

    written = {}
    split_stats = {}
    split_ok = True
    for split_name, relative_path in OUTPUT_PATHS:
        window = SPLIT_WINDOWS[split_name]
        mask = out['split'].astype('string').eq(split_name).to_numpy()
        subset = final.loc[mask].copy()
        subset = subset.sort_values([TIME_COLUMN, ID_COLUMN], kind='mergesort')
        target_path = output / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        subset.to_csv(target_path, index=False)
        readback_columns = [str(name) for name in pd.read_csv(target_path, nrows=0).columns]
        if len(subset):
            dates = pd.to_datetime(subset[TIME_COLUMN], errors='coerce')
            inside_window = bool(
                dates.notna().all()
                and (dates >= pd.Timestamp(window['start'])).all()
                and (dates < pd.Timestamp(window['end'])).all()
            )
        else:
            inside_window = False
        split_stats[split_name] = {
            'path': relative_path,
            'rows': int(len(subset)),
            'positives': int(subset[TARGET_COLUMN].sum()) if len(subset) else 0,
            'min_start_date': str(subset[TIME_COLUMN].min()) if len(subset) else None,
            'max_start_date': str(subset[TIME_COLUMN].max()) if len(subset) else None,
            'columns_match': readback_columns == expected_columns,
            'inside_window': inside_window,
        }
        written[split_name] = subset
        if not (len(subset) > 0 and readback_columns == expected_columns and inside_window):
            split_ok = False

    _add_check(
        checks,
        'written split files are nonempty, keep the declared columns and respect the frozen windows',
        'split statistics ' + str(split_stats),
        'each of public/train.csv, public/eval.csv and private/holdout.csv has at least one row, the exact declared columns, and start dates inside its half-open window',
        split_ok,
    )

    identifier_sets = {
        name: set(written[name][ID_COLUMN].astype(str)) for name in written
    }
    overlap = {
        'train_eval': len(identifier_sets['train'] & identifier_sets['eval']),
        'train_holdout': len(identifier_sets['train'] & identifier_sets['holdout']),
        'eval_holdout': len(identifier_sets['eval'] & identifier_sets['holdout']),
    }
    _add_check(
        checks,
        'qualification numbers do not straddle the frozen splits',
        'identifier overlaps between written splits ' + str(overlap),
        'no qualification number appears in more than one written split',
        all(value == 0 for value in overlap.values()),
    )

    return checks
