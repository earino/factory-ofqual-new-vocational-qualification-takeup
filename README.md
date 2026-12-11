---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-23fe993b8e95d660**

[Dataset website](https://earino.github.io/factory-ofqual-new-vocational-qualification-takeup/versions/v-23fe993b8e95d660/) · [GitHub release](https://github.com/earino/factory-ofqual-new-vocational-qualification-takeup/releases/tag/v-23fe993b8e95d660) · [Hugging Face](https://huggingface.co/datasets/earino/factory-ofqual-new-vocational-qualification-takeup/tree/v-23fe993b8e95d660) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 7b5c4c95e03c3200cd42e3637a085529e248537066894545349523e7349f3b65
<!-- /dataset-factory:links -->

# Will a newly accredited Ofqual vocational qualification reach at least five certificates in a quarter within its first two years?

Will a newly accredited vocational qualification reach a quarterly volume of at least five certificates within its first two years?

Derived from Ofqual (Office of Qualifications and Examinations Regulation). This is not its official product.

Prediction time: At the qualification's Operational Start Date, the date Ofqual defines as when it first became available to learners. Only register attributes on that record are inputs; the quarter containing the start date is excluded from the outcome window, and future certificate counts and end dates are not features.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.6818146738647253,
    "brier": 0.2640211893468642
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.2507793149233019
  },
  "calendar_identity": {
    "auc": 0.5,
    "brier": 0.2507793149233019
  }
}
```

## Limitations

- Current-vintage snapshot: the file is a 2026 extract, and register attributes and recognition numbers may reflect later corrections or mergers. This is retrospective research and does not prove what was operationally available at each historical launch.
- Multiple recognition numbers: the same qualification can appear under more than one recognition number. Grouping by qualification number and treating any row with an integer of 5 or more as positive can overstate or understate the milestone when awards are split across rows.
- Censored counts: values below five are published only as 'Fewer than 5'. The target treats those as below five, so a qualification with two sub-five reporting lines could be classified negative even if its true total reached five.
- No product-market covariates: the file lacks price, centre network, marketing spend, entry requirements, and predecessor-qualification links. The model is limited to register attributes known at launch.
- Scope and geography: the dataset excludes GCSEs, AS and A levels, apprenticeship end-point assessments, and T Levels, and covers England only. Results do not generalise to those qualifications or to Wales, Scotland, or Northern Ireland.
- Start-date quality: operational start dates are planned dates and may be revised. Using only complete post-start quarters avoids a partial first quarter, but late starts and later corrections can still shift the outcome window.
- Licence limits: OGL v3.0 does not cover personal data or third-party rights. Any CC0 dedication applies only to the derived construction; upstream Ofqual data remains OGL v3.0 and requires attribution.
- No metrics are claimed here. Target prevalence, split sizes, and class balance must be measured during construction, not assumed from this selection.
- Current-vintage 2026.3 extract; there is no full-row historical availability ledger, training_label_timing is unverified, and launch-time feature availability is assumed.
- Complete-case selection requires eight non-missing future quarterly counts, so eligibility is outcome-conditioned; late starts, revisions, and missing cells can change the population.
- Multiple recognition-number rows are collapsed; a qualification can be positive through one retained row even if another recognition row is blank or negative.
- Censoring: Fewer than 5 means 1-4, not zero. A qualification with multiple sub-five reporting lines could reach five in an unobserved total but be labelled negative.
- No product-market covariates such as price, centre network, marketing spend, entry requirements, or predecessor links are present.
- England scope; the publisher states GCSE, AS/A level, apprenticeship end-point assessments, and T Levels are excluded.
- Operational Start Dates are planned and may be revised; the start quarter is excluded, but late starts and corrections can still shift the eight-quarter window.
- No publication dates or known lag are supplied for the current vintage, so timing observations are empty and no historical forecasting claim is made.
- No metrics, prevalence, or split sizes are asserted here; the controller measures them from the produced CSVs.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
