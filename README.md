# Will this hotel booking be cancelled?

Final project for **FEE308 Data Mining** (İstanbul Topkapı University, Fall 2026–27).

We predict, at the moment a booking is made, whether it will be cancelled. A hotel's revenue
manager can use the predicted risk to decide where to overbook, when to ask for a deposit and
which guests to contact before arrival.

| | |
|---|---|
| **Route** | Classification (binary) |
| **Target** | `is_canceled`: 1 = cancelled or no-show (37.0%), 0 = stayed (63.0%) |
| **Dataset** | Hotel Booking Demand [1]: 119,390 bookings × 32 columns, two hotels in Portugal, 2015–2017 |
| **Models** | Majority-class baseline; logistic regression, k-NN, decision tree; random forest, histogram gradient boosting |
| **Feature selection** | Filter (mutual information) and embedded (L1 logistic regression), each compared with the full feature set |
| **Metrics** | PR-AUC (primary), F1 and recall for the cancelled class, ROC-AUC (mean ± sd over 5 CV folds; each final model is scored once on the held-out test set) |

## Main result

**Expected PR-AUC on new bookings: about 0.91** (0.909 ± 0.004 in a grouped 5-fold CV on the training set, where
identical bookings stay in the same fold). The majority-class baseline scores PR-AUC 0.371 and F1 0.

The best model is a random forest. The final models of the two paths, one with filter selection (path 1, 80 columns)
and one with L1 selection (path 2, about 57 columns), are almost equal in repeated CV (PR-AUC 0.935 ± 0.002 for both,
path 1 is better by 0.0007). By our rule, the highest mean CV PR-AUC, path 1 is the overall winner.

With a random split its scores are higher, because about a third of the test bookings have an identical twin in the
training data: CV PR-AUC 0.935, test PR-AUC 0.938 and F1 0.849 (precision 0.835, recall 0.864 at threshold 0.49).
The guest's `country` adds about 0.03 PR-AUC, and it may be filled in only at check-in. The report explains all checks
and limits.

## Team

Group name: **NonRefundable**

| Name | Student number | Responsibility |
|---|---|---|
| Mikhail Savushkin | 23040102083 | EDA, shared preprocessing, modelling path 1 (filter selection), report, video |
| Ahmet Sait Almış | 23040102057 | Modelling path 2 (embedded selection), final comparison, threshold and test evaluation, subgroup and leakage checks, video |

Both members use the same cleaned data, train/test split, CV folds and metrics
(`src/preprocessing.py`), so the two paths can be compared fairly.

## Repository structure

```
├── data/                 # raw CSV goes here (not committed, see "Setup")
├── notebooks/            # four notebooks, named after their authors
├── src/
│   ├── download_data.py  # downloads and checks the dataset
│   └── preprocessing.py  # shared cleaning, split, CV folds and preprocessing pipeline
├── results/              # CV and test result tables written by the notebooks (CSV)
├── report/               # proposal, final report (PDF) and figures/
├── presentation/         # presentation video (.mp4, under 100 MB)
├── requirements.txt
└── README.md
```

## Setup

You need Python 3.12. Run these commands from the repository folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
```

The last command saves `data/hotels.csv` and checks that it has 119,390 rows and 32 columns.
The data is not stored in this repository.

## Reproducing the results

Run the four notebooks from top to bottom, in this order. Open them with `jupyter lab` (or
`jupyter notebook`) from the repository folder, or run them all from the terminal:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    MikhailSavushkin_23040102083_NonRefundable_FEE308_1.ipynb \
    MikhailSavushkin_23040102083_NonRefundable_FEE308_2.ipynb \
    AhmetSaitAlmis_23040102057_NonRefundable_FEE308_1.ipynb \
    AhmetSaitAlmis_23040102057_NonRefundable_FEE308_2.ipynb
```

| # | Notebook | Content | Run time |
|---|---|---|---|
| 1 | `MikhailSavushkin_23040102083_NonRefundable_FEE308_1.ipynb` | data, data dictionary, split and folds, leakage, EDA | under 1 min |
| 2 | `MikhailSavushkin_23040102083_NonRefundable_FEE308_2.ipynb` | path 1: filter selection (mutual information), six models | about 55 min |
| 3 | `AhmetSaitAlmis_23040102057_NonRefundable_FEE308_1.ipynb` | path 2: embedded selection (L1 logistic regression), six models | about 40 min |
| 4 | `AhmetSaitAlmis_23040102057_NonRefundable_FEE308_2.ipynb` | final comparison, threshold, test set, leakage, subgroup and duplicate checks | about 25 min |

All four take about 2 hours on a laptop with 16 GB RAM. The heavy searches use at most 4 CPU cores
(`N_JOBS` in `src/preprocessing.py`). Notebooks 3 and 4 read the result tables written by the
notebooks before them, so keep the order.

Where to find the output:

- `results/path1_filter_cv.csv`, `results/path2_embedded_cv.csv`: CV results (mean and sd over 5 folds) of every model and feature set.
- `results/path1_filter_test.csv`, `results/path2_embedded_test.csv`: test results of the final model of each path
  at threshold 0.5. The final comparison notebook loads them and adds the winner's test metrics at threshold 0.49.
- `results/team_table.csv`: the team table of the report.
- `report/figures/`: all figures used in the notebooks and the report.

Every notebook uses the same split (stratified 80/20) and the same stratified 5-fold CV, both with
`random_state=42`. All models also use `random_state=42`, so a new run gives the same numbers.
Only the run times change.

## Leak-free rules we follow

- The test set is split off first. Each final model is scored on the test set once, after every choice was made
  with cross-validation on the training set.
- Columns known only after the outcome are dropped: `reservation_status`,
  `reservation_status_date` and `assigned_room_type`.
- Imputation, encoding, scaling and feature selection are inside a scikit-learn `Pipeline`,
  fitted on the training folds only.
- Hyperparameters and the decision threshold are chosen with cross-validation on the training
  set, never on the test set.

## File naming (from the Project Brief)

Files start with the name and student number of the member who submits them (for a notebook, the
member who wrote it), then the group name:

| Deliverable | File name |
|---|---|
| Proposal | `<StudentName>_<StudentNumber>_<GroupName>_FEE308_ProjectOutline.pdf` |
| Report | `<StudentName>_<StudentNumber>_<GroupName>_FEE308_ProjectReport.pdf` |
| Notebooks | `<StudentName>_<StudentNumber>_<GroupName>_FEE308_1.ipynb`, `…_2.ipynb`, … |
| Video | `<StudentName>_<StudentNumber>_<GroupName>_FEE308_Presentation.mp4` |

## Presentation video

YouTube: https://www.youtube.com/watch?v=njzE_33919Q

The .mp4 file is in `presentation/`.

## Dataset and licence

Hotel Booking Demand, by Nuno Antonio, Ana de Almeida and Luís Nunes [1], published under the
CC BY 4.0 licence. We use the combined CSV of both hotels from the TidyTuesday repository [2].
The original authors removed all hotel and customer identifiers.

## References

[1] N. Antonio, A. de Almeida, and L. Nunes, "Hotel booking demand datasets," *Data in Brief*,
vol. 22, pp. 41–49, 2019, doi: [10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126).

[2] R for Data Science Online Learning Community, "Hotels," TidyTuesday, GitHub, 2020. [Online].
Available: https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11
