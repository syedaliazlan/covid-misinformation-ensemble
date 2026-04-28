# Data

This project uses the CONSTRAINT shared-task dataset for COVID-19 fake news detection in English. The dataset is not redistributed in this repository.

## Obtaining the data

The CONSTRAINT dataset was released as part of the CONSTRAINT 2021 shared task at AAAI:

> Patwa, P. *et al.* (2021). *Fighting an Infodemic: COVID-19 Fake News Dataset*. CONSTRAINT 2021.

The original distribution is available through the shared-task organisers. Search for "CONSTRAINT COVID-19 Fake News Detection in English" to locate the most current public mirror.

## Expected files

After obtaining the dataset, place the following files into this `data/` directory:

```
data/
├── Constraint_English_Train.csv     n = 6420
├── Constraint_English_Val.csv       n = 2140
└── Constraint_English_Test.csv      n = 2140
```

Each file is a CSV with columns:

| Column | Description |
|---|---|
| `id` | Integer identifier for the record. |
| `tweet` | The text content (a tweet or short article). |
| `label` | One of `real` or `fake`. |

The pipeline assumes these exact filenames and columns. If your filenames differ, edit `run.py` accordingly or rename the files to match.

## Why the data is not in the repository

The CONSTRAINT dataset is distributed under terms that permit research use but not free redistribution. This repository follows that convention by leaving the `data/` directory empty in version control.
