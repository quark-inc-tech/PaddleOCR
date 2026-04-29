# v5 training assets

This directory holds the inputs for the PP-OCRv5 server fine-tuning pipeline.
None of the actual files are tracked in git — they are either too large for
GitHub's 100 MB per-file limit (the ONNX base models) or proprietary customer
data (the `.asm` plan files and their rendered PDFs). The `.gitignore` rule
that excludes them lives at the repo root:

```
/v5_training/*
!/v5_training/README.md
```

Only this README is committed. Populate the rest locally before running any
training or export script.

## Expected layout

```
v5_training/
├── README.md                                   (tracked)
├── base_models/                                (ignored)
│   ├── det_v5_server_base.onnx                 ~85 MB  detection base model
│   ├── rec_v5_server_base.onnx                 ~81 MB  recognition base model
│   └── ppocr_keys_v5_server_base.txt           ~92 KB  character dictionary
└── training_data/                              (ignored)
    ├── 01_woodhouse/
    │   ├── 01_woodhouse.asm                    AssessMeister project file
    │   └── 01_woodhouse.pdf                    rendered plan
    ├── 02_hashimasmartoffice/
    │   ├── 02_hashimasmartoffice.asm
    │   └── 02_hashimasmartoffice.pdf
    ├── 03_nonwood_shop/
    │   ├── 03_nonwood_shop.asm
    │   └── 03_nonwood_shop.pdf
    ├── 04_nonwood_factory/
    │   ├── 04_nonwood_factory.asm
    │   └── 04_nonwood_factory.pdf
    ├── 05_wood_office/
    │   ├── 05_wood_office.asm
    │   └── 05_wood_office.pdf
    ├── 06_nonwood_hotel/
    │   ├── 06_nonwood_hotel.asm
    │   └── 06_nonwood_hotel.pdf
    └── 07_office_shop_building/
        ├── 07_office_shop_building.asm
        └── 07_office_shop_building.pdf
```

## How to populate

- **`base_models/`** — copy the PP-OCRv5 server detection/recognition ONNX
  files and the character dictionary from the AssessMeister model bundle (or
  re-export them from a stock PP-OCRv5 server checkpoint with
  `tools/export_model.py` followed by `paddle2onnx`).
- **`training_data/`** — request the customer plan set from the AssessMeister
  team. Each project ships as an `.asm` file plus a rendered `.pdf`; both
  are needed for crop extraction and label generation.
