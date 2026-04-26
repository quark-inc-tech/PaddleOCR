# `training/source/` — committed source data for `rec_new` fine-tune

These files are copied from the AssessMeister sibling repo so the PaddleOCR training pipeline is self-contained. Total size kept small (~10 MB) so it's safe to commit. **Generated/derived data does NOT go here** — see `training/generated/` (gitignored).

## Contents

### Tracked in git

| File / dir | Bytes | Source in AssessMeister | Refresh command |
| --- | --: | --- | --- |
| `ppocr_keys_new.txt` | ~17 KB | `src/AssessMeister.Presentation.Wpf/Models/PaddleOcr/ppocr_keys_new.txt` | `cp <src>/.../ppocr_keys_new.txt training/source/` |
| `roomname_corpus.txt` | ~600 KB | `data/部屋名識別/roomname_fasttext_train_30000.txt` | `cp <src>/data/部屋名識別/roomname_fasttext_train_30000.txt training/source/roomname_corpus.txt` |
| `asm_files/*.asm` | ~9 MB | `data/asm/samples/*.asm` and `docs/raw/data/*.asm` | see below |

### Gitignored (too large for GitHub's 100 MB push limit) — fetch separately

| File | Bytes | Where to get it |
| --- | --: | --- |
| `det.onnx` | ~85 MB | Copy from `<assess>/src/AssessMeister.Presentation.Wpf/Models/PaddleOcr/det.onnx` |
| `japan_PP-OCRv3_mobile_rec_pretrained.pdparams` | ~119 MB | `wget https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/japan_PP-OCRv3_mobile_rec_pretrained.pdparams -O training/source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams` |

**Fetch script** (run once after a fresh `git clone`):

```powershell
# Windows / PowerShell
$src = "D:\Projects\Quark\Hashima\AssessMeister-ground-up"
$dst = "training\source"
Copy-Item "$src\src\AssessMeister.Presentation.Wpf\Models\PaddleOcr\det.onnx" $dst
Invoke-WebRequest `
    -Uri "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/japan_PP-OCRv3_mobile_rec_pretrained.pdparams" `
    -OutFile "$dst\japan_PP-OCRv3_mobile_rec_pretrained.pdparams"
```

```bash
# Linux / EC2
SRC=/path/to/AssessMeister-ground-up
DST=training/source
cp "$SRC/src/AssessMeister.Presentation.Wpf/Models/PaddleOcr/det.onnx" "$DST/"
wget -O "$DST/japan_PP-OCRv3_mobile_rec_pretrained.pdparams" \
    https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/japan_PP-OCRv3_mobile_rec_pretrained.pdparams
```

`asm_files/` holds **13 content-unique** ASM project files (gold-pair samples + working states + extended regression set). The AssessMeister repo actually contains 16 `.asm` files but 3 are byte-identical duplicates of others (Latin-named copies of Japanese-named files, and one sample stored under two different folder paths).

Currently included:

| File | Building / scenario |
| --- | --- |
| `01_woodhouse.asm` | 木造戸建 — wood detached house, gold sample |
| `01_mokuzou_kodate_diagram.asm` | Same building, different edit state |
| `01_mokuzou_kodate_diagram_working.asm` | Same building, working/in-progress state |
| `02_hashimasmartoffice.asm` | Hashima smart office, gold sample |
| `03_【非木造】店舗.asm` | Non-wood store |
| `03_【非木造】店舗_working.asm` | Non-wood store, working state |
| `04_【非木造】工場.asm` | Non-wood factory |
| `05_【木造】事務所.asm` | Wood office |
| `06_【非木造】ホテル.asm` | Non-wood hotel (largest sample) |
| `07_事務所店舗用建物.asm` | Mixed-use office/store |
| `テスト4（式場）.asm` | Test case: ceremony hall |
| `テスト３（倉庫）.asm` | Test case: warehouse |
| `sample_hikazei_genmen.asm` | Sample from 固定資産税課様 dataset (5.6 KB — may be label-only) |

Refresh whenever the AssessMeister side adds or relabels a project. The script below de-duplicates by content hash:

```powershell
$src = "D:\Projects\Quark\Hashima\AssessMeister-ground-up"
$dst = "D:\Projects\Quark\Hashima\PaddleOCR\training\source\asm_files"
Remove-Item "$dst\*.asm" -Force
$seen = @{}
Get-ChildItem -Path $src -Recurse -Filter "*.asm" | ForEach-Object {
    $hash = (Get-FileHash $_.FullName -Algorithm MD5).Hash
    if (-not $seen.ContainsKey($hash)) {
        $seen[$hash] = $_.Name
        Copy-Item $_.FullName "$dst\$($_.Name)"
    }
}
```

## Provenance + invariants

- `ppocr_keys_new.txt` is the **production charset** the AssessMeister WPF runtime expects (4399 chars + space). Do not modify — keeps the trained CRNN's output layer drop-in compatible. If AssessMeister updates the charset, refresh this file *and* re-train.
- `roomname_corpus.txt` is the same fastText corpus the room-name classifier uses. Includes ~25 k `__label__ROOM` lines (Japanese room names) and ~5 k `__label__OTHER` lines (digit-only fragments etc). The training scripts strip the `__label__` prefix before rendering.
- `asm_files/*.asm` are ZIP archives. The training scripts unpack them in memory; do not extract here.

## Why these files and not others

We deliberately *don't* commit:

- The 7 raw `*_diagram.pdf` files (~6 MB total) — they're already represented inside the ASM files as embedded base64 PNGs (`AssessMeister.Common,ASM.Diagram.json` → `Items[i].Image`).
- The Models-Archive `rec_japan.onnx` — fine-tune warm-start is currently set to "skip" (see plan); if we change our minds, fetch it on demand.
- The 81-PDF real-world corpus — too big (~150 MB) and only used for held-out evaluation, not training. Stays in AssessMeister.
