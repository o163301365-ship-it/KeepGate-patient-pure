# Data placement

## Zenodo pretreatment (8 patients)

1. Download Zenodo record 19123188 and set `ZENODO_RAW`.
2. Run `prepare_zenodo_liv.py` → expression maps under `$ZENODO_GP/gene_maps/`.
3. Tile and extract features into `$ZENODO_GP` (GigaPath) and `$ZENODO_CT` (CTransPath).
4. Copy or symlink `configs/global_markers2000.json` to `$ZENODO_GP/gene_list.json` if a script expects that filename beside the features.

Patients and slides: see `configs/patients.json`. Fold splits: `configs/protocol_patient_pure.json`.

## TCGA-LIHC pilot (10 slides)

Manifest of the paper’s 10 SVS barcodes: `examples/tcga_pilot_manifest.csv`.  
All are `01Z-00-DX1`. RNA is the same patient’s open GDC STAR `01A` file (analyte R), not a cut from the diagnostic slide. Pairing note: `docs/tcga_rnaseq_pairing.txt`.

Suggested layout:

```
$TCGA_ROOT/
  *.svs
  manifest.csv
  tcga_lihc_pilot_rnaseq/
    *.rna_seq.augmented_star_gene_counts.tsv
  work/          # created by tile / extract / predict
```

## What is intentionally not shipped

- Raw SVS / Visium / RNA matrices  
- Pretrained GigaPath / CTransPath weights  
- Trained checkpoints under `output/` (large; regenerate with the scripts or host separately on Zenodo/Release)
