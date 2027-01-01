"""
Prepare TCIA `Prostate-MRI-US-Biopsy` external validation cohort:
1. Parses official `TCIA-Biopsy-Data_2020-07-14.xlsx` to compute patient-level
   csPCa ground truth (`ISUP >= 2` <-> max Gleason sum >= 7, i.e., >= 3+4),
   PSA (ng/mL), Prostate Volume (cc), and PSAD.
2. Matches each patient's downloaded DICOM MR series (via `idc-index` metadata)
   to `T2W`, `ADC`, and `HBV` (calculated high-b-value / b=1400 DWI) within the
   same `StudyInstanceUID`, and extracts `PatientAge` from DICOM headers.
3. Converts matched DICOM series to `.mha` using `SimpleITK.ImageSeriesReader`.
4. Writes `/workspace/data/tcia_prostate_mri_us_biopsy/tcia_manifest.csv`
   directly compatible with `scripts/evaluate_external_zero_shot.py`.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from idc_index import index

TCIA_ROOT = Path("/workspace/data/tcia_prostate_mri_us_biopsy")
DICOM_ROOT = TCIA_ROOT / "dicom"
MHA_ROOT = TCIA_ROOT / "mha"
BIOPSY_XLSX = TCIA_ROOT / "metadata" / "TCIA-Biopsy-Data_2020-07-14.xlsx"
MANIFEST_OUT = TCIA_ROOT / "tcia_manifest.csv"


def _classify_series(desc: str) -> str | None:
    d = str(desc or "").lower()
    if "adc" in d:
        return "adc"
    if any(k in d for k in ("calc_bval", "1400", "hbv", "high_b", "b_1400", "b1400")):
        return "hbv"
    if "t2" in d and ("ax" in d or "tra" in d) and "cor" not in d and "sag" not in d:
        return "t2w"
    return None


def _parse_dicom_age(age_str: str | None) -> float:
    if not age_str:
        return float("nan")
    m = re.search(r"(\d+)", str(age_str))
    if not m:
        return float("nan")
    val = float(m.group(1))
    return val if 18.0 <= val <= 110.0 else float("nan")


def _convert_series_to_mha(series_dir: Path, out_mha: Path) -> tuple[bool, float]:
    """Convert a DICOM series folder to .mha and return (ok, patient_age)."""
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(series_dir))
    if not dicom_names:
        return False, float("nan")

    # Read PatientAge from first slice metadata
    age_val = float("nan")
    try:
        meta_reader = sitk.ImageFileReader()
        meta_reader.SetFileName(dicom_names[0])
        meta_reader.ReadImageInformation()
        if meta_reader.HasMetaDataKey("0010|1010"):
            age_val = _parse_dicom_age(meta_reader.GetMetaData("0010|1010"))
    except Exception:
        pass

    if not out_mha.exists():
        reader.SetFileNames(dicom_names)
        img = reader.Execute()
        out_mha.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(img, str(out_mha), useCompression=True)
    return True, age_val


def _index_dicom_series_dirs(dicom_root: Path) -> dict[str, Path]:
    """Map SeriesInstanceUID -> local directory containing its DICOM files."""
    uid_to_dir: dict[str, Path] = {}
    for d in dicom_root.rglob("*"):
        if d.is_dir() and any(d.glob("*.dcm")):
            key = d.name[3:] if d.name.startswith("MR_") else d.name
            uid_to_dir[key] = d
    return uid_to_dir


def main() -> None:
    print("[1/4] Parsing TCIA biopsy spreadsheet...", flush=True)
    bx = pd.read_excel(BIOPSY_XLSX)
    bx["PatientID"] = bx["Patient Number"].astype(str).str.strip()
    bx["prim"] = pd.to_numeric(bx["Primary Gleason"], errors="coerce").fillna(0)
    bx["sec"] = pd.to_numeric(bx["Secondary Gleason"], errors="coerce").fillna(0)
    bx["gleason_sum"] = bx["prim"] + bx["sec"]
    # ISUP >= 2 <=> Gleason >= 3+4 (sum >= 7)
    bx["core_cspca"] = (bx["gleason_sum"] >= 7).astype(int)
    bx["psa"] = pd.to_numeric(bx["PSA (ng/mL)"], errors="coerce")
    bx["prostate_volume"] = pd.to_numeric(bx["Prostate Volume (CC)"], errors="coerce")

    pat_clin = (
        bx.groupby("PatientID", as_index=False)
        .agg(
            label=("core_cspca", "max"),
            psa=("psa", "first"),
            prostate_volume=("prostate_volume", "first"),
            ref_mri_series=("Series Instance UID (MRI)", "first"),
        )
    )
    pat_clin["psad"] = pat_clin["psa"] / pat_clin["prostate_volume"]
    print(
        f"  Biopsy table patients: {len(pat_clin)} | "
        f"csPCa(ISUP>=2)={int(pat_clin['label'].sum())} ({pat_clin['label'].mean():.1%})",
        flush=True,
    )

    print("[2/4] Matching downloaded MR DICOM series via idc-index...", flush=True)
    client = index.IDCClient()
    df_idc = client.index
    mr = df_idc[(df_idc["collection_id"] == "prostate_mri_us_biopsy") & (df_idc["Modality"] == "MR")].copy()
    mr["mod"] = mr["SeriesDescription"].map(_classify_series)
    mr = mr[mr["mod"].notna()].copy()

    uid_to_dir = _index_dicom_series_dirs(DICOM_ROOT)
    print(f"  Indexed {len(uid_to_dir)} local DICOM series directories.", flush=True)

    # Also match by SeriesInstanceUID directly if folders are named differently
    mr = mr[mr["SeriesInstanceUID"].isin(uid_to_dir)].copy()

    # For each patient, find a study with all 3 modalities (t2w, adc, hbv)
    tasks: list[tuple[str, dict[str, Path], dict]] = []
    pat_clin_map = pat_clin.set_index("PatientID").to_dict(orient="index")

    for pid, grp in mr.groupby("PatientID"):
        if pid not in pat_clin_map:
            continue
        chosen_mods: dict[str, Path] | None = None
        for _, sgrp in grp.groupby("StudyInstanceUID"):
            mods_here = {}
            for row in sgrp.itertuples(index=False):
                if row.mod not in mods_here:
                    mods_here[row.mod] = uid_to_dir[row.SeriesInstanceUID]
            if {"t2w", "adc", "hbv"}.issubset(mods_here.keys()):
                chosen_mods = mods_here
                break
        if chosen_mods is not None:
            tasks.append((str(pid), chosen_mods, pat_clin_map[pid]))

    print(f"[3/4] Converting {len(tasks)} complete TCIA patients (T2W+ADC+HBV) DICOM -> .mha...", flush=True)

    def _process_one(item: tuple[str, dict[str, Path], dict]) -> dict | None:
        pid, mod_dirs, clin = item
        out_dir = MHA_ROOT / pid
        paths = {}
        age = float("nan")
        for mod in ("t2w", "adc", "hbv"):
            out_mha = out_dir / f"{pid}_{mod}.mha"
            ok, a = _convert_series_to_mha(mod_dirs[mod], out_mha)
            if not ok:
                return None
            if np.isnan(age) and not np.isnan(a):
                age = a
            paths[f"{mod}_path"] = str(out_mha)
        return {
            "patient_id": pid,
            "t2w_path": paths["t2w_path"],
            "adc_path": paths["adc_path"],
            "hbv_path": paths["hbv_path"],
            "patient_age": age,
            "psa": clin["psa"],
            "psad": clin["psad"],
            "prostate_volume": clin["prostate_volume"],
            "label": int(clin["label"]),
        }

    manifest_rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_process_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            if res is not None:
                manifest_rows.append(res)
            if idx % 100 == 0 or idx == len(tasks):
                print(f"  Converted {idx}/{len(tasks)} patients...", flush=True)

    df_out = pd.DataFrame(manifest_rows).sort_values("patient_id").reset_index(drop=True)
    df_out.to_csv(MANIFEST_OUT, index=False)
    print(
        f"\n[4/4 DONE] TCIA manifest saved -> {MANIFEST_OUT}\n"
        f"  Complete patients (T2W+ADC+HBV+Biopsy): {len(df_out)} | "
        f"csPCa(ISUP>=2)={int(df_out['label'].sum())} ({df_out['label'].mean():.1%}) | "
        f"Non-csPCa={int((df_out['label']==0).sum())} | "
        f"Age available={int(df_out['patient_age'].notna().sum())}/{len(df_out)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
