import numpy as np
import pytest
import SimpleITK as sitk
from pathlib import Path
import pandas as pd
import torch

from src.data.preprocessing import resample_to_reference, center_crop_or_pad
from src.data.multimodal_dataset import PicaiMultimodalDataset


def test_resample_to_reference_physical_metadata():
    """Verify that resample_to_reference aligns spacing, origin, and direction within 1e-3."""
    # Reference image (T2W-like): fine resolution 0.5 mm
    ref = sitk.Image([192, 192, 20], sitk.sitkFloat32)
    ref.SetSpacing([0.5, 0.5, 3.0])
    ref.SetOrigin([15.2, -22.4, 45.0])
    ref.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    # Moving image (ADC-like): coarse resolution 2.0 mm
    moving = sitk.Image([64, 64, 20], sitk.sitkFloat32)
    moving.SetSpacing([2.0, 2.0, 3.0])
    moving.SetOrigin([15.2, -22.4, 45.0])
    moving.SetDirection([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    resampled = resample_to_reference(moving, ref)

    # 1. Size must match reference
    assert resampled.GetSize() == ref.GetSize()

    # 2. Spacing must match within 1e-3
    for s_res, s_ref in zip(resampled.GetSpacing(), ref.GetSpacing()):
        assert abs(s_res - s_ref) < 1e-3, f"Spacing mismatch: {s_res} vs {s_ref}"

    # 3. Origin must match within 1e-3
    for o_res, o_ref in zip(resampled.GetOrigin(), ref.GetOrigin()):
        assert abs(o_res - o_ref) < 1e-3, f"Origin mismatch: {o_res} vs {o_ref}"

    # 4. Direction must match within 1e-3
    for d_res, d_ref in zip(resampled.GetDirection(), ref.GetDirection()):
        assert abs(d_res - d_ref) < 1e-3, f"Direction mismatch: {d_res} vs {d_ref}"


def test_multimodal_dataset_default_align_to_t2w():
    """Verify that PicaiMultimodalDataset has align_to_t2w=True by default."""
    marksheet = pd.DataFrame([{"patient_id": "10001", "label": 0}])
    ds = PicaiMultimodalDataset(
        data_root=Path("."),
        patient_ids=["10001"],
        marksheet=marksheet,
        modalities=["t2w", "adc", "hbv"],
    )
    assert ds.align_to_t2w is True


def test_unaligned_geometry_check_raises():
    """Verify that a check function detects and rejects non-matching physical geometries."""
    img1 = sitk.Image([100, 100, 10], sitk.sitkFloat32)
    img1.SetSpacing([0.5, 0.5, 3.0])

    img2 = sitk.Image([50, 50, 10], sitk.sitkFloat32)
    img2.SetSpacing([2.0, 2.0, 3.0])

    def assert_same_geometry(im_a: sitk.Image, im_b: sitk.Image):
        sp_diff = max(abs(a - b) for a, b in zip(im_a.GetSpacing(), im_b.GetSpacing()))
        orig_diff = max(abs(a - b) for a, b in zip(im_a.GetOrigin(), im_b.GetOrigin()))
        dir_diff = max(abs(a - b) for a, b in zip(im_a.GetDirection(), im_b.GetDirection()))
        if sp_diff > 1e-3 or orig_diff > 1e-3 or dir_diff > 1e-3:
            raise ValueError(f"Geometry mismatch: spacing diff {sp_diff}, origin diff {orig_diff}, dir diff {dir_diff}")

    with pytest.raises(ValueError, match="Geometry mismatch"):
        assert_same_geometry(img1, img2)

    # After resampling, it should pass without error
    img2_res = resample_to_reference(img2, img1)
    assert_same_geometry(img1, img2_res)
