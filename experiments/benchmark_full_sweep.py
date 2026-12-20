"""Export the matched FFT and simulated QFT sweep to an Excel workbook."""

from math import isfinite

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

from experiments.benchmark_primary import (
    FILTERS,
    IMAGE_NAMES,
    PATCH_CUTOFFS,
    ROOT,
    load_case,
    metric_row,
    patch_rows,
)

SIZES = (64, 128, 256)
NOISE = (("gaussian", 25), ("salt_and_pepper", 0.05))
METRICS = ("MSE", "PSNR", "SSIM")


def excel_value(value):
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    return value


def format_sheet(sheet):
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        column[0].font = Font(bold=True)
        width = max(len(str(cell.value)) for cell in column) + 2
        sheet.column_dimensions[column[0].column_letter].width = min(width, 75)


def run():
    workbook = Workbook()
    pairs = workbook.active
    pairs.title = "Paired results"
    baselines = workbook.create_sheet("Noisy baselines")
    setup = workbook.create_sheet("Setup")
    case_fields = ("image", "size", "noise", "level", "seed")
    pairs.append([
        "Case ID", *case_fields, "Filter", "Cutoff (bins)",
        *(f"{method} {metric}" for method in ("FFT", "QFT") for metric in METRICS),
        "FFT runtime (s)", "QFT runtime (s)", "Max FFT-QFT pixel difference",
    ])
    baselines.append(["Case ID", *case_fields, *METRICS])
    for row in [
        ("Setting", "Value"),
        ("Gaussian strength", "Sigma 25 on the 0–255 scale"),
        ("Salt-and-pepper strength", "Amount parameter 0.05 (5%)"),
        ("Patch layout", "Non-overlapping 8 × 8 tiles for both methods"),
        ("Speck removal", "Disabled"),
        ("Metrics reference", "Clean grayscale image at the same size"),
        ("Runtime", "One timed denoising call per method and configuration"),
        ("FFT/QFT agreement", "Absolute tolerance 1e-12, relative tolerance 0"),
    ]:
        setup.append(row)

    case_id = 0
    for image in IMAGE_NAMES:
        for size in SIZES:
            for noise, level in NOISE:
                case_id += 1
                clean, noisy, case = load_case(image, size, noise, level)
                identifiers = [case_id, *(case[field] for field in case_fields)]
                baseline = metric_row(case, clean, noisy, "noisy")
                baselines.append([*identifiers, *(excel_value(baseline[m]) for m in METRICS)])
                for filter_type in FILTERS:
                    for cutoff in PATCH_CUTOFFS:
                        fft, qft = patch_rows(case, clean, noisy, filter_type, cutoff)
                        pairs.append([
                            *identifiers, filter_type, cutoff,
                            *(excel_value(result[m]) for result in (fft, qft) for m in METRICS),
                            fft["seconds"], qft["seconds"], float(fft["max_fft_qft_error"]),
                        ])
                print(f"Completed case {case_id}/18: {image}, {size}, {noise}", flush=True)

    for sheet in workbook:
        format_sheet(sheet)
    path = ROOT / "outputs" / "project_experiments" / "fft_qft_full_sweep.xlsx"
    workbook.save(path)
    checked = load_workbook(path, read_only=True)
    try:
        if checked[pairs.title].max_row != 163 or checked[baselines.title].max_row != 19:
            raise RuntimeError("Workbook row counts differ from the planned sweep")
    finally:
        checked.close()
    print(path, flush=True)


if __name__ == "__main__":
    run()
