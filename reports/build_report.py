"""Generate the editable project report from the checked benchmark artifacts.

Run with Python and python-docx installed: python -B reports/build_report.py
"""

import csv
from pathlib import Path
from statistics import mean, median

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DESTINATION = ROOT / "reports" / "quantum_image_denoising_template_report.docx"
TITLE = "Image Denoising Using the Quantum Fourier Transform"
NAVY = RGBColor.from_string("193657")


def read_rows(filename):
    with (OUTPUTS / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def configure(document):
    section = document.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.82)
    section.bottom_margin = Inches(0.81)
    section.left_margin = section.right_margin = Inches(0.87)
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing = 1.14
    normal.paragraph_format.space_after = Pt(8)
    for name, size in (("Title", 32), ("Subtitle", 15), ("Heading 1", 19), ("Heading 2", 13)):
        style = styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
    styles["Title"].paragraph_format.space_after = Pt(12)
    for name in ("Heading 1", "Heading 2"):
        styles[name].paragraph_format.keep_with_next = True
    styles["Heading 1"].paragraph_format.space_before = Pt(0)
    for name, size in (("Figure caption", 9.5), ("Table caption", 9.5), ("Reference entry", 10)):
        style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = normal
        style.font.size = Pt(size)
        style.paragraph_format.line_spacing = 1.06
    ref = styles["Reference entry"].paragraph_format
    ref.left_indent = Pt(23)
    ref.first_line_indent = Pt(-23)
    ref.keep_together = True
    styles["Table caption"].paragraph_format.keep_with_next = True
    styles["Table caption"].paragraph_format.space_after = Pt(4)
    styles["Table caption"].paragraph_format.space_before = Pt(9)
    styles["Figure caption"].paragraph_format.space_before = Pt(5)
    document.core_properties.title = TITLE
    document.core_properties.subject = "Six-qubit statevector denoising and matched classical baselines"
    document.core_properties.author = "Team 03"


def numbered_section(document, number_format):
    section = document.add_section(WD_SECTION_START.NEW_PAGE)
    section.footer.is_linked_to_previous = False
    numbering = OxmlElement("w:pgNumType")
    numbering.set(qn("w:fmt"), number_format)
    numbering.set(qn("w:start"), "1")
    section._sectPr.insert_element_before(numbering, "w:cols")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(footer, "PAGE", "I" if number_format == "upperRoman" else "1")


def field(paragraph, instruction, placeholder):
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), instruction)
    run = paragraph.add_run(placeholder)
    field.append(run._r)
    paragraph._p.append(field)


def front_title(document, title, *, new_page=True):
    heading = document.add_paragraph(title, style="Heading 1")
    properties = heading._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "9")
    properties.append(outline)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.paragraph_format.page_break_before = new_page


def front_lists(document):
    for title, instruction in (
        ("TABLE OF CONTENTS", r'TOC \u \h'),
        ("LIST OF FIGURES", r'TOC \t "Figure caption,1" \h'),
        ("LIST OF TABLES", r'TOC \t "Table caption,1" \h'),
    ):
        front_title(document, title)
        field(document.add_paragraph(), instruction, "Update this field in Word to show entries and page numbers.")
    front_title(document, "LIST OF ABBREVIATIONS")
    grid = document.add_table(rows=0, cols=2)
    grid.style = "Table Grid"
    for short, long in (
        ("Abbreviation", "Meaning"), ("DC", "Zero-frequency component"),
        ("DFT", "Discrete Fourier transform"), ("FFT", "Fast Fourier transform"),
        ("MSE", "Mean squared error"), ("PSNR", "Peak signal-to-noise ratio"),
        ("QFT", "Quantum Fourier transform"), ("SSIM", "Structural similarity index measure"),
    ):
        left, right = grid.add_row().cells
        left.text, right.text = short, long
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    document.settings.element.append(update)


def new_section(document, title):
    heading = document.add_heading(title, level=1)
    heading.paragraph_format.page_break_before = True


def body(document, *paragraphs):
    for text in paragraphs:
        document.add_paragraph(text)


def sub(document, title):
    document.add_heading(title, level=2)


def formula(document, text):
    p = document.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_together = True
    p.runs[0].italic = True


def figure(document, filename, width, caption):
    image = document.add_paragraph()
    image.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image.paragraph_format.space_after = Pt(0)
    image.paragraph_format.keep_with_next = True
    inline = image.add_run().add_picture(str(OUTPUTS / filename), width=Inches(width))
    inline._inline.docPr.set("descr", caption)
    document.add_paragraph(caption, style="Figure caption")


def table(document, caption, headers, rows, widths):
    document.add_paragraph(caption, style="Table caption")
    grid = document.add_table(rows=0, cols=len(headers))
    grid.style = "Table Grid"
    grid.autofit = False
    for i, width in enumerate(widths):
        grid.columns[i].width = Inches(width)
    for index, row in enumerate([headers, *rows]):
        tr = grid.add_row()
        properties = tr._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if index == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(tr.cells, row)):
            cell.width = Inches(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = index < len(rows)
            run = p.add_run(str(value))
            run.font.size = Pt(9.5)
            if index == 0 or index % 2 == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "193657" if index == 0 else "EDF2F7")
                cell._tc.get_or_add_tcPr().append(shading)
            if index == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)


def score_rows(rows):
    return [
        (method, f"{mean(float(r['PSNR']) for r in group):.2f}",
         f"{mean(float(r['SSIM']) for r in group):.3f}")
        for method in dict.fromkeys(row["method"] for row in rows)
        if (group := [row for row in rows if row["method"] == method])
    ]


def primary_results(rows):
    key = lambda r: (r["image"], r["noise"], r["level"], r["seed"])
    baseline = {key(r): r for r in rows if r["method"] == "noisy"}
    assert len(baseline) == 24 and len(rows) == 456
    result = []
    for noise, label in (("gaussian", "Gaussian"), ("salt_and_pepper", "Salt-and-pepper")):
        noise_baseline = [r for r in baseline.values() if r["noise"] == noise]
        base_psnr = mean(float(r["PSNR"]) for r in noise_baseline)
        base_ssim = mean(float(r["SSIM"]) for r in noise_baseline)
        result.append((label, "Noisy input", f"{base_psnr:.2f}", f"{base_ssim:.3f}", "—", "—"))
        for method, name in (("Patch FFT", "Patch FFT"), ("QFT", "Simulated patch QFT")):
            subset = [r for r in rows if r["noise"] == noise and r["method"] == method]
            assert len(subset) == 108
            gain = mean(float(r["PSNR"]) - float(baseline[key(r)]["PSNR"]) for r in subset)
            psnr = mean(float(r["PSNR"]) for r in subset)
            ssim = mean(float(r["SSIM"]) for r in subset)
            elapsed = 1000 * median(float(r["seconds"]) for r in subset)
            result.append((label, name, f"{psnr:.2f}", f"{ssim:.3f}", f"{gain:+.2f}", f"{elapsed:.2f}"))
    return result


def main():
    document = Document()
    configure(document)
    sweep = read_rows("m7_denoising_benchmark.csv")
    overlap = read_rows("overlap_denoising_benchmark.csv")
    despeckle = read_rows("despeckle_denoising_benchmark.csv")
    gaussian = read_rows("gaussian_adaptive_benchmark.csv")
    assert (len(overlap), len(despeckle), len(gaussian)) == (132, 84, 84)

    cover = document.add_paragraph("Quantum Computing Project Report", style="Subtitle")
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover.paragraph_format.space_before = Pt(115)
    document.add_paragraph(TITLE, style="Title").alignment = WD_ALIGN_PARAGRAPH.CENTER
    byline = document.add_paragraph("Submitted by\nTeam 03")
    byline.alignment = WD_ALIGN_PARAGRAPH.CENTER
    byline.paragraph_format.space_before = Pt(34)
    numbered_section(document, "upperRoman")
    front_title(document, "ABSTRACT", new_page=False)
    body(document,
         "Image denoising must suppress random variation while retaining meaningful edges and texture. This project implements a patch-based denoiser that uses a simulated two-dimensional quantum Fourier transform (QFT) and compares it with classical fast Fourier transform (FFT) filtering. Each 8×8 grayscale patch is encoded in the amplitudes of a six-qubit state, transformed, masked in the frequency domain, and reconstructed with the inverse QFT. The primary experiment evaluated three synthetic images under Gaussian and salt-and-pepper noise in 456 recorded evaluations. Across 216 matched comparisons, patch FFT and simulated patch QFT agreed within 10⁻¹² per pixel. Both improved mean peak signal-to-noise ratio (PSNR) by 2.12 dB under Gaussian noise and 4.20 dB under salt-and-pepper noise across the tested filters and cutoffs. Follow-up experiments found that adaptive masks improved fixed patch filtering for Gaussian noise, local Wiener filtering achieved the highest structural similarity for Gaussian noise, and a 3×3 median filter achieved the highest PSNR for salt-and-pepper noise. A Streamlit application provides interactive visual comparison. These results validate the simulated implementation and show the importance of filter choice and a matched classical baseline.",
         "Index Terms — Amplitude encoding, discrete Fourier transform, Gaussian noise, image denoising, quantum Fourier transform, salt-and-pepper noise, statevector simulation.")
    front_lists(document)
    numbered_section(document, "decimal")
    document.add_heading("I. INTRODUCTION", level=1)
    sub(document, "1.1 Project Overview and Problem Statement")
    body(document,
         "A noisy image records observed brightness values without identifying which changes came from the scene and which came from noise. Gaussian noise perturbs many brightness values, while salt-and-pepper noise swaps a subset of values for near-black or near-white impulses. Both can corrupt high-frequency content, where meaningful texture and edges also appear. The technical problem is to reduce error against a clean reference while retaining structure that helps a person recognize the image.")
    sub(document, "1.2 Project Objectives")
    body(document, "The project implements a reproducible route from noisy pixels to simulated qubit amplitudes and back, isolates the effect of patching and filtering through a matched FFT baseline, and compares methods tailored to Gaussian and impulse noise.")
    sub(document, "1.3 Project Planning")
    body(document, "The repository records the work in stages: image preprocessing, classical FFT baseline, patch encoding, QFT circuit verification, frequency filtering, image reconstruction, and benchmarking. The Streamlit interface brings these stages together in an interactive demonstration.")

    new_section(document, "II. LITERATURE REVIEW")
    sub(document, "2.1 Classical Image Denoising")
    body(document,
         "The OpenCV Fourier transform tutorial [1] explains how to look at an image in terms of spatial frequencies. Low frequencies describe parts of the image where brightness changes slowly, such as a smooth background. High frequencies describe rapid changes, including grain, fine texture, and sharp edges. A low-pass filter reduces the strength of high frequencies. After the inverse transform, the image may look smoother, but some edges and details can also become less clear.",
         "NumPy documents the two-dimensional fast Fourier transform, or FFT [2], which we use for our classical baseline. The classical baseline uses the same 8×8 tiles and filter settings as the simulated QFT. This lets us check whether the two transforms give the same result under matching conditions.")
    sub(document, "2.2 Filters for Different Noise Types")
    body(document,
         "Gaussian noise adds small brightness changes across the image. The SciPy signal-processing guide [3] describes a local Wiener filter that uses the average and variation in a small neighborhood. It can smooth a flat area more strongly than an area with a clear edge. We use a Wiener-style baseline to see how this approach compares with frequency filtering on the same noisy images.",
         "Salt-and-pepper noise changes some pixels to very dark or very bright values. The OpenCV smoothing tutorial [4] explains that a median filter replaces the center pixel with the middle value from its neighborhood. An isolated extreme value has little effect on that middle value. We compare a 3×3 median filter with selective speck removal and frequency filtering.")
    sub(document, "2.3 Quantum Image Encoding and the QFT")
    body(document,
         "IBM Quantum Learning [5] explains amplitude encoding as a way to store the values of a vector in a quantum state. An 8×8 patch contains 64 brightness values, so six qubits provide one amplitude per pixel position. We scale the patch values to create a valid state and save the scale so that we can restore brightness when reconstructing the image.",
         "IBM’s QFT tutorial [6] explains how the transform changes a state into a frequency representation. We apply it to the row and column registers, reduce selected frequencies in the simulated state [7], and apply the inverse QFT. We use PSNR and structural similarity (SSIM) [8] to compare reconstructed images with their clean references.")

    new_section(document, "III. IMPLEMENTATION")
    sub(document, "3.1 Challenge Analysis and Architecture")
    body(document, "Frequency filtering must balance noise suppression against loss of edges. The system converts noisy grayscale images to patches, encodes each patch, applies the separable QFT and a frequency mask, then inverts the transform and reconstructs the image. A parallel patch FFT path isolates differences introduced by the transform.")
    architecture = document.add_table(rows=1, cols=1)
    architecture.style = "Table Grid"
    flow = architecture.cell(0, 0).paragraphs[0]
    flow.alignment = WD_ALIGN_PARAGRAPH.CENTER
    flow.add_run("Image upload or test image\n↓\nGrayscale → resize → normalize → optional test noise\n↓\nQFT path: 8×8 patches → encode → QFT → mask → inverse QFT → rebuild\nFFT path: 8×8 patches → FFT → mask → inverse FFT\n↓\nCompare images, runtime, and quality scores when a clean reference exists")
    document.add_paragraph("Fig. A. Project architecture and comparison paths.", style="Figure caption")
    document.add_heading("Implementation Stages", level=3)
    for stage in (
        "Prepare the image. Convert to grayscale, resize, and normalize. For tests, save the clean image before adding noise.",
        "Build the FFT baseline. Run FFT on the same 8×8 patches used by QFT.",
        "Split and encode. Flatten each patch and scale its 64 values to form a six-qubit state.",
        "Run the QFT. Transform the rows and columns into frequencies using Qiskit Statevector.",
        "Apply the mask. Reduce selected high frequencies using the chosen filter and cutoff.",
        "Reconstruct the image. Apply inverse QFT, restore brightness, and assemble the patches.",
        "Evaluate and display. Compare outputs against the reference, record runtime, and show the results in Streamlit.",
    ):
        document.add_paragraph(stage, style="List Number")
    document.add_heading("3.1.1 Preprocessing and Noise Models", level=3)
    body(document,
         "The experiment uses a gradient, a geometric pattern, and a checkerboard created by the project’s dataset generator. These examples emphasize smooth areas, mixed shapes, and repeated sharp boundaries. The preprocessing stage converts inputs to grayscale, resizes each image to 64×64, and normalizes brightness to [0, 1]. The clean reference is stored before corruption and is used only for scoring.",
         "For the Gaussian model, an independent zero-mean normal sample is added to each normalized pixel and values are clipped to [0, 1]. The requested standard deviations 15 and 25 are expressed on the 0–255 brightness scale, so the implementation uses 15/255 and 25/255 internally. For salt-and-pepper noise, sampled locations are set to 0 or 1. The requested corruption fractions are 0.03 and 0.08. Sampling can revisit a location and a replacement can match the original value, so the actual fraction of changed pixels can differ from the requested fraction. Seeds 42 and 43 reproduce the corrupted inputs.")
    document.add_heading("3.1.2 Patch Extraction and Six-Qubit Amplitude Encoding", level=3)
    body(document,
         "The base method partitions the 64×64 image into 64 non-overlapping 8×8 patches. Each patch contains 64 pixel values. For zero-based row r and column c, row-major flattening maps the pixel to index i = 8r + c. Three bits index the row and three index the column. For example, row 2 and column 5 map to index 21 and the basis state |010101⟩. Increasing the image size increases the number of patches while keeping the six-qubit register size fixed.")
    formula(document, "s = √(Σᵢ vᵢ²),     aᵢ = vᵢ / s,     |ψ⟩ = Σᵢ aᵢ|i⟩,     Σᵢ |aᵢ|² = 1.     (1)")
    body(document,
         "Here v is the 64-element brightness vector and s is its L2 norm. The six-qubit state stores the normalized amplitudes a; the classical scalar s restores brightness after processing. A black patch is represented by a valid placeholder basis state with s = 0 and reconstructs as black. Qiskit loads each vector directly with Statevector(amplitudes). A physical measurement in the computational basis samples |aᵢ|², whereas the simulator exposes the complex amplitudes for every index.",
         "The simulator applies a three-qubit QFT on the column register and another on the row register. Each subcircuit uses Hadamard, controlled-phase, and SWAP gates. The result describes horizontal and vertical spatial frequencies. A single one-dimensional QFT on the flattened 64 samples would transform a different spatial sequence and is not used for the denoiser.")
    formula(document, "A(u,v) = (1/8) Σ a(r,c) exp[2πi(ur + vc)/8].     (2)")
    body(document,
         "The sum runs over all pairs of rows r and columns c, each from 0 through 7. Each term compares a pixel amplitude with the phase of the frequency pattern at that position. The magnitude describes the strength of the pattern, and the complex phase matters when the inverse QFT rebuilds the image. For real input patches, the coefficient array is the complex conjugate of NumPy’s forward FFT divided by eight.")

    document.add_heading("3.1.3 Frequency Masking and Inverse Reconstruction", level=3)
    body(document,
         "Let U be the unitary two-dimensional QFT, A = Ua the frequency amplitudes, and H the mask. Distance D is measured from the zero-frequency bin with frequency indices wrapped around the 8×8 grid. The Ideal mask keeps bins within the cutoff D₀. The Gaussian mask uses exp[−D²/(2D₀²)]. The Butterworth mask uses 1/[1 + (D/D₀)²ⁿ] with order n = 2. All three leave the DC coefficient unchanged. Fig. 1 shows the noisy patch, two example patterns, and the spectra before and after masking.")
    formula(document, "b = H ⊙ A,     ρ = ‖b‖₂,     v̂ = sρ Re{U†(b/ρ)}.     (3)")
    body(document,
         "The mask attenuates selected amplitudes, which can reduce the state norm below one. The simulator normalizes the filtered vector by ρ, applies the inverse QFT U†, and then restores both s and ρ. A zero residual yields a zero patch. The reconstructed patches are reassembled and clipped to [0, 1]. Weighted overlap is optional. With stride four, the implementation blends coincident pixels with a tapered window and normalizes by the summed weights.")
    figure(document, "qft_8x8_frequency_comparison.png", 5.75,
           "Fig. 1. Frequency-domain trace of noisy patch 18. The top row shows the spatial patch and two horizontal basis patterns. The bottom row shows the centered magnitude spectrum, Gaussian mask at cutoff 2.5, and attenuated spectrum on the same magnitude scale. The DC bin remains unchanged.")

    sub(document, "3.2 Experimental Design and Evaluation")
    body(document,
         "The two patch methods share the same bin grid, input patches, and mask weights.")
    table(document, "TABLE I. PRIMARY BENCHMARK CONFIGURATION",
          ("Factor", "Values and controls"), [
              ("Images", "Three synthetic grayscale references at 64×64"),
              ("Noise", "Gaussian σ = 15 or 25 on the 0–255 scale. Salt-and-pepper fraction = 0.03 or 0.08."),
              ("Replicates", "Seeds 42 and 43 for each image, noise type, and noise level"),
              ("Frequency masks", "Ideal, Gaussian, and Butterworth (order 2)"),
              ("Cutoff", "1.5, 2.5, or 3.5 bins on the 8×8 grid"),
              ("Methods", "Patch FFT, and simulated patch QFT"),
              ("Noisy-input baseline", "One matching unfiltered reference per case, for 24 baseline rows"),
          ], (1.55, 4.95))
    body(document,
         "Three images, two noise types, two strengths, and two seeds produce 24 distinct cases. Each case uses nine filter and cutoff combinations per method, for 432 denoising rows plus 24 noisy baselines. For each combination, the benchmark checks the patch QFT image against the matched patch FFT image pixel by pixel. Quality metrics are computed from the unrounded floating-point arrays.")
    document.add_heading("3.2.1 Quality and Timing Measurements", level=3)
    formula(document, "MSE = mean[(v̂ − v)²],     PSNR = 10 log₁₀(1/MSE) dB.     (4)")
    body(document,
         "Here v denotes the clean reference image and v̂ the reconstructed image on [0, 1]. A smaller mean squared error (MSE) and larger PSNR indicate closer pixel values. SSIM compares local luminance, contrast, and structure [8]. Each reported PSNR gain subtracts the score of the noisy input from the score of the corresponding result. Per-method runtimes include the denoising routine and exclude data loading, noise generation, scoring, and plotting. The QFT runtime includes amplitude encoding and reconstruction on a classical machine.")
    document.add_heading("3.2.2 Implementation Verification", level=3)
    body(document,
         "Unit checks cover all-pass reconstruction, zero patches, and agreement with matched patch FFT for all three masks at strides eight and four. In the worked example in Notebook 6, the maximum reconstruction difference versus patch FFT was 1.89 × 10⁻¹⁵. Across all 216 matched trials in the primary sweep, pixel differences stayed within the 10⁻¹² tolerance. This separates implementation correctness from whether a mask improves a particular image.")

    sub(document, "3.3 Results and Discussion")
    body(document,
         "Table II shows mean absolute scores and mean paired gains, averaged across the tested settings. Patch FFT and simulated QFT have the same reported quality under each noise model. The two metrics can disagree because structural similarity and squared error emphasize different properties.")
    table(document, "TABLE II. AVERAGE QUALITY AND MEDIAN RUNTIME IN THE PRIMARY SWEEP",
          ("Noise", "Method", "PSNR (dB)", "SSIM", "ΔPSNR (dB)", "Time (ms)"),
          primary_results(sweep), (1.18, 1.58, 0.88, 0.70, 1.10, 1.06))
    body(document,
         "Both pipelines produced equivalent pixel values under matched settings. Runtime values come from the recorded local benchmark and vary with the machine and its workload. They do not represent quantum hardware timings.",
         "Fig. 2 shows the benefit and cost at the pixel level. For the outlined pixel, the values were 50 before noise, 25 after noise, and 47 after QFT denoising. At the edge pixel in row 2, column 0, the values went from 240 to 230 and then to 166. Across the 64 pixels in this demonstration patch, MSE fell by about 12%. The final image remains an estimate, and individual values can move farther from the reference.")
    figure(document, "qft_8x8_pixel_comparison.png", 6.48,
           "Fig. 2. Pixel-level comparison for patch 18 of the geometric image, with Gaussian noise σ = 25/255, seed 42, and Gaussian cutoff 2.5. Values are rounded to 8-bit brightness for display. The outlined pixel is row 2, column 5.")
    body(document, "Figure 4 in Appendix A shows the saved full-image QFT reconstruction. The main geometric shapes remain visible, with residual grain and softer boundaries.")

    sub(document, "3.4 Follow-Up Experiments")
    document.add_heading("3.4.1 Overlap and Boundary Error", level=3)
    body(document,
         "Stride four introduces overlapping patches and weighted blending. At Gaussian cutoff 2.5, overlap lowered mean PSNR from 26.17 to 23.46 dB under Gaussian noise and from 21.77 to 20.72 dB under salt-and-pepper noise. The mean error in adjacent-pixel jumps across the original tile boundaries also increased for both noise types. This measure includes errors at real edges crossing those boundaries. Stride eight remains the app default.")
    document.add_heading("3.4.2 Salt-and-Pepper Prefiltering", level=3)
    body(document,
         "The selective prefilter checks pixels at or below 0.05 and at or above 0.95, identifies candidates with at most one neighboring pixel at the same extreme, and replaces a candidate with the 3×3 median when they differ by at least 0.15. FFT and QFT share the same pre-cleaned input. Table III reports 12 paired cases per method with the default cutoff 2.5 on the patch grid.")
    table(document, "TABLE III. SALT-AND-PEPPER RESULTS WITH AND WITHOUT SELECTIVE SPECK REMOVAL",
          ("Method", "Mean PSNR (dB)", "Mean SSIM"),
          score_rows(despeckle), (3.8, 1.43, 1.27))
    body(document,
         "Pre-cleaning raised PSNR by about 7.57 dB for both patch transforms. Median alone achieved the highest PSNR. Selective speck removal alone had the highest SSIM, indicating that the subsequent low-pass mask could soften useful structure even after many impulses had been removed.")
    document.add_heading("3.4.3 Adaptive Filtering for Gaussian Noise", level=3)
    body(document,
         "The adaptive patch method subtracts the known or estimated noise variance σ² from each patch’s measured variance and floors the estimated signal variance at zero. It chooses a cutoff from 0.5 to 1.75 times the base cutoff according to the estimated signal fraction. Smooth patches receive stronger damping, while patches with more signal variation receive lighter damping. The 5×5 local Wiener baseline shrinks pixel deviations from the local mean according to local variance and σ². Table IV and Fig. 3 compare these methods.")
    table(document, "TABLE IV. GAUSSIAN-NOISE RESULTS AT THE DEFAULT STARTING CUTOFF",
          ("Method", "Mean PSNR (dB)", "Mean SSIM"),
          score_rows(gaussian), (3.8, 1.43, 1.27))

    figure(document, "gaussian_adaptive_edge_crop.png", 5.45,
           "Fig. 3. Zoomed geometric-image crop at Gaussian noise σ = 25/255. Fixed and adaptive QFT, fixed patch FFT, and local Wiener results share the same brightness scale. Matched patch FFT is visually equivalent to the corresponding QFT result.")
    body(document,
         "Adaptive patch filtering raised mean PSNR by 2.10 dB over fixed patch filtering and improved mean SSIM from 0.745 to 0.817. Wiener had the highest mean SSIM, 0.883, in these Gaussian cases. The zoomed crop shows reduced texture variation in smooth regions alongside differences in how edges are preserved.")
    sub(document, "3.5 Tools and Technologies")
    stack = document.add_table(rows=0, cols=2)
    stack.style = "Table Grid"
    for logo, name, purpose in (
        ("python", "Python", "Runs the pipeline."),
        ("qiskit", "Qiskit Statevector", "Simulates the QFT and its inverse."),
        ("numpy", "NumPy", "Handles image arrays and computes the classical FFT."),
        ("opencv", "OpenCV", "Preprocesses images for experiments."),
        ("pillow", "Pillow", "Reads and converts uploaded images."),
        ("skimage", "scikit-image", "Calculates PSNR and SSIM."),
        ("matplotlib", "Matplotlib", "Plots images and experiment results."),
        ("jupyter", "Jupyter Notebook", "Documents and checks each stage."),
        ("streamlit", "Streamlit", "Displays the interactive comparison."),
    ):
        image_cell, detail = stack.add_row().cells
        paragraph = image_cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        picture = paragraph.add_run().add_picture(str(ROOT / "reports" / "tech_images" / f"{logo}.png"), width=Inches(0.65))
        picture._inline.docPr.set("descr", name)
        detail.paragraphs[0].add_run(name).bold = True
        detail.paragraphs[0].add_run(f"\n{purpose}")
    body(document,
         "The local interface accepts PNG, JPEG, and WebP uploads. It converts images to 64×64 or 128×128 grayscale and offers optional synthetic noise, frequency-mask settings, overlap, selective speck removal, adaptive patch filtering, and median and Wiener outputs. The button runs the selected methods and shows downloadable results, pixel differences, and runtime. When synthetic noise is added, the clean reference enables MSE, PSNR, and SSIM. With an already noisy upload, the true clean image is unknown.")
    new_section(document, "IV. CONCLUSION")
    sub(document, "4.1 Performance Evaluation")
    body(document, "The matched patch FFT and simulated QFT achieved equivalent reconstruction quality. The follow-up experiments show why the noise model matters. A median filter performed strongly for impulse noise, while variance-adaptive frequency masks and local Wiener filtering improved results for Gaussian noise.")
    sub(document, "4.2 Limitations")
    body(document,
         "The benchmark covers three synthetic grayscale images at one evaluation resolution and two seeds per noise setting. Its means describe the tested cases. Sharp edges, texture, clipping, or unusually smooth inputs can respond differently. Exact simulator access to the complex vector, state initialization, and classical masking are central to this implementation. A hardware study would need to account for state preparation, mask realization, possible post-selection, and readout costs before making end-to-end performance claims.")

    sub(document, "4.3 Future Work")
    body(document,
         "Future evaluation should include photographed scenes, more seeds and noise levels, and separate images for cutoff tuning and final testing. A hardware extension would require a specified preparation and measurement protocol, a circuit for the mask, and a fair timing comparison that includes state loading and image readout.")
    new_section(document, "REFERENCES")
    references = (
        ("OpenCV, Fourier Transform tutorial", "https://docs.opencv.org/4.11.0/de/dbc/tutorial_py_fourier_transform.html"),
        ("NumPy, numpy.fft.fft2 documentation", "https://numpy.org/doc/stable/reference/generated/numpy.fft.fft2.html"),
        ("SciPy, Signal Processing tutorial", "https://docs.scipy.org/doc/scipy/tutorial/signal.html"),
        ("OpenCV, Smoothing Images tutorial", "https://docs.opencv.org/3.3.1/dd/d6a/tutorial_js_filtering.html"),
        ("IBM Quantum Learning, Data encoding", "https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning/data-encoding"),
        ("IBM Quantum Learning, Quantum Fourier transform", "https://quantum.cloud.ibm.com/learning/en/modules/computer-science/qft"),
        ("IBM Quantum Documentation, Qiskit implementation and Statevector", "https://qiskit.qotlabs.org/learning/courses/basics-of-quantum-information/single-systems/qiskit-implementation"),
        ("scikit-image, Image quality metrics", "https://scikit-image.org/docs/stable/api/skimage.metrics.html"),
    )
    for number, (title, url) in enumerate(references, start=1):
        paragraph = document.add_paragraph(f"[{number}] {title}. ", style="Reference entry")
        hyperlink = OxmlElement("w:hyperlink")
        hyperlink.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
        run = paragraph.add_run("Open documentation")
        run.underline = True
        run.font.color.rgb = NAVY
        hyperlink.append(run._r)
        paragraph._p.append(hyperlink)

    new_section(document, "APPENDICES")
    sub(document, "Appendix A. Saved QFT Reconstruction")
    figure(document, "m6_qft_denoised.png", 2.5,
           "Fig. 4. Saved 64 × 64 QFT-denoised geometric image (outputs/m6_qft_denoised.png), enlarged for viewing. The circular and rectangular shapes remain visible, with residual grain and softened boundaries.")
    sub(document, "Appendix B. Reproduction")
    body(document, "Install the Python dependencies in requirements.txt from the repository root. Run the reconstruction checks with python -B -m experiments.test_quantum_denoising and the primary benchmark with python -B -m experiments.benchmark_denoising. Start the interface with python -m streamlit run app.py.")

    document.save(DESTINATION)
    print(DESTINATION)


if __name__ == "__main__":
    main()
