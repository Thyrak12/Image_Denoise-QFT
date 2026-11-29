"""Generate the editable project report from the checked benchmark artifacts.

Run with Python and python-docx installed: python -B reports/build_report.py
"""

import csv
from pathlib import Path
from statistics import mean, median

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DESTINATION = ROOT / "reports" / "quantum_image_denoising_report.docx"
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
    normal.font.name = "Cambria"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.14
    normal.paragraph_format.space_after = Pt(8)
    for name, size in (("Title", 32), ("Subtitle", 15), ("Heading 1", 19), ("Heading 2", 13)):
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = NAVY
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
    header = section.header.paragraphs[0]
    header.add_run("TEAM 03  /  QUANTUM IMAGE DENOISING").font.size = Pt(9)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("TECHNICAL PROJECT REPORT  •  ").font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    document.core_properties.title = TITLE
    document.core_properties.subject = "Six-qubit statevector denoising and matched classical baselines"
    document.core_properties.author = "Team 03"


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
    assert len(baseline) == 24 and len(rows) == 672
    result = []
    for noise, label in (("gaussian", "Gaussian"), ("salt_and_pepper", "Salt-and-pepper")):
        noise_baseline = [r for r in baseline.values() if r["noise"] == noise]
        base_psnr = mean(float(r["PSNR"]) for r in noise_baseline)
        base_ssim = mean(float(r["SSIM"]) for r in noise_baseline)
        result.append((label, "Noisy input", f"{base_psnr:.2f}", f"{base_ssim:.3f}", "—", "—"))
        for method, name in (("FFT", "Whole-image FFT"), ("Patch FFT", "Patch FFT"), ("QFT", "Simulated patch QFT")):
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

    document.add_paragraph(TITLE, style="Title")
    document.add_paragraph("A six-qubit statevector study with matched classical baselines", style="Subtitle")
    body(document, "Team 03  |  Technical Project Report")
    sub(document, "Abstract")
    body(document,
         "Image denoising must suppress random variation while retaining meaningful edges and texture. This project implements a patch-based denoiser that uses a simulated two-dimensional quantum Fourier transform (QFT) and compares it with classical fast Fourier transform (FFT) filtering. Each 8×8 grayscale patch is encoded in the amplitudes of a six-qubit state, transformed, masked in the frequency domain, and reconstructed with the inverse QFT. The primary experiment evaluated three synthetic images under Gaussian and salt-and-pepper noise in 672 recorded evaluations. Across 216 matched comparisons, patch FFT and simulated patch QFT agreed within 10⁻¹² per pixel. Both improved mean peak signal-to-noise ratio (PSNR) by 2.12 dB under Gaussian noise and 4.20 dB under salt-and-pepper noise across the tested filters and cutoffs. Follow-up experiments found that adaptive masks improved fixed patch filtering for Gaussian noise, local Wiener filtering achieved the highest structural similarity for Gaussian noise, and a 3×3 median filter achieved the highest PSNR for salt-and-pepper noise. A Streamlit application provides interactive visual comparison. These results validate the simulated implementation and show the importance of filter choice and a matched classical baseline.",
         "Index Terms — Amplitude encoding, discrete Fourier transform, Gaussian noise, image denoising, quantum Fourier transform, salt-and-pepper noise, statevector simulation.")
    document.add_heading("I. Introduction and Problem Statement", level=1)
    body(document,
         "A noisy image records observed brightness values without identifying which changes came from the scene and which came from noise. Gaussian noise perturbs many brightness values, while salt-and-pepper noise swaps a subset of values for near-black or near-white impulses. Both can corrupt high-frequency content, where meaningful texture and edges also appear. The technical problem is to reduce error against a clean reference while retaining structure that helps a person recognize the image.",
         "Our first objective is to implement a reproducible route from noisy pixels to simulated qubit amplitudes and back. The second is to measure the effect of patching and filtering without confusing it with the choice of transform. The third is to compare methods tailored to the two noise models and make the results accessible through a local application. The study uses grayscale images and classical statevector simulation. All references to runtime describe software executed locally.")

    new_section(document, "II. Literature Review")
    sub(document, "A. Fourier filtering and the detail tradeoff")
    body(document,
         "The discrete Fourier transform represents sampled data as a weighted combination of oscillatory patterns. Cooley and Tukey [1] provided an efficient method for computing the transform, which underlies the classical FFT reference in this project. In images, low spatial frequencies describe brightness that changes slowly and higher frequencies describe rapid changes. A low-pass mask reduces rapid variations, which may suppress grain and also weaken edges. The location and sharpness of the cutoff affect this tradeoff.",
         "Transform-domain denoising can also use rules beyond a single radial cutoff. Donoho [2] showed how shrinkage of wavelet coefficients can remove Gaussian noise in a model with additive white noise. The wavelet approach illustrates why retaining or shrinking coefficients according to their strength and location can better preserve structure than uniform smoothing. The present project implements frequency masks and evaluates a variance-adaptive variant. Wavelet shrinkage remains a related method outside the benchmark.")
    sub(document, "B. Spatial, noise-specific alternatives")
    body(document,
         "Lee [3] used local mean and variance to develop image filters that adapt to the statistics of nearby pixels. This motivates the project’s 5×5 Wiener-style baseline. A flat neighborhood often has little variation beyond noise, whereas a high-contrast neighborhood near an edge has useful signal variation. This difference lets the baseline apply stronger smoothing on flat regions.",
         "Impulse noise presents a different problem because it introduces extreme values at individual locations. Hwang and Haddad [4] studied adaptive median approaches for impulse removal. The project uses a fixed 3×3 median baseline and a separate selective prefilter. The median baseline replaces every pixel with the local median. The selective prefilter uses the median only at suspected outliers, which can leave more fine structure intact.")
    sub(document, "C. Quantum image representation and transforms")
    body(document,
         "Yao et al. [5] demonstrated quantum image representation using amplitudes for intensity and basis indices for position. Our encoding follows the same representation principle at the patch level. The QFT in IBM’s teaching materials [6] gives a unitary Fourier change of basis, which we apply independently to the row and column registers. In a full quantum realization, a non-unitary mask requires additional machinery. Block encoding provides a framework for embedding such a linear map inside a larger unitary [7]. Our implementation applies the mask directly to the simulated amplitude array and studies its image-processing effect.",
         "Image quality is evaluated with pixel errors and structural similarity. Wang et al. [8] introduced SSIM to quantify degradation of local image structure. Using SSIM with PSNR is useful because the same mask can reduce visible grain and still damage particular features enough to worsen pixel-wise error.")

    new_section(document, "III. Methodology")
    sub(document, "A. Preprocessing and noise models")
    body(document,
         "The experiment uses a gradient, a geometric pattern, and a checkerboard created by the project’s dataset generator. These examples emphasize smooth areas, mixed shapes, and repeated sharp boundaries. The preprocessing stage converts inputs to grayscale, resizes each image to 64×64, and normalizes brightness to [0, 1]. The clean reference is stored before corruption and is used only for scoring.",
         "For the Gaussian model, an independent zero-mean normal sample is added to each normalized pixel and values are clipped to [0, 1]. The requested standard deviations 15 and 25 are expressed on the 0–255 brightness scale, so the implementation uses 15/255 and 25/255 internally. For salt-and-pepper noise, sampled locations are set to 0 or 1. The requested corruption fractions are 0.03 and 0.08. Sampling can revisit a location and a replacement can match the original value, so the actual fraction of changed pixels can differ from the requested fraction. Seeds 42 and 43 reproduce the corrupted inputs.")
    sub(document, "B. Patch extraction and six-qubit amplitude encoding")
    body(document,
         "The base method partitions the 64×64 image into 64 non-overlapping 8×8 patches. Each patch contains 64 pixel values. For zero-based row r and column c, row-major flattening maps the pixel to index i = 8r + c. Three bits index the row and three index the column. For example, row 2 and column 5 map to index 21 and the basis state |010101⟩. Increasing the image size increases the number of patches while keeping the six-qubit register size fixed.")
    formula(document, "s = √(Σᵢ vᵢ²),     aᵢ = vᵢ / s,     |ψ⟩ = Σᵢ aᵢ|i⟩,     Σᵢ |aᵢ|² = 1.     (1)")
    body(document,
         "Here v is the 64-element brightness vector and s is its L2 norm. The six-qubit state stores the normalized amplitudes a; the classical scalar s restores brightness after processing. A black patch is represented by a valid placeholder basis state with s = 0 and reconstructs as black. Qiskit loads each vector directly with Statevector(amplitudes). A physical measurement in the computational basis samples |aᵢ|², whereas the simulator exposes the complex amplitudes for every index.",
         "The simulator applies a three-qubit QFT on the column register and another on the row register. Each subcircuit uses Hadamard, controlled-phase, and SWAP gates. The result describes horizontal and vertical spatial frequencies. A single one-dimensional QFT on the flattened 64 samples would transform a different spatial sequence and is not used for the denoiser.")
    formula(document, "A(u,v) = (1/8) Σ a(r,c) exp[2πi(ur + vc)/8].     (2)")
    body(document,
         "The sum runs over all pairs of rows r and columns c, each from 0 through 7. Each term compares a pixel amplitude with the phase of the frequency pattern at that position. The magnitude describes the strength of the pattern, and the complex phase matters when the inverse QFT rebuilds the image. For real input patches, the coefficient array is the complex conjugate of NumPy’s forward FFT divided by eight.")

    new_section(document, "III. Methodology (continued)")
    sub(document, "C. Frequency masking and inverse reconstruction")
    body(document,
         "Let U be the unitary two-dimensional QFT, A = Ua the frequency amplitudes, and H the mask. Distance D is measured from the zero-frequency bin with frequency indices wrapped around the 8×8 grid. The Ideal mask keeps bins within the cutoff D₀. The Gaussian mask uses exp[−D²/(2D₀²)]. The Butterworth mask uses 1/[1 + (D/D₀)²ⁿ] with order n = 2. All three leave the DC coefficient unchanged. Fig. 1 shows the noisy patch, two example patterns, and the spectra before and after masking.")
    formula(document, "b = H ⊙ A,     ρ = ‖b‖₂,     v̂ = sρ Re{U†(b/ρ)}.     (3)")
    body(document,
         "The mask attenuates selected amplitudes, which can reduce the state norm below one. The simulator normalizes the filtered vector by ρ, applies the inverse QFT U†, and then restores both s and ρ. A zero residual yields a zero patch. The reconstructed patches are reassembled and clipped to [0, 1]. Weighted overlap is optional. With stride four, the implementation blends coincident pixels with a tapered window and normalizes by the summed weights.")
    figure(document, "qft_8x8_frequency_comparison.png", 5.75,
           "Fig. 1. Frequency-domain trace of noisy patch 18. The top row shows the spatial patch and two horizontal basis patterns. The bottom row shows the centered magnitude spectrum, Gaussian mask at cutoff 2.5, and attenuated spectrum on the same magnitude scale. The DC bin remains unchanged.")

    new_section(document, "IV. Experimental Design and Evaluation")
    body(document,
         "The primary experiment compares three implementations on identical noisy inputs. The first uses a whole-image FFT. The second applies an FFT to each 8×8 patch. The third applies the simulated QFT to the same patches. Table I specifies the sweep. The matched cutoff follows cycles per pixel. For example, 2.5 frequency bins on an 8-pixel transform correspond to 20 bins on a 64-pixel transform. The two patch methods also share the same bin grid, input patches, and mask weights.")
    table(document, "TABLE I. PRIMARY BENCHMARK CONFIGURATION",
          ("Factor", "Values and controls"), [
              ("Images", "Three synthetic grayscale references at 64×64"),
              ("Noise", "Gaussian σ = 15 or 25 on the 0–255 scale. Salt-and-pepper fraction = 0.03 or 0.08."),
              ("Replicates", "Seeds 42 and 43 for each image, noise type, and noise level"),
              ("Frequency masks", "Ideal, Gaussian, and Butterworth (order 2)"),
              ("Cutoff", "1.5, 2.5, or 3.5 bins on the 8×8 grid, with matched whole-image scaling"),
              ("Methods", "Whole-image FFT, patch FFT, and simulated patch QFT"),
              ("Noisy-input baseline", "One matching unfiltered reference per case, for 24 baseline rows"),
          ], (1.55, 4.95))
    body(document,
         "Three images, two noise types, two strengths, and two seeds produce 24 distinct cases. Each case uses nine filter and cutoff combinations per method, for 648 denoising rows plus 24 noisy baselines. For each combination, the benchmark checks the patch QFT image against the matched patch FFT image pixel by pixel. Quality metrics are computed from the unrounded floating-point arrays.")
    sub(document, "A. Quality and timing measurements")
    formula(document, "MSE = mean[(v̂ − v)²],     PSNR = 10 log₁₀(1/MSE) dB.     (4)")
    body(document,
         "Here v denotes the clean reference image and v̂ the reconstructed image on [0, 1]. A smaller mean squared error (MSE) and larger PSNR indicate closer pixel values. SSIM compares local luminance, contrast, and structure [8]. Each reported PSNR gain subtracts the score of the noisy input from the score of the corresponding result. Per-method runtimes include the denoising routine and exclude data loading, noise generation, scoring, and plotting. The QFT runtime includes amplitude encoding and reconstruction on a classical machine.")
    sub(document, "B. Implementation verification")
    body(document,
         "Unit checks cover all-pass reconstruction, zero patches, and agreement with matched patch FFT for all three masks at strides eight and four. In the worked example in Notebook 6, the maximum reconstruction difference versus patch FFT was 1.89 × 10⁻¹⁵. Across all 216 matched trials in the primary sweep, pixel differences stayed within the 10⁻¹² tolerance. This separates implementation correctness from whether a mask improves a particular image.")

    new_section(document, "V. Primary Results and Interpretation")
    body(document,
         "Table II shows mean absolute scores and mean paired gains, averaged across the tested settings. Patch FFT and simulated QFT have the same reported quality under each noise model. Under Gaussian noise, the whole-image FFT result had higher mean SSIM than the noisy baseline and lower mean PSNR. The two metrics can disagree because structural similarity and squared error emphasize different properties.")
    table(document, "TABLE II. AVERAGE QUALITY AND MEDIAN RUNTIME IN THE PRIMARY SWEEP",
          ("Noise", "Method", "PSNR (dB)", "SSIM", "ΔPSNR (dB)", "Time (ms)"),
          primary_results(sweep), (1.18, 1.58, 0.88, 0.70, 1.10, 1.06))
    body(document,
         "The matched comparison shows that the observed quality difference between patch QFT and whole-image FFT comes from changing the spatial support and frequency grid under these masks. Runtime values come from the recorded local benchmark and vary with the machine and its workload. They do not represent quantum hardware timings.",
         "Fig. 2 shows the benefit and cost at the pixel level. For the outlined pixel, the values were 50 before noise, 25 after noise, and 47 after QFT denoising. At the edge pixel in row 2, column 0, the values went from 240 to 230 and then to 166. Across the 64 pixels in this demonstration patch, MSE fell by about 12%. The final image remains an estimate, and individual values can move farther from the reference.")
    figure(document, "qft_8x8_pixel_comparison.png", 6.48,
           "Fig. 2. Pixel-level comparison for patch 18 of the geometric image, with Gaussian noise σ = 25/255, seed 42, and Gaussian cutoff 2.5. Values are rounded to 8-bit brightness for display. The outlined pixel is row 2, column 5.")

    new_section(document, "VI. Follow-Up Experiments")
    sub(document, "A. Overlap and boundary error")
    body(document,
         "Stride four introduces overlapping patches and weighted blending. At Gaussian cutoff 2.5, overlap lowered mean PSNR from 26.17 to 23.46 dB under Gaussian noise and from 21.77 to 20.72 dB under salt-and-pepper noise. The mean error in adjacent-pixel jumps across the original tile boundaries also increased for both noise types. This measure includes errors at real edges crossing those boundaries. Stride eight remains the app default.")
    sub(document, "B. Salt-and-pepper prefiltering")
    body(document,
         "The selective prefilter checks pixels at or below 0.05 and at or above 0.95, identifies candidates with at most one neighboring pixel at the same extreme, and replaces a candidate with the 3×3 median when they differ by at least 0.15. FFT and QFT share the same pre-cleaned input. Table III reports 12 paired cases per method with the default cutoff 2.5 on the patch grid.")
    table(document, "TABLE III. SALT-AND-PEPPER RESULTS WITH AND WITHOUT SELECTIVE SPECK REMOVAL",
          ("Method", "Mean PSNR (dB)", "Mean SSIM"),
          score_rows(despeckle), (3.8, 1.43, 1.27))
    body(document,
         "Pre-cleaning raised PSNR by about 5.01 dB for FFT and 7.57 dB for QFT. Median alone achieved the highest PSNR. Selective speck removal alone had the highest SSIM, indicating that the subsequent low-pass mask could soften useful structure even after many impulses had been removed.")
    sub(document, "C. Adaptive filtering for Gaussian noise")
    body(document,
         "The adaptive patch method subtracts the known or estimated noise variance σ² from each patch’s measured variance and floors the estimated signal variance at zero. It chooses a cutoff from 0.5 to 1.75 times the base cutoff according to the estimated signal fraction. Smooth patches receive stronger damping, while patches with more signal variation receive lighter damping. The 5×5 local Wiener baseline shrinks pixel deviations from the local mean according to local variance and σ². Table IV and Fig. 3 compare these methods.")
    table(document, "TABLE IV. GAUSSIAN-NOISE RESULTS AT THE DEFAULT STARTING CUTOFF",
          ("Method", "Mean PSNR (dB)", "Mean SSIM"),
          score_rows(gaussian), (3.8, 1.43, 1.27))

    new_section(document, "VII. Application and Limitations")
    figure(document, "gaussian_adaptive_edge_crop.png", 5.45,
           "Fig. 3. Zoomed geometric-image crop at Gaussian noise σ = 25/255. Fixed and adaptive QFT, whole-image FFT, and local Wiener results share the same brightness scale. Matched patch FFT is visually equivalent to the corresponding QFT result.")
    body(document,
         "Adaptive patch filtering raised mean PSNR by 2.10 dB over fixed patch filtering and improved mean SSIM from 0.745 to 0.817. Wiener had the highest mean SSIM, 0.883, in these Gaussian cases. The zoomed crop shows reduced texture variation in smooth regions alongside differences in how edges are preserved.")
    sub(document, "A. Streamlit application")
    body(document,
         "The local interface accepts PNG, JPEG, and WebP uploads. It converts images to 64×64 or 128×128 grayscale and offers optional synthetic noise, frequency-mask settings, overlap, selective speck removal, adaptive patch filtering, and median and Wiener outputs. The button runs the selected methods and shows downloadable results, pixel differences, and runtime. When synthetic noise is added, the clean reference enables MSE, PSNR, and SSIM. With an already noisy upload, the true clean image is unknown.")
    sub(document, "B. Limits of the study")
    body(document,
         "The benchmark covers three synthetic grayscale images at one evaluation resolution and two seeds per noise setting. Its means describe the tested cases. Sharp edges, texture, clipping, or unusually smooth inputs can respond differently. Exact simulator access to the complex vector, state initialization, and classical masking are central to this implementation. A hardware study would need to account for state preparation, mask realization, possible post-selection, and readout costs before making end-to-end performance claims.")

    new_section(document, "VIII. Conclusion")
    body(document,
         "This project completes a reproducible path from noisy image pixels through six-qubit amplitude encoding, a separable 2D QFT, frequency attenuation, and inverse reconstruction. The decisive control was the matched patch FFT baseline. It verified the expected QFT result and showed that the advantage observed over whole-image FFT in this sweep arose from the choice of patch-based filtering. The follow-up experiments show why the noise model matters. A median filter performed strongly for impulse noise, while variance-adaptive frequency masks and local Wiener filtering improved results for Gaussian noise.",
         "Future evaluation should include photographed scenes, more seeds and noise levels, and separate images for cutoff tuning and final testing. A hardware extension would require a specified preparation and measurement protocol, a circuit for the mask, and a fair timing comparison that includes state loading and image readout.")
    sub(document, "Reproduction")
    body(document,
         "From the repository root, install the Python dependencies in requirements.txt. Run the reconstruction checks with python -B -m experiments.test_quantum_denoising. Run the main experiment with python -B -m experiments.benchmark_denoising. The follow-up modules are experiments.benchmark_overlap, experiments.benchmark_despeckle, and experiments.benchmark_gaussian_adaptive. Notebooks 3–7 document encoding, QFT, filtering, reconstruction, and evaluation. Start the interface with python -m streamlit run app.py.")
    document.add_heading("References", level=1)
    references = (
        "[1]  J. W. Cooley and J. W. Tukey, “An algorithm for the machine calculation of complex Fourier series,” Math. Comput., vol. 19, no. 90, pp. 297–301, Apr. 1965, doi: 10.1090/S0025-5718-1965-0178586-1.",
        "[2]  D. L. Donoho, “De-noising by soft-thresholding,” IEEE Trans. Inf. Theory, vol. 41, no. 3, pp. 613–627, May 1995, doi: 10.1109/18.382009.",
        "[3]  J.-S. Lee, “Digital image enhancement and noise filtering by use of local statistics,” IEEE Trans. Pattern Anal. Mach. Intell., vol. PAMI-2, no. 2, pp. 165–168, Mar. 1980, doi: 10.1109/TPAMI.1980.4766994.",
        "[4]  H. Hwang and R. A. Haddad, “Adaptive median filters: New algorithms and results,” IEEE Trans. Image Process., vol. 4, no. 4, pp. 499–502, Apr. 1995, doi: 10.1109/83.370679.",
        "[5]  X.-W. Yao et al., “Quantum image processing and its application to edge detection: Theory and experiment,” Phys. Rev. X, vol. 7, no. 3, Art. no. 031041, Sep. 2017, doi: 10.1103/PhysRevX.7.031041.",
        "[6]  IBM Quantum Learning, “Quantum Fourier transform.” Accessed: Nov. 29, 2026. [Online]. Available: https://quantum.cloud.ibm.com/learning/en/modules/computer-science/qft",
        "[7]  A. Gilyén, Y. Su, G. H. Low, and N. Wiebe, “Quantum singular value transformation and beyond: Exponential improvements for quantum matrix arithmetics,” 2018, arXiv:1806.01838.",
        "[8]  Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: From error visibility to structural similarity,” IEEE Trans. Image Process., vol. 13, no. 4, pp. 600–612, Apr. 2004, doi: 10.1109/TIP.2003.819861.",
    )
    for entry in references:
        document.add_paragraph(entry, style="Reference entry")

    document.save(DESTINATION)
    print(DESTINATION)


if __name__ == "__main__":
    main()
