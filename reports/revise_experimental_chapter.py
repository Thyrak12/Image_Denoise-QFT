"""Build the illustrated experimental report from the measured CSVs."""

import csv
from pathlib import Path
from statistics import mean, median
from xml.dom import minidom
from xml.sax.saxutils import escape
from zipfile import ZipFile

from build_internship_draft import body, children, content


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "outputs"
NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def read(name):
    with (DATA / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def select(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]


def avg(rows, key):
    return mean(float(r[key]) for r in rows)


def ms(rows, key):
    return 1000 * median(float(r[key]) for r in rows)


def quality(rows):
    return [f"{avg(rows,'PSNR'):.2f}", f"{avg(rows,'SSIM'):.3f}", f"{avg(rows,'MSE'):.5f}"]


def main():
    primary = read("m7_denoising_benchmark.csv")
    sizes = read("report_size_profile.csv")
    adaptive = read("gaussian_adaptive_benchmark.csv")
    speck = read("despeckle_denoising_benchmark.csv")
    overlap = read("overlap_denoising_benchmark.csv")
    assert (len(primary), len(sizes)) == (456, 18)
    with ZipFile(HERE / "internship_report_qft_illustrated_revised_tech_stack.docx") as z:
        parts = {k: z.read(k) for k in z.namelist()}
    doc = minidom.parseString(parts["word/document.xml"])
    target = body(doc)
    old = children(target)
    first = next(i for i,x in enumerate(old) if content(x) == "Experimental setup and verification")
    last = next(i for i,x in enumerate(old) if content(x) == "CONCLUSION") - 1
    anchor = old[last]

    def add(xml):
        node = minidom.parseString(xml.replace("XMLNS", f'xmlns:w="{NS}"', 1)).documentElement
        target.insertBefore(doc.importNode(node, True), anchor)

    def para(value, style=None):
        props = (f'<w:pStyle w:val="{style}"/><w:numPr><w:numId w:val="0"/></w:numPr><w:keepNext/>'
                 if style else '<w:spacing w:after="100"/>')
        add(f'<w:p XMLNS><w:pPr>{props}</w:pPr><w:r><w:t>{escape(value)}</w:t></w:r></w:p>')

    def heading(value):
        para(value, "Heading3" if value.split()[0].count(".") == 2 else "Heading2")

    def table(header, rows):
        borders = "".join(f'<w:{edge} w:val="single" w:sz="4" w:color="B6C4D1"/>' for edge in
                          ("top","left","bottom","right","insideH","insideV"))
        width = 8500 // len(header)
        lines = []
        for i, row in enumerate([header, *rows]):
            cells = []
            for v in row:
                shade = '<w:shd w:fill="DFEAF1"/>' if i == 0 else ""
                bold = '<w:b/>' if i == 0 else ""
                cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>'
                             f'<w:p><w:r><w:rPr>{bold}<w:sz w:val="20"/></w:rPr><w:t>{escape(str(v))}</w:t></w:r></w:p></w:tc>')
            lines.append('<w:tr><w:trPr><w:cantSplit/>'+('<w:tblHeader/>' if i == 0 else '')+'</w:trPr>'+''.join(cells)+'</w:tr>')
        grid = f'<w:gridCol w:w="{width}"/>' * len(header)
        add(f'<w:tbl XMLNS><w:tblPr><w:tblBorders>{borders}</w:tblBorders></w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
            + ''.join(lines) + '</w:tbl>')

    def figure(number):
        i = next(i for i,x in enumerate(old) if content(x).startswith(f"Figure {number}."))
        for node in old[i-1:i+1]:
            target.insertBefore(node.cloneNode(True), anchor)

    noises = (("gaussian","Gaussian"), ("salt_and_pepper","Salt-and-pepper"))
    heading("5.2 Experimental Setup and Verification")
    para("The primary experiment asked whether classical FFT and simulated QFT produce the same denoised pixels when the surrounding operations are held fixed. Each method received the same normalized grayscale input, non-overlapping 8 × 8 patches, frequency mask, cutoff and reassembly rule. The QFT implementation represented each patch by six simulated qubits and restored the patch scale after the inverse transform.")
    table(["Experiment","Images and noise","Filter settings"], [
        ["Primary comparison","64 × 64 geometric, checkerboard and gradient images. Gaussian σ = 15 or 25 on the 0–255 scale. Salt-and-pepper fraction = 3% or 8%. Seeds 42 and 43.","Ideal, Gaussian and order-2 Butterworth masks. Cutoffs of 1.5, 2.5 and 3.5 patch-frequency bins."],
        ["Image-size and timing study","Same three images at 64 × 64, 128 × 128 and 256 × 256. Gaussian σ = 25 or salt-and-pepper fraction = 8%. Seed 42.","Gaussian mask, cutoff 2.5 bins, stride 8. Six paired cases per dimension."]])
    para("The primary sweep contains 24 noisy inputs × 9 filter settings × 2 methods = 432 denoised outputs, plus 24 noisy reference measurements. Each of the 216 FFT–QFT pairs passed a pixel-by-pixel absolute tolerance of 10⁻¹² with zero relative tolerance. Verification used unrounded arrays. A separate check on the clean reference measures how well a correctly implemented filter removes noise.")
    para("MSE is the mean squared pixel error relative to the clean reference. Lower values indicate greater pixel accuracy. With pixels on [0, 1], PSNR = 10 log₁₀(1/MSE) dB. Subtracting the noisy input’s PSNR gives the gain attributable to filtering. SSIM [8] compares local brightness, contrast and structure, with values closer to one indicating greater structural agreement. Tables report arithmetic means of per-image quality scores. Runtime tables report median elapsed milliseconds per image, excluding loading, noise generation, scoring and plotting.")

    heading("5.3 Primary Experimental Results")
    heading("5.3.1 Comparison of Low-Pass Filters")
    para("Each filter entry averages 36 configurations per transform across the three images, two strengths, two seeds and three cutoffs. Both patch transforms give the displayed scores. The noisy reference averages 12 inputs per noise model.")
    rows = []
    for noise,label in noises:
        for mask in ("", "ideal","gaussian","butterworth"):
            group = select(primary, noise=noise, method="QFT" if mask else "noisy", filter=mask)
            rows.append([label,mask.title() or "Noisy reference",*quality(group)])
    table(["Noise","Mask","PSNR (dB)","SSIM","MSE"], rows)
    para("Butterworth had the highest mean PSNR and SSIM under both noise models. Under Gaussian noise its PSNR exceeded the Gaussian mask by only 0.04 dB. Under salt-and-pepper noise the gap was 0.35 dB. These rankings average over cutoffs and images, so they describe this sweep rather than a universal choice of filter.")
    heading("5.3.2 Effect of Image Size")
    para("The following comparison holds the patch width, cutoff, seed and noise strength fixed within each noise model. Each row averages three image patterns. Resizing changes how much of a shape or edge falls within an 8 × 8 patch, so the measured quality change includes the effect of resampling the reference.")
    rows = []
    for noise,label in noises:
        for size in (64,128,256):
            g = select(sizes,noise=noise,size=size)
            rows.append([label,str(size)+" × "+str(size),f"{avg(g,'noisy_psnr'):.2f}",*quality(g)])
    table(["Noise","Size","Input PSNR","Output PSNR","SSIM","MSE"], rows)
    for noise,label in noises:
        a,b = (select(sizes,noise=noise,size=k) for k in (64,256))
        para(f"For {label.lower()} noise, increasing the image width from 64 to 256 pixels changed the mean PSNR gain over the noisy input from {avg(a,'PSNR')-avg(a,'noisy_psnr'):+.2f} to {avg(b,'PSNR')-avg(b,'noisy_psnr'):+.2f} dB.")
    heading("5.3.3 Comparison of Patch FFT and Simulated Patch QFT")
    para("Identical filter settings produced matching quality scores throughout the primary sweep. The remaining practical difference was elapsed time. Each row below summarizes 108 evaluations.")
    rows=[]
    for noise,label in noises:
        for key,method in (("Patch FFT","Patch FFT"),("QFT","Simulated patch QFT")):
            g=select(primary,noise=noise,method=key)
            rows.append([label,method,*quality(g),f"{ms(g,'seconds'):.2f}"])
    table(["Noise","Method","PSNR (dB)","SSIM","MSE","Time (ms)"],rows)
    figure(5)
    heading("5.4 Advanced and Noise-Specific Filtering")
    para("These follow-up experiments used 64 × 64 inputs, both strengths and both seeds. The fixed frequency baseline used a Gaussian mask with cutoff 2.5.")
    heading("5.4.1 Isolated Speck Removal")
    para("The selective prefilter looks for isolated near-black or near-white pixels. It replaces a candidate with the 3 × 3 neighborhood median when at most one neighbor shares its extreme and the median differs by at least 0.15 on the normalized scale.")
    table(["Salt-and-pepper treatment","PSNR (dB)","SSIM","MSE"],
          [[label,*quality(select(speck,method=m))] for m,label in
           [("Noisy","Noisy input"),("QFT","Patch filtering"),("Speck removal alone","Selective removal alone"),
            ("Speck removal + QFT","Selective removal + patch filtering"),("3x3 median","3 × 3 median alone")]])
    para("Selective removal before patch filtering raised mean PSNR by 7.57 dB. The median filter achieved the highest mean PSNR, while selective removal alone preserved the most structure by mean SSIM. Additional low-pass smoothing could therefore reduce the benefit after isolated impulses were removed.")
    heading("5.4.2 Overlapping Patch Analysis")
    para("Stride 4 produces 225 overlapping tiles at 64 × 64, compared with 64 tiles at stride 8. Weighted blending averages overlapping reconstructions. Boundary error measures the mean absolute discrepancy from the clean image in adjacent-pixel jumps across the original tile grid. A lower value indicates more accurate transitions.")
    table(["Noise","Stride","PSNR (dB)","SSIM","Boundary error"],
          [[label,stride,*quality(g)[:2],f"{avg(g,'boundary_error'):.4f}"] for noise,label in noises
           for stride in (8,4) for g in [select(overlap,noise=noise,stride=stride,method="Patch FFT")]])
    para("Overlap lowered mean PSNR and increased mean boundary error under both noise models in this experiment. Patch placement matters for the checkerboard because blending tiles across genuine sharp transitions can blur the pattern.")
    heading("5.4.3 Adaptive Patch Filtering")
    para("For Gaussian noise, the adaptive method estimates signal variance by subtracting the known noise variance from the observed patch variance and flooring the result at zero. The signal fraction adjusts each cutoff between 0.5 and 1.75 times its starting value. Flat patches receive stronger smoothing, while high-variation patches retain more detail.")
    table(["Gaussian-noise treatment","PSNR (dB)","SSIM","MSE"],
          [[m,*quality(select(adaptive,method=m))] for m in ("Noisy","Fixed patch FFT","Fixed patch QFT","Adaptive patch FFT","Adaptive patch QFT","Local Wiener")])
    para("Adaptive patch filtering raised mean PSNR from 26.17 to 28.28 dB and SSIM from 0.745 to 0.817. The improvement appeared in both transforms because they shared the adaptive mask.")
    heading("5.4.4 Comparison with Local Wiener Filtering")
    para("The 5 × 5 local Wiener filter shrinks deviations from the neighborhood mean according to the estimated signal and noise variances. It reached 28.35 dB PSNR and 0.883 SSIM on the Gaussian cases. Its PSNR advantage over adaptive patch filtering was about 0.07 dB, while its SSIM advantage was 0.066. In these images, structural similarity distinguished the methods more clearly than pixel error.")
    figure(6)
    heading("5.5 Computational Performance Analysis")
    para("Each size has six paired end-to-end timings from the controlled size study. Times are medians over images and noise cases on the local classical machine. One timed run per case limits timing precision. The QFT routine was instrumented to measure its component operations.")
    groups=[select(sizes,size=k) for k in (64,128,256)]
    table(["Image size","8 × 8 tiles","Patch FFT (ms)","Patch QFT (ms)","QFT / FFT"],
          [[f"{k} × {k}",(k//8)**2,f"{ms(g,'fft_seconds'):.2f}",f"{ms(g,'qft_seconds'):.2f}",f"{ms(g,'qft_seconds')/ms(g,'fft_seconds'):.0f}×"] for k,g in zip((64,128,256),groups)])
    para("Doubling both image dimensions quadruples the number of tiles. Each tile still uses six qubits, but the simulator must repeat the forward and inverse transforms for every additional tile. From 64 × 64 to 256 × 256, the patch count increased sixteenfold and median QFT time increased by "+f"{ms(groups[-1],'qft_seconds')/ms(groups[0],'qft_seconds'):.1f}×.")
    table(["Width (px)","Encoding (ms)","QFT + IQFT (ms)","Filtering (ms)","Rebuild (ms)"],
          [[k,*[f"{ms(g,c):.3f}" for c in ("encoding","transforms","filtering","reconstruction")]] for k,g in zip((64,128,256),groups)])
    para("Encoding measures patch amplitude preparation. Transform time includes circuit construction and forward and inverse statevector evolution. Filtering includes mask construction and multiplication. Rebuild time includes amplitude decoding and tile assembly. End-to-end time also includes patch extraction, renormalization, clipping and other overhead. Stage medians need not sum to the median total. Classical FFT operates directly on pixel arrays and avoids quantum amplitude preparation.")
    heading("5.6 Summary of Experimental Findings")
    para("Butterworth led the fixed-mask sweep on mean PSNR and SSIM for both noise types. Noise-specific methods improved on fixed filtering: local Wiener achieved the highest mean SSIM for Gaussian noise, and median filtering achieved the highest mean PSNR for salt-and-pepper noise. Overlap was sensitive to image structure. Across all 216 primary comparisons and all 18 size-study pairs, matched FFT and simulated QFT agreed within 10⁻¹² per pixel.")
    para(f"The largest absolute pixel difference in the size study was {max(float(r['max_error']) for r in sizes):.2e}. Larger images increased the number of patch transforms, and classical statevector evolution dominated QFT runtime. These measurements describe three synthetic images, controlled noise and software simulation. Physical state preparation, hardware noise and measurement costs would require a separate experiment.")
    for node in old[first:last]:
        target.removeChild(node)
    limitation=next(x for x in old if content(x).startswith("The benchmark covers three synthetic"))
    texts=limitation.getElementsByTagName("w:t")
    texts[0].firstChild.data=content(limitation).replace("at one evaluation resolution","at 64 × 64 in the primary sweep and at three resolutions in the controlled size study")
    for t in texts[1:]:
        if t.firstChild: t.firstChild.data=""
    parts["word/document.xml"]=doc.toxml(encoding="UTF-8")
    parts["word/media/project_gaussian_adaptive_edge_crop.png"]=(DATA/"gaussian_adaptive_edge_crop.png").read_bytes()
    output=HERE/"internship_report_patch_experiments.docx"
    from zipfile import ZIP_DEFLATED
    with ZipFile(output,"w",compression=ZIP_DEFLATED) as z:
        for name,data in parts.items(): z.writestr(name,data)
    with ZipFile(output) as z:
        assert z.testzip() is None
        assert len([x for x in children(body(minidom.parseString(z.read("word/document.xml")))) if content(x).startswith(("5.2 ","5.3 ","5.3.","5.4 ","5.4.","5.5 ","5.6 "))])==12
    print(output)


if __name__ == "__main__":
    main()
