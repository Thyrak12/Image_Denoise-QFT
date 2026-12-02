"""Populate the CADT internship template with the project's technical chapters."""

import argparse
from pathlib import Path
from xml.dom import minidom
from zipfile import ZipFile


def content(node):
    return "".join(t.firstChild.data for t in node.getElementsByTagName("w:t") if t.firstChild)


def body(document):
    return document.getElementsByTagName("w:body")[0]


def children(node):
    return [child for child in node.childNodes if child.nodeType == child.ELEMENT_NODE]


def load(path):
    with ZipFile(path) as archive:
        return minidom.parseString(archive.read("word/document.xml"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    source = children(body(load(directory / "quantum_image_denoising_template_report.docx")))
    document = load(args.template)
    target = body(document)
    original = children(target)

    def insert(anchor, value, subheading=False):
        paragraph = document.createElement("w:p")
        props = original[97].getElementsByTagName("w:pPr")[0].cloneNode(True)
        paragraph.appendChild(props)
        if subheading:
            style = document.createElement("w:pStyle")
            style.setAttribute("w:val", "Heading2")
            props.insertBefore(style, props.firstChild)
        run = paragraph.appendChild(document.createElement("w:r"))
        node = run.appendChild(document.createElement("w:t"))
        node.appendChild(document.createTextNode(value))
        target.insertBefore(paragraph, anchor)

    def replace(start, stop, entries):
        anchor = original[stop]
        for item in entries:
            if isinstance(item, int):
                node = source[item]
                if node.tagName == "w:tbl":
                    target.insertBefore(document.importNode(node, True), anchor)
                else:
                    value = content(node)
                    if item == 47:
                        value = value.split(" Fig. 1 shows")[0]
                    if item == 80:
                        value = value.replace("Table IV and Fig. 3 compare", "Table IV compares")
                    insert(anchor, value)
            elif isinstance(item, tuple):
                insert(anchor, item[0], subheading=True)
            else:
                insert(anchor, item)
        for node in original[start:stop]:
            target.removeChild(node)

    replace(97, 98, [18])
    replace(99, 100, [20])
    replace(101, 121, [22])
    replace(123, 147, [
        ("Gaussian and salt-and-pepper noise",),
        "Gaussian noise adds a random brightness change to every pixel. Most changes are small, and larger changes occur less often. Its standard deviation controls the strength of the visible grain. The experiments use standard deviations of 15 and 25 on the 0–255 intensity scale.",
        "Salt-and-pepper noise replaces selected pixels with black (pepper) or white (salt), producing isolated specks. The noise fraction controls how many pixels are selected. The experiments use fractions of 3% and 8%. A median filter can remove isolated extremes by replacing each pixel with the median of its neighborhood.",
        ("Fourier and spatial denoising methods",), 25, 26,
        "A low-pass filter preserves slowly varying image content and attenuates higher frequencies. Random grain contributes to high frequencies, and so do real edges and fine textures. A smaller cutoff applies stronger smoothing and can remove useful detail.",
        "The ideal low-pass filter keeps frequencies inside the cutoff and removes those outside it. Its abrupt transition can create ripples near sharp edges, known as ringing. The Gaussian low-pass filter reduces frequencies gradually, which limits ringing and can soften edges. The Butterworth low-pass filter also has a gradual transition. Its order controls how sharply that transition approaches the ideal cutoff. The experiments use order two.",
        "Gaussian noise describes how random brightness changes are distributed. A Gaussian filter describes how frequency components are weighted. The experiments compare all three masks so that the effect of the filter can be evaluated for each noise type.",
        28, 29,
        ("Quantum image representation and evaluation",), 31, 32,
    ])
    replace(149, 165, [
        ("System workflow",), 35,
        ("Baseline design",),
        "Matched patch FFT uses the same patch grid, frequency masks, and reconstruction as the simulated QFT. This controlled comparison isolates the transform implementation.",
        ("Scope",),
        "The experiments use synthetic grayscale images and exact statevector simulation. Classical code applies the frequency mask and reads the simulated amplitudes for reconstruction.",
    ])
    replace(167, 171, [
        ("Preprocessing and noise models",), 37, 38,
        ("Patch extraction and amplitude encoding",), 40, 41, 42,
        ("Two-dimensional QFT",), 43, 44, 45,
        ("Frequency masking and reconstruction",), 47, 48, 49,
    ])
    replace(173, 184, [
        ("Software implementation",), 87,
        "The Streamlit interface processes grayscale inputs at 64 × 64, 128 × 128, or 256 × 256. It displays denoised outputs, pixel differences between FFT and simulated QFT, and image-quality scores when synthetic noise is applied to a known reference.",
        ("Experimental setup and verification",), 53, 54, 55, 56, 58, 59, 61,
        ("Results and discussion",), 63, 64, 65, 66,
        ("Overlap and noise-specific filtering",), 73, 75, 76, 77, 78, 80, 81, 82, 85,
    ])
    replace(186, 189, [91, ("Limitations",), 93, ("Future work",), 95])
    replace(191, 192, range(97, 105))

    output = directory / "internship_report_qft_draft.docx"
    with ZipFile(args.template) as template, ZipFile(output, "w") as draft:
        for item in template.infolist():
            data = template.read(item)
            if item.filename == "word/document.xml":
                data = document.toxml(encoding="UTF-8")
            draft.writestr(item, data)
    with ZipFile(output) as draft:
        assert draft.testzip() is None
        load(output)
    print(output)


if __name__ == "__main__":
    main()
