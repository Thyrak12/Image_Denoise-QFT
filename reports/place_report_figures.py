"""Insert project figures beside their discussion in the internship draft."""

from pathlib import Path
from struct import unpack
from xml.dom import minidom
from zipfile import ZipFile

from build_internship_draft import body, children, content


DIRECTORY = Path(__file__).resolve().parent
FIGURES = [
    ("A noisy image records", "m1_preprocessing_verification.png",
     "Preprocessing and synthetic noise on the geometric test image."),
    ("The base method partitions", "m3_patching_encoding_verification.png",
     "Extraction and amplitude encoding of 8 × 8 image patches."),
    ("The simulator applies a three-qubit", "m4_qft_verification.png",
     "Verification of the separable two-dimensional QFT on an image patch."),
    ("The mask attenuates", "qft_8x8_frequency_comparison.png",
     "A geometric image patch and its frequency spectrum before and after masking."),
    ("The matched comparison shows", "qft_8x8_pixel_comparison.png",
     "Clean, noisy, and QFT-denoised pixel values for a geometric image patch."),
    ("Adaptive patch filtering raised", "gaussian_adaptive_edge_crop.png",
     "Geometric edge detail under fixed and adaptive filtering and the classical baselines."),
]


def main():
    source = DIRECTORY / "internship_report_qft_draft.docx"
    output = DIRECTORY / "internship_report_qft_illustrated.docx"
    with ZipFile(source) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    document = minidom.parseString(parts["word/document.xml"])
    relationships_path = "word/_rels/document.xml.rels"
    relationships = minidom.parseString(parts[relationships_path])
    target = body(document)
    paragraphs = children(target)
    for index, (prefix, filename, caption) in enumerate(FIGURES, 1):
        anchor, = [p for p in paragraphs if content(p).startswith(prefix)]
        image = (DIRECTORY.parent / "outputs" / filename).read_bytes()
        width, height = unpack(">II", image[16:24])
        scale = min(5000000 / width, 3600000 / height)
        cx, cy = round(width * scale), round(height * scale)
        rel_id = f"rIdProjectFigure{index}"
        media = f"media/project_{filename}"
        parts[f"word/{media}"] = image
        relationship = relationships.createElement("Relationship")
        relationship.setAttribute("Id", rel_id)
        relationship.setAttribute("Target", media)
        relationship.setAttribute("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        relationships.documentElement.appendChild(relationship)
        fragment = minidom.parseString(f"""
          <root xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
                xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
            <w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr>
             <w:r><w:drawing><wp:inline>
              <wp:extent cx="{cx}" cy="{cy}"/>
              <wp:docPr id="{9000 + index}" name="Project figure {index}"/>
              <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
               <pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="{filename}"/><pic:cNvPicPr/></pic:nvPicPr>
                <pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
                <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                 <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
               </pic:pic></a:graphicData></a:graphic>
             </wp:inline></w:drawing></w:r>
            </w:p>
            <w:p><w:pPr><w:pStyle w:val="Caption"/><w:jc w:val="center"/></w:pPr>
             <w:r><w:t xml:space="preserve">Figure </w:t></w:r>
             <w:fldSimple w:instr=" SEQ Figure "><w:r><w:t>{index}</w:t></w:r></w:fldSimple>
             <w:r><w:t>. {caption}</w:t></w:r></w:p>
          </root>""")
        next_node = anchor.nextSibling
        for element in children(fragment.documentElement):
            for attribute in ("xmlns:wp", "xmlns:a", "xmlns:pic", "xmlns:r"):
                element.setAttribute(attribute, fragment.documentElement.getAttribute(attribute))
            target.insertBefore(document.importNode(element, True), next_node)

    parts["word/document.xml"] = document.toxml(encoding="UTF-8")
    parts[relationships_path] = relationships.toxml(encoding="UTF-8")
    with ZipFile(output, "w") as archive:
        for name, data in parts.items():
            archive.writestr(name, data)
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        written = minidom.parseString(archive.read("word/document.xml"))
        assert len([node for node in written.getElementsByTagName("a:blip")
                    if node.getAttribute("r:embed").startswith("rIdProjectFigure")]) == len(FIGURES)
    print(output)


if __name__ == "__main__":
    main()
