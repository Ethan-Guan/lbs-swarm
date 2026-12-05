"""
Audit English & Chinese LaTeX manuscripts and build self-contained Overleaf (.zip)
and arXiv (.tar.gz) upload bundles with all vector PDF figures and BibTeX references.
"""

from __future__ import annotations

import re
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"


def audit_tex(tex_path: Path, bib_keys: set[str], require_zero_unused: bool = False) -> tuple[int, int, int]:
    tex = tex_path.read_text(encoding="utf-8")
    cited = {k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", tex) for k in m.split(",")}
    missing = cited - bib_keys
    assert not missing, f"[{tex_path.name}] Missing BibTeX keys: {missing}"
    if require_zero_unused:
        unused = bib_keys - cited
        assert not unused, f"[{tex_path.name}] Unused BibTeX keys: {unused}"

    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    assert sorted(begins) == sorted(ends), f"[{tex_path.name}] Unbalanced environments!"
    assert tex.count("{") == tex.count("}"), f"[{tex_path.name}] Unbalanced braces!"

    for tag in ["section", "subsection", "paragraph", "title"]:
        for m in re.findall(r"\\" + tag + r"\{([^}]+)\}", tex):
            assert not re.search(r"(?<!\\)&", m), f"[{tex_path.name}] Unescaped & in \\{tag}: {m}"

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figs) == 5, f"[{tex_path.name}] Expected 5 figures, found {len(figs)}: {figs}"
    for fig_rel in figs:
        fp = PAPER_DIR / fig_rel
        assert fp.exists(), f"[{tex_path.name}] Missing figure file: {fp}"

    print(
        f"AUDIT PASSED [{tex_path.name}]: {len(cited)} citations, {len(figs)} vector figures, "
        f"{len(begins)} environments balanced, {tex.count('{')} braces balanced."
    )
    return len(cited), len(figs), len(begins)


def main() -> None:
    en_tex = PAPER_DIR / "lbs_swarm_paper.tex"
    zh_tex = PAPER_DIR / "lbs_swarm_paper_zh.tex"
    bib_path = PAPER_DIR / "references.bib"

    bib_text = bib_path.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    print(f"Found {len(bib_keys)} BibTeX entries in {bib_path.name}")

    audit_tex(en_tex, bib_keys, require_zero_unused=True)
    audit_tex(zh_tex, bib_keys, require_zero_unused=False)

    fig_pdfs = sorted(FIG_DIR.glob("fig*.pdf"))
    assert len(fig_pdfs) == 5, f"Expected 5 PDF figures in {FIG_DIR}, got {len(fig_pdfs)}"

    arxiv_manifest = "main.tex toplevelfile\n"
    build_readme = (
        "LBS-Swarm & SwarmLM v6.1 Overleaf / arXiv Ready Bundle\n"
        "======================================================\n\n"
        "1. Overleaf (English Camera-Ready PDF):\n"
        "   - Upload lbs_swarm_arxiv_overleaf.zip via 'New Project -> Upload Project'.\n"
        "   - Set Main document = main.tex, Compiler = pdfLaTeX -> Recompile.\n\n"
        "2. Overleaf (Chinese PDF / 中文终稿):\n"
        "   - In the same uploaded Overleaf project, open Menu -> Compiler -> XeLaTeX.\n"
        "   - Set Main document = main_zh.tex -> Recompile.\n\n"
        "3. Direct arXiv Submission:\n"
        "   - Upload lbs_swarm_arxiv_overleaf.tar.gz directly to arXiv.org\n"
        "     (contains single top-level main.tex, references.bib, 00README.XXX, and vector figures/*.pdf).\n"
    )

    # 1) Overleaf all-in-one ZIP (EN + ZH + bib + vector PDFs + guide)
    zip_path = PAPER_DIR / "lbs_swarm_arxiv_overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(en_tex, "main.tex")
        zf.write(zh_tex, "main_zh.tex")
        zf.write(bib_path, "references.bib")
        zf.writestr("00README.XXX", arxiv_manifest)
        zf.writestr("BUILD_INSTRUCTIONS.txt", build_readme)
        for fp in fig_pdfs:
            zf.write(fp, f"figures/{fp.name}")
    print(f"Built Overleaf ZIP: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")

    # 2) Strict single-top-level arXiv TAR.GZ (EN main.tex + bib + 00README.XXX + vector PDFs)
    tar_path = PAPER_DIR / "lbs_swarm_arxiv_overleaf.tar.gz"
    manifest_tmp = PAPER_DIR / "00README.XXX"
    manifest_tmp.write_text(arxiv_manifest, encoding="utf-8")
    try:
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(en_tex, arcname="main.tex")
            tf.add(bib_path, arcname="references.bib")
            tf.add(manifest_tmp, arcname="00README.XXX")
            for fp in fig_pdfs:
                tf.add(fp, arcname=f"figures/{fp.name}")
    finally:
        manifest_tmp.unlink(missing_ok=True)
    print(f"Built arXiv TAR.GZ: {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
