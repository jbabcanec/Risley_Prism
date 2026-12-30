"""Typeset the five notes of Supplement 1 as supplement.tex.

    python -B make_supplement.py          then compile supplement.tex three times with pdfLaTeX

Master copies, all under research/full24:
    Note 1  audit_2026_12_29/general_wedge_proof.md          Theorem 2 of the paper for three prisms
    Note 2  unknown_times_2026_12_30/unknown_times.md        its extension to all setups, scans without times
    Note 3  timed_positions_2026_12_30/timed_positions.md    Theorem 1, and Theorem 2 for two prisms
    Note 4  optics_paper_2026_12_30/third_order.md           Eqs. (6) to (8) and (12)
    Note 5  optics_paper_2026_12_30/computations.md          settings and records of the computations

Edit the notes and not supplement.tex. The converter handles exactly the markdown that the notes use:
two heading levels, bold, italics, inline and display mathematics, pipe tables, lists, and links. A link to a
file is printed as the file name and points to the file in the public repository. The replacements below only
adapt references between the notes and statements about dates and status. Each states how often its text has
to occur, so a change of a note cannot pass unnoticed.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FULL = ROOT / "research" / "full24"
WEB = "https://github.com/jbabcanec/Risley_Prism/blob/main/"

GENERAL = "[general_wedge_proof.md](../audit_2026_12_29/general_wedge_proof.md)"
UNTIMED = "[unknown_times.md](../unknown_times_2026_12_30/unknown_times.md)"
TIMED = "[timed_positions.md](../timed_positions_2026_12_30/timed_positions.md)"
PAPER = "[paper of December 30, 2026](../../../manuscript/edition_2026_12_30/README.md)"
OLD = "../../../archive/full18/research/full18/clock_invariance_2026_12_13/"
SQUARE = "square entrance faces"
PERPENDICULAR = "entrance faces perpendicular to the axis"
QED = "\u220e"

# file, and (old text, new text, how often it has to occur, or None for at least once)
NOTES = [
    ("audit_2026_12_29/general_wedge_proof.md", [
        ("**Proof note, December 29, 2026, written in units of the thickness on December 30.**\n", "", 1),
        ("In the " + PAPER + " it is the part of Theorem 2 on three prisms, and Section 8 there discusses positions "
         "without exposure times. It is the main part of Theorem 1 of the manuscript in its edition of December 29, "
         "2026. The manuscript states that theorem for the whole physical set. Proposition D of the note " + UNTIMED +
         " extends the statement below to that set. The same note proves Theorem 2 of the manuscript, on positions "
         "without exposure times. Theorems 3 and 4 of the manuscript, which are machine checked, treat the subfamily "
         "in which every entrance face is square, that is, perpendicular to the axis.",
         "It is the part of Theorem 2 of the paper on three prisms, for all setups that can be deformed into the "
         "reference setup within the set of physical setups. Proposition D of Note 2 extends it to all physical "
         "setups. The Rigidity Theorem of Section 8 is also used in Notes 2 and 3.", 1),
        ("The proof has not been checked in Lean.", "The proof has not been formalized in a proof assistant.", 1),
        ("The theorems for square entrance faces are checked in Lean. The present one has a written proof whose "
         "computed steps are certified by interval arithmetic.",
         "Its computed steps are certified by interval arithmetic.", 1),
        ("Proposition D of " + UNTIMED, "Proposition D of Note 2", 1),
        ("are treated in " + TIMED, "are treated in Note 3", 1),
        (SQUARE, PERPENDICULAR, 1),
        ("the manuscript", "the paper", 2),
    ]),
    ("unknown_times_2026_12_30/unknown_times.md", [
        ("December 30, 2026. Written proof. It has not been checked in Lean or by anyone outside the project. "
         "Two separate AI reviews found no gap in the proof, and their corrections are included. "
         "The first replayed the computations. "
         "The second computed the ranks in floating point with code of its own.\n", "", 1),
        ("Theorem A is Theorem 2 of the manuscript. Corollary B and Proposition C are the statements about arcs and "
         "about 21 positions that follow it there. Proposition D completes the proof of Theorem 1 of the manuscript. "
         "These numbers are those of the edition of December 29, 2026. In the " + PAPER + " the results on unknown "
         "times are described in Section 8, and Proposition D belongs to Theorem 2.",
         "Section 8 of the paper describes Theorem A and Proposition C. Proposition D completes the proof of "
         "Theorem 2 of the paper for three prisms.", 1),
        ("This note extends an argument of December 13 ([untimed_exact.md](" + OLD + "untimed_exact.md), [arcs.md](" +
         OLD + "arcs.md)), which covers prisms with square entrance faces and requires 17 spots. The additional "
         "ingredient for general wedges is the Rigidity Theorem of the note " + GENERAL + ", called the *general "
         "note* below. Its model, notation and Theorem 8.1 are used as they stand.",
         "The proof rests on the Rigidity Theorem of Note 1 (Theorem 8.1). The model and the notation of Note 1 are "
         "used as they stand.", 1),
        ("The general note", "Note 1", None),
        ("the general note", "Note 1", None),
        ("the note shows", "Note 1 shows", 1),
        ("The solver of [direct24_2026_12_30](../direct24_2026_12_30/README.md) requires spots in known order and "
         "equally spaced in time.", "The programs of the paper require spots in known order and equally spaced in time.", 1),
        ("prisms with " + SQUARE, "prisms with " + PERPENDICULAR, 1),
        ("$\\blacksquare$", QED, None),
    ]),
    ("timed_positions_2026_12_30/timed_positions.md", [
        ("December 30, 2026. Written proof. The computed steps are certified by interval arithmetic. The proof has not "
         "been checked in Lean or by anyone outside the project. A separate AI review found no fatal error, repeated "
         "the computations with code of its own, and led to the corrections listed in the [README](README.md).\n", "", 1),
        ("In the " + PAPER + " Theorem E(b) and Theorem E(c) are the two parts of Theorem 1, and Theorem F is the part "
         "of Theorem 2 on two prisms.",
         "Theorem E(b) and Theorem E(c) are the two parts of Theorem 1 of the paper, and Theorem F is the part of its "
         "Theorem 2 on two prisms.", 1),
        ("the theorem of the note " + GENERAL + ", called the *general note* below. Its model, notation, conditions "
         "(N), (T), (S) and Theorem 8.1 are used as they stand. Two lemmas are taken from the note " + UNTIMED +
         ", called the *second note*.",
         "the theorem of Note 1. The model, the notation, the conditions (N), (T), (S) and Theorem 8.1 of Note 1 are "
         "used as they stand. Two lemmas are taken from Note 2.", 1),
        ("the general note", "Note 1", None),
        ("the second note", "Note 2", None),
        ("the manuscript", "the paper", 1),
        ("$\\blacksquare$", QED, None),
    ]),
    ("optics_paper_2026_12_30/third_order.md", [
        ("December 30, 2026. Derivation of Eqs. (6) to (8) and (12) of the paper. The symbolic steps",
         "This note derives Eqs. (6) to (8) and (12) of the paper. The symbolic steps", 1),
    ]),
    ("optics_paper_2026_12_30/computations.md", [
        ("December 30, 2026. Settings and records of the computations in Sections 3 and 5 to 7 of the paper "
         "([manuscript/edition_2026_12_30](../../../manuscript/edition_2026_12_30/README.md)).\n", "", 1),
        ("the [note on the third-order expansion](third_order.md)", "Note 4", 1),
    ]),
]

# Column widths in parts of the line, by note and number of the table. Other tables take their natural width.
WIDTHS = {
    (1, 1): [0.12, 0.36, 0.42],
    (1, 3): [0.23, 0.13, 0.165, 0.24, 0.16],
    (2, 1): [0.30, 0.13, 0.15, 0.175, 0.17],
    (3, 2): [0.28, 0.12, 0.16, 0.235, 0.13],
    (4, 1): [0.20, 0.74],
    (4, 2): [0.46, 0.29, 0.10, 0.09],
    (5, 2): [0.38, 0.07, 0.09, 0.20, 0.17],
    (5, 4): [0.25, 0.22, 0.22, 0.22],
    (5, 5): [0.27, 0.07, 0.21, 0.17, 0.18],
    (5, 6): [0.58, 0.14, 0.20],
    (5, 7): [0.52, 0.20, 0.20],
    (5, 9): [0.22, 0.30, 0.42],
}
# Tables that may be divided between two pages.
LONG = {(1, 3), (5, 9)}

PREAMBLE = r"""% Generated by make_supplement.py from the five notes named there. Edit the notes, then regenerate.
\documentclass[10pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[left=1in,right=1in,top=0.95in,bottom=0.9in,headsep=0.22in,footskip=0.4in]{geometry}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{microtype}
\usepackage{graphicx,booktabs,array,longtable,titlesec,fancyhdr,enumitem}
\usepackage[colorlinks=true,allcolors=black,pdftitle={Supplement 1: Unique identification of three-element Risley prism scanners from a single timed scan},pdfauthor={J. Babcanec, B. Campbell and E. Latash}]{hyperref}
\titleformat{\section}{\normalfont\large\bfseries}{}{0pt}{}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{}{0pt}{}
\titlespacing*{\section}{0pt}{0pt}{6pt}
\titlespacing*{\subsection}{0pt}{11pt plus 3pt minus 2pt}{3pt plus 1pt}
\setcounter{secnumdepth}{0}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt plus 1pt minus 1pt}
\setlength{\emergencystretch}{2em}
\setlength{\LTpre}{6pt}
\setlength{\LTpost}{4pt}
\setlist{itemsep=2pt,topsep=2pt,parsep=0pt,leftmargin=1.6em}
\allowdisplaybreaks
\raggedbottom
\widowpenalty=10000
\clubpenalty=10000
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyhead[L]{\small Supplement 1}
\fancyhead[R]{\small Babcanec, Campbell, and Latash}
\fancyfoot[C]{\small\thepage}
\newsavebox{\formulabox}
\newcommand{\fitmath}[1]{\sbox{\formulabox}{$\displaystyle #1$}%
\ifdim\wd\formulabox>.9\linewidth\resizebox{.9\linewidth}{!}{\usebox{\formulabox}}\else\usebox{\formulabox}\fi}
\newcommand{\qedmark}{\leavevmode\unskip\penalty9999 \hbox{}\nobreak\hfill\quad\hbox{$\blacksquare$}}
\newcommand{\file}[2]{\href{#1}{\texttt{#2}}}
\begin{document}
\begin{center}
{\large Supplement 1\par}\vspace{6pt}
{\LARGE\bfseries Unique identification of three-element Risley prism\\[2pt] scanners from a single timed scan\par}\vspace{9pt}
{\large J. Babcanec, B. Campbell, and E. Latash\par}
\end{center}
\vspace{4pt}

\begin{center}\small\renewcommand{\arraystretch}{1.15}
\begin{tabular}{@{}lp{4.9in}r@{}}
\toprule
Note & Content & Page\\
\midrule
1 & Consecutive exposures: Theorem 2 of the paper for three prisms, and the rigidity theorem on which Notes 2 and 3 rest & \pageref{note1}\\
2 & Extension of Note 1 to all physical setups, and positions without recorded times (Section 8 of the paper) & \pageref{note2}\\
3 & Chosen exposure times: Theorem 1 of the paper, and Theorem 2 for two prisms & \pageref{note3}\\
4 & Third-order expansion of the spot: Eqs.~(6) to (8) and (12) of the paper & \pageref{note4}\\
5 & Computational details: settings, additional tables, programs, and records & \pageref{note5}\\
\bottomrule
\end{tabular}\end{center}

\textbf{Notation.} Notes 1 to 3 write $\sigma^a_j$ and $\sigma^b_j$ for the slopes $a_j$ and $b_j$ of the paper and $b$ for the position $p_0$ of the beam, and they treat vectors perpendicular to the axis as pairs of real numbers. Notes 4 and 5 use the symbols of the paper. Equations, sections, lemmas, and theorems are numbered within each note.

\textbf{Status of the proofs.} The proofs in Notes 1 to 3 are written out in full. The steps that were computed are listed in Section 9 of Note 1 and in Section 7 of Notes 2 and 3 and are certified by interval arithmetic. The proofs have not been formalized in a proof assistant. Names of files refer to the repository of the paper, \url{https://github.com/jbabcanec/Risley_Prism}, and are linked to it.
"""

REFERENCES = r"""
\subsection{References}

{\small\raggedright
J. Ax, ``On Schanuel's conjectures,'' \href{https://doi.org/10.2307/1970774}{Ann. Math. \textbf{93}, 252--268 (1971)}.\par
J. Kirby, ``Variants of Schanuel's conjecture,'' \href{https://arxiv.org/abs/1801.08765}{arXiv:1801.08765 (2018)}.\par
B. T. Smith, ``Error bounds for zeros of a polynomial based upon Gerschgorin's theorems,'' \href{https://doi.org/10.1145/321607.321615}{J. ACM \textbf{17}, 661--674 (1970)}.\par
L. van den Dries and C. Miller, ``Geometric categories and o-minimal structures,'' \href{https://doi.org/10.1215/S0012-7094-96-08416-1}{Duke Math. J. \textbf{84}, 497--540 (1996)}.\par}
"""


def link(text, target, folder):
    """A file is printed by its name and linked to the public repository, a web address by the text of the link."""
    if target.startswith("http"):
        return r"\href{" + target + "}{" + text.replace("_", r"\_") + "}"
    path = (folder / target).resolve()
    if not path.exists():
        raise SystemExit(f"missing file: {path}")
    if path.name == "README.md":
        raise SystemExit(f"a link to a README has no name to print: {text}")
    name = path.name.replace("_", r"\_\allowbreak{}").replace(".", r"\allowbreak{}.", 1)
    return r"\file{" + WEB + path.relative_to(ROOT).as_posix() + "}{" + name + "}"


def inline(text, folder):
    """Convert one run of markdown text to LaTeX. Mathematics is passed through untouched."""
    spans = []

    def keep(s):
        spans.append(s)
        return f"\x00{len(spans) - 1}\x00"

    text = re.sub(r"\$[^$]+\$", lambda m: keep(m.group(0)), text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: keep(link(m.group(1), m.group(2), folder)), text)
    leftover = sorted({ch for ch in text if (ord(ch) > 127 and ch not in QED + "\u2212") or ch in "`<>|~^\\{}"})
    if leftover:
        raise SystemExit(f"unhandled characters {leftover} in: {text[:120]}")
    for ch in "_%&#":
        text = text.replace(ch, "\\" + ch)
    text = re.sub(r'"([^"]+)"', r"``\1''", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"\*(.+?)\*", r"\\emph{\1}", text)
    text = text.replace(QED, r"\qedmark{}").replace("\u2212", "$-$")
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], text)


def display(body):
    body = body.strip()
    tag = ""
    m = re.search(r"\\tag\{[^}]*\}", body)
    if m:
        tag = m.group(0)
        body = (body[: m.start()] + body[m.end():]).strip()
    return "\\begin{equation*}\n\\fitmath{" + body + "}" + tag + "\n\\end{equation*}"


def table(rows, folder, widths, long=False):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, rule, body = cells[0], cells[1], cells[2:]
    center = [r.endswith(":") for r in rule]
    if widths:
        if len(widths) != len(head):
            raise SystemExit(f"{len(head)} columns but {len(widths)} widths: {head}")
        spec = "".join(r">{%s\arraybackslash}p{%.3f\linewidth}" % (r"\centering" if c else r"\raggedright", w) for c, w in zip(center, widths))
    else:
        spec = "".join("c" if c else "l" for c in center)
    if long:
        first = " & ".join(inline(c, folder) for c in head) + r" \\\midrule"
        out = ["{\\small\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.12}",
               "\\begin{longtable}{@{}" + spec + "@{}}", "\\toprule " + first + "\\endhead", "\\bottomrule\\endfoot"]
        out += [" & ".join(inline(c, folder) for c in r) + r" \\" for r in body]
        return "\n".join(out + ["\\end{longtable}}"])
    out = ["\\begin{center}\\small\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.12}",
           "\\begin{tabular}{@{}" + spec + "@{}}\\toprule"]
    if any(head):
        out.append(" & ".join(inline(c, folder) for c in head) + r" \\\midrule")
    for r in body:
        out.append(" & ".join(inline(c, folder) for c in r) + r" \\")
    out.append("\\bottomrule\\end{tabular}\\end{center}")
    return "\n".join(out)


def convert(md, number, folder):
    blocks, tables = [], 0

    def stash(m):
        blocks.append(display(m.group(1)))
        return f"\x01{len(blocks) - 1}\x01"

    md = re.sub(r"\$\$(.+?)\$\$", stash, md, flags=re.S)
    lines = md.split("\n")
    out, para, i = [], [], 0

    def flush():
        if para:
            out.append(inline(" ".join(para), folder))
            out.append("")
            para.clear()

    while i < len(lines):
        s = lines[i].strip()
        if not s:
            flush()
            i += 1
            continue
        if s.startswith("# "):
            flush()
            out += [r"\clearpage" if number > 1 else r"\vspace{12pt}", r"\section{Note %d. %s}\label{note%d}" % (number, inline(s[2:], folder), number), ""]
            i += 1
            continue
        if s.startswith("## "):
            flush()
            out += [r"\subsection{" + inline(s[3:], folder) + "}", ""]
            i += 1
            continue
        if s.startswith("#"):
            raise SystemExit(f"unknown heading: {s}")
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            tables += 1
            out += [table(rows, folder, WIDTHS.get((number, tables)), (number, tables) in LONG), ""]
            continue
        bullet = s.startswith("- ")
        if bullet or re.match(r"\d+\.\s+", s):
            flush()
            env = "itemize" if bullet else "enumerate"
            pattern = r"-\s+" if bullet else r"\d+\.\s+"
            items = []
            while i < len(lines) and lines[i].strip():
                t = lines[i].strip()
                if re.match(pattern, t):
                    items.append([re.sub("^" + pattern, "", t)])
                else:
                    items[-1].append(t)
                i += 1
            out.append("\\begin{%s}" % env)
            out += ["\\item " + inline(" ".join(it), folder) for it in items]
            out += ["\\end{%s}" % env, ""]
            continue
        para.append(s)
        i += 1
    flush()
    text = "\n".join(out)
    text = re.sub(r"\s*\x01(\d+)\x01\s*", lambda m: "\n" + blocks[int(m.group(1))] + "\n", text)
    # text that follows a display in lower case continues the sentence
    text = re.sub(r"(\\end\{equation\*\})\n(?=[A-Z\\])", r"\1\n\n", text)
    unused = [k for k in WIDTHS if k[0] == number and k[1] > tables]
    if unused:
        raise SystemExit(f"note {number} has only {tables} tables, but widths are given for {unused}")
    return text


def load(name, changes):
    """Read a note, leave out its list of references and apply the replacements that belong to it."""
    md = (FULL / name).read_text(encoding="utf-8").split("\n## References\n")[0]
    for old, new, times in changes:
        count = md.count(old)
        if not count or (times is not None and count != times):
            raise SystemExit(f"{name}: {count} times instead of {times or 'at least once'}: {old[:90]!r}")
        md = md.replace(old, new)
    return md


def main():
    parts = [convert(load(name, changes), k, (FULL / name).parent) for k, (name, changes) in enumerate(NOTES, 1)]
    body = "\n".join(parts)
    for word in ("Lean", "manuscript", "the general note", "the second note"):
        if word in body:
            raise SystemExit(f"left in the text: {word!r} in {body[max(0, body.index(word) - 80):body.index(word) + 40]!r}")
    (HERE / "supplement.tex").write_text(PREAMBLE + "\n" + body + "\n" + REFERENCES + "\n\\end{document}\n", encoding="utf-8", newline="\n")
    print("wrote supplement.tex,", len(body), "characters")


if __name__ == "__main__":
    main()
