#!/usr/bin/env bash
# Compila os relatórios e artigos da versão 0.6 e copia os PDFs com o nome versionado.
#   bash docs/report/v06/build_pdfs.sh            # todos
#   bash docs/report/v06/build_pdfs.sh cambio     # só um
# Requer XeLaTeX, latexmk e as fontes TeX Gyre. Os arquivos auxiliares ficam fora do Git.
set -euo pipefail
cd "$(dirname "$0")"
VERSION=$(python3 -c "import re;print(re.search(r'version\s*=\s*\"([^\"]+)\"',open('../../../pyproject.toml').read()).group(1))")
declare -A NAME=([manual]=manual_de_metodos [artigo]=artigo [eficacia]=eficacia [aves]=aves
                 [comunidades]=comunidades [cambio]=cambio [energia]=energia [goleiro]=goleiro)
DOCS=("${@:-manual artigo eficacia aves comunidades cambio energia goleiro}")
for doc in ${DOCS[@]}; do
  [ -f "$doc.tex" ] || { echo "--  $doc.tex não existe"; continue; }
  latexmk -xelatex -interaction=nonstopmode -halt-on-error -silent "$doc.tex" >/dev/null
  cp "$doc.pdf" "tangara_v${VERSION}_${NAME[$doc]}.pdf"
  echo "ok  tangara_v${VERSION}_${NAME[$doc]}.pdf ($(pdfinfo "$doc.pdf" | awk '/Pages/{print $2}') páginas)"
done
latexmk -c -silent >/dev/null 2>&1 || true
