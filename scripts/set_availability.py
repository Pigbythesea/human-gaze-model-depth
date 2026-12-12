"""Generate final availability paragraphs from the published repository/archive URLs."""
import argparse
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]


def public_url(value):
    parsed = urlparse(value)
    if parsed.scheme != 'https' or not parsed.netloc or any(x in value.lower() for x in ['placeholder', 'example.com', '<', '>', '{', '}']):
        raise argparse.ArgumentTypeError('Supply the actual public HTTPS repository or archive URL.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-url', type=public_url, required=True)
    parser.add_argument('--archive-url', type=public_url, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'reproduced/availability.tex')
    args = parser.parse_args()
    text = r'''\section*{Data availability}
The derived numerical results and source data supporting the main figures, Supplementary Figures and Supplementary Tables are available in the versioned archive at \url{ARCHIVE_URL}. The archive includes model-by-depth results, per-image behavioral measures, participant-by-region cortical measures, statistical resampling outputs and figure inputs. The original datasets are available from their providers: COCO-FreeView and COCO-Search18 (\url{https://sites.google.com/view/cocosearch/}), CAT2000 (\url{https://saliency.mit.edu/downloads.html}), SALICON (\url{https://www.salicon.net/}), and the Natural Scenes Dataset through the Algonauts 2023 release (\url{https://algonautsproject.com/2023/challenge.html}; \url{https://registry.opendata.aws/nsd/}). Original images and participant records are obtained under the respective providers' access conditions.

\section*{Code availability}
The code for model feature extraction, fixation prediction, cortical encoding, statistical analysis and figure generation is available at \url{CODE_URL}. The version used for this article is archived at \url{ARCHIVE_URL}, together with the scientific configurations, checkpoint identities and reproduction instructions.
'''.replace('CODE_URL', args.code_url).replace('ARCHIVE_URL', args.archive_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
