"""Character error rate evaluation for aligned UTF-8 text samples.

Install: python -m pip install rapidfuzz
Run from the benchmarking directory:
    python evaluate.py gold_normalised ptp_normalised tesseract_normalised --metric nCER
For CER, supply cleaned, passage-aligned files BEFORE typographic normalisation:
    python evaluate.py gold_cleaned ptp_cleaned tesseract_cleaned --metric CER
Use --output results.csv to save detailed counts and aggregate scores.

Files follow OCR_<language>_<source>[_normalised|_cleaned].txt,
where source is gold, ptp or tesseract. Any language codes are accepted.
All three directories must contain the same set of samples (one per language).
Remove paratext and rejoin printed line-break hyphenation beforehand; preserve
recognition errors. The script does not perform OCR or infer passage boundaries.
"""
import argparse
import csv
import re
import unicodedata
from pathlib import Path
from rapidfuzz.distance import Levenshtein


def normalise(text, language, metric):
    text = re.sub(r'\s+', '', unicodedata.normalize('NFC', text))
    if metric == 'nCER':
        text = text.translate(str.maketrans({
            '’': "'", '‘': "'", '“': '"', '”': '"',
            '–': '-', '—': '-', '―': '-'}))
        if language.upper() == 'RU':
            text = text.replace('\u0301', '')
    return text


def load_samples(directory, source, metric):
    samples = {}
    for path in sorted(directory.glob('*.txt')):
        match = re.fullmatch(rf'OCR_(.+)_{source}(?:_normalised|_cleaned)?', path.stem)
        if not match:
            raise ValueError(f'Unexpected filename: {path.name}')
        language = match[1].upper()
        if language in samples:
            raise ValueError(f'Duplicate sample: {language} in {directory}')
        if metric == 'CER' and path.stem.endswith('_normalised'):
            raise ValueError('CER requires texts before typographic normalisation.')
        samples[language] = normalise(path.read_text(encoding='utf-8-sig'), language, metric)
    if not samples:
        raise ValueError(f'No samples in {directory}')
    return samples


def evaluate(reference, hypothesis):
    if not reference:
        raise ValueError('Empty reference text')
    ops = Levenshtein.editops(reference, hypothesis)
    s, d, i = (sum(op.tag == tag for op in ops) for tag in ('replace', 'delete', 'insert'))
    errors = s + d + i
    return dict(gold_characters=len(reference), ocr_characters=len(hypothesis),
                substitutions=s, deletions=d, insertions=i, errors=errors,
                rate=100 * errors / len(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for source in ('gold', 'ptp', 'tesseract'):
        parser.add_argument(source, type=Path, help=f'{source} text directory')
    parser.add_argument('--metric', choices=['CER', 'nCER'], default='nCER')
    parser.add_argument('--output', type=Path, help='Optional CSV output path')
    args = parser.parse_args()
    gold = load_samples(args.gold, 'gold', args.metric)
    rows = []
    for source in ('ptp', 'tesseract'):
        ocr = load_samples(getattr(args, source), source, args.metric)
        if gold.keys() != ocr.keys():
            raise ValueError(f'Mismatched sample sets for {source}: {gold.keys() ^ ocr.keys()}')
        details = [dict(tool=source, metric=args.metric, sample=lang,
                        **evaluate(gold[lang], ocr[lang])) for lang in sorted(gold)]
        rows.extend(details)
        totals = {key: sum(r[key] for r in details) for key in
                  ('gold_characters', 'ocr_characters', 'substitutions', 'deletions', 'insertions', 'errors')}
        rows.append(dict(tool=source, metric=args.metric, sample='Macro-average',
                         rate=sum(r['rate'] for r in details) / len(details)))
        rows.append(dict(tool=source, metric=args.metric, sample='Micro-average',
                         **totals, rate=100 * totals['errors'] / totals['gold_characters']))
    print(f'{"Tool":12} {"Sample":15} {args.metric + " (%)":>10}')
    for row in rows:
        print(f'{row["tool"]:12} {row["sample"]:15} {row["rate"]:10.3f}')
    if args.output:
        with args.output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
