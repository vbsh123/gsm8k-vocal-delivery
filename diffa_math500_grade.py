"""MATH-500 final-answer grading in an isolated Math-Verify process."""
import json
from pathlib import Path
import re
import sys

REQUIREMENTS = ('math-verify==0.8.0', 'latex2sympy2_extended==1.10.2',
                'antlr4-python3-runtime==4.13.2', 'sympy==1.14.0', 'mpmath==1.3.0')


def expression(text):
    from math_verify import parse, LatexExtractionConfig
    text = text.strip()
    if text.startswith('$') and text.endswith('$'):
        text = text.strip('$').strip()
    if (text.startswith(r'\(') and text.endswith(r'\)')) or (text.startswith(r'\[') and text.endswith(r'\]')):
        text = text[2:-2].strip()
    return parse('$' + text + '$', extraction_config=[LatexExtractionConfig()], extraction_mode='first_match')


def grade(gold, response):
    from math_verify import parse, verify
    text = response.strip()
    last = text.splitlines()[-1] if text else ''
    marked = re.fullmatch(r'#### (\S.*)', last)
    # Explicit answers take precedence over earlier numbers in the working.
    if marked:
        pred = expression(marked[1])
    elif '####' in text:
        pred = expression(text.rsplit('####', 1)[1].strip())
    else:
        pred = parse(text, extraction_mode='first_match')
    ref = expression(gold)
    if not ref:
        raise ValueError(f'Unparseable MATH-500 reference {gold!r}')
    correct = bool(pred and verify(ref, pred))
    return {'strict-match': bool(marked and correct), 'flexible-math': correct,
            'format-compliant': bool(marked)}


if __name__ == '__main__':
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    json.dump([grade(gold, response) for gold, response in json.load(sys.stdin)], sys.stdout)
