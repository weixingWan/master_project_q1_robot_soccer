"""Plot matched official and private evaluations after the final Actor freeze."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FONT = Path('/usr/share/fonts/truetype/dejavu')
DRAW_NAMES = ('Instructor assessment', 'Fresh mixed starts', 'Fresh 0.8 m starts')
COLORS = ('#4b6274', '#087f77')
INK, MUTED, LINE = '#182d39', '#4a5b66', '#d7dfe2'


def read(path):
    return json.loads(path.read_text())


def evaluations():
    selection = read(ROOT / 'candidate/selection.json')
    expected = [selection['parent'], selection['winner_sha256']]
    official_paths = [ROOT.parent / 'kicking-full-goal-20261206/course-submission/kicking.json',
                      ROOT / 'official/kicking.json']
    reports = [read(p) for p in official_paths]
    assert [r['checkpoint']['checkpoint_sha256'] for r in reports] == expected
    panels = [[r['episodes'] for r in reports]]
    for report in reports:
        assert sum(row['verified_success'] for row in report['episodes']) == report['overall']['successes']
    for name in ('mixed', 'close'):
        pair = []
        for tag, checksum in zip(('frozen', 'challenger'), expected):
            path = ROOT / 'review' / name / tag
            receipt, summary = read(path / 'identity.json'), read(path / 'summary.json')
            assert receipt['sha256'] == checksum
            rows = [read(path / f"{start['seed']}.json") for _, start in receipt['starts']]
            assert sum(r['verified_success'] for r in rows) == summary['all']['goals']
            pair.append(rows)
        panels.append(pair)
    for pair, total in zip(panels, (40, 40, 24)):
        assert len(pair[0]) == len(pair[1]) == total
        assert [(r['seed'], r['initial_conditions']) for r in pair[0]] == [
            (r['seed'], r['initial_conditions']) for r in pair[1]]
    return panels, [r['task_score_out_of_15'] for r in reports]


def render(panels, scores):
    canvas = Image.new('RGB', (1380, 892), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    def label(x, y, string, size=22, color=INK, bold=False):
        name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        draw.text((x, y), string, fill=color, font=ImageFont.truetype(str(FONT / name), size), anchor='lt')
    def bars(x, y, values, total, width, height=15):
        for i, (value, color) in enumerate(zip(values, COLORS)):
            top = y + i * 29
            draw.rectangle((x, top, x + width - 1, top + height - 1), fill='#eaf0f1')
            filled = round(width * value / total)
            if filled:
                draw.rectangle((x, top, x + filled - 1, top + height - 1), fill=color)
            label(x + width + 14, top - 3, f'{value}/{total}', 21, color, True)
    label(58, 37, 'Kicking performance on matched starts', 43, bold=True)
    label(60, 100, f'Instructor score out of 15     Protected {scores[0]:.3f}     ·     Challenger {scores[1]:.3f}', 23, MUTED)
    for x, color, name in zip((60, 448), COLORS, ('Protected 25-goal Actor', 'Frozen challenger')):
        draw.rectangle((x, 157, x + 27, 173), fill=color)
        label(x + 41, 153, name, 23, color, True)
    draw.line((60, 205, 1320, 205), fill=LINE, width=2)
    label(58, 234, 'Verified goals across all starts', 30, bold=True)
    for x, title, pair in zip((60, 495, 930), DRAW_NAMES, panels):
        label(x, 302, title, 23, bold=True)
        bars(x, 353, [sum(r['verified_success'] for r in rows) for rows in pair],
             len(pair[0]), 267, 17)
    draw.line((60, 429, 1320, 429), fill=LINE, width=2)
    label(58, 463, 'Close-right starts at 0.8 m and +60°', 30, bold=True)
    label(60, 511, 'Each denominator counts the matching starts in that draw.', 21, MUTED)
    cols = (315, 666, 1013)
    for x, title in zip(cols, DRAW_NAMES):
        label(x, 566, title, 20, bold=True)
    labels = ('Foot contact', 'Verified goal', 'Fall')
    events = (lambda r: r['first_touch_s'] is not None, lambda r: r['verified_success'], lambda r: r['fall'])
    for i, (name, event) in enumerate(zip(labels, events)):
        y = 620 + 80 * i
        label(60, y + 7, name, 23, bold=True)
        for x, pair in zip(cols, panels):
            def close_right(row):
                base = row['initial_conditions']['base_case']
                return base['distance'] == .8 and base['heading_degrees'] == 60
            subsets = [[r for r in rows if close_right(r)] for rows in pair]
            assert len(subsets[0]) == len(subsets[1]) > 0
            bars(x, y, [sum(event(r) for r in rows) for rows in subsets], len(subsets[0]), 190, 13)
    label(60, 854, 'Counts show episodes meeting each condition. A fall can occur after foot contact.', 17, MUTED)
    return canvas


if __name__ == '__main__':
    required = [ROOT / 'candidate/selection.json', ROOT / 'official/kicking.json']
    required += [ROOT / 'review' / pane / tag / 'summary.json'
                 for pane in ('mixed', 'close') for tag in ('frozen', 'challenger')]
    if not all(p.is_file() for p in required):
        raise SystemExit('Waiting for candidate freeze, official score, and four complete paired summaries.')
    image = render(*evaluations())
    output = ROOT / 'kicking-results.png'
    temporary = output.with_suffix('.tmp')
    image.save(temporary, format='PNG', optimize=True)
    with Image.open(temporary) as checked:
        assert checked.format == 'PNG' and checked.size == image.size
        checked.verify()
    temporary.replace(output)
    print(output)
