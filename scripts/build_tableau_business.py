"""Build a business presentation from measured results, with no invented sales data."""
import csv
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

from build_tableau import ROOT, OUT, element, datasource, worksheet, normalize_workbook

NAVY = '#10182C'
TEAL = '#087F8C'
PURPLE = '#7755CC'
INK = '#17243D'
MUTED = '#56657A'
PAPER = '#F2F5FA'
WHITE = '#FFFFFF'
W, H = 1440, 940


def style(zone, background, padding=0):
    rules = element(zone, 'zone-style')
    for attr, value in [('border-style', 'none'), ('border-width', 0), ('margin', 0),
                        ('padding', padding), ('background-color', background)]:
        element(rules, 'format', attr=attr, value=value)


class Page:
    def __init__(self, parent, number, title, subtitle):
        self.name = f'{number:02d} | {title}'
        self.dash = element(parent, 'dashboard', name=self.name)
        element(self.dash, 'style')
        element(self.dash, 'size', maxheight=H, minheight=H, maxwidth=W, minwidth=W)
        sources = element(self.dash, 'datasources')
        element(sources, 'datasource', name='Evidence', caption='Evidence')
        self.base = element(element(self.dash, 'zones'), 'zone', id=1, type='layout-basic',
                            x=0, y=0, w=100000, h=100000)
        self.next_id = 2
        self.sheets = []
        self.box(0, 0, W, 182, NAVY)
        self.text(32, 18, 1100, 24, 'SONORA  /  MUSIC DISCOVERY', 12, '#62DEC9', True, NAVY)
        self.text(32, 53, 1340, 51, title, 29, WHITE, True, NAVY)
        self.text(32, 115, 1340, 45, subtitle, 13, '#D1DBEE', False, NAVY)
        tabs = ['THE OPPORTUNITY', 'PRODUCT PROOF', 'DELIVERY & SCALE', 'PILOT PROPOSAL']
        for i, label in enumerate(tabs):
            self.text(32+i*350, 196, 330, 31, f'0{i+1}  {label}', 11,
                      WHITE if i+1 == number else MUTED, True,
                      PURPLE if i+1 == number else '#E5EAF3')
        self.text(32, 898, 1376, 30,
                  f'SONORA  |  Concept brand for this project     •     {number:02d} / 04     •     Use the workbook tabs to switch pages',
                  10, MUTED)

    def zone(self, x, y, w, h, **attrs):
        z = element(self.base, 'zone', id=self.next_id, x=round(x/W*100000),
                    y=round(y/H*100000), w=round(w/W*100000), h=round(h/H*100000), **attrs)
        self.next_id += 1
        return z

    def box(self, x, y, w, h, background):
        z = self.zone(x, y, w, h, type='text')
        element(element(z, 'formatted-text'), 'run', ' ')
        style(z, background)

    def text(self, x, y, w, h, text, size=13, color=INK, bold=False, background=PAPER):
        z = self.zone(x, y, w, h, type='text')
        element(element(z, 'formatted-text'), 'run', text, fontname='Arial', fontsize=size,
                fontcolor=color, bold=str(bold).lower())
        style(z, background, 3)

    def card(self, x, value, label, note, accent=TEAL):
        self.box(x, 248, 328, 137, WHITE)
        self.box(x, 248, 5, 137, accent)
        self.text(x+19, 260, 295, 49, value, 28, accent, True, WHITE)
        self.text(x+19, 309, 295, 28, label, 12, INK, True, WHITE)
        self.text(x+19, 342, 295, 32, note, 10, MUTED, False, WHITE)

    def panel(self, x, y, w, h, title, body, accent=TEAL):
        self.box(x, y, w, h, WHITE)
        self.box(x, y, w, 4, accent)
        self.text(x+16, y+16, w-32, 34, title, 17, accent, True, WHITE)
        self.text(x+16, y+59, w-32, h-70, body, 13, INK, False, WHITE)

    def chart(self, name, x, y, w, h):
        z = self.zone(x, y, w, h, name=name, show_title='true')
        style(z, WHITE, 12)
        self.sheets.append(name)

    def finish(self):
        style(self.base, PAPER)


def build():
    report_path = ROOT/'results/upgraded_evaluation.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    methods = report['methods']
    before, after = methods['Original two-signal'], methods['Upgraded with variety']
    users = report['test_users']
    labels = {'Original two-signal': 'Original mix', 'Listening only': 'Listening only',
              'PageRank without variety': 'Graph ranking', 'Upgraded with variety': 'Graph + variety'}
    metrics = [('Recovered songs', 'recall_at_10', users, 'n0'),
               ('Recovery percent', 'recall_at_10', 100, 'n0.0'),
               ('Ranking score', 'ndcg_at_10', 1, 'n0.000'),
               ('Artist variety percent', 'artist_variety', 100, 'n0.0'),
               ('Feature similarity', 'intra_list_similarity', 1, 'n0.000'),
               ('Catalog reached percent', 'catalog_coverage', 100, 'n0.00'),
               ('Request median ms', 'median_seconds', 1000, 'n0.0')]
    schema = [('Method', 'string', 'dimension', None)] + [(label, 'real', 'measure', fmt) for label, _, _, fmt in metrics]
    rows = [[labels[name]]+[values[key]*scale for _, key, scale, _ in metrics] for name, values in methods.items()]
    wb = ET.Element('workbook', version='18.1', **{'source-platform': 'win', 'locale': 'en_US'})
    element(wb, 'style-theme', name='smooth')
    defs = datasource(element(wb, 'datasources'), 'Evidence', 'evidence.csv', schema)
    actions = element(wb, 'actions')
    sheets = element(wb, 'worksheets')
    chart_specs = [
        ('Recovery | hidden songs found out of 500', 'Recovered songs', TEAL, 'One hidden song per test listener; ten recommendations. Higher is better.'),
        ('Recovery | percent of hidden songs found', 'Recovery percent', TEAL, 'Share of 500 hidden songs found. Percent units, not a fraction.'),
        ('Variety | distinct artists per list (%)', 'Artist variety percent', PURPLE, 'Distinct normalized artists divided by returned songs. Higher is more artist variety.'),
        ('Repetition | similarity between songs', 'Feature similarity', TEAL, 'Mean feature similarity within each list. Lower means less feature repetition; not measured enjoyment.'),
        ('Reach | share of catalog recommended (%)', 'Catalog reached percent', PURPLE, 'Unique recommended track IDs across this test divided by 50,683 tracks.'),
        ('Speed | different requests, median milliseconds', 'Request median ms', PURPLE, 'First 30 test requests, indexes preloaded, separate method caches. Excludes browser rendering and audio previews.')]
    for title, metric, color, context in chart_specs:
        worksheet(sheets, title, 'Evidence', defs, 'Method', metric, context, color, [])
        sheet = sheets[-1]
        for fmt in sheet.findall(".//style-rule[@element='mark']/format[@attr='color']"):
            fmt.set('attr', 'mark-color')
        for fmt in sheet.findall(".//style-rule[@element='header']/format[@attr='width']"):
            fmt.set('value', '155')
        for run in sheet.findall('./layout-options/title/formatted-text/run'):
            run.set('fontsize', '13')
    names = [spec[0] for spec in chart_specs]
    dashboards = element(wb, 'dashboards')
    pages = []
    p = Page(dashboards, 1, 'A better next song. A clearer product story.',
             'A music discovery concept for streaming teams: combine sound, listening patterns and song connections.')
    pages.append(p)
    p.card(32, '50,683', 'Songs in the catalog', 'Project dataset • not licensed inventory')
    p.card(381, '9.71M', 'Listening records processed', '962,037 listeners in the dataset', PURPLE)
    p.card(730, f"{after['recall_at_10']/before['recall_at_10']:.2f}×", 'Recovery vs the original mix', '94 hidden songs found vs 41 / 500')
    p.card(1079, '18.8%', 'Upgraded recovery at 10', 'Measured offline • 500 test listeners', PURPLE)
    p.chart(names[0], 32, 406, 824, 356)
    p.panel(879, 406, 529, 170, 'THE PROBLEM TO EXPLORE',
            'Listeners can get stuck hearing similar songs.\nOur proposal: make discovery easier while giving\npeople control over how familiar the next song feels.')
    p.panel(879, 592, 529, 170, 'THE PRODUCT PROMISE',
            'Start with a song. Get a varied shortlist, a reason\nfor each suggestion, and a playlist that fits the time\nyou have. Validate the benefit in a listener pilot.', PURPLE)
    p.text(32, 786, 1376, 88,
           'DECISION  /  Move to a measured pilot, not a revenue forecast.\nListening-only recovered 120 / 500 songs and remains the strongest recovery baseline. The product case is control and discovery; retention and revenue benefits are still hypotheses.',
           13, WHITE, False, NAVY)
    p.finish()
    p = Page(dashboards, 2, 'Show the evidence. Explain the trade-offs.',
             'Same 500 test listeners • same hidden songs • settings chosen on 100 separate validation listeners')
    pages.append(p)
    p.chart(names[1], 32, 249, 676, 268)
    p.chart(names[2], 732, 249, 676, 268)
    p.chart(names[3], 32, 537, 676, 268)
    p.chart(names[4], 732, 537, 676, 268)
    p.text(32, 823, 1376, 61,
           'READ THIS TOGETHER  /  Adding variety to graph ranking raises artist share from 43.1% to 53.5%, while recovery changes from 18.6% to 18.8%. The original mix has higher artist variety; the upgraded mix does not win every metric. Click a bar to highlight its method.',
           12, WHITE, False, NAVY)
    p.finish()
    latency = report['latency']
    p = Page(dashboards, 3, 'Build for a smooth listening experience.',
             'Local engineering measurements • response times cover recommendation logic, not the full browser experience')
    pages.append(p)
    p.card(32, f"{latency['warm_repeated_request_median_seconds']*1000:.1f} ms", 'Repeated request median', '30 repeats • cached result')
    p.card(381, f"{latency['warm_repeated_request_p95_seconds']*1000:.1f} ms", 'Repeated request p95', '95% of measured repeats below this', PURPLE)
    p.card(730, f"{after['median_seconds']*1000:.0f} ms", 'Different request median', '30 requests • indexes preloaded')
    p.card(1079, f"{latency['cold_engine_and_request_seconds']:.2f} s", 'New engine + first request', 'Separate scope from cached timings', PURPLE)
    p.chart(names[5], 32, 406, 824, 351)
    p.panel(879, 406, 529, 351, 'HOW THE PRODUCT WORKS',
            '01   INPUT\nA song, optional mood and available time.\n\n02   FIND + RANK\nSound features and shared listeners find options.\nLocal PageRank follows candidate connections.\n\n03   ADD VARIETY\nReduce repeated features; explain the shortlist.\n\n04   REUSE\nKeep indexes loaded and cache repeat requests.')
    p.text(32, 781, 1376, 99,
           'ENGINEERING PRIORITY  /  Optimize new requests before expanding the pilot.\nThe upgraded median is 355 ms versus 171 ms for the original mix in the same request comparison. Cached speed is useful, but it is not the speed of every new request. Next: measure end-to-end p95 and concurrent users.',
           13, WHITE, False, NAVY)
    p.finish()
    p = Page(dashboards, 4, 'Turn the prototype into a testable business.',
             'Proposed pilot • timeline and commercial approach are a plan, not completed work or measured business results')
    pages.append(p)
    p.panel(32, 249, 442, 229, '01  CUSTOMER & VALUE',
            'Start with a small music app or catalog team.\n\nOffer a discovery module that accepts a song\nand returns an explainable shortlist.\n\nPossible pricing: a pilot fee, then usage-based\nAPI pricing if customer value is demonstrated.')
    p.panel(499, 249, 442, 229, '02  WHAT TO MEASURE',
            'Compare listening-only with graph + variety.\n\nTrack saves per recommendation, early skips,\nrepeat sessions, end-to-end p95 latency,\nand cost per 1,000 requests.\n\nAgree success thresholds before launch.', PURPLE)
    p.panel(966, 249, 442, 229, '03  WHAT WE NEED',
            'A pilot partner and consented feedback.\n\nConfirm music rights and data permissions.\nInstrument recommendations and outcomes.\n\nSet a capacity limit and rollback plan.\nNo paid customers or revenue are claimed.')
    p.text(32, 499, 1376, 37, 'A PROPOSED FOUR-WEEK PILOT', 18, INK, True)
    stages = [('WEEK 01', 'Define', 'Choose the audience.\nAgree metrics and consent.'),
              ('WEEK 02', 'Integrate', 'Connect the app.\nCheck quality and latency.'),
              ('WEEK 03', 'Observe', 'Run a controlled comparison.\nCollect saves and skips.'),
              ('WEEK 04', 'Decide', 'Review benefit and cost.\nExpand, revise or stop.')]
    for i, (week, title, body) in enumerate(stages):
        p.panel(32+349*i, 550, 328, 179, f'{week}  /  {title}', body, TEAL if i%2 == 0 else PURPLE)
    p.text(32, 758, 1376, 117,
           'THE ASK  /  Approve a limited pilot and the measurement work needed to judge it.\n\nWe have offline evidence of stronger recovery than the original mix, working recommendation controls and local timing measurements. A pilot must now establish whether real listeners save more songs and return more often, at an acceptable operating cost.',
           14, WHITE, False, NAVY)
    p.finish()
    windows = element(wb, 'windows', source_height='1000')
    for index, p in enumerate(pages):
        if p.sheets:
            action = element(actions, 'action', name=f'[Highlight{index}]', caption='Highlight this method')
            element(action, 'activation', auto_clear='true', type='on-select')
            element(action, 'source', dashboard=p.name, type='sheet')
            command = element(action, 'command', command='tsc:brush')
            element(command, 'param', name='field-captions', value='Method')
            element(command, 'param', name='target', value=p.name)
        window = element(windows, 'window', name=p.name, **{'class': 'dashboard', 'maximized': 'true'})
        viewpoints = element(window, 'viewpoints')
        for name in p.sheets:
            element(element(viewpoints, 'viewpoint', name=name), 'zoom', type='entire-view')
        element(window, 'active', id=-1)
    for name in names:
        window = element(windows, 'window', name=name, **{'class': 'worksheet'})
        element(element(window, 'viewpoint'), 'zoom', type='entire-view')
    element(wb, 'thumbnails')
    normalize_workbook(wb)
    ET.indent(wb, space='  ')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow([s[0] for s in schema])
    writer.writerows(rows)
    OUT.mkdir(exist_ok=True)
    output = OUT/'Music_Recommendation_Business_Proposal.twbx'
    with ZipFile(output, 'w', ZIP_DEFLATED) as package:
        package.writestr('Music_Recommendation_Business_Proposal.twb', ET.tostring(wb, encoding='utf-8', xml_declaration=True))
        package.writestr('Data/evidence.csv', stream.getvalue())
        package.writestr('provenance.json', json.dumps({
            'source': 'results/upgraded_evaluation.json',
            'sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
            'test_users': users, 'tableau_open_verified': False,
            'scope': 'Offline evidence. Commercial positioning and four-week pilot are proposals, not business results.'}, indent=2))
    with ZipFile(output) as package:
        assert package.testzip() is None
        parsed = ET.fromstring(package.read('Music_Recommendation_Business_Proposal.twb'))
        assert len(parsed.findall('./dashboards/dashboard')) == 4
        assert len(parsed.findall('./worksheets/worksheet')) == 6
        assert parsed.get('source-build')
        for window in parsed.findall('./windows/window[@class="worksheet"]'):
            assert window[0].tag == 'cards'
        for column in parsed.findall('.//column[@default-format]'):
            assert column.get('default-format').startswith('n0')
        for dash in parsed.findall('./dashboards/dashboard'):
            zones = dash.findall('.//zone')
            assert len({z.get('id') for z in zones}) == len(zones)
            for z in zones:
                assert int(z.get('x'))+int(z.get('w')) <= 100001
                assert int(z.get('y'))+int(z.get('h')) <= 100001
                if z.get('name'):
                    assert z.get('name') in names
        data = list(csv.DictReader(io.StringIO(package.read('Data/evidence.csv').decode())))
        upgraded = next(row for row in data if row['Method'] == 'Graph + variety')
        assert float(upgraded['Recovered songs']) == 94
        assert float(upgraded['Recovery percent']) == 18.8
    print(f'Created {output}: four dashboards, six interactive worksheets. Structure and source values checked; native opening unverified.')


if __name__ == '__main__':
    build()
