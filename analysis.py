from datetime import date
from pathlib import Path
import csv
import hashlib

import matplotlib
import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon
from PIL import Image

root = Path(__file__).resolve().parent
data = root / 'data'
tables = root / 'tables'
figures = root / 'figures'
tables.mkdir(exist_ok=True)
figures.mkdir(exist_ok=True)

for item in pd.read_csv(data / 'sources.csv').itertuples():
    assert hashlib.sha256((data / item.file).read_bytes()).hexdigest() == item.sha256, item.file

streams = ['incineration', 'alternative', 'offensive']
spending = ['cost_' + k for k in streams]
prefixes = ['incineration (clinical', 'alternative treatment (clinical', 'offensive waste']
stream_names = ['Incineration', 'Alternative treatment', 'Offensive waste']
years = list(range(18, 26))
window = [22, 23, 24, 25]
start, end = 22, 25


def period(y, mark='/'):
    return '20%02d%s%02d' % (y, mark, y + 1)


def growth(a, b):
    return 100 * (b / a - 1)


def number(column):
    return pd.to_numeric(column.str.strip().str.replace(',', '', regex=False), errors='coerce')


def read_sites(y):
    path = data / ('eric_site_%s.csv' % period(y, '-'))
    head = path.read_bytes()[:3]
    raw = pd.read_csv(path, skiprows=int(head[:2] == b',,'), dtype=str, keep_default_na=False,
                      encoding='utf-8-sig' if head == b'\xef\xbb\xbf' else 'latin1')

    def field(prefix, unit):
        column, = [c for c in raw if c.lower().startswith(prefix) and unit in c.lower()]
        return number(raw[column])

    out = raw[['Trust Code', 'Trust Name', 'Trust Type', 'Site Code']].copy()
    out.columns = ['code', 'name', 'kind', 'site']
    out = out.apply(lambda s: s.str.strip())
    out['year'] = y
    for k, prefix in zip(streams, prefixes):
        out[k] = field(prefix, 'tonnes')
        out['cost_' + k] = field(prefix, 'cost')
    out['municipal'] = field('clinical waste processed at municipal', 'tonnes') if y >= 22 else np.nan
    return out


sites = pd.concat([read_sites(y) for y in years], ignore_index=True)
assert not sites.duplicated(['year', 'code', 'site']).any()

amendments = []
for y in (19, 21, 22, 23):
    book = openpyxl.load_workbook(data / ('eric_amendments_%s.xlsx' % period(y, '-')), read_only=True, data_only=True)
    for sheet in book:
        rows = list(sheet.iter_rows(max_col=9, values_only=True))
        if len(rows) < 8:
            continue
        heading = str(rows[5][0]).lower().strip()
        stream = next((k for k, prefix in zip(streams, prefixes) if heading.startswith(prefix)), None)
        if stream is None or not ('tonnes' in heading or 'cost' in heading):
            continue
        field = 'cost_' + stream if 'cost' in heading else stream
        for row in rows[7:]:
            code = str(row[0]).strip()
            if len(code) == 3 and code.startswith('R') and all(isinstance(v, (int, float)) for v in row[6:8]):
                amendments.append([y, code, str(row[2]).strip(), field, float(row[6]), float(row[7]), 'Official amendment'])
    book.close()
quality = pd.read_csv(data / 'eric_amendments_2018-19.csv')
amendments += [[18, r.trust, r.site, r.stream, float(r.reported), float(r.amended), 'Data quality report']
               for r in quality.itertuples()]
amendments = pd.DataFrame(amendments, columns=['year', 'code', 'site', 'field', 'before', 'after', 'source'])
assert amendments.field.isin(streams).sum() == 28 and amendments.field.isin(spending).sum() == 25
for item in amendments.itertuples():
    hit = sites.year.eq(item.year) & sites.code.eq(item.code) & sites.site.eq(item.site)
    assert hit.sum() == 1 and abs(sites.loc[hit, item.field].item() - item.before) < 1e-5, item
    sites.loc[hit, item.field] = item.after

succession = pd.read_csv(data / 'successors.csv')
follow = dict(zip(succession.source, succession.analytic_key))
acute = set(sites.loc[sites.year.eq(end) & sites.kind.str.startswith('ACUTE'), 'code'])
assert len(follow) == 20 and len(acute) == 134
sites['trust'] = sites.code.replace(follow)
linked = sites[sites.trust.isin(acute)].copy()

panel = linked.groupby(['year', 'trust'], as_index=False)[streams + spending].sum(min_count=1)
panel[streams + spending] = panel[streams + spending].fillna(0)
panel['total'] = panel[streams].sum(axis=1)
panel = panel[panel.total > 0].copy()
assert len(panel) == 8 * 133 and panel.trust.nunique() == 133


def wide(column):
    return panel.pivot(index='trust', columns='year', values=column)


inc, alt, off = [wide(k) for k in streams]
tot = inc + alt + off
ratio = inc / tot
share = 100 * ratio
trusts = inc.index
recent = linked[linked.year.ge(start)].copy()
recent['overlap'] = recent[['incineration', 'municipal']].fillna(0).min(axis=1)
mun = recent.groupby(['trust', 'year']).municipal.sum().unstack().reindex(trusts).fillna(0)
overlap = recent.groupby(['trust', 'year']).overlap.sum().unstack().reindex(trusts).fillna(0)
national = panel.groupby('year')[streams + spending + ['total']].sum()
everyone = sites.groupby('year')[streams].sum().sum(axis=1)
coverage = 100 * national.total / everyone
acute_part = 100 * sites.loc[sites.year.eq(end) & sites.kind.str.startswith('ACUTE'), streams].sum().sum() / everyone[end]

latest = sites.sort_values('year').drop_duplicates('code', keep='last').set_index('code').name


def proper(text, short=False):
    words = []
    for i, word in enumerate(text.split()):
        if word in ('NHS', 'UK'):
            words.append(word)
        elif i and word in ('AND', 'OF', 'THE', 'FOR', 'IN', 'ON', 'UPON'):
            words.append(word.lower())
        else:
            words.append('-'.join(part.capitalize() for part in word.split('-')))
    out = ' '.join(words)
    if short:
        for tail in (' NHS Foundation Trust', ' NHS Trust'):
            if out.endswith(tail):
                out = out[:-len(tail)]
    return out


codes = sorted(set(linked.loc[linked.year.isin([start, end]), 'code']))
attended = ['Attended first appointment', 'Attended subsequent appointment']


def admissions(y):
    sheet = pd.read_excel(data / ('admissions_%s.xlsx' % period(y, '-')), sheet_name='Hospital Providers', header=None)
    assert any('admission' in str(v).lower() for v in sheet[8].iloc[:42])
    body = sheet.loc[sheet[0].astype(str).str.fullmatch('R[A-Z0-9]{2}(?:-X)?'), [0, 8]].copy()
    body.columns = ['code', 'admissions']
    body['code'] = body.code.astype(str).str.replace(r'-X$', '', regex=True)
    body = body[body.code.isin(codes)].set_index('code')
    assert body.index.is_unique
    return pd.to_numeric(body.admissions, errors='coerce')


def attendances(y):
    raw = pd.read_csv(data / ('outpatients_%s.csv' % period(y, '-')), encoding='cp1252', dtype=str, keep_default_na=False)
    raw['code'] = raw.ORGANISATION_CODE.str.replace(r'-X$', '', regex=True)
    raw['measure'] = raw.MEASURE.str.replace(r'^\d+\.', '', regex=True)
    kept = raw[raw.GEOGRAPHY_LEVEL.str.endswith('Provider') & raw.code.isin(codes) & raw.measure.isin(attended)].copy()
    assert not kept.duplicated(['ORGANISATION_CODE', 'measure']).any()
    kept['count'] = pd.to_numeric(kept.MEASURE_VALUE, errors='coerce')
    grid = kept.groupby(['code', 'measure'])['count'].sum(min_count=1).unstack()
    out = pd.DataFrame({'attendances': grid[attended].sum(axis=1, min_count=2)})
    out['suppressed'] = kept['count'].isna().groupby(kept.code).sum()
    return out


def occupied(y):
    parts = []
    for q in range(1, 5):
        sheet = pd.read_excel(data / ('beds_%s_q%d.xlsx' % (period(y, '-'), q)), sheet_name='NHS Trust by Sector', header=None)
        top = sheet.index[sheet[4].astype(str).str.strip().eq('Org Code')][0]
        assert str(sheet.iloc[top - 1, 12]).strip() == 'Occupied'
        body = sheet.loc[sheet[4].notna() & sheet[3].astype(str).str.fullmatch('Y..'), [4, 12]].copy()
        body.columns = ['code', 'occupied']
        edges = [date(2000 + y, 4, 1), date(2000 + y, 7, 1), date(2000 + y, 10, 1), date(2001 + y, 1, 1), date(2001 + y, 4, 1)]
        days = (edges[q] - edges[q - 1]).days
        body['occupied'] = (days * pd.to_numeric(body.occupied, errors='coerce')).round()
        assert body.code.is_unique
        parts.append(body[body.code.isin(codes)])
    return pd.concat(parts).groupby('code').occupied.sum(min_count=4)


measures = ['admissions', 'attendances', 'occupied']
activity = []
for y in (start, end):
    frame = pd.DataFrame(index=pd.Index(codes, name='code'))
    frame['admissions'] = admissions(y).reindex(codes)
    seen = attendances(y)
    frame['attendances'] = seen.attendances.reindex(codes)
    frame['suppressed'] = seen.suppressed.reindex(codes)
    frame['occupied'] = occupied(y).reindex(codes)
    frame['year'] = y
    activity.append(frame.reset_index())
activity = pd.concat(activity, ignore_index=True)
membership = linked.loc[linked.year.isin([start, end]), ['year', 'trust', 'code']].drop_duplicates()
activity = membership.merge(activity, on=['year', 'code'], how='left', validate='1:1')
incomplete = activity.code.eq('RDU') & activity.year.eq(start)
activity['usable'] = ~incomplete & activity.suppressed.eq(0) & activity[measures].gt(0).all(axis=1)
complete = activity.groupby('trust').usable.all().reindex(trusts)
volume = activity.groupby(['trust', 'year'])[measures].sum(min_count=1).unstack()
before = volume.xs(start, axis=1, level='year').reindex(trusts)
after = volume.xs(end, axis=1, level='year').reindex(trusts)

book = openpyxl.load_workbook(data / 'gdp_deflator.xlsx', data_only=True)
deflator = {str(row[1]): row[2] for row in book.worksheets[0].iter_rows(min_row=8, max_col=3, values_only=True) if row[1]}
book.close()
prices = {y: deflator[period(y, '-')] for y in window}
assert prices[start] == 88.4564 and prices[end] == 100

factors = {'NHS': [901.29, 359.2936, 21.29], 'published': [1074, 569, 249], 'domestic': [1074, 569, 172]}


def emitted(key, year, mask=None):
    rows = slice(None) if mask is None else mask
    return sum(f * frame.loc[rows, year].sum() for f, frame in zip(factors[key], (inc, alt, off))) / 1000


def on_target(i, a, o):
    t = i + a + o
    return (i / t <= .2) & (a <= .2 * t) & (o >= .6 * t)


met = {y: on_target(inc[y], alt[y], off[y]) for y in window}
target = met[end]
low = ratio[start] <= .2
low_end = ratio[end] <= .2
change = inc[end] - inc[start]
more = change > 0
less = change < 0
forced = inc[start] > .2 * tot[end]
offensive_up = off[end] / tot[end] > off[start] / tot[start]
share_up = ratio[end] > ratio[start]
share_down = ratio[end] < ratio[start]
majority = share[window].gt(50).all(axis=1)
others = ~majority
kept_cornwall = inc[end].copy()
kept_cornwall.loc['REF'] = inc.loc['REF', end - 1]
rate_up = {m: (inc[end] * before[m] > inc[start] * after[m]) & complete for m in measures}
rate_down = (inc[end] / after.admissions < inc[start] / before.admissions) & complete
per_admission = (100 * ((inc[end] / inc[start]) / (after.admissions / before.admissions) - 1)).where(complete)
seven = target & rate_up['admissions'] & more


def per_thousand(mask, frame, year, measure='admissions'):
    keep = mask & complete
    return 1e6 * inc.loc[keep, year].sum() / frame.loc[keep, measure].sum()


def counted(to=None):
    i = inc[end] + (mun[end] if to == 'incineration' else 0)
    a = alt[end] + (mun[end] if to == 'alternative' else 0)
    t = tot[end] + mun[end]
    return (i <= .2 * t) & (a <= .2 * t) & (off[end] >= .6 * t)


with_municipal = {'own': counted(), 'incineration': counted('incineration'), 'alternative': counted('alternative')}
always = with_municipal['own'] & with_municipal['incineration'] & with_municipal['alternative']
lowest = np.maximum.reduce([mun[end] - overlap[end], 5 * inc[end] - tot[end], 5 * alt[end] - tot[end]])
highest = np.minimum(mun[end], off[end] / .6 - tot[end])
possible = pd.Series(lowest <= highest + 1e-8, index=trusts)
assert (always <= possible).all() and (always <= target).all()


def certain(error):
    lo, hi = 1 - error, 1 + error
    sure = ((hi * inc[end] <= .2 * (hi * inc[end] + lo * (alt[end] + off[end])))
            & (hi * alt[end] <= .2 * (hi * alt[end] + lo * (inc[end] + off[end])))
            & (lo * off[end] >= .6 * (lo * off[end] + hi * (inc[end] + alt[end]))))
    return sure, sure & (lo * inc[end] > hi * inc[start])


real = {y: national.loc[y, spending] * 100 / prices[y] / 1e6 for y in (start, end)}
fall_alt = growth(national.alternative[20], national.alternative[end])
fall_inc = growth(national.incineration[20], national.incineration[end])
gain = national.offensive[end] - national.offensive[start]
imperial = panel[panel.trust.eq('RYJ')].set_index('year')

def screen_returns(weights):
    screened = weights.copy()
    flags = pd.DataFrame(False, index=weights.index, columns=years)
    for year in years:
        nearest = sorted((y for y in years if y != year), key=lambda y: abs(year - y))[:2]
        first, second = (weights[y] for y in nearest)
        mean = (first + second) / 2
        current = weights[year]
        outside = (current > 3 * np.maximum(first, second)) | (current < np.minimum(first, second) / 3)
        flags[year] = outside & ((current - mean).abs() > 100)
        screened[year] = current.mask(flags[year], mean)
    return screened, flags.sum()


screened, counts = zip(*(screen_returns(frame) for frame in (inc, alt, off)))
replacements = sum(counts)
adjusted = pd.DataFrame({stream: values.sum() for stream, values in zip(streams, screened)})
differences = growth(adjusted.loc[start], adjusted.loc[end])
screen_inc, screen_alt, screen_off = screened
screen_target = on_target(*(stream[end] for stream in screened))
screen_more = screen_inc[end] > screen_inc[start]
screen_majority = (screen_inc[window] > (screen_alt + screen_off)[window]).all(axis=1)
screen_fixed = screen_inc[end].copy()
screen_fixed.loc['REF'] = screen_inc.loc['REF', end - 1]
screen_change = growth(screen_inc[start].sum(), screen_fixed.sum())
increases = change[target & more]
open_markers = (adjusted - national.loc[years, streams]).abs() > 1000
assert [years_mask.index[years_mask].tolist() for _, years_mask in open_markers.items()] == [[18], [18, 19, 23], [18, 22, 25]]
additional_counts = {
    measure: int((always & complete & (inc[end] * before[measure] < inc[start] * after[measure])).sum())
    for measure in measures
}
assert [additional_counts[m] for m in measures] == [10, 13, 11]
exception = change[always & rate_down & ~less]
assert exception.index.tolist() == ['RTH'] and round(exception.item(), 1) == 15.8

found = [
    national.incineration[start], national.incineration[end],
    national.alternative[start], national.alternative[end],
    national.offensive[start], national.offensive[end],
    national.total[start], national.total[end],
    100 * (national.alternative[start] - national.alternative[end]) / gain,
    100 * (national.incineration[start] - national.incineration[end]) / gain,
    growth(national.alternative[start], national.alternative[end]),
    growth(national.offensive[start], national.offensive[end]),
    growth(national.incineration[start], national.incineration[end]),
    100 * national.incineration[start] / national.total[start],
    100 * national.incineration[end] / national.total[end],
    fall_alt, fall_inc,
    round(-fall_alt, 1) / 61, round(-fall_inc, 1) / 35,
    offensive_up.sum(), (offensive_up & share_up).sum(), (offensive_up & share_down).sum(),
    change[offensive_up & share_up].sum(), change[offensive_up & share_down].sum(),
    met[start].sum(), target.sum(), (target & more).sum(),
    (target & low).sum(), (target & low & more).sum(), change[target & low].sum(),
    (target & ~low).sum(), (target & ~low & less).sum(), change[target & ~low].sum(),
    (target & ~low & forced).sum(), (target & low & forced).sum(),
    change[target].sum(),
    (low & low_end).sum(), (low & low_end & more).sum(), (low & low_end & less).sum(), change[low & low_end].sum(),
    majority.sum(),
    100 * tot.loc[majority, end].sum() / tot[end].sum(),
    100 * inc.loc[majority, end].sum() / inc[end].sum(),
    inc.loc[majority, start].sum(), inc.loc[majority, end].sum(),
    others.sum(),
    growth(inc.loc[others, start].sum(), inc.loc[others, end].sum()),
    growth(inc.loc[majority, start].sum(), inc.loc[majority, end].sum()),
    100 * change['REF'] / change[majority].sum(),
    inc.loc['REF', end - 1], inc.loc['REF', end],
    growth(inc.loc[majority, start].sum(), kept_cornwall[majority].sum()),
    growth(inc[start].sum(), kept_cornwall.sum()),
    complete.sum(),
    per_thousand(majority, after, end), per_thousand(others, after, end),
    per_thousand(complete, before, start), per_thousand(complete, after, end),
    growth(before.loc[complete, 'admissions'].sum(), after.loc[complete, 'admissions'].sum()),
    growth(before.loc[complete, 'occupied'].sum(), after.loc[complete, 'occupied'].sum()),
    emitted('NHS', start), emitted('NHS', end),
    growth(emitted('NHS', start), emitted('NHS', end)), growth(emitted('NHS', 20), emitted('NHS', end)),
    100 * factors['NHS'][0] * inc[start].sum() / 1000 / emitted('NHS', start),
    100 * factors['NHS'][0] * inc[end].sum() / 1000 / emitted('NHS', end),
    emitted('published', start), emitted('published', end),
    growth(emitted('published', start), emitted('published', end)), growth(emitted('published', 20), emitted('published', end)),
    100 * factors['published'][0] * inc[start].sum() / 1000 / emitted('published', start),
    100 * factors['published'][0] * inc[end].sum() / 1000 / emitted('published', end),
    (target & rate_up['admissions']).sum(), seven.sum(),
    emitted('NHS', end, seven) - emitted('NHS', start, seven),
    emitted('published', end, seven) - emitted('published', start, seven),
    *[(f[0] - f[2]) / (f[1] - f[2]) for f in factors.values()],
    national.alternative[18], national.alternative[19],
    share.loc['RK9', 24], share.loc['RHM', 23],
    mun[start].sum(), mun[end].sum(),
    (target & rate_down).sum(), always.sum(), (always & rate_down).sum(),
    imperial.alternative[23], imperial.alternative[24], mun.loc['RYJ', 24], mun.loc['RYJ', end],
    100 * off.loc['RYJ', end] / (tot.loc['RYJ', end] + mun.loc['RYJ', end]),
    certain(.05)[0].sum(), certain(.05)[1].sum(), certain(.1)[0].sum(), certain(.1)[1].sum(),
    growth(inc.loc[complete, start].sum() / before.loc[complete, 'occupied'].sum(),
           inc.loc[complete, end].sum() / after.loc[complete, 'occupied'].sum()),
    real[start].sum(), real[end].sum(),
    acute_part,
    (always & rate_down & less).sum(),
    replacements.sum(), replacements[years[0]], *adjusted.to_numpy().ravel(), *differences,
    screen_change, screen_target.sum(), (screen_target & screen_more).sum(), screen_majority.sum(),
    (increases < 16).sum(), increases.sum(), increases.nlargest(2).sum(),
]

with open(data / 'checks.csv', encoding='utf-8-sig', newline='') as handle:
    listed = list(csv.DictReader(handle))
assert len(listed) == len(found) == 138
failed = []
for number, (row, value) in enumerate(zip(listed, found), 2):
    digits = len(row['calculated'].partition('.')[2])
    same = not row['calculated'] or abs(float(value) - float(row['calculated'])) <= .5 * 10 ** -digits + 1e-9
    rounded = abs(float(value) - float(row['reported'])) <= float(row['step']) / 2 + 1e-9
    if not (same and rounded):
        failed.append(f'checks.csv line {number}, %s: calculated %.6f, listed %s, reported %s' % (row['measure'], value, row['calculated'], row['reported']))
if failed:
    raise SystemExit('Values that disagree with the text:\n' + '\n'.join(failed))


def cell(value, digits=0, sign=False):
    if value is None or pd.isna(value):
        return ''
    text = f'{abs(value):,.{digits}f}'
    if float(text.replace(',', '')) == 0:
        return text
    return ('−' if value < 0 else '+' if sign else '') + text


def curly(rows):
    return [[str(value).replace("'", '’') for value in row] for row in rows]


def save(name, grid):
    width = max(len(row) for row in grid)
    with open(tables / (name + '.csv'), 'w', encoding='utf-8-sig', newline='') as out:
        csv.writer(out).writerows(curly([list(row) + [''] * (width - len(row)) for row in grid]))


def pair(name, a, b, digits):
    return [name, cell(a, digits), cell(b, digits), cell(b - a, digits, True)]


grid = [['Measure', period(start), period(end), 'Change']]
for k, name in zip(streams, stream_names):
    grid.append(pair(name + ', tonnes', national.loc[start, k], national.loc[end, k], 0))
grid.append(pair('Three streams, tonnes', national.total[start], national.total[end], 0))
for k, name in zip(streams, stream_names):
    grid.append(pair(name + ', % of the three streams', 100 * national.loc[start, k] / national.total[start],
                     100 * national.loc[end, k] / national.total[end], 2))
grid.append(pair('Clinical waste sent to municipal plants, tonnes', mun[start].sum(), mun[end].sum(), 0))
grid.append(pair('Incineration, kg per 1,000 admissions', per_thousand(complete, before, start), per_thousand(complete, after, end), 0))
for key, name in [('NHS', 'NHS factors'), ('published', 'published factors')]:
    grid.append(pair('Emissions, %s, tonnes CO₂e' % name, emitted(key, start), emitted(key, end), 0))
    grid.append(pair('Incineration, %% of emissions, %s' % name,
                     100 * factors[key][0] * inc[start].sum() / 1000 / emitted(key, start),
                     100 * factors[key][0] * inc[end].sum() / 1000 / emitted(key, end), 2))
grid.append(pair('Expenditure, £ million at 2025/26 prices', real[start].sum(), real[end].sum(), 2))
grid.append(pair('Expenditure, £ per tonne at 2025/26 prices', 1e6 * real[start].sum() / national.total[start],
                 1e6 * real[end].sum() / national.total[end], 2))
save('Table_1', grid)

grid = [['A. Shares and target', 'Trusts', 'Trusts incinerating more tonnes', 'Net change, tonnes']]
for name, mask in [('All trusts', pd.Series(True, index=trusts)), ('Share of offensive waste rose', offensive_up),
                   ('  Share of incineration also rose', offensive_up & share_up),
                   ('  Share of incineration fell', offensive_up & share_down),
                   ('Target met in 2025/26', target), ('  Incineration above 20% in 2022/23', target & ~low),
                   ('  Incineration at or below 20% in 2022/23', target & low)]:
    grid.append([name, cell(mask.sum()), cell((mask & more).sum()), cell(change[mask].sum(), 0, True)])
grid.append(['B. Persistent majority incineration', 'Above half in every return (%d trusts)' % majority.sum(),
             'Other trusts (%d)' % others.sum()])
columns = []
for mask in (majority, others):
    first, last = inc.loc[mask, start].sum(), inc.loc[mask, end].sum()
    columns.append([cell(first), cell(last), cell(growth(first, last), 1, True),
                    cell(growth(first, kept_cornwall[mask].sum()), 1, True),
                    cell(100 * tot.loc[mask, end].sum() / tot[end].sum(), 1), cell(100 * last / inc[end].sum(), 1),
                    cell(per_thousand(mask, before, start)), cell(per_thousand(mask, after, end))])
for i, name in enumerate(['Incineration in 2022/23, tonnes', 'Incineration in 2025/26, tonnes', 'Change, %',
                          'Change with the last return of Royal Cornwall held at 2024/25, %',
                          'Part of the three streams in 2025/26, %', 'Part of all incineration in 2025/26, %',
                          'Incineration per 1,000 admissions in 2022/23, kg', 'Incineration per 1,000 admissions in 2025/26, kg']):
    grid.append([name, columns[0][i], columns[1][i]])
save('Table_A11', grid)


def day(text):
    moment = date.fromisoformat(text)
    return '%d %s %d' % (moment.day, moment.strftime('%B'), moment.year)


def listed_names(mask):
    return ' and '.join(proper(latest[code], True) for code in trusts[mask])


notes = []

grid = [['Former trust', 'Code', 'Trust followed with', 'Code', 'Legal date', 'ODS record number']]
for item in succession.sort_values(['successor_start', 'source'], na_position='last').itertuples():
    legal = isinstance(item.successor_start, str)
    grid.append([proper(latest[item.source]), item.source, proper(latest[item.analytic_key]), item.analytic_key,
                 day(item.successor_start) if legal else '', '%d' % item.ods_succession_id if legal else ''])
single = succession[succession.successor_start.isna()]
divided = succession[succession.all_legal_successors.fillna('').str.contains('|', regex=False)]
assert len(single) == 1 and len(divided) == 1 and set(divided.all_legal_successors.item().split('|')) == {single.source.item(), single.analytic_key.item()}
save('Table_A1', grid)
notes.append(['Table A.1', 'Trusts followed together with their predecessors or successors',
              'ODS, Organisation Data Service [14]. %s is not a former trust. %s was divided between it and %s, so that the '
              'returns made before the division belong to neither alone, and the two successors were followed as one unit. '
              'Numbers in square brackets refer to the reference list of the article.'
              % (proper(latest[single.source.item()]), proper(latest[divided.source.item()]), proper(latest[single.analytic_key.item()]))])

grid = [['A. Reported weight and shares of the three streams in the %d trusts' % len(trusts)],
        ['Year', 'Incineration, tonnes', 'Alternative treatment, tonnes', 'Offensive waste, tonnes', 'Three streams, tonnes',
         'Incineration, %', 'Alternative treatment, %', 'Offensive waste, %']]
for y in years:
    line = national.loc[y]
    grid.append([period(y)] + [cell(line[k]) for k in streams] + [cell(line.total)]
                + [cell(100 * line[k] / line.total, 1) for k in streams])
grid += [['B. Part of the %d trusts in the three streams of all NHS providers' % len(trusts)],
         ['Year', 'All NHS providers, tonnes', 'The %d trusts, tonnes' % len(trusts), 'The %d trusts, %%' % len(trusts)]]
for y in (start, end):
    grid.append([period(y), cell(everyone[y]), cell(national.total[y]), cell(coverage[y], 1)])
grid += [['C. Amendments applied to the returns of the %d trusts' % len(trusts)],
         ['Year', 'Trust', 'Field', 'Source', 'Sites', 'As first published', 'As amended']]
units = {k: name + ', tonnes' for k, name in zip(streams, stream_names)}
units.update({'cost_' + k: name + ', £' for k, name in zip(streams, stream_names)})
applied = amendments[amendments.code.isin(set(linked.code))].sort_values(['year', 'code'], kind='stable')
for (y, code, field, source), part in applied.groupby(['year', 'code', 'field', 'source'], sort=False):
    grid.append([period(y), '%s (%s)' % (proper(sites.loc[sites.year.eq(y) & sites.code.eq(code), 'name'].iloc[0], True), code),
                 units[field], source, cell(len(part)), cell(part.before.sum(), 0 if field in spending else 2),
                 cell(part.after.sum(), 0 if field in spending else 2)])
grid += [['D. Definition of clinical waste sent to municipal plants'], ['Year', 'Wording of the data definitions']]
for y in (start, end):
    book = openpyxl.load_workbook(data / ('eric_definitions_%s.xlsx' % period(y, '-')), read_only=True, data_only=True)
    wording = []
    for row in book['Data definitions'].iter_rows(values_only=True):
        filled = [str(v).strip() for v in row if v is not None]
        if 'Tonnes' in filled and any(v.lower().startswith('clinical waste processed at municipal') for v in filled):
            wording.append(filled[-1].split('\n')[0].strip())
    book.close()
    assert len(wording) == 1
    grid.append([period(y), wording[0]])
grid += [['E. National change in incineration with single returns held at their value of %s' % period(end - 1)],
         ['Returns', 'Incineration in %s, tonnes' % period(end), 'Change from %s, tonnes' % period(start), 'Change from %s, %%' % period(start)]]
for name, fixed in [('As reported', []), ('Royal Cornwall Hospitals held', ['REF']),
                    ('Royal Cornwall Hospitals and Royal Orthopaedic Hospital held', ['REF', 'RRJ'])]:
    kept = inc[end].copy()
    kept.loc[fixed] = inc.loc[fixed, end - 1]
    grid.append([name, cell(kept.sum()), cell(kept.sum() - inc[start].sum(), 0, True), cell(growth(inc[start].sum(), kept.sum()), 1, True)])
grid += [['F. Weights with returns out of line with the two nearest years replaced'],
         ['Year', 'Weights replaced', 'Incineration, tonnes', 'Alternative treatment, tonnes',
          'Offensive waste, tonnes', 'Three streams, tonnes']]
for y in years:
    grid.append([period(y), cell(replacements[y]), *[cell(z) for z in adjusted.loc[y]], cell(adjusted.loc[y].sum())])
grid += [['Results with these weights', 'Value'],
         ['Weights replaced across all years', cell(replacements.sum())]]
for stream, name in zip(streams, stream_names):
    grid.append(['Change in %s from 2022/23 to 2025/26, %%' % name.lower(), cell(differences[stream], 1, True)])
grid += [['Change in incineration with Royal Cornwall at its 2024/25 weight, %', cell(screen_change, 1, True)],
         ['Trusts meeting the target in 2025/26', cell(screen_target.sum())],
         ['Of these, trusts incinerating more tonnes than in 2022/23', cell((screen_target & screen_more).sum())],
         ['Trusts incinerating more than half in all four returns from 2022/23 to 2025/26', cell(screen_majority.sum())]]
save('Table_A2', grid)
notes.append(['Table A.2', 'The three streams by year, coverage and reporting definitions',
              'Shares are percentages of the three streams, and changes were calculated from unrounded values. The amendment of '
              '2018/19 follows the data quality report of that year, '
              'and the others the amendment files published with the returns [11]. EWC, European Waste Catalogue, in which code '
              '18-01-09 denotes medicines and code 18-01-03 infectious waste. In block E the returns named were given the '
              'incinerated tonnes that the trust had reported for %s, and the Royal Orthopaedic Hospital is the specialist trust '
              'whose board papers differ from its return [39]. In block F a weight was replaced by the mean of the two nearest '
              'original returns for the same trust and stream only if two conditions were met. The weight had to differ '
              'from that mean by more than 100 tonnes. It also had to exceed three times the larger value or fall below '
              'one-third of the smaller. The largest replacements were in the return of the Queen Victoria Hospital '
              'for 2018/19, which gave 8,090 tonnes for the three streams, compared with 96 to 275 tonnes in the other years.'
              % period(end - 1)])

mean_first = [frame[[22, 23]].mean(axis=1) for frame in (inc, alt, off)]
mean_last = [frame[[24, 25]].mean(axis=1) for frame in (inc, alt, off)]
mean_change = mean_last[0] - mean_first[0]
five = 100 * (off[end] / tot[end] - off[start] / tot[start]) >= 5
grid = [['Definition', 'Trusts', 'Trusts incinerating more tonnes', 'Net change, tonnes']]
for name, mask, moved in [
        ('Incineration and alternative treatment each at most 20% and offensive waste at least 60% in 2025/26 (main definition)', target, change),
        ('Incineration at most 20% and offensive waste at least 60% in 2025/26, alternative treatment not considered',
         low_end & (off[end] >= .6 * tot[end]), change),
        ('Main definition applied to the mean of 2024/25 and 2025/26, with change from the mean of 2022/23 and 2023/24',
         on_target(*mean_last), mean_change),
        ('Share of offensive waste at least 5 percentage points higher in 2025/26 than in 2022/23', five, change)]:
    grid.append([name, cell(mask.sum()), cell((mask & (moved > 0)).sum()), cell(moved[mask].sum(), 0, True)])
save('Table_A3', grid)
notes.append(['Table A.3', 'Results under other definitions of the target',
              'Shares are percentages of the three streams. Net change is the change in incinerated tonnes between 2022/23 and '
              '2025/26 in the trusts of each row. In the third row the shares and the change were calculated from two-year means of tonnes.'])

grid = [['Measure of activity', 'Activity', '', '', 'Incineration per unit of activity, kg', '', '',
         'Trusts on target incinerating more per unit'],
        ['', period(start), period(end), 'Change, %', period(start), period(end), 'Change, %', '']]
for m, name, scale, unit, digits in [('admissions', 'Admissions (incineration per 1,000)', 1, 1e6, 0),
                                     ('attendances', 'Face-to-face outpatient attendances (incineration per 1,000)', 1, 1e6, 0),
                                     ('occupied', 'Occupied overnight beds, daily average (incineration per bed)', 365, 1e3, 1)]:
    a, b = before.loc[complete, m].sum() / scale, after.loc[complete, m].sum() / scale
    h0, h1 = inc.loc[complete, start].sum(), inc.loc[complete, end].sum()
    grid.append([name, cell(a), cell(b), cell(growth(a, b), 1, True), cell(unit * h0 / a, digits), cell(unit * h1 / b, digits),
                 cell(growth(h0 / a, h1 / b), 1, True), cell((target & rate_up[m]).sum())])
assert [(target & rate_up[m]).sum() for m in measures] == [7, 4, 6]
save('Table_A4', grid)
notes.append(['Table A.4', 'Incineration in relation to admissions, outpatient attendances and occupied beds',
              'Activity and incineration are those of the %d trusts with complete activity data for both years [15–17]. The last '
              'column counts, among the %d trusts on target with complete data, those in which incineration per unit of activity '
              'was higher in 2025/26 than in 2022/23. Changes were calculated from unrounded values.'
              % (complete.sum(), (target & complete).sum())])

grid = [['A. Trusts on target in 2025/26 under further conditions'],
        ['Waste counted in the total', 'Trusts on target', 'Of these, incinerating less per admission than in 2022/23',
         'Of these, not judged on admissions']]
for name, mask in [('Three streams only', target),
                   ('With waste sent to municipal plants as a stream of its own', with_municipal['own']),
                   ('With that waste added to incineration', with_municipal['incineration']),
                   ('With that waste added to alternative treatment', with_municipal['alternative']),
                   ('Under each of these three allocations', always),
                   ('With that waste counted once where it may repeat incinerated waste', possible & target)]:
    grid.append([name, cell(mask.sum()), cell((mask & rate_down).sum()), cell((mask & ~complete).sum())])
grid += [['B. Reporting error in every stream of the %d trusts on target' % target.sum()],
         ['Error in either direction', 'Trusts certain to have met the target', 'Of these, certain to have incinerated more tonnes']]
for error, name in [(.01, '1%'), (.025, '2.5%'), (.05, '5%'), (.1, '10%')]:
    sure, rising = certain(error)
    grid.append([name, cell(sure.sum()), cell(rising.sum())])
added = possible & target & ~always
assert [with_municipal[k].sum() for k in with_municipal] == [18, 18, 18] and always.sum() == 18
assert (added.sum(), (added & rate_down).sum(), (target & ~complete).sum(), (always & ~complete).sum()) == (1, 1, 1, 1)
save('Table_A5', grid)
notes.append(['Table A.5', 'Attainment of the target with waste sent to municipal plants and with reporting errors',
              'Waste sent to municipal plants is reported outside the three streams. With that waste in the total, a trust met the '
              'target only if offensive waste also made up at least 60% of the total. In the last row of block A that waste was '
              'taken to repeat incinerated waste by up to the smaller of the two entries at each site, with the rest counted as a '
              'stream of its own, and a trust was counted if it met the target for any amount within that range. A trust was not '
              'judged on admissions unless its activity data were complete for both years. In block B a trust was certain to have met the target if it met it under every combination of '
              'errors, and certain to have incinerated more if the lowest tonnage consistent with its return of 2025/26 exceeded '
              'the highest consistent with that of 2022/23.'])

grid = [['Stream', 'Expenditure, £ million', '', '', '', 'Expenditure per tonne, £', '', '', ''],
        ['', '2022/23 at current prices', '2022/23 at 2025/26 prices', '2025/26', 'Change',
         '2022/23 at current prices', '2022/23 at 2025/26 prices', '2025/26', 'Change']]
for k, name in list(zip(streams, stream_names)) + [(None, 'Three streams')]:
    keys = spending if k is None else ['cost_' + k]
    weight = {y: national.total[y] if k is None else national.loc[y, k] for y in (start, end)}
    paid = national.loc[start, keys].sum() / 1e6
    a, b = real[start][keys].sum(), real[end][keys].sum()
    grid.append([name, cell(paid, 2), cell(a, 2), cell(b, 2), cell(b - a, 2, True), cell(1e6 * paid / weight[start], 2),
                 cell(1e6 * a / weight[start], 2), cell(1e6 * b / weight[end], 2),
                 cell(1e6 * (b / weight[end] - a / weight[start]), 2, True)])
save('Table_A6', grid)
notes.append(['Table A.6', 'Expenditure on the three streams',
              'Expenditure of 2022/23 was converted to 2025/26 prices with the GDP deflator [20]. Changes are at 2025/26 prices '
              'and were calculated from unrounded values.'])

grid = [['Trust', 'Code', 'Incineration in 2022/23, %', 'Incinerated tonnes', '', '', 'Change per admission, %',
         'On target with waste sent to municipal plants counted', 'Both further conditions met'],
        ['', '', '', period(start), period(end), 'Change', '', '', '']]
for code in share.loc[target, start].sort_values(ascending=False).index:
    judged = bool(complete[code])
    grid.append([proper(latest[code], True), code, cell(share.loc[code, start], 1), cell(inc.loc[code, start], 1),
                 cell(inc.loc[code, end], 1), cell(change[code], 1, True), cell(per_admission[code], 1, True),
                 'Yes' if always[code] else 'No',
                 ('Yes' if always[code] and rate_down[code] else 'No') if judged or not always[code] else 'Not judged'])
assert sum(row[-1] == 'Yes' for row in grid) == 10 and sum(row[-2] == 'Yes' for row in grid) == 18
edge = target & ~low & share[start].round(1).eq(20)
assert edge.sum() == 1
assert [cell(alt.loc['RXW', y]) for y in [21, 22, 23]] == ['1,071', '81', '938']
assert cell(share.loc['RXW', start], 1) == '70.1'
save('Table_A7', grid)
notes.append(['Table A.7', 'The %d trusts that met the target in 2025/26' % target.sum(),
              'Trusts are ordered by the share of incineration in 2022/23. %s incinerated %s%% of its waste in that year and was '
              'counted above 20%%. Change per admission is the change in incinerated tonnes per admission between 2022/23 and '
              '2025/26, and changes were calculated from unrounded values. The two further conditions are lower incineration per admission '
              'than in 2022/23 and attainment of the target with waste sent to municipal plants counted under each of the three '
              'allocations of Table A.5. %s could not be judged because its admissions for 2022/23 were incomplete. %s would meet '
              'both conditions if its waste sent to municipal plants repeated waste already entered as incinerated and the rest were '
              'counted as a stream of its own.'
              % (listed_names(edge), cell(share.loc[edge, start].item(), 2), listed_names(target & ~complete),
                 listed_names(added & rate_down))])

grid = [['Returns in which more than half of the waste was incinerated', 'Trusts', 'Incineration in 2022/23, tonnes',
         'Incineration in 2025/26, tonnes', 'Change, %', 'Change in the other trusts, %']]
for count, name in enumerate(['2022/23', '2022/23 and 2023/24', '2022/23 to 2024/25', '2022/23 to 2025/26'], 1):
    mask = share[window[:count]].gt(50).all(axis=1)
    first, last = inc.loc[mask, start].sum(), inc.loc[mask, end].sum()
    grid.append([name, cell(mask.sum()), cell(first), cell(last), cell(growth(first, last), 1, True),
                 cell(growth(inc.loc[~mask, start].sum(), inc.loc[~mask, end].sum()), 1, True)])
save('Table_A8', grid)
notes.append(['Table A.8', 'Trusts that incinerated more than half of their waste, by number of returns required',
              'Each row requires more than half of the three streams to have been incinerated in every return named. The other '
              'trusts are the rest of the %d.' % len(trusts)])

documents = pd.read_csv(data / 'documents.csv').set_index('code').statement
assert set(documents.index) <= set(trusts[majority])
grid = [['Trust', 'Code', 'Incinerated tonnes', '', '', '', 'Share of waste incinerated, %', '', '', '', 'Published document'],
        ['', ''] + [period(y) for y in window] * 2 + ['']]
for code in inc.loc[majority, end].sort_values(ascending=False).index:
    grid.append([proper(latest[code], True), code] + [cell(inc.loc[code, y]) for y in window]
                + [cell(share.loc[code, y], 1) for y in window] + [documents.get(code, '')])
save('Table_A9', grid)
notes.append(['Table A.9', 'The nine trusts that incinerated more than half of their waste in every return',
              'Trusts are ordered by incinerated tonnes in 2025/26. The last column gives one statement from a document published '
              'by the trust, and the cell is empty where none was found. Numbers in square brackets refer to the reference list of the article.'])
assert majority.sum() == 9
for caption in notes:
    if caption[0] == 'Table A.7':
        caption[2] += (' The share of 70.1% at Shrewsbury and Telford Hospital rests on a return for 2022/23 with '
                       '81 tonnes of alternative treatment, compared with 1,071 tonnes the year before and 938 the year after.')
    if caption[0] == 'Table A.4':
        caption[2] += (' When clinical waste sent to municipal plants was counted, the number meeting the target with '
                       'a fall in incineration per unit of activity was %d for admissions, %d for outpatient attendances '
                       'and %d for occupied overnight beds.' % tuple(additional_counts[m] for m in measures))

seed = 20261224
calendar = [2000 + y for y in years]
origin, final = 2000 + start, 2000 + end
series_names = ['Reported returns', 'Outlying returns replaced']
two = ['incineration', 'alternative']
versus = 'incineration relative to alternative treatment'


def tidy(frames):
    out = pd.concat([frame.stack().rename(k) for k, frame in zip(streams, frames)], axis=1).reset_index()
    out.columns = ['trust', 'year'] + streams
    out['year'] += 2000
    return out


def spread(frame, column):
    return frame.pivot(index='trust', columns='year', values=column)


def by_trust(frame):
    return {'cov_type': 'cluster', 'cov_kwds': {'groups': frame.trust.astype('category').cat.codes}}


def poisson(formula, frame):
    return smf.glm(formula, frame, family=sm.families.Poisson()).fit(**by_trust(frame))


def logistic(formula, frame):
    return smf.glm(formula, frame, family=sm.families.Binomial()).fit(**by_trust(frame))


def percent(value):
    return 100 * (np.exp(value) - 1)


def active(frame, unit, column):
    return frame[frame.groupby(unit)[column].transform('sum') > 0].copy()


def paired(frame, kept=None, without=()):
    use = frame if kept is None else frame[frame.year.isin(kept)]
    use = use[~use.trust.isin(without)]
    out = pd.concat([use[['trust', 'year']].assign(tonnes=use.incineration, burned=1),
                     use[['trust', 'year']].assign(tonnes=use.alternative, burned=0)])
    out['unit'] = out.trust + out.burned.astype(str)
    return active(out, 'unit', 'tonnes')


def contrast(frame, kept=None, without=(), turn=origin):
    use = paired(frame, kept, without)
    use['t'] = use.year - turn
    use['later'] = use.t.clip(lower=0)
    use['t_burned'], use['later_burned'] = use.t * use.burned, use.later * use.burned
    return poisson('tonnes ~ t + later + t_burned + later_burned + C(unit)', use)


def trend(frame, stream):
    use = active(frame, 'trust', stream)
    use['t'] = use.year - origin
    use['later'] = use.t.clip(lower=0)
    return poisson(stream + ' ~ t + later + C(trust)', use)


def pooled(totals, turn=origin):
    time = np.array(calendar) - turn
    x = np.column_stack([time, np.clip(time, 0, None)]).astype(float)
    b, size = np.zeros(2), totals.sum()
    for _ in range(60):
        p = np.exp(x @ b)
        p /= p.sum()
        centred = x - p @ x
        step = np.linalg.solve(size * (centred.T * p) @ centred, x.T @ (totals - size * p))
        b = b + step
        if np.abs(step).max() < 1e-12:
            break
    p = np.exp(x @ b)
    p /= p.sum()
    return b, size * p, float((totals * np.log(p)).sum())


def within_year(frame):
    frame = frame[(frame.groupby('trust').incineration.transform('sum') > 0) & (frame.groupby('trust').alternative.transform('sum') > 0)]
    x = np.column_stack([frame[['t', 'later']].to_numpy(float), pd.get_dummies(frame.trust, dtype=float).to_numpy()])
    y, n = frame.incineration.to_numpy(), frame.n.to_numpy()
    b = np.zeros(x.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-x @ b))
        step = np.linalg.solve((x * (n * p * (1 - p))[:, None]).T @ x, x.T @ (y - n * p))
        step = step * min(1, 2 / np.abs(step).max())
        b = b + step
        if np.abs(step).max() < 1e-11:
            break
    p = 1 / (1 + np.exp(-x @ b))
    bread = np.linalg.inv((x * (n * p * (1 - p))[:, None]).T @ x)
    scores = pd.DataFrame(x * (y - n * p)[:, None]).groupby(frame.trust.to_numpy()).sum().to_numpy()
    count = len(scores)
    return b[1], np.sqrt((bread @ scores.T @ scores @ bread)[1, 1] * count / (count - 1))


def displacement(frame):
    use = frame.assign(total=frame[streams].sum(axis=1))
    use = pd.concat([use[use.year <= origin].assign(w=0), use[use.year >= origin].assign(w=1)])
    for name in ('incineration', 'offensive', 'total'):
        use[name] = (use[name] - use.groupby(['w', 'trust'])[name].transform('mean') - use.groupby(['w', 'year'])[name].transform('mean')
                     + use.groupby('w')[name].transform('mean'))
    x = pd.DataFrame({name + str(k): use[name] * (use.w == k) for name in ('offensive', 'total') for k in (0, 1)})
    model = sm.OLS(use.incineration, x).fit(**by_trust(use))
    return -model.params.offensive0, -model.params.offensive1, np.ravel(model.t_test('offensive1 - offensive0 = 0').pvalue)[0]


def crossings(part):
    pieces = []
    for name, flag in zip(two, (1, 0)):
        z = part[name]
        for year in calendar[:-1]:
            above = z[year] > 20
            pieces.append(pd.DataFrame({'trust': z.index[above], 'post': int(year >= origin), 'burned': flag, 'gap': (z[year][above] - 20).to_numpy() / 10,
                                        'under': (z[year + 1][above] <= 20).astype(int).to_numpy()}))
    return pd.concat(pieces, ignore_index=True)


estimates = []


def record(block, series, term, estimate, lower=np.nan, upper=np.nan, p=np.nan, unit='%'):
    estimates.append([block, series, term, unit, estimate, lower, upper, p])
    return p


def coefficient(block, series, term, model, name, scale=1):
    lower, upper = model.conf_int().loc[name]
    return record(block, series, term, percent(scale * model.params[name]), percent(scale * lower), percent(scale * upper), model.pvalues[name])


reported = tidy([inc, alt, off])
replaced = tidy(screened)
paid = tidy([wide(k) for k in spending])
admitted = pd.DataFrame({origin: before.admissions.where(complete), final: after.admissions.where(complete)})
sent = mun.reindex(columns=years, fill_value=0).stack().to_numpy()
outside = sites[~sites.trust.isin(acute)].groupby(['year', 'trust'], as_index=False)[streams].sum(min_count=1)
outside[streams] = outside[streams].fillna(0)
outside = outside[outside[streams].sum(axis=1) > 0]
outside = outside[outside.groupby('trust').year.transform('size') == len(years)]
elsewhere = [spread(outside, k) for k in streams]
chance = {key: np.random.default_rng(seed) for key in ('strategy', 'limits', 'contrast')}
spans = ((calendar[0], origin - 1, 0), (origin, final, 1))
spoken = {post: '%s to %s' % (period(first - 2000), period(last - 2000)) for first, last, post in spans}
tests, held = {}, {}

for series, frame in zip(series_names, (reported, replaced)):
    burned, treated, soft = weights = [spread(frame, k) for k in streams]
    whole = burned + treated + soft
    part = {k: 100 * w / whole for k, w in zip(streams, weights)}
    for year in calendar:
        for k, name in zip(two, ('incineration', 'alternative treatment')):
            record('Trusts and the line', series, 'Trusts above 20%% in %s, %s' % (name, period(year - 2000)), (part[k][year] > 20).sum(), unit='trusts')
        record('Trusts and the line', series, 'Trusts meeting the target, ' + period(year - 2000),
               ((part['incineration'][year] <= 20) & (part['alternative'][year] <= 20)).sum(), unit='trusts')
    own = {}
    for k, name, w in zip(streams, stream_names, weights):
        model = trend(frame, k)
        coefficient('Yearly trend', series, name + ', to 2022/23', model, 't')
        later = model.t_test('t + later = 0')
        lower, upper = later.conf_int()[0]
        record('Yearly trend', series, name + ', from 2022/23', percent(later.effect[0]), percent(lower), percent(upper), np.ravel(later.pvalue)[0])
        coefficient('Yearly trend', series, name + ', change in trend', model, 'later')
        coefficient('Level in 2025/26', series, name + ', model relative to the earlier trend continued', model, 'later', final - origin)
        if k == 'incineration':
            record('Detectable change', series, 'Smallest fall in the yearly trend in incineration found with 80% power',
                   100 * (np.exp(-(1.959964 + .841621) * model.bse['later']) - 1))
        slopes, fitted, _ = pooled(w.to_numpy().sum(0))
        continued = fitted[calendar.index(origin)] * np.exp((final - origin) * slopes[0])
        record('Level in 2025/26', series, name + ', reported', w[final].sum(), unit='tonnes')
        record('Level in 2025/26', series, name + ', model', fitted[-1], unit='tonnes')
        record('Level in 2025/26', series, name + ', earlier trend continued', continued, unit='tonnes')
        record('Level in 2025/26', series, name + ', reported relative to the earlier trend continued', 100 * (w[final].sum() / continued - 1))
        held[series, k] = fitted, fitted[calendar.index(origin)] * np.exp(slopes[0] * np.arange(final - origin + 1))
    own['H01'] = coefficient('H01', series, 'Change in trend, ' + versus, contrast(frame), 'later_burned')
    reached = ((burned[final] <= .2 * whole[final]) & (treated[final] <= .2 * whole[final])).astype(int)
    trusts_frame = pd.DataFrame({'met': reached, 'share': burned[origin] / whole[origin], 'change': np.log(burned[final] / burned[origin])})
    trusts_frame['rate'] = trusts_frame.change - np.log(admitted[final] / admitted[origin])
    for outcome, name in (('change', 'tonnes incinerated'), ('rate', 'incineration per admission')):
        use = trusts_frame.dropna(subset=[outcome])
        for formula, extra in ((outcome + ' ~ met', ''), (outcome + ' ~ met + share', ', adjusted for the share incinerated in 2022/23')):
            p = coefficient('H02', series, 'Change in ' + name + extra + ', trusts meeting the target relative to the others',
                            smf.ols(formula, use).fit(cov_type='HC3'), 'met')
            own.setdefault('H02', p)
    windows = pd.concat([pd.DataFrame({'trust': whole.index, 'post': post, 'burned': flag, 'opening': part[k][a].to_numpy(), 'closing': part[k][b].to_numpy(),
                                       'first': w[a].to_numpy(), 'last': w[b].to_numpy()})
                         for a, b, post in spans for k, w, flag in zip(two, weights, (1, 0))], ignore_index=True)
    fire = windows[windows.burned == 1].assign(change=lambda q: np.log(q['last'] / q['first']), above=lambda q: (q.opening > 20).astype(int))
    lined = smf.ols('change ~ above * post', fire).fit(**by_trust(fire))
    own['H03'] = coefficient('H03', series, 'Change after the target less change before it, trusts above the 20% line relative to the others',
                             lined, 'above:post')
    coefficient('H03', series, 'Trusts above the 20% line relative to the others, ' + spoken[0], lined, 'above')
    second = lined.t_test('above + above:post = 0')
    lower, upper = second.conf_int()[0]
    record('H03', series, 'Trusts above the 20% line relative to the others, ' + spoken[1], percent(second.effect[0]), percent(lower), percent(upper),
           np.ravel(second.pvalue)[0])
    for first, _, post in spans:
        record('H03', series, 'Trusts above the 20% line in ' + period(first - 2000), fire.above[fire.post == post].sum(), unit='trusts')
    earlier, afterwards, p = displacement(frame)
    record('Replacement', series, 'Incineration replaced by each added tonne of offensive waste, to 2022/23', earlier, unit='tonnes')
    own['Replacement'] = record('Replacement', series, 'Incineration replaced by each added tonne of offensive waste, from 2022/23', afterwards, p=p, unit='tonnes')
    base = frame[frame.year == origin][streams].sum()
    need = {k: np.log(.2 / (base[k] / base.sum())) / (final - origin) for k in two}
    for k, name in zip(two, ('incineration', 'alternative treatment')):
        record('Required change', series, 'Yearly change in the share of %s required to reach 20%% by %s' % (name, period(end)), percent(need[k]))
    fired, cleaned = burned.to_numpy(), treated.to_numpy()

    def achieved(a, b):
        return pooled(b.sum(0))[0][1] / need['alternative'] - pooled(a.sum(0))[0][1] / need['incineration']

    gap = np.array([achieved(fired[k], cleaned[k]) for k in chance['limits'].integers(0, len(fired), (5000, len(fired)))])
    own['Required'] = record('Required change', series, 'Part of the required change in trend achieved, alternative treatment less incineration',
                             achieved(fired, cleaned), *np.percentile(gap, [2.5, 97.5]), 2 * min((gap <= 0).mean(), (gap >= 0).mean()), 'ratio')
    late = windows[windows.post == 1].assign(closed=lambda q: (q.opening - q.closing) / (q.opening - 20))
    late = late[late.opening > 20].pivot(index='trust', columns='burned', values='closed').dropna()
    own['Gap'] = stats.wilcoxon(late[0], late[1]).pvalue
    record('Gap closed', series, 'Median part of the gap above 20% closed, alternative treatment', late[0].median(), unit='ratio')
    record('Gap closed', series, 'Median part of the gap above 20% closed, incineration', late[1].median(), p=own['Gap'], unit='ratio')
    record('Gap closed', series, 'Trusts above 20% in both streams in 2022/23', len(late), unit='trusts')
    over = windows[windows.opening > 20].assign(gap=lambda q: (q.opening - 20) / 10, under=lambda q: (q.closing <= 20).astype(int))
    own['Passing'] = coefficient('Passing under the line', series, 'Odds after 2022/23 relative to before, ' + versus + ', three-year windows',
                                 logistic('under ~ post * burned + gap * burned', over), 'post:burned')
    own['Passing yearly'] = coefficient('Passing under the line', series, 'Odds after 2022/23 relative to before, ' + versus + ', year by year',
                                        logistic('under ~ post * burned + gap * burned', crossings(part)), 'post:burned')
    away = (part['incineration'] - 20).abs() / 2 + (part['alternative'] - 20).abs() / 2 + (part['offensive'] - 60).abs() / 2
    near = pd.DataFrame({'closer': (away[origin] - away[final]) / 10, 'change': np.log(burned[final] / burned[origin])})
    own['Approach'] = coefficient('Approach to the ratio', series, 'Incineration for each 10 points closer, 2022/23 to 2025/26',
                                  smf.ols('change ~ closer', near).fit(cov_type='HC3'), 'closer')
    yearly = frame[frame.year >= origin].merge((-away / 10).stack().rename('closer').reset_index(), on=['trust', 'year'])
    own['Approach yearly'] = coefficient('Approach to the ratio', series, 'Incineration for each 10 points closer, year by year with trust and year effects',
                                         poisson('incineration ~ closer + C(trust) + C(year)', yearly), 'closer')
    own['Spending'] = tests[series_names[0]]['Spending'] if tests else coefficient('H01', 'Expenditure', 'Change in trend, ' + versus, contrast(paid), 'later_burned')
    long = pd.concat([windows.assign(y=windows['first'], late=0.), windows.assign(y=windows['last'], late=1.)])
    long['unit'] = long.trust + long.post.astype(str) + long.burned.astype(str)
    long = long[long.groupby('unit')['first'].transform('sum') > 0].copy()
    long['gap'] = (long.opening - 20).clip(lower=0) / 10
    for new, parts in {'lp': ('late', 'post'), 'lh': ('late', 'burned'), 'lg': ('late', 'gap'), 'lph': ('late', 'post', 'burned'), 'lgp': ('late', 'gap', 'post'),
                       'lgh': ('late', 'gap', 'burned'), 'lgph': ('late', 'gap', 'post', 'burned')}.items():
        long[new] = long[list(parts)].prod(axis=1)
    own['Distance'] = coefficient('Distance from the line', series, 'Extra response for each 10 points above the 20% line, ' + versus,
                                  poisson('y ~ late + lp + lh + lg + lph + lgp + lgh + lgph + C(unit)', long), 'lgph')
    high = part['incineration'][calendar[:4]].median(axis=1) > 50
    fires = active(frame, 'trust', 'incineration')
    fires['t'] = fires.year - origin
    fires['later'] = fires.t.clip(lower=0)
    fires['high'] = fires.trust.map(high).astype(int)
    fires['t_high'], fires['later_high'] = fires.t * fires.high, fires.later * fires.high
    own['High'] = coefficient('High incineration', series, 'Extra change in trend, trusts incinerating more than half in 2018/19 to 2021/22',
                              poisson('incineration ~ t + later + t_high + later_high + C(trust)', fires), 'later_high')
    record('High incineration', series, 'Trusts incinerating more than half in 2018/19 to 2021/22', high.sum(), unit='trusts')
    tests[series] = own
    for k, name, w in zip(streams, stream_names, weights):
        y = w.fillna(0).to_numpy()
        fit = {turn: pooled(y.sum(0), turn)[2] for turn in calendar[1:-1]}
        picks = np.array([max(calendar[1:-1], key=lambda turn: pooled(y[rows].sum(0), turn)[2]) for rows in chance['limits'].integers(0, len(y), (2000, len(y)))])
        for turn in calendar[1:-1]:
            record('Year of the break chosen by the data', series, '%s, %s' % (name, period(turn - 2000)), 100 * np.mean(picks == turn),
                   unit='% of resamples, best fit' if fit[turn] == max(fit.values()) else '% of resamples')
    for k, name in zip(two, stream_names):
        early = active(frame[frame.year.isin([calendar[0], calendar[1], final])], 'trust', k)
        early['late'] = (early.year == final).astype(int)
        coefficient('Level in 2025/26', series, name + ', relative to 2018/19 and 2019/20', poisson(k + ' ~ late + C(trust)', early), 'late')
    both = frame.assign(n=frame.incineration + frame.alternative, t=frame.year - origin)
    both['later'] = both.t.clip(lower=0)
    slope, error = within_year(both[both.n > 0])
    record('H01', series + ', trust by year effects', 'Change in trend, ' + versus, percent(slope), percent(slope - 1.959964 * error), percent(slope + 1.959964 * error),
           2 * stats.norm.sf(abs(slope / error)))
    draws = np.array([pooled(fired[rows].sum(0))[0][1] - pooled(cleaned[rows].sum(0))[0][1] for rows in chance['contrast'].integers(0, len(fired), (10000, len(fired)))])
    record('H01', series + ', trusts resampled', 'Change in trend, ' + versus, percent(pooled(fired.sum(0))[0][1] - pooled(cleaned.sum(0))[0][1]),
           *percent(np.percentile(draws, [2.5, 97.5])), 2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    present = (burned[[origin, final]] > 0).all(axis=1) & (treated[[origin, final]] > 0).all(axis=1)
    apart = np.log(burned[final][present] / burned[origin][present] * treated[origin][present] / treated[final][present]).to_numpy()
    middle = np.median(apart[chance['contrast'].integers(0, len(apart), (10000, len(apart)))], axis=1)
    record('H01', series + ', each trust counted once', 'Median ratio of the two changes from 2022/23 to 2025/26', percent(np.median(apart)),
           *percent(np.percentile(middle, [2.5, 97.5])), stats.wilcoxon(apart).pvalue)
    record('H01', series + ', each trust counted once', 'Trusts with both streams in 2022/23 and 2025/26', present.sum(), unit='trusts')
    for base, text in ((calendar[:2], '2018/19 and 2019/20'), (calendar[2:4], '2020/21 and 2021/22'), (calendar[1:4], '2019/20 to 2021/22')):
        above = (burned / whole)[base].mean(axis=1) > .2
        use = frame.assign(above=frame.trust.map(above).astype(int))
        moments = [year for year in calendar if year != origin]
        for year in moments:
            use['e%d' % year] = ((use.year == year) & (use.above == 1)).astype(int)
        model = poisson('incineration ~ C(trust) + C(year) + ' + ' + '.join('e%d' % year for year in moments), use)
        coefficient('H03', series, 'Incineration in 2025/26 relative to 2022/23, trusts above 20%% in %s relative to the others' % text, model, 'e%d' % final)
        record('H03', series, 'Trusts above 20% in ' + text, above.sum(), unit='trusts')
    rows = chance['strategy'].integers(0, len(fired), (20000, len(fired)))
    for name, w in zip(stream_names, weights[:2]):
        values = w[final].to_numpy()[rows].sum(1) / w[calendar[2]].to_numpy()[rows].sum(1) - 1
        record('Change from 2020/21 to 2025/26', series, name, 100 * (w[final].sum() / w[calendar[2]].sum() - 1), *(100 * np.percentile(values, [2.5, 97.5])))

for series, frames in zip(series_names, (elsewhere, [screen_returns(frame)[0] for frame in elsewhere])):
    frame = tidy(frames)
    frame = frame[(frame.groupby('trust').incineration.transform('sum') > 0) & (frame.groupby('trust').alternative.transform('sum') > 0)]
    coefficient('H01', series + ', NHS providers outside the sample', 'Change in trend, ' + versus, contrast(frame), 'later_burned')
    record('H01', series + ', NHS providers outside the sample', 'Providers', frame.trust.nunique(), unit='trusts')

for label, model in (('without 2020/21 and 2021/22', contrast(reported, [y for y in calendar if y not in calendar[2:4]])),
                     ('without 2018/19', contrast(reported, calendar[1:])),
                     ('without Royal Cornwall Hospitals', contrast(reported, without=('REF',))),
                     ('without Imperial College Healthcare', contrast(reported, without=('RYJ',))),
                     ('municipal waste added to alternative treatment', contrast(reported.assign(alternative=reported.alternative + sent))),
                     ('municipal waste added to incineration', contrast(reported.assign(incineration=reported.incineration + sent))),
                     ('break placed after 2019/20, returns to 2022/23', contrast(reported, calendar[:5], turn=calendar[1])),
                     ('break placed after 2020/21, returns to 2022/23', contrast(reported, calendar[:5], turn=calendar[2])),
                     ('break placed after 2021/22, returns to 2022/23', contrast(reported, calendar[:5], turn=calendar[3]))):
    coefficient('H01', series_names[0] + ', ' + label, 'Change in trend, ' + versus, model, 'later_burned')

comparisons = list(tests[series_names[0]])
single_form = {'eleven, three-year forms': ('Passing yearly', 'Approach yearly'), 'eleven, three-year and year-by-year forms': ('Passing yearly', 'Approach'),
               'eleven, year-by-year and three-year forms': ('Passing', 'Approach yearly'), 'eleven, year-by-year forms': ('Passing', 'Approach'), 'thirteen': ()}
for series in series_names:
    raw = pd.Series(tests[series])
    for text, dropped in single_form.items():
        kept = raw.drop(list(dropped))
        for name, value in zip(kept.index, multipletests(kept, method='holm')[1]):
            record('Holm', series, '%s, family of %s' % (name, text), value, unit='P')
    further = [row[7] for row in estimates if row[0] == 'H02' and row[1] == series][1:]
    record('Holm', series, 'H01, family of sixteen', multipletests(list(raw) + further, method='holm')[1][0], unit='P')
    for name, value in raw.items():
        record('Raw', series, name, value, unit='P')

results = pd.DataFrame(estimates, columns=['block', 'series', 'term', 'unit', 'estimate', 'lower', 'upper', 'p'])
assert not results.duplicated(['block', 'series', 'term']).any()
results.to_csv(tables / 'Estimates.csv', index=False, encoding='utf-8-sig', float_format='%.10g')
at = results.set_index(['block', 'series', 'term'])

main, second = series_names
effect = 'Change in trend, ' + versus


def got(block, series, term):
    return at.loc[(block, series, term)]


def spanned(row, digits=1):
    return '%s (%s to %s)' % tuple(cell(value, digits, True) for value in (row.estimate, row.lower, row.upper))


def probability(p):
    return '' if pd.isna(p) else '<0.001' if p < .001 else '%.3f' % p


def tested(label, block, series, term):
    row = got(block, series, term)
    return [label, spanned(row), probability(row.p)]


def twice(label, block, term, digits=1):
    rows = [got(block, series, term) for series in series_names]
    return [label] + [text for row in rows for text in (spanned(row, digits), probability(row.p))]


kinds = {'H02': ['Change in %s%s, trusts meeting the target relative to the others' % (name, extra)
                 for name in ('tonnes incinerated', 'incineration per admission') for extra in ('', ', adjusted for the share incinerated in 2022/23')],
         'H03': 'Change after the target less change before it, trusts above the 20% line relative to the others'}
table_order = [stream_names[1], stream_names[2], stream_names[0]]

grid = [['A. Yearly trend, %', 'To 2022/23 (95% CI)', 'From 2022/23 (95% CI)', 'Change in trend (95% CI)', 'P']]
for name in table_order:
    rows = [got('Yearly trend', main, name + tail) for tail in (', to 2022/23', ', from 2022/23', ', change in trend')]
    grid.append([name] + [spanned(row) for row in rows] + [probability(rows[2].p)])
grid += [['B. Null hypotheses', 'Difference, % (95% CI)', 'P'],
         tested('Incineration relative to alternative treatment, change in trend (H₀₁)', 'H01', main, effect),
         tested('Trusts meeting the target relative to the others, change in incineration (H₀₂)', 'H02', main, kinds['H02'][0]),
         tested('Trusts above the 20% line relative to the others, change after the target less change before it (H₀₃)', 'H03', main, kinds['H03'])]
save('Table_2', grid)

shown = {
    'H01': ('Change in trend after 2022/23, incineration relative to alternative treatment (H₀₁), %', spanned(got('H01', main, effect))),
    'H02': ('Change in incineration from 2022/23 to 2025/26, trusts meeting the target relative to the others (H₀₂), %', spanned(got('H02', main, kinds['H02'][0]))),
    'H03': ('Change after the target less change before it, trusts above the 20% line relative to the others (H₀₃), %', spanned(got('H03', main, kinds['H03']))),
    'Replacement': ('Tonnes of incineration replaced by each added tonne of offensive waste at a given total, to 2022/23 and from 2022/23',
                    ' and '.join(cell(got('Replacement', main, 'Incineration replaced by each added tonne of offensive waste, %s 2022/23' % side).estimate, 2)
                                 for side in ('to', 'from'))),
    'Required': ('Part of the change in trend required by the 20% limit that was achieved, alternative treatment less incineration',
                 spanned(got('Required change', main, 'Part of the required change in trend achieved, alternative treatment less incineration'), 2)),
    'Gap': ('Median part of the gap above 20%% closed by 2025/26 in the %d trusts above it in both streams, alternative treatment and incineration, %%'
            % got('Gap closed', main, 'Trusts above 20% in both streams in 2022/23').estimate,
            ' and '.join(cell(100 * got('Gap closed', main, 'Median part of the gap above 20% closed, ' + name).estimate)
                         for name in ('alternative treatment', 'incineration'))),
    'Passing': ('Odds of passing under the 20% line after 2022/23 relative to before, incineration relative to alternative treatment, three-year periods, %',
                spanned(got('Passing under the line', main, 'Odds after 2022/23 relative to before, ' + versus + ', three-year windows'))),
    'Passing yearly': ('The same odds from one year to the next, %',
                       spanned(got('Passing under the line', main, 'Odds after 2022/23 relative to before, ' + versus + ', year by year'))),
    'Approach': ('Change in incineration for each 10 points closer to the ratio, 2022/23 to 2025/26, %',
                 spanned(got('Approach to the ratio', main, 'Incineration for each 10 points closer, 2022/23 to 2025/26'))),
    'Approach yearly': ('The same change in each year from 2022/23, with trust and year effects, %',
                        spanned(got('Approach to the ratio', main, 'Incineration for each 10 points closer, year by year with trust and year effects'))),
    'Spending': ('Change in trend after 2022/23 in expenditure, incineration relative to alternative treatment, %', spanned(got('H01', 'Expenditure', effect))),
    'Distance': ('Further change for each 10 points above the 20% line, incineration relative to alternative treatment, %',
                 spanned(got('Distance from the line', main, 'Extra response for each 10 points above the 20% line, ' + versus))),
    'High': ('Further change in trend in the %d trusts that incinerated more than half of their waste before the target, %%'
             % got('High incineration', main, 'Trusts incinerating more than half in 2018/19 to 2021/22').estimate,
             spanned(got('High incineration', main, 'Extra change in trend, trusts incinerating more than half in 2018/19 to 2021/22')))}
assert list(shown) == comparisons and len(comparisons) == 13
grid = [['Comparison', 'Estimate (95% CI)', 'P', 'Holm P', 'P, outlying returns replaced', 'Holm P, outlying returns replaced']]
for key in comparisons:
    line = list(shown[key])
    for series in series_names:
        once = key == 'Spending' and series == second
        line += ['', ''] if once else [probability(got('Raw', series, key).estimate), probability(got('Holm', series, key + ', family of thirteen').estimate)]
    grid.append(line)
save('Table_A12', grid)
smaller = [got('Holm', main, 'H01, family of ' + text).estimate for text in single_form if text != 'thirteen'] + [got('Holm', main, 'H01, family of sixteen').estimate]

grid = [['Analysis', 'Difference, % (95% CI)', 'P'], ['A. Returns'],
        tested('As reported (main estimate)', 'H01', main, effect),
        tested('Returns out of line with the two nearest years replaced', 'H01', second, effect),
        ['B. Years and trusts left out']]
for label, tail in [('Without 2020/21 and 2021/22', 'without 2020/21 and 2021/22'), ('Without 2018/19', 'without 2018/19'),
                    ('Without Royal Cornwall Hospitals', 'without Royal Cornwall Hospitals'),
                    ('Without Imperial College Healthcare', 'without Imperial College Healthcare')]:
    grid.append(tested(label, 'H01', main + ', ' + tail, effect))
grid += [['C. Clinical waste sent to municipal plants'],
         tested('Added to alternative treatment', 'H01', main + ', municipal waste added to alternative treatment', effect),
         tested('Added to incineration', 'H01', main + ', municipal waste added to incineration', effect)]
for heading, tail, term, count in [('D. An effect for each trust in each year', ', trust by year effects', effect, None),
                                   ('E. Trusts resampled', ', trusts resampled', effect, None),
                                   ('F. Each trust counted once', ', each trust counted once', 'Median ratio of the two changes from 2022/23 to 2025/26',
                                    'Trusts with both streams in 2022/23 and 2025/26')]:
    grid.append([heading])
    for series in series_names:
        label = series if count is None else '%s (%d trusts)' % (series, got('H01', series + tail, count).estimate)
        grid.append(tested(label, 'H01', series + tail, term))
grid.append(['G. Break placed before the strategy, returns to 2022/23'])
for y in years[1:4]:
    grid.append(tested('After ' + period(y), 'H01', '%s, break placed after %s, returns to 2022/23' % (main, period(y)), effect))
grid += [['H. Expenditure on the two streams'], tested('Reported expenditure', 'H01', 'Expenditure', effect), ['I. NHS providers outside the sample']]
for series in series_names:
    tail = ', NHS providers outside the sample'
    grid.append(tested('%s (%d providers)' % (series, got('H01', series + tail, 'Providers').estimate), 'H01', series + tail, effect))
save('Table_A13', grid)

pairs = ['Reported returns, % (95% CI)', 'P', 'Outlying returns replaced, % (95% CI)', 'P']
grid = [['A. Trusts meeting the target relative to the others (H₀₂), change in incineration from 2022/23 to 2025/26'] + pairs]
for label, term in zip(['Tonnes incinerated (main form)', 'Tonnes incinerated, adjusted for the share incinerated in 2022/23', 'Incineration per admission',
                        'Incineration per admission, adjusted for the share incinerated in 2022/23'], kinds['H02']):
    grid.append(twice(label, 'H02', term))
grid += [['B. Trusts above the 20% line relative to the others (H₀₃)'] + pairs,
         twice('Change after the target less change before it, groups set in the first year of each period (main form)', 'H03', kinds['H03'])]
for first, _, post in spans:
    sizes = [got('H03', series, 'Trusts above the 20% line in ' + period(first - 2000)).estimate for series in series_names]
    grid.append(twice('Trusts above the line relative to the others, %s (%d and %d trusts above the line)' % (spoken[post], *sizes),
                      'H03', 'Trusts above the 20% line relative to the others, ' + spoken[post]))
for text in ('2018/19 and 2019/20', '2020/21 and 2021/22', '2019/20 to 2021/22'):
    sizes = [got('H03', series, 'Trusts above 20% in ' + text).estimate for series in series_names]
    grid.append(twice('Incineration in 2025/26 relative to 2022/23, groups set by the mean share of %s (%d and %d trusts above the line)' % (text, *sizes),
                      'H03', 'Incineration in 2025/26 relative to 2022/23, trusts above 20%% in %s relative to the others' % text))
grid.append(['C. Weight in 2025/26', 'Reported, tonnes', 'Fitted, tonnes', 'Earlier trend continued, tonnes', 'Fitted relative to the earlier trend, % (95% CI)',
             'Reported relative to the earlier trend, %'])
for series in series_names:
    for name in table_order:
        values = [got('Level in 2025/26', series, name + tail) for tail in (', reported', ', model', ', earlier trend continued',
                                                                               ', model relative to the earlier trend continued',
                                                                               ', reported relative to the earlier trend continued')]
        grid.append(['%s, %s' % (name, series.lower())] + [cell(row.estimate) for row in values[:3]] + [spanned(values[3]), cell(values[4].estimate, 1, True)])
needed = 'Part of the required change in trend achieved, alternative treatment less incineration'
grid += [['D. Change in trend set against the change that the 20% limit required', 'Reported returns (95% CI)', 'P', 'Outlying returns replaced (95% CI)', 'P'],
         twice('Part achieved, alternative treatment less incineration', 'Required change', needed, 2),
         *[['Yearly change in the share of %s required to reach 20%% by %s, %%' % (name, period(end))]
           + [text for series in series_names
              for text in (cell(got('Required change', series, 'Yearly change in the share of %s required to reach 20%% by %s'
                                    % (name, period(end))).estimate, 1, True), '')]
           for name in ('alternative treatment', 'incineration')],
         ['E. Part of the gap above 20% closed by 2025/26 in the trusts above it in both streams in 2022/23', *series_names],
         ['Trusts'] + [cell(got('Gap closed', series, 'Trusts above 20% in both streams in 2022/23').estimate) for series in series_names]]
for name in ('alternative treatment', 'incineration'):
    grid.append(['Median in %s, %%' % name] + [cell(100 * got('Gap closed', series, 'Median part of the gap above 20% closed, ' + name).estimate)
                                               for series in series_names])
grid.append(['P'] + [probability(got('Gap closed', series, 'Median part of the gap above 20% closed, incineration').p) for series in series_names])
grid.append(['F. Year after which the data placed the break, % of resamples'] + [period(y) for y in years[1:-1]] + ['Best fit in all trusts'])
for series in series_names:
    for name in table_order:
        rows = [got('Year of the break chosen by the data', series, '%s, %s' % (name, period(y))) for y in years[1:-1]]
        best, = [period(y) for y, row in zip(years[1:-1], rows) if row.unit.endswith('best fit')]
        grid.append(['%s, %s' % (name, series.lower())] + [cell(row.estimate, 1) for row in rows] + [best])
grid.append(['G. Weight in 2025/26 relative to 2018/19 and 2019/20'] + pairs)
for name in table_order[::2]:
    grid.append(twice(name, 'Level in 2025/26', name + ', relative to 2018/19 and 2019/20'))
grid += [['H. Smallest fall in the yearly trend in incineration that would be found with 80% power', *series_names],
         ['Fall, %'] + [cell(got('Detectable change', series, 'Smallest fall in the yearly trend in incineration found with 80% power').estimate, 1, True)
                        for series in series_names]]
grid.append(['I. Trusts above the 20% line and trusts meeting the target'] + [period(y) for y in years])
for series in series_names:
    for label, term in (('Above 20% in incineration', 'Trusts above 20% in incineration, '),
                        ('Above 20% in alternative treatment', 'Trusts above 20% in alternative treatment, '),
                        ('Meeting the target', 'Trusts meeting the target, ')):
        grid.append(['%s, %s' % (label, series.lower())] + [cell(got('Trusts and the line', series, term + period(y)).estimate) for y in years])
save('Table_A14', grid)

notes += [
    ['Table A.11', 'Incinerated tonnes by change in shares, attainment of the target and persistent majority incineration in acute hospital '
     'trusts in England, 2022/23 to 2025/26',
     'The target was met when incineration and alternative treatment were each at most 20% of the three streams. Rates per admission '
     'exclude two of the other trusts, whose activity data for 2022/23 were incomplete.'],
    ['Table A.12', 'The thirteen comparisons examined, with P values adjusted by the Holm method',
     'Estimates are those of the reported returns. Holm P values treat the thirteen comparisons as one family in each series. Expenditure was '
     'examined once and enters both families. In families of eleven and sixteen comparisons the Holm P value of H₀₁ in the reported returns lay '
     'between %s and %s.' % (probability(min(smaller)), probability(max(smaller)))
     + ' The odds of passing under the line come from logistic regression with the distance above the line as a covariate. '
     'Distance from the ratio is half the sum of the absolute differences between the three shares of a trust and 20%, 20% and 60%, '
     'in percentage points.'],
    ['Table A.13', 'Other forms of the main hypothesis (H₀₁) and its sensitivity',
     'Differences are changes after 2022/23 in the yearly trend in incineration relative to alternative treatment. Block F gives instead the median '
     'across trusts of the change in incineration relative to the change in alternative treatment between 2022/23 and 2025/26, with a P value from '
     'the Wilcoxon signed-rank test. Intervals in blocks E and F are percentile intervals from 10,000 resamples of trusts.'],
    ['Table A.14', 'Further forms of the secondary hypotheses, fitted and continued weights, and other comparisons',
     'In block C the fitted weight comes from the yearly trend with a change after 2022/23, and the earlier trend continued is the trend to 2022/23 '
     'carried forward three years. In block D the interval and the P value come from 5,000 resamples of trusts. In block E the P value is from the '
     'Wilcoxon signed-rank test. Block F rests on 2,000 resamples of trusts for each stream.']]

with open(tables / 'Appendix_A.csv', 'w', encoding='utf-8-sig', newline='') as out:
    csv.writer(out).writerows(curly([['table', 'title', 'note']] + notes))

for file in sorted((data / 'fonts').glob('*.ttf')):
    font_manager.fontManager.addfont(file)
installed = {font.name for font in font_manager.fontManager.ttflist}
family = next((name for name in ('Fira Sans', 'Segoe UI') if name in installed), None)
if family is None:
    raise SystemExit('Neither Fira Sans nor Segoe UI is available.')
for weight in ('regular', 'medium', 'bold'):
    face = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight), fallback_to_default=False)
    assert font_manager.get_font(face).family_name == family, face
ink, grey, pale, tint, quiet = '#183042', '#5F7280', '#DCE4E9', '#F1F5F7', '#8DA2B1'
colours = dict(zip(streams, ('#AE481E', '#315A8A', '#00796D')))
drawn = [streams[1], streams[2], streams[0]]
plt.rcParams.update({'font.family': family, 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': ink, 'xtick.color': ink, 'ytick.color': ink,
                     'axes.linewidth': .8, 'xtick.major.width': .8, 'ytick.major.width': .8, 'xtick.minor.width': .6,
                     'ytick.alignment': 'center', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True})


def export(fig, name):
    fig.savefig(figures / (name + '.pdf'), metadata={'Creator': None, 'Producer': None, 'CreationDate': None, 'ModDate': None})
    fig.set_dpi(600)
    fig.canvas.draw()
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).save(figures / (name + '.tif'), dpi=(600, 600), compression='tiff_lzw')
    plt.close(fig)


fig = plt.figure(figsize=(7.2, 6.9))
upper = fig.add_gridspec(1, 3, left=.085, right=.985, top=.955, bottom=.63, wspace=.07)
edge = calendar[-1] + .62
for position, k in enumerate(drawn):
    ax = fig.add_subplot(upper[position])
    name = stream_names[streams.index(k)]
    fitted, continued = held[main, k]
    row = got('Level in 2025/26', main, name + ', model relative to the earlier trend continued')
    ax.axvspan(origin, edge + .7, color=tint, lw=0, zorder=0)
    ax.grid(axis='y', color=pale, lw=.5, zorder=0)
    ax.plot(calendar[calendar.index(origin):], continued / 1e3, color=grey, lw=1.2, ls=(0, (4, 2)), zorder=2)
    ax.plot([calendar[-1], edge + .27], [continued[-1] / 1e3] * 2, color=grey, lw=.6, ls=(0, (1, 1.6)), zorder=2)
    ax.plot(calendar, fitted / 1e3, color=colours[k], lw=1.8, zorder=3, solid_capstyle='round')
    ax.plot(calendar, national[k].to_numpy() / 1e3, ls='none', marker='o', ms=4.4, mfc='white', mec=colours[k], mew=1.15, zorder=4)
    ax.plot([edge] * 2, [continued[-1] * (1 + value / 100) / 1e3 for value in (row.lower, row.upper)], color=colours[k], lw=3.4, alpha=.32,
            solid_capstyle='butt', zorder=3)
    ax.plot([edge - .27, edge + .27], [continued[-1] / 1e3] * 2, color=grey, lw=1.2, zorder=4)
    ax.plot(edge, fitted[-1] / 1e3, marker='D', ms=4.2, mfc=colours[k], mec='white', mew=.5, zorder=5)
    ax.text(0, 1.035, name, transform=ax.transAxes, color=colours[k], fontsize=9.5, fontweight='medium', va='bottom')
    height = 13 if fitted[0] > 60000 else 73
    ax.text(calendar[0] - .05, height, cell(row.estimate, 0, True) + '%', fontsize=15, color=colours[k], va='center')
    ax.text(calendar[0], height - 8.2, '95%% CI %s to %s' % (cell(row.lower, 0, True), cell(row.upper, 0, True)), fontsize=7.5, va='center')
    ax.set_xlim(calendar[0] - .5, edge + .7)
    ax.set_ylim(0, 92)
    ax.set_xticks(calendar[::2], [period(y) for y in years[::2]])
    ax.set_xticks(calendar[1::2], minor=True)
    ax.set_yticks(range(0, 81, 20))
    ax.tick_params(length=3.4, pad=3.5)
    ax.tick_params(which='minor', length=2.2)
    if position:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel('Waste, thousand tonnes a year', labelpad=5)
handles = [Line2D([], [], ls='none', marker='o', ms=4.4, mfc='white', mec=ink, mew=1.15, label='Reported'),
           Line2D([], [], color=ink, lw=1.8, label='Fitted trend'),
           Line2D([], [], color=grey, lw=1.2, ls=(0, (4, 2)), label='Trend to 2022/23 continued'),
           Line2D([], [], color=(*matplotlib.colors.to_rgb(ink), .32), lw=3.4, marker='D', ms=4.2, mfc=ink, mec='white', mew=.5,
                  label='Fitted value for 2025/26 against that trend, 95% CI')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .596), ncols=4, frameon=False, fontsize=7.8, handletextpad=.6, columnspacing=1.5)

ax = fig.add_axes([.385, .088, .335, .44])
plan = [('Main estimate', [('All returns as reported', main)]),
        ('Changed data or model', [('Returns out of line replaced', second), ('Without 2020/21 and 2021/22', main + ', without 2020/21 and 2021/22'),
                                   ('Without 2018/19', main + ', without 2018/19'), ('Without Royal Cornwall Hospitals', main + ', without Royal Cornwall Hospitals'),
                                   ('Without Imperial College Healthcare', main + ', without Imperial College Healthcare'),
                                   ('Municipal waste in alternative treatment', main + ', municipal waste added to alternative treatment'),
                                   ('Municipal waste in incineration', main + ', municipal waste added to incineration'),
                                   ('With an effect for each trust in each year', main + ', trust by year effects')]),
        ('Break placed before the strategy', [('After ' + period(y), '%s, break placed after %s, returns to 2022/23' % (main, period(y))) for y in years[1:4]])]
across = ax.get_yaxis_transform()
level = 0
for block, (heading, rows) in enumerate(plan):
    ax.text(-1.118, level, heading, transform=across, fontsize=8.2, fontweight='medium', va='center')
    level += 1
    for text, key in rows:
        row = got('H01', key, effect)
        colour = colours['incineration'] if block == 0 else ink if block == 1 else grey
        ax.plot([row.lower, row.upper], [level, level], color=colour, lw=2 if block == 0 else 1.2, zorder=3, solid_capstyle='butt')
        ax.plot(row.estimate, level, marker='D' if block == 0 else 'o', ms=6.2 if block == 0 else 4.6, color=colour, mfc='white' if block == 2 else colour,
                mec=colour, mew=1.2, zorder=4)
        ax.text(-1.078, level, text, transform=across, fontsize=7.8, va='center')
        for at_x, value, side in ((1.17, cell(row.estimate, 1, True), 'right'), (1.352, cell(row.lower, 1, True), 'right'), (1.385, 'to', 'center'),
                                  (1.528, cell(row.upper, 1, True), 'right'), (1.725, probability(row.p), 'right')):
            ax.text(at_x, level, value, transform=across, fontsize=7.8, va='center', ha=side)
        level += 1
    level += .35
for at_x, text, side in ((1.17, '%', 'right'), (1.385, '95% CI', 'center'), (1.725, 'P', 'right')):
    ax.text(at_x, -1.05, text, transform=across, fontsize=7.8, color=grey, va='center', ha=side)
ax.axvline(0, color=ink, lw=.8, zorder=2)
ax.axvline(got('H01', main, effect).estimate, color=colours['incineration'], lw=.7, ls=(0, (1, 2.2)), zorder=1)
ax.grid(axis='x', color=pale, lw=.5, zorder=0)
ax.set_xlim(-48, 62)
ax.set_ylim(level - .2, -.65)
ax.set_xticks(range(-40, 61, 20), [cell(value, 0, True) for value in range(-40, 61, 20)])
ax.set_yticks([])
ax.tick_params(length=3.4, pad=3.5)
ax.set_xlabel('Change in the yearly trend in incineration\nrelative to alternative treatment, %', labelpad=5)
fig.text(.012, .972, 'a', fontsize=11, fontweight='bold')
fig.text(.012, .539, 'b', fontsize=11, fontweight='bold')
export(fig, 'Figure_1')


def place(burned, soft):
    return 100 * (soft + burned / 2), 100 * burned * np.sqrt(3) / 2


parts = {k: frame / tot for k, frame in zip(streams, (inc, alt, off))}
same = (change == 0).sum()
fig = plt.figure(figsize=(7.2, 3.6))
for position, y in enumerate((start, end)):
    ax = fig.add_axes([.018 + position * .492, .105, .472, .885])
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_xlim(-10, 110)
    ax.set_ylim(-14, 97)
    ax.add_patch(Polygon([place(0, 1), place(.2, .8), place(.2, .6), place(0, .8)], fc='#D3E8E4', ec='none', zorder=0))
    for value in (.2, .4, .6, .8):
        for ends in ((place(value, 0), place(value, 1 - value)), (place(0, value), place(1 - value, value)), (place(1 - value, 0), place(0, 1 - value))):
            ax.plot(*zip(*ends), color=pale, lw=.55, zorder=1)
        x, h = place(value, 1 - value)
        ax.text(x + 3.4, h, '%d' % (100 * value), color=colours['incineration'], fontsize=7, va='center')
        x, h = place(0, value)
        ax.text(x, h - 2.4, '%d' % (100 * value), color=colours['offensive'], fontsize=7, ha='center', va='top')
        x, h = place(1 - value, 0)
        ax.text(x - 3.4, h, '%d' % (100 * value), color=colours['alternative'], fontsize=7, ha='right', va='center')
    ax.add_patch(Polygon([place(1, 0), place(0, 0), place(0, 1)], fc='none', ec=ink, lw=.9, joinstyle='miter', zorder=6))
    border = np.array([place(.2, .8), place(.2, .6), place(0, .8)])
    ax.plot(border[:, 0], border[:, 1], color=colours['offensive'], lw=1, ls=(0, (3, 2)), zorder=2)
    for mask, marker, colour, layer in ((~more, 'v', quiet, 4), (more, '^', colours['incineration'], 5)):
        x, h = place(parts['incineration'].loc[mask, y], parts['offensive'].loc[mask, y])
        ax.scatter(x, h, s=tot.loc[mask, y] / 42, marker=marker, color=colour, edgecolor='white', lw=.45, alpha=.9, zorder=layer, clip_on=False)
    together = [place(national.incineration[moment] / national.total[moment], national.offensive[moment] / national.total[moment]) for moment in (start, end)]
    if position:
        ax.add_patch(FancyArrowPatch(*together, arrowstyle='-|>', mutation_scale=9, color=ink, lw=1.3, shrinkA=3, shrinkB=4.5, zorder=8))
        ax.plot(*together[0], marker='o', ms=4.5, mfc='white', mec=ink, mew=1.1, zorder=9)
    ax.plot(*together[position], marker='o', ms=7.5, mfc='white', mec=ink, mew=1.6, zorder=9)
    ax.text(-8, 91, period(y), fontsize=11, va='center')
    text = '%d trusts met\nthe target' % met[y].sum()
    if position:
        text += ',\n%d of them\nincinerating more' % (met[y] & more).sum()
    ax.text(110, 76, text, fontsize=7.8, ha='right', va='top', linespacing=1.25)
    ax.text(50, 100 * np.sqrt(3) / 2 + 4.6, 'All incinerated', ha='center', fontsize=8, color=colours['incineration'])
    ax.text(-9, -12, 'All to alternative treatment', ha='left', fontsize=8, color=colours['alternative'])
    ax.text(109, -12, 'All offensive waste', ha='right', fontsize=8, color=colours['offensive'])
handles = [Line2D([], [], ls='none', marker='^', ms=6.5, mfc=colours['incineration'], mec='white', mew=.45,
                  label='More tonnes incinerated in 2025/26 than in 2022/23'),
           Line2D([], [], ls='none', marker='v', ms=6.5, mfc=quiet, mec='white', mew=.45, label='Fewer or the same' if same else 'Fewer'),
           Line2D([], [], ls='none', marker='o', ms=7, mfc='white', mec=ink, mew=1.5, label='All trusts together'),
           Patch(fc='#D3E8E4', ec=colours['offensive'], lw=1, ls=(0, (3, 2)), label='Target met')]
fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .005), ncols=4, frameon=False, fontsize=7.8, handletextpad=.5, columnspacing=1.6)
export(fig, 'Figure_2')

print('%d of %d listed values agree with the text. %d estimates, tables and figures written. Figures set in %s.'
      % (len(found) - len(failed), len(found), len(results), family))
