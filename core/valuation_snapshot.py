"""Append-only, compressed scan records. No executable serialization or network calls."""

from dataclasses import fields, is_dataclass
from datetime import date, datetime
import gzip
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from core.stock_quotes import CHINA_TZ
from core.valuation_estimates import Estimate
from core.valuation_screen import IndependentConfig, projected_paths


ARCHIVE = Path(__file__).resolve().parents[1] / 'data' / 'valuation_snapshots'


def _json(value):
    if is_dataclass(value):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError(type(value).__name__)


def _records(scan):
    settings = scan['settings']
    independent = isinstance(settings, IndependentConfig)
    yield {'schema': 1, 'created': datetime.now(CHINA_TZ), 'scan': scan['time'], 'model': scan['model'],
           'scope': scan['scope'], 'markets': scan['markets'], 'settings': settings, 'independent': independent,
           'fx': scan['fx'], 'warnings': scan['warnings'], 'stats': scan['stats'].to_dict('records'),
           'risk_failures': [{'market': m, 'currency': c, 'reason': reason}
                             for (m, c), (_, reason) in scan.get('risk_failures', {}).items()]}
    results = {(r['market'], r['code']): r for r in scan['stocks'].to_dict('records')}
    skips = {(r['市场'], r['代码']): r for r in scan['skipped'].to_dict('records')}
    for market, (universe, quotes, reports, estimates) in scan['inputs'].items():
        for member in universe.members:
            key = market, member.code
            row = results.get(key)
            inputs = estimates.get(member.report_code)
            custom = scan['individual'].get(key, {})
            record = {'market': market, 'code': member.code, 'listing': member, 'quote': quotes.get(member.code),
                      'report': reports.get(member.report_code), 'overrides': custom, 'skip': skips.get(key)}
            if isinstance(inputs, Estimate):
                record.update(blockers=inputs.blockers, quality_notes=inputs.quality_notes, periods=inputs.periods, risk=inputs.risk, drivers=inputs.drivers, reasons=inputs.reasons)
            if row:
                record['result'] = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                                    for k, v in row.items()}
                config = settings.resolve(inputs, custom) if independent else settings
                if config.plans:
                    record['plans'] = config.plans  # reporting currency per share
                else:
                    paths, _ = projected_paths(row['start_eps'], config, fx=row['fx'])
                    record['quote_paths'] = paths  # uniform EPS and DPS only; no fiscal model
            yield record


def save_snapshot(scan, directory=None):
    folder = Path(directory or ARCHIVE)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{datetime.now(CHINA_TZ):%Y%m%d_%H%M%S}_{uuid4().hex}.jsonl.gz"
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with gzip.open(partial, 'wt', encoding='utf8', compresslevel=2) as stream:
            for record in _records(scan):
                stream.write(json.dumps(record, default=_json, ensure_ascii=False, allow_nan=False) + '\n')
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def read_snapshot(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        header = json.loads(next(stream))
        if header.get('schema') != 1:
            raise ValueError('不支持的估值快照版本')
        yield header
        for line in stream:
            yield json.loads(line)
