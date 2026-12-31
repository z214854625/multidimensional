"""Eligibility checks; suspect inputs remain available for a separate raw trial only."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityRules:
    share_warning: float = .03
    share_review: float = .05
    share_block: float = .10
    share_severe: float = .20
    reversal_tolerance: float = .0001


def financial_checks(aligned, rules=QualityRules()):
    latest = max(aligned)
    critical = {latest, 0, -4, latest - 4}
    for years in (5, 4, 3):
        end = latest - 4 * years
        if end in aligned:
            critical.update((end, end - aligned[end].quarter, end - 4) if aligned[end].quarter != 4 else (end,))
    blockers, warnings = [], []
    gaps = []
    for i in sorted(aligned):
        row = aligned[i]
        if i < latest - 23 and i not in critical:
            continue
        # Compare all earlier cumulative reports, including when an intermediate quarter is absent.
        previous = [aligned[j] for j in range(i - row.quarter + 1, i)
                    if j in aligned and (aligned[j].revenue or 0) > 0]
        if row.quarter == 1 and row.revenue is not None and row.revenue < 0:
            blockers.append(f'{row.end} 首季营收为负，核对收入冲回及口径')
        if previous and row.revenue is not None:
            high = max(previous, key=lambda p: p.revenue)
            difference = row.revenue - high.revenue
            if difference < 0:
                reason = f'{row.end} 累计营收低于 {high.end}（差额 {difference:,.2f} 财报币）'
                if difference < -rules.reversal_tolerance * high.revenue:
                    blockers.append(reason)
                else:
                    warnings.append(reason + '，核对舍入')
        if row.quarter < 4 and i - 4 in aligned:
            annual = aligned.get(i - row.quarter)
            prior = aligned[i - 4]
            if (annual and (prior.revenue or 0) > 0 and annual.revenue is not None
                    and annual.revenue < prior.revenue * (1 - rules.reversal_tolerance)
                    and (row.revenue or 0) > 0):
                blockers.append(f'{row.end} TTM 营收低于本年累计，上年剩余期间为负')
        gap = abs(row.share_gap or 0)
        if i in critical and row.share_gap is not None:
            gaps.append(gap)
        if gap <= rules.share_warning:
            continue
        level = ('严重' if gap > rules.share_severe else '高' if gap > rules.share_block else
                 '中' if gap > rules.share_review else '轻')
        reason = f'{row.end} 股数偏差 {row.share_gap:+.2%}（{level}）'
        if row.verified_shares and row.share_source.strip():
            warnings.append(reason + '，已有人工股数依据')
        elif i in critical and gap > rules.share_block:
            blockers.append(reason)
        else:
            warnings.append(reason)
    if blockers:
        warnings.append('核对收入冲回、历史重述、合并范围及 EPS 分子；不能据此认定重组')
    return tuple(blockers), tuple(warnings), max(gaps, default=None)


def structure_alerts(outlook):
    ttm = outlook.ttm
    for other in outlook.forecasts:
        if (other.revenue > 0 and abs(other.eps / ttm.eps - 1) < .05 and
                (abs(other.revenue / ttm.revenue - 1) > .20 or abs(other.margin - ttm.margin) > .03)):
            yield f'{other.basis}与 TTM 的 EPS 接近，但营收或净利率差异明显'
