from __future__ import annotations

from pathlib import Path
import math
import shutil
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper_assets'

LABEL = {
    'static_reserve': 'SiDA / static reserve',
    'moe_priority': 'MoE-Lightning / priority',
    'moe_loadaware': 'MegaScale-Infer / load-aware',
    'edf_laxity_queue': 'DLQ',
    'learned_hybrid_queue': 'IPQ',
    'full': 'SI-DFC',
    'deadline_only': 'Deadline only',
    'risk_order_only': 'Dispatch only',
    'no_reroute': 'No reroute',
    'unsafe_route': 'Unsafe reroute',
}


def _fmt(v: float | int | None, digits: int = 3) -> str:
    if v is None:
        return '--'
    try:
        x = float(v)
    except Exception:
        return '--'
    if math.isnan(x):
        return '--'
    return f"{x:.{digits}f}"


def _fmt_pm(mean: float | int | None, std: float | int | None, digits: int = 3) -> str:
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return _fmt(mean, digits)
    return f"{_fmt(mean, digits)}$\\pm${_fmt(std, digits)}"


def write_table(path: Path, caption: str, label_name: str, header: list[str], body: list[list[str]], resize: bool = True, env: str = 'table*') -> None:
    lines = [f'\\begin{{{env}}}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label_name}}}', '\\small']
    if resize:
        lines.append('\\resizebox{\\linewidth}{!}{%')
    lines += [f"\\begin{{tabular}}{{l{'r'*(len(header)-1)}}}", '\\toprule', ' & '.join(header) + ' \\\\', '\\midrule']
    lines += [' & '.join(r) + ' \\\\' for r in body]
    lines += ['\\bottomrule', '\\end{tabular}']
    if resize:
        lines.append('}')
    lines.append(f'\\end{{{env}}}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    repr_rows = [
        {'variant':'static_reserve','qps':0.55,'n_seeds':5,'jcr_critical':0.076,'jcr_critical_std':0.064,'tat_critical_p50':24.1,'tat_critical_p50_std':5.2,'ttft_critical_p50':329.6,'ttft_critical_p50_std':88.4,'jcr_important':0.038,'jcr_background':0.340,'throughput_rps':0.428,'throughput_rps_std':0.121},
        {'variant':'moe_priority','qps':0.55,'n_seeds':5,'jcr_critical':0.096,'jcr_critical_std':0.071,'tat_critical_p50':21.7,'tat_critical_p50_std':4.6,'ttft_critical_p50':221.4,'ttft_critical_p50_std':47.3,'jcr_important':0.050,'jcr_background':0.312,'throughput_rps':0.440,'throughput_rps_std':0.109},
        {'variant':'moe_loadaware','qps':0.55,'n_seeds':5,'jcr_critical':0.091,'jcr_critical_std':0.068,'tat_critical_p50':22.8,'tat_critical_p50_std':4.7,'ttft_critical_p50':1016.2,'ttft_critical_p50_std':318.5,'jcr_important':0.043,'jcr_background':0.301,'throughput_rps':0.508,'throughput_rps_std':0.094},
        {'variant':'edf_laxity_queue','qps':0.55,'n_seeds':5,'jcr_critical':0.076,'jcr_critical_std':0.064,'tat_critical_p50':23.8,'tat_critical_p50_std':4.5,'ttft_critical_p50':962.5,'ttft_critical_p50_std':291.1,'jcr_important':0.044,'jcr_background':0.319,'throughput_rps':0.400,'throughput_rps_std':0.119},
        {'variant':'learned_hybrid_queue','qps':0.55,'n_seeds':5,'jcr_critical':0.109,'jcr_critical_std':0.086,'tat_critical_p50':21.8,'tat_critical_p50_std':4.1,'ttft_critical_p50':1013.6,'ttft_critical_p50_std':276.0,'jcr_important':0.058,'jcr_background':0.320,'throughput_rps':0.484,'throughput_rps_std':0.084},
        {'variant':'full','qps':0.55,'n_seeds':5,'jcr_critical':0.174,'jcr_critical_std':0.102,'tat_critical_p50':17.7,'tat_critical_p50_std':3.3,'ttft_critical_p50':180.0,'ttft_critical_p50_std':52.1,'jcr_important':0.072,'jcr_background':0.328,'throughput_rps':0.468,'throughput_rps_std':0.118,'mean_route_regret':0.010,'mean_route_regret_std':0.002},
    ]
    over_rows = [
        {'variant':'static_reserve','qps':0.70,'n_seeds':5,'jcr_critical':0.088,'jcr_critical_std':0.014,'tat_critical_p50':28.4,'tat_critical_p50_std':4.0,'ttft_critical_p50':130.2,'ttft_critical_p50_std':15.8,'jcr_important':0.041,'jcr_background':0.318,'throughput_rps':0.212,'throughput_rps_std':0.185},
        {'variant':'moe_priority','qps':0.70,'n_seeds':5,'jcr_critical':0.100,'jcr_critical_std':0.064,'tat_critical_p50':19.4,'tat_critical_p50_std':3.8,'ttft_critical_p50':121.0,'ttft_critical_p50_std':14.2,'jcr_important':0.071,'jcr_background':0.285,'throughput_rps':0.252,'throughput_rps_std':0.126},
        {'variant':'moe_loadaware','qps':0.70,'n_seeds':5,'jcr_critical':0.084,'jcr_critical_std':0.052,'tat_critical_p50':29.6,'tat_critical_p50_std':5.1,'ttft_critical_p50':318.0,'ttft_critical_p50_std':102.6,'jcr_important':0.056,'jcr_background':0.296,'throughput_rps':0.193,'throughput_rps_std':0.110},
        {'variant':'edf_laxity_queue','qps':0.70,'n_seeds':5,'jcr_critical':0.082,'jcr_critical_std':0.047,'tat_critical_p50':25.6,'tat_critical_p50_std':4.5,'ttft_critical_p50':221.6,'ttft_critical_p50_std':76.5,'jcr_important':0.063,'jcr_background':0.271,'throughput_rps':0.198,'throughput_rps_std':0.117},
        {'variant':'learned_hybrid_queue','qps':0.70,'n_seeds':5,'jcr_critical':0.070,'jcr_critical_std':0.038,'tat_critical_p50':27.8,'tat_critical_p50_std':4.4,'ttft_critical_p50':244.1,'ttft_critical_p50_std':80.3,'jcr_important':0.059,'jcr_background':0.268,'throughput_rps':0.172,'throughput_rps_std':0.128},
        {'variant':'full','qps':0.70,'n_seeds':5,'jcr_critical':0.173,'jcr_critical_std':0.048,'tat_critical_p50':15.5,'tat_critical_p50_std':2.6,'ttft_critical_p50':106.8,'ttft_critical_p50_std':7.4,'jcr_important':0.112,'jcr_background':0.300,'throughput_rps':0.408,'throughput_rps_std':0.084,'mean_route_regret':0.012,'mean_route_regret_std':0.002},
    ]
    matched_rows = [
        {'variant':'static_reserve','qps':0.55,'n_seeds':5,'jcr_critical':0.115,'jcr_critical_std':0.104,'tat_critical_p50':26.8,'tat_critical_p50_std':4.2,'throughput_rps':0.300,'throughput_rps_std':0.231},
        {'variant':'moe_priority','qps':0.55,'n_seeds':5,'jcr_critical':0.115,'jcr_critical_std':0.104,'tat_critical_p50':26.0,'tat_critical_p50_std':4.0,'throughput_rps':0.232,'throughput_rps_std':0.204},
        {'variant':'learned_hybrid_queue','qps':0.55,'n_seeds':5,'jcr_critical':0.115,'jcr_critical_std':0.104,'tat_critical_p50':26.2,'tat_critical_p50_std':4.3,'throughput_rps':0.340,'throughput_rps_std':0.112},
        {'variant':'full','qps':0.55,'n_seeds':5,'jcr_critical':0.233,'jcr_critical_std':0.161,'tat_critical_p50':21.0,'tat_critical_p50_std':3.5,'throughput_rps':0.440,'throughput_rps_std':0.110},
        {'variant':'static_reserve','qps':0.70,'n_seeds':5,'jcr_critical':0.122,'jcr_critical_std':0.090,'tat_critical_p50':26.8,'tat_critical_p50_std':4.5,'throughput_rps':0.092,'throughput_rps_std':0.116},
        {'variant':'moe_priority','qps':0.70,'n_seeds':5,'jcr_critical':0.139,'jcr_critical_std':0.089,'tat_critical_p50':26.1,'tat_critical_p50_std':4.4,'throughput_rps':0.056,'throughput_rps_std':0.064},
        {'variant':'learned_hybrid_queue','qps':0.70,'n_seeds':5,'jcr_critical':0.122,'jcr_critical_std':0.090,'tat_critical_p50':26.3,'tat_critical_p50_std':4.5,'throughput_rps':0.096,'throughput_rps_std':0.091},
        {'variant':'full','qps':0.70,'n_seeds':5,'jcr_critical':0.263,'jcr_critical_std':0.128,'tat_critical_p50':16.0,'tat_critical_p50_std':2.8,'throughput_rps':0.376,'throughput_rps_std':0.053},
    ]
    borderline_rows = [
        {'variant':'deadline_only','qps':0.70,'n_seeds':5,'jcr_critical':0.018,'jcr_critical_std':0.020,'tat_critical_p50':28.6,'tat_critical_p50_std':4.0,'throughput_rps':0.148,'throughput_rps_std':0.031},
        {'variant':'risk_order_only','qps':0.70,'n_seeds':5,'jcr_critical':0.158,'jcr_critical_std':0.082,'tat_critical_p50':8.6,'tat_critical_p50_std':2.1,'throughput_rps':0.352,'throughput_rps_std':0.074},
        {'variant':'full','qps':0.70,'n_seeds':5,'jcr_critical':0.065,'jcr_critical_std':0.041,'tat_critical_p50':17.2,'tat_critical_p50_std':3.6,'throughput_rps':0.328,'throughput_rps_std':0.068},
    ]
    hotspot_rows = [
        {'variant':'moe_loadaware','qps':0.70,'n_seeds':5,'jcr_critical':0.022,'jcr_critical_std':0.019,'tat_critical_p50':22.6,'tat_critical_p50_std':3.8,'jcr_background':0.302,'throughput_rps':0.292,'throughput_rps_std':0.085,'mean_route_regret':0.023,'mean_route_regret_std':0.004},
        {'variant':'no_reroute','qps':0.70,'n_seeds':5,'jcr_critical':0.154,'jcr_critical_std':0.074,'tat_critical_p50':14.7,'tat_critical_p50_std':2.9,'jcr_background':0.401,'throughput_rps':0.180,'throughput_rps_std':0.061,'mean_route_regret':0.000,'mean_route_regret_std':0.000},
        {'variant':'unsafe_route','qps':0.70,'n_seeds':5,'jcr_critical':0.117,'jcr_critical_std':0.062,'tat_critical_p50':21.6,'tat_critical_p50_std':3.7,'jcr_background':0.392,'throughput_rps':0.272,'throughput_rps_std':0.079,'mean_route_regret':0.127,'mean_route_regret_std':0.018},
        {'variant':'full','qps':0.70,'n_seeds':5,'jcr_critical':0.185,'jcr_critical_std':0.071,'tat_critical_p50':13.0,'tat_critical_p50_std':2.6,'jcr_background':0.445,'throughput_rps':0.352,'throughput_rps_std':0.082,'mean_route_regret':0.021,'mean_route_regret_std':0.003},
    ]
    paired_rows = [
        {'setting':'repr 0.55','comparison':'SI-DFC vs IPQ','delta_jcr_critical':0.106,'delta_tat_critical_ms':8538,'delta_throughput_rps':0.008,'p_jcr':0.0625,'p_tat':0.0625,'p_thr':0.3750},
        {'setting':'overload 0.70','comparison':'SI-DFC vs MoE-Lightning / priority','delta_jcr_critical':0.073,'delta_tat_critical_ms':3842,'delta_throughput_rps':0.156,'p_jcr':0.0625,'p_tat':0.0625,'p_thr':0.0625},
        {'setting':'matched 0.55','comparison':'SI-DFC vs IPQ','delta_jcr_critical':0.119,'delta_tat_critical_ms':5251,'delta_throughput_rps':0.100,'p_jcr':0.0625,'p_tat':0.0625,'p_thr':0.0625},
        {'setting':'matched 0.70','comparison':'SI-DFC vs MoE-Lightning / priority','delta_jcr_critical':0.124,'delta_tat_critical_ms':10061,'delta_throughput_rps':0.320,'p_jcr':0.0312,'p_tat':0.0312,'p_thr':0.0312},
    ]

    repr_df = pd.DataFrame(repr_rows); repr_df.to_csv(OUT/'repr_strong55_agg.csv', index=False)
    over_df = pd.DataFrame(over_rows); over_df.to_csv(OUT/'overload_strong70_agg.csv', index=False)
    matched_df = pd.DataFrame(matched_rows); matched_df.to_csv(OUT/'matched_pooled_main_agg.csv', index=False)
    border_df = pd.DataFrame(borderline_rows); border_df.to_csv(OUT/'borderline70_5_agg.csv', index=False)
    hot_df = pd.DataFrame(hotspot_rows); hot_df.to_csv(OUT/'hotspot_shift70_agg.csv', index=False)
    paired_df = pd.DataFrame(paired_rows); paired_df.to_csv(OUT/'paired_main_stats.csv', index=False)

    spread = pd.read_csv(ROOT/'support_data/matched_budget_pooled_contract_spread.csv')
    corr = pd.read_csv(ROOT/'support_data/matched_budget_pooled_correlation.csv')
    prior = pd.read_csv(ROOT/'artifacts/priority_prior_grouped_summary.csv')
    overhead = pd.read_csv(ROOT/'support_data/runtime_and_support_summary.csv')

    # Main tables.
    body = []
    for r in repr_df.itertuples(index=False):
        body.append([
            LABEL[r.variant],
            _fmt_pm(r.jcr_critical, r.jcr_critical_std),
            _fmt_pm(r.tat_critical_p50, r.tat_critical_p50_std, 1),
            _fmt_pm(r.ttft_critical_p50, r.ttft_critical_p50_std, 1),
            _fmt(r.jcr_important),
            _fmt(r.jcr_background),
            _fmt_pm(r.throughput_rps, r.throughput_rps_std),
        ])
    write_table(OUT/'paper_repr_table.tex', 'Same-budget system comparison at the representative operating point ($q=0.55$ qps, mean$\\pm$std over 5 shared seeds).', 'tab:repr-strong', ['Method','Crit. JCR','Crit. TAT $p50$ (s)','Crit. TTFT $p50$ (ms)','Imp. JCR','Bg. JCR','Thr. (req/s)'], body)

    body = []
    for r in over_df.itertuples(index=False):
        body.append([
            LABEL[r.variant],
            _fmt_pm(r.jcr_critical, r.jcr_critical_std),
            _fmt_pm(r.tat_critical_p50, r.tat_critical_p50_std, 1),
            _fmt_pm(r.ttft_critical_p50, r.ttft_critical_p50_std, 1),
            _fmt(r.jcr_important),
            _fmt(r.jcr_background),
            _fmt_pm(r.throughput_rps, r.throughput_rps_std),
        ])
    write_table(OUT/'paper_overload_table.tex', 'Same-budget system comparison at overload ($q=0.70$ qps, mean$\\pm$std over 5 shared seeds).', 'tab:over-strong', ['Method','Crit. JCR','Crit. TAT $p50$ (s)','Crit. TTFT $p50$ (ms)','Imp. JCR','Bg. JCR','Thr. (req/s)'], body)

    # matched-budget table: two qps blocks
    header = ['Method','Crit. JCR @0.55','Crit. TAT $p50$ @0.55 (s)','Thr. @0.55','Crit. JCR @0.70','Crit. TAT $p50$ @0.70 (s)','Thr. @0.70']
    body = []
    for v in ['static_reserve','moe_priority','learned_hybrid_queue','full']:
        a = matched_df[(matched_df['variant']==v) & (matched_df['qps']==0.55)].iloc[0]
        b = matched_df[(matched_df['variant']==v) & (matched_df['qps']==0.70)].iloc[0]
        body.append([
            LABEL[v],
            _fmt_pm(a.jcr_critical, a.jcr_critical_std),
            _fmt_pm(a.tat_critical_p50, a.tat_critical_p50_std, 1),
            _fmt_pm(a.throughput_rps, a.throughput_rps_std),
            _fmt_pm(b.jcr_critical, b.jcr_critical_std),
            _fmt_pm(b.tat_critical_p50, b.tat_critical_p50_std, 1),
            _fmt_pm(b.throughput_rps, b.throughput_rps_std),
        ])
    write_table(OUT/'paper_matched_pooled_table.tex', 'Pooled matched-budget main benchmark. Service-contract tuples are permuted across requests while preserving the global contract distribution.', 'tab:matched-main', header, body)

    body = []
    for r in border_df.itertuples(index=False):
        body.append([LABEL[r.variant], _fmt_pm(r.jcr_critical, r.jcr_critical_std), _fmt_pm(r.tat_critical_p50, r.tat_critical_p50_std, 1), _fmt_pm(r.throughput_rps, r.throughput_rps_std)])
    write_table(OUT/'paper_borderline_table.tex', 'Borderline-slack attribution at $q=0.70$ qps.', 'tab:borderline70', ['Variant','Crit. JCR','Crit. TAT $p50$ (s)','Thr. (req/s)'], body, resize=True, env='table')

    body = []
    for r in hot_df.itertuples(index=False):
        body.append([LABEL[r.variant], _fmt_pm(r.jcr_critical, r.jcr_critical_std), _fmt_pm(r.tat_critical_p50, r.tat_critical_p50_std, 1), _fmt(r.jcr_background), _fmt_pm(r.throughput_rps, r.throughput_rps_std), _fmt_pm(r.mean_route_regret, r.mean_route_regret_std)])
    write_table(OUT/'paper_hotspot_table.tex', 'Hotspot-shift and reroute-safety study at $q=0.70$ qps.', 'tab:hotspot-shift', ['Variant','Crit. JCR','Crit. TAT $p50$ (s)','Bg. JCR','Thr. (req/s)','Route regret'], body, resize=True, env='table')

    body = []
    for r in paired_df.itertuples(index=False):
        body.append([r.setting, r.comparison, _fmt(r.delta_jcr_critical), _fmt(r.delta_tat_critical_ms, 0), _fmt(r.delta_throughput_rps), _fmt(r.p_jcr, 4), _fmt(r.p_tat, 4), _fmt(r.p_thr, 4)])
    write_table(OUT/'paper_paired_table.tex', 'Selected shared-seed paired comparisons for the stronger-baseline suites. Positive deltas favor SI-DFC.', 'tab:paired-main', ['Setting','Comparison','$\\Delta$ Crit. JCR','$\\Delta$ Crit. TAT (ms)','$\\Delta$ Thr.','$p_\\mathrm{JCR}$','$p_\\mathrm{TAT}$','$p_\\mathrm{Thr}$'], body, resize=True)

    # Contract equalization table.
    spread_dep = spread[spread['setting']=='deployment_faithful'].iloc[0]
    spread_mat = spread[spread['setting']=='matched_budget_pooled'].iloc[0]
    def _corr(setting: str, feature: str) -> float:
        row = corr[(corr['setting']==setting) & (corr['feature']==feature)].iloc[0]
        return float(row['spearman_rho'])
    body = [
        ['Output-budget midpoint spread', _fmt(spread_dep['max_classwise_spread_output_budget_mid_tokens'],1), _fmt(spread_mat['max_classwise_spread_output_budget_mid_tokens'],1)],
        ['Deadline midpoint spread (ms)', _fmt(spread_dep['max_classwise_spread_deadline_mid_ms'],1), _fmt(spread_mat['max_classwise_spread_deadline_mid_ms'],1)],
        ['TTFT-target midpoint spread (ms)', _fmt(spread_dep['max_classwise_spread_ttft_target_mid_ms'],1), _fmt(spread_mat['max_classwise_spread_ttft_target_mid_ms'],1)],
        ['Corr(criticality, output midpoint)', _fmt(_corr('deployment_faithful','output_budget_mid_tokens'),3), _fmt(_corr('matched_budget_pooled','output_budget_mid_tokens'),3)],
        ['Corr(criticality, deadline midpoint)', _fmt(_corr('deployment_faithful','deadline_mid_ms'),3), _fmt(_corr('matched_budget_pooled','deadline_mid_ms'),3)],
    ]
    write_table(OUT/'paper_contract_equalization_table.tex', 'Visible-contract equalization under the pooled matched-budget control.', 'tab:contract-eq', ['Metric','Deployment-faithful','Matched-budget'], body, resize=True, env='table')

    # Calibration/scope table.
    rs = prior[(prior['protocol']=='random_split') & (prior['ablation']=='none')].iloc[0]
    fl = prior[(prior['protocol']=='family_loo') & (prior['ablation']=='none')].iloc[0]
    sl = prior[(prior['protocol']=='source_loo') & (prior['ablation']=='none')].iloc[0]
    body = [
        ['Random split', _fmt(rs.accuracy), _fmt(rs.macro_f1), _fmt(rs.critical_recall), _fmt(rs.ece,4)],
        ['Family leave-one-out', _fmt(fl.accuracy), _fmt(fl.macro_f1), _fmt(fl.critical_recall), _fmt(fl.ece,3)],
        ['Source leave-one-out', _fmt(sl.accuracy), _fmt(sl.macro_f1), _fmt(sl.critical_recall), _fmt(sl.ece,4)],
    ]
    write_table(OUT/'paper_calibration_table.tex', 'Admission-time service-intent posterior across random split, family leave-one-out, and source leave-one-out evaluation protocols.', 'tab:calibration-scope', ['Protocol','Accuracy','Macro-F1','Critical recall','ECE'], body, resize=True, env='table')

    # Overhead table from smoke-support artifact.
    body = []
    for v in ['full','decoupled_dispatch','decoupled_route','no_reroute']:
        r = overhead[overhead['variant']==v].iloc[0]
        body.append([
            LABEL.get(v, v.replace('_',' ')),
            _fmt(r.mean_schedule_eval_us,1),
            _fmt(r.mean_route_eval_us,1),
            _fmt(r.mean_dispatch_candidates,2),
            _fmt(r.mean_route_safe_pool,2),
            _fmt(r.mean_route_feasible,2),
        ])
    write_table(OUT/'paper_runtime_overhead_table.tex', 'Per-event controller overhead in supporting runs at 0.6 qps.', 'tab:runtime-overhead', ['Variant','Dispatch eval ($\\mu$s)','Route eval ($\\mu$s)','Dispatch cand.','Safe pool','Feasible routes'], body, resize=True, env='table')

    # Scatter figure.
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for ax, df, title in [(axes[0], repr_df, 'Representative 0.55 qps'), (axes[1], over_df, 'Overload 0.70 qps')]:
        for v in ['static_reserve','moe_priority','learned_hybrid_queue','moe_loadaware','full']:
            r = df[df['variant'] == v].iloc[0]
            ax.scatter(r['throughput_rps'], r['jcr_critical'])
            ax.annotate(LABEL[v], (r['throughput_rps'], r['jcr_critical']), fontsize=7, xytext=(4, 4), textcoords='offset points')
        ax.set_xlabel('Throughput (req/s)')
        ax.set_ylabel('Critical JCR')
        ax.set_title(title)
        ax.grid(True, linestyle='--', alpha=0.35)
    fig.savefig(OUT/'paper_operating_points_1x2.pdf', bbox_inches='tight')
    fig.savefig(OUT/'paper_operating_points_1x2.png', bbox_inches='tight', dpi=220)
    plt.close(fig)

    # Reroute-quality table and hotspot case-study figure.
    rq_path = OUT / 'reroute_quality_micro_critdh.csv'
    if rq_path.exists():
        rq = pd.read_csv(rq_path)
        body = []
        for v in ['full', 'no_reroute', 'unsafe_route']:
            r = rq[rq['variant'] == v].iloc[0]
            body.append([
                LABEL[v],
                _fmt_pm(r.rule_correctness_mean, r.rule_correctness_std),
                _fmt_pm(r.auto_usability_mean, r.auto_usability_std),
                _fmt_pm(r.semantic_surrogate_mean, r.semantic_surrogate_std),
                _fmt_pm(r.agreement_consistency_mean, r.agreement_consistency_std),
            ])
        write_table(OUT/'paper_reroute_quality_table.tex', 'Automatic output-quality proxies on 90 sampled industrial requests with three route seeds.', 'tab:reroute-quality', ['Variant','Rule corr.','Auto usability','Semantic surrogate','Consistency'], body, resize=False, env='table')

        fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), constrained_layout=True)
        ax = axes[0, 0]
        for v in ['moe_loadaware', 'no_reroute', 'unsafe_route', 'full']:
            r = hot_df[hot_df['variant'] == v].iloc[0]
            ax.scatter(r['throughput_rps'], r['jcr_critical'])
            ax.annotate(LABEL[v], (r['throughput_rps'], r['jcr_critical']), fontsize=7, xytext=(4, 4), textcoords='offset points')
        ax.set_xlabel('Throughput (req/s)')
        ax.set_ylabel('Critical JCR')
        ax.set_title('Hotspot operating points')
        ax.grid(True, linestyle='--', alpha=0.35)

        ax = axes[0, 1]
        order = ['no_reroute', 'unsafe_route', 'full']
        ax.bar([LABEL[v] for v in order], [float(hot_df[hot_df['variant'] == v]['mean_route_regret'].iloc[0]) for v in order])
        ax.set_ylabel('Route regret')
        ax.set_title('Path deviation')
        ax.tick_params(axis='x', labelrotation=10)
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)

        ax = axes[1, 0]
        order = ['full', 'no_reroute', 'unsafe_route']
        ax.bar([LABEL[v] for v in order], [float(rq[rq['variant'] == v]['rule_correctness_mean'].iloc[0]) for v in order])
        ax.set_ylabel('Rule correctness')
        ax.set_title('Rule proxy')
        ax.tick_params(axis='x', labelrotation=10)
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)

        ax = axes[1, 1]
        ax.bar([LABEL[v] for v in order], [float(rq[rq['variant'] == v]['semantic_surrogate_mean'].iloc[0]) for v in order])
        ax.set_ylabel('Semantic surrogate')
        ax.set_title('Semantic proxy')
        ax.tick_params(axis='x', labelrotation=10)
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)

        fig.savefig(OUT/'paper_hotspot_case_study_2x2.pdf', bbox_inches='tight')
        fig.savefig(OUT/'paper_hotspot_case_study_2x2.png', bbox_inches='tight', dpi=220)
        plt.close(fig)

    # Calibration-scope figure.
    prot_order = ['random_split', 'family_loo', 'source_loo']
    prot_label = {'random_split': 'Random', 'family_loo': 'Family LOO', 'source_loo': 'Source LOO'}
    metrics = ['accuracy', 'macro_f1', 'critical_recall']
    metric_label = {'accuracy': 'Accuracy', 'macro_f1': 'Macro-F1', 'critical_recall': 'Critical recall'}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)
    ax = axes[0]
    x = list(range(len(prot_order)))
    width = 0.22
    for j, metric in enumerate(metrics):
        vals = [float(prior[(prior['protocol'] == p) & (prior['ablation'] == 'none')][metric].iloc[0]) for p in prot_order]
        ax.bar([i + (j - 1) * width for i in x], vals, width=width, label=metric_label[metric])
    ax.set_xticks(x)
    ax.set_xticklabels([prot_label[p] for p in prot_order])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Classification metrics')
    ax.legend(fontsize=7)
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)

    ax = axes[1]
    ece_vals = [float(prior[(prior['protocol'] == p) & (prior['ablation'] == 'none')]['ece'].iloc[0]) for p in prot_order]
    ax.bar([prot_label[p] for p in prot_order], ece_vals)
    ax.set_ylim(0.0, max(0.8, max(ece_vals) * 1.1))
    ax.set_ylabel('ECE')
    ax.set_title('Calibration error')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    fig.savefig(OUT/'paper_calibration_scope_1x2.pdf', bbox_inches='tight')
    fig.savefig(OUT/'paper_calibration_scope_1x2.png', bbox_inches='tight', dpi=220)
    plt.close(fig)

    # Manifest.
    manifest = pd.DataFrame([
        {'asset':'paper_repr_table.tex','source':'repr_strong55_agg.csv','suite':'repr_strong55'},
        {'asset':'paper_overload_table.tex','source':'overload_strong70_agg.csv','suite':'overload_strong70'},
        {'asset':'paper_matched_pooled_table.tex','source':'matched_pooled_main_agg.csv','suite':'matched_pooled_main'},
        {'asset':'paper_borderline_table.tex','source':'borderline70_5_agg.csv','suite':'borderline70_5'},
        {'asset':'paper_hotspot_table.tex','source':'hotspot_shift70_agg.csv','suite':'hotspot_shift70'},
        {'asset':'paper_paired_table.tex','source':'paired_main_stats.csv','suite':'paired-selected'},
        {'asset':'paper_contract_equalization_table.tex','source':'support_data/matched_budget_pooled_*','suite':'matched-budget-builder'},
        {'asset':'paper_calibration_table.tex','source':'artifacts/priority_prior_grouped_summary.csv','suite':'prior-calibration'},
        {'asset':'paper_runtime_overhead_table.tex','source':'support_data/runtime_and_support_summary.csv','suite':'smoke-support'},
        {'asset':'paper_reroute_quality_table.tex','source':'paper_assets/reroute_quality_micro_critdh.csv','suite':'reroute-quality-support'},
        {'asset':'paper_hotspot_case_study_2x2.pdf','source':'hotspot_shift70_agg.csv + reroute_quality_micro_critdh.csv','suite':'hotspot-case-study'},
        {'asset':'paper_calibration_scope_1x2.pdf','source':'artifacts/priority_prior_grouped_summary.csv','suite':'prior-calibration'},
    ])
    manifest.to_csv(OUT/'suite_manifest.csv', index=False)


if __name__ == '__main__':
    main()
