"""Command-line entry point. Runs the pipeline stage by stage; every stage is resumable and reads the previous
stages' outputs from paths.out_dir.

    python src/main.py --stage all                                   # everything, all six models
    python src/main.py --stage extract --models Gemma-3-4B           # one stage, one model
    python src/main.py --stage probe --set probe.n_boot=100          # override any config key
    python src/main.py --config src/configs/default.yaml src/configs/smoke.yaml --stage all   # smoke test

Stages (in order)            needs GPU   writes
  data      GQA download, tables     no     objdf.pkl, reldf.pkl, vocab.json
  audit     Experiment-0 rescoring   no     exp0_*.csv                       (needs Experiment-0 CSVs)
  extract   per-model features       yes    features/<model>/shard_*.pt, meta.json
  probe     probes, geometry, deltas  opt.  probe_all.csv, concept_deltas.csv, geometry_all.csv, ...
  lens      logit lens on objects    no     logit_lens.csv
  causal    LEACE erasure + val QA   yes    qa/causal_v2_*.csv, qa/valqa_*.csv, causal_erasure.csv
  link      projector change vs QA   no     table4_*.csv, qa_*_logit.csv
  flow      information flow         yes    flow/*, answer_emergence.csv, vision_cutoff.csv, ...
  explain   qualitative examples     no     figures/fig8_explain_*.png
  figures   all figures from tables  no     figures/*.png|pdf
  summary   one-row-per-model table  no     summary.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, setup_env  # noqa: E402

STAGES = ['data', 'audit', 'extract', 'probe', 'lens', 'causal', 'link', 'flow', 'explain', 'figures', 'summary']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', nargs='+', default=['all'], choices=STAGES + ['all'])
    ap.add_argument('--config', nargs='+', default=None, help='experiment YAMLs, later ones override earlier ones')
    ap.add_argument('--paths', default=None, help='paths YAML (default: src/configs/paths.yaml)')
    ap.add_argument('--models', nargs='+', default=None, help='model names from the config (default: all)')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config keys, e.g. probe.n_boot=100')
    args = ap.parse_args(argv)

    cfg = load_config(args.config or [], args.paths, args.set)
    setup_env(cfg)                                     # before any Hugging Face import
    stages = STAGES if 'all' in args.stage else [s for s in STAGES if s in args.stage]
    names = args.models or [m['name'] for m in cfg.models]
    unknown = set(names) - set(cfg.spec)
    if unknown:
        ap.error(f'unknown models {sorted(unknown)}; choose from {list(cfg.spec)}')

    import data as gqa
    D = gqa.prepare(cfg)
    print(f'{len(D.objdf)} objects, {len(D.reldf)} relation edges, {len(D.sel)} images')
    print(D.summary())

    for stage in stages:
        print(f'\n========== {stage} ==========', flush=True)
        if stage == 'audit':
            from qa import audit_exp0
            try:
                audit_exp0(cfg, D)
            except FileNotFoundError as e:
                print('skipped:', e)
        elif stage == 'extract':
            from extract import check_shards, run_extraction
            for n in names:
                run_extraction(cfg, D, cfg.spec[n])
            bad = check_shards(cfg, repair=True)      # recompute any shard with NaN / Inf once
            for n in sorted({p.parent.name for p in bad}):
                run_extraction(cfg, D, cfg.spec[n])
        elif stage == 'probe':
            from analysis import run_probes
            run_probes(cfg, D, names)
        elif stage == 'lens':
            from analysis import run_logit_lens
            run_logit_lens(cfg, D, names)
        elif stage == 'causal':
            from qa import run_causal
            run_causal(cfg, D, names)
        elif stage == 'link':
            from qa import run_link
            run_link(cfg, D, names)
        elif stage == 'flow':
            from flow import analyze_flow, run_flow
            run_flow(cfg, D, names)
            analyze_flow(cfg, D, names)
        elif stage == 'explain':
            from analysis import explain
            for n in names[:3]:
                print(explain(cfg, D, n))
        elif stage == 'figures':
            from plots import make_all
            done = make_all(cfg.dirs.tables, cfg.dirs.figures, cfg.dirs.features, D.obj_vocab)
            print('figures written:', ', '.join(done))
        elif stage == 'summary':
            from analysis import summary_table
            S, floor = summary_table(cfg.dirs.tables)
            S.to_csv(cfg.dirs.tables / 'summary.csv')
            print(f'noise floor {floor:.3f}\n', S.T.to_string())
    print('\noutputs in', cfg.paths.out_dir)


if __name__ == '__main__':
    main()
