# Recomputes the LLM-level metrics of every run from the raw LLM output, correcting two attribution leaks
# of the original pipeline:
#   1. Timestamp score: computed on the timestamps written by the LLM, in response order
#      (0 if a full-output method returned no timestamps), instead of on the curated series.
#   2. Over-long outputs: the parser silently truncated numeric lists to the target length.
#      LLM-level metrics now use the full list produced by the model, and the points removed
#      at parse time are counted as truncated points in the curation change rate.
# Final-series metrics are unchanged.
# Usage: unzip the per-run archives of both phases into p1/ and p2/ and run from the folder
# that contains repo/, p1/ and p2/.
import sys, json, glob, re, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, 'repo/TFM_CarmenMontesTrujillo/src')
from profile_metrics import compute_profile_metrics
from profiles import PROFILES
spec = importlib.util.spec_from_file_location('rexp', 'repo/TFM_CarmenMontesTrujillo/src/run_experiment.py')
rexp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rexp)

# Parser identical to the pipeline's, except that numeric lists are not truncated to the target length.
_orig_v2df = rexp.values_to_dataframe
def values_to_dataframe_no_trunc(values, profile):
    p = dict(profile); p['length'] = max(len(values), 1)
    return _orig_v2df(values, p)

def full_llm_values(raw, profile):
    data, _ = rexp.extract_json_array(raw)
    rexp.values_to_dataframe = values_to_dataframe_no_trunc
    try:
        df_raw, _ = rexp.parsed_output_to_dataframe(data, profile)
    finally:
        rexp.values_to_dataframe = _orig_v2df
    return pd.to_numeric(df_raw['value'], errors='coerce').dropna().tolist()

def llm_timestamps(raw):
    try:
        data, _ = rexp.extract_json_array(raw)
    except Exception:
        return None
    def find(obj):
        if isinstance(obj, list) and obj and all(isinstance(i, dict) for i in obj): return obj
        if isinstance(obj, list):
            if obj and all(isinstance(i, (int, float, str)) for i in obj): return None
            for it in obj:
                r = find(it)
                if r is not None: return r
        if isinstance(obj, dict):
            for v in obj.values():
                r = find(v)
                if r is not None: return r
        return None
    lod = find(data)
    if lod is None or not any('timestamp' in d for d in lod): return None
    return [d.get('timestamp') for d in lod]

def ts_score(ts):
    if not ts: return 0.0
    t = pd.to_datetime(pd.Series(ts), errors='coerce')
    notnull = float(t.notna().all())
    tt = t.dropna()
    daily = float((tt.diff().dropna() == pd.Timedelta(days=1)).all()) if len(tt) > 1 else 0.0
    return (notnull + daily) / 2

rows = []
for phase, pat in [('phase1', 'p1/phase1_individual_results/*_metrics.json'),
                   ('phase2', 'p2/phase2_individual_results/*_metrics.json')]:
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f)); pb = d['profile_based_metrics']
        prof_id = d['structured_profile']['profile_id']; prof = PROFILES[prof_id]; n = prof.expected_length
        raw = open(f.replace('_metrics.json', '_raw_output.txt'), encoding='utf-8').read()
        stored = d.get('values_before_curation') or []
        ps = int(pb.get('parse_success') or 0)
        src = pb.get('timestamp_source')
        v = d.get('validation', {})
        old_ts = float(np.mean([bool(v.get('timestamps_not_null')), bool(v.get('daily_frequency_ok'))])) if src == 'llm_output' else 1.0

        values = stored
        if d['status'] == 'success' and stored:
            # Multi-attempt methods store several responses in one file; use the block that produced the kept series.
            blocks = [b for b in re.split(r'=== [A-Z0-9 ]*RAW OUTPUT ===', raw) if b.strip()] if '=== ' in raw and 'RAW OUTPUT ===' in raw else [raw]
            for b in blocks:
                try:
                    full = full_llm_values(b, d['profile'])
                except Exception:
                    continue
                if len(full) >= len(stored) and full[:len(stored)] == stored:
                    values = full
                    break
        parse_trunc = len(values) - len(stored)
        new_ts = ts_score(llm_timestamps(raw)) if src == 'llm_output' else 1.0

        m_old = compute_profile_metrics(stored, prof, parse_success=ps, timestamp_score=old_ts)
        m_new = compute_profile_metrics(values, prof, parse_success=ps, timestamp_score=new_ts)
        comp = pb.get('completed_points') or 0; trunc = pb.get('truncated_points') or 0
        rows.append(dict(
            phase=phase, experiment_id=d['experiment_id'], profile_id=prof_id, method=d['method'], model=d['model'],
            status=d['status'], timestamp_source=src, parse_success=ps,
            raw_json_valid=d.get('parse_info', {}).get('raw_json_valid'),
            parse_repaired=d.get('parse_info', {}).get('parse_repaired'),
            llm_length=len(values), parse_truncated_points=parse_trunc,
            completed_points=comp, truncated_points=trunc + parse_trunc,
            old_curation_rate=pb.get('curation_change_rate'),
            curation_rate=(comp + trunc + parse_trunc) / max(n, len(values)),
            old_ts=old_ts, llm_ts=new_ts,
            stored_llm_pc=pb.get('llm_profile_compliance_score'), check_old_pc=m_old['profile_compliance_score'],
            old_strict=pb.get('strict_llm_valid'),
            llm_fv=m_new['formal_validity_score'], llm_tp=m_new['temporal_profile_score'],
            llm_pc=m_new['profile_compliance_score'], strict_llm_valid=m_new['final_valid'],
            final_fv=pb.get('final_formal_validity_score'), final_tp=pb.get('final_temporal_profile_score'),
            final_pc=pb.get('final_profile_compliance_score'), curated_series_valid=pb.get('curated_series_valid'),
            elapsed=d.get('elapsed_time_seconds')))
df = pd.DataFrame(rows)
df.to_csv('recomputed_runs.csv', index=False)
print('runs:', df.groupby('phase').size().to_dict())
print('sanity (old definition reproduces stored LLM PC), max abs diff:',
      (df.check_old_pc - df.stored_llm_pc).abs().max())
