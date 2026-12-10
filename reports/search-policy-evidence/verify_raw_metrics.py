import json, math, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
campaign = root / 'policy-benchmark-v3'
checked = []
for path in sorted(campaign.glob('*/trial-*/observation.json')):
    observation = json.loads(path.read_text())
    result = observation['result']
    source = observation.get('source')
    directory = root / source if source else path.parent
    if directory.is_file():
        directory = directory.parent
    memory = json.loads((directory / 'memory-summary.json').read_text())
    peak = max(memory['peak_gib_per_device'].values())
    assert math.isclose(peak, result['hbm_gib'], rel_tol=1e-10), path
    if result['status'] == 'ok':
        rows = {}
        for line in (directory / 'metrics.jsonl').read_text().splitlines():
            record = json.loads(line)
            if 'perf/total_num_tokens' in record['data']:
                rows[int(record['step'])] = record['data']
        assert set(rows) == {1, 2, 3, 4}, path
        steady = [rows[2], rows[3]]
        tokens = sum(r['perf/total_num_tokens'] for r in steady)
        duration = sum(r['perf/time_per_step'] for r in steady)
        recalculated = {'tokens': tokens, 'throughput': tokens / duration / 16,
                        'reward': statistics.mean(r['critic/score/mean'] for r in steady)}
        for key, value in recalculated.items():
            assert math.isclose(value, result[key], rel_tol=1e-10), (path, key)
        for phase, value in result['phases'].items():
            assert math.isclose(value, statistics.mean(r['timing_s/' + phase] for r in steady), rel_tol=1e-10), (path, phase)
        assert not memory.get('error') and memory['samples'] >= 2
        assert len(memory['peak_gib_per_device']) == 16
    checked.append({'trial': str(path.parent.relative_to(campaign)), 'status': result['status']})
print(json.dumps({'raw_metrics_match': True, 'trials_checked': len(checked), 'trials': checked}, indent=2))
