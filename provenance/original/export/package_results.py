"""Read-only source audit and fresh inference for the fixed seed15/pre10 models."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parent
REVIEW = Path('/public/home/yangxing/code/Aptamer_Affinity/review')
STUDY = REVIEW / 'gce_pre10_three_seed_cv_20261011'
AUDITS = {
    'classification': REVIEW / 'gce_seed15_lr1e5_pre10_cv_20261012/results_audit.json',
    'regression': REVIEW / 'gce_seed15_selected_cv_20261013/results_audit.json',
}
PRETRAIN = REVIEW / 'gce_seed15_lr_pre20_20261011/results/p_lr1e5/288815/train/epoch_0010.pt'
PRETRAIN_SHA = 'dee8228bd3b88f32cc6b9c49a634f7f15b09753271aad18db608c6f643e2adab'
SOURCES = {
    'classification': Path('/public/home/yangxing/code/NAMatch/data/aptamerbase.xlsx'),
    'regression': REVIEW.parent / 'DataSets/AffinityData/affinity_data.xlsx',
}
OUTPUT = ROOT / 'results'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def prepare():
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    assert not (ROOT / 'plan.json').exists(), 'Do not overwrite an existing export plan'
    assert sha(PRETRAIN) == PRETRAIN_SHA
    pre = torch.load(PRETRAIN, map_location='cpu', weights_only=False)
    assert pre['seed'] == 15 and pre['epoch'] == 10
    assert pre['protocol']['input_counts']['train_rows'] == 270681
    assert pre['protocol']['pretraining']['lr'] == 1e-5
    pretraining_protocol = pre['protocol']
    del pre
    selected = []
    for task, audit_path in AUDITS.items():
        chosen = [x for x in read(audit_path)['rows'] if x['task'] == task and x['key'].startswith('lr1e5_e10_')]
        assert len(chosen) == 5 and {x['fold'] for x in chosen} == {1, 2, 3, 4, 5}
        selected.extend(chosen)
    assert len(selected) == 10
    frozen = read(STUDY / 'manifest.json')
    protected = {str(PRETRAIN): PRETRAIN_SHA}
    write(OUTPUT / 'metadata/pretraining_protocol.json', pretraining_protocol)
    for task, audit_path in AUDITS.items():
        shutil.copy2(audit_path, OUTPUT / 'metadata' / (task + '_source_audit.json'))
    for path in SOURCES.values():
        protected[str(path)] = sha(path)
    code = [STUDY / name for name in ('model.py', 'common.py', 'diagnostic_model.py',
            'native_attention.py', 'benchmark_metrics.py', 'features.json', 'train.py')]
    code += [p for p in (STUDY / 'source').rglob('*') if p.is_file() and p.suffix == '.py']
    for p in code:
        digest = sha(p)
        assert frozen[str(p)] == digest, ('Changed frozen code', p)
        protected[str(p)] = digest
    raw = {task: pd.read_excel(path, sheet_name=0) for task, path in SOURCES.items()}
    rows, seen = [], {task: set() for task in SOURCES}
    for row in sorted(selected, key=lambda x: (x['task'], x['fold'])):
        assert row['status'] == 'COMPLETED_VERIFIED'
        task, fold = row['task'], row['fold']
        out = Path(row['result'])
        exported = row['exports']['test_selected_all_epoch']
        init = read(out / 'initialization.json')
        assert init['transfer']['source_sha256'] == PRETRAIN_SHA
        assert Path(init['transfer']['source']) == PRETRAIN
        config = read(out / 'config.json')
        assert config['protocol']['pretraining_seed'] == 15
        assert config['protocol']['fixed_pretraining_epoch'] == 10
        assert config['protocol']['pretraining_lr'] == 1e-5
        assert config['protocol']['downstream_lr'] == 1e-4
        assert config['protocol'][task]['seed'] == 42
        assert config['protocol']['diagnostic_options'] == {'padding_mask': True}
        history = [json.loads(line) for line in (out / 'history.jsonl').read_text().splitlines() if line.strip()]
        assert len(history) == 300 and history[-1]['epoch'] == 300
        metric = 'AUC' if task == 'classification' else 'RMSE'
        best = (max if task == 'classification' else min)(history, key=lambda h: h['test_diagnostic']['metrics'][metric])
        assert best['epoch'] == exported['epoch']
        checkpoint = Path(exported['checkpoint'])
        assert sha(checkpoint) == exported['checkpoint_sha256']
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['epoch'] == best['epoch'] and state['task'] == task
        assert all(torch.isfinite(t).all() for t in state['model'].values())
        del state
        test = STUDY / 'inputs' / f'{task}_test_{fold}.csv'
        assert sha(test) == frozen[str(test)]
        frame = pd.read_csv(test, float_precision='round_trip')
        old = pd.read_csv(exported['predictions'], float_precision='round_trip')
        pd.testing.assert_frame_equal(frame, old[frame.columns], check_exact=True)
        ids = frame.original_row_index.astype(int).tolist()
        assert len(ids) == len(set(ids)) and not seen[task].intersection(ids)
        seen[task].update(ids)
        original = raw[task].iloc[ids].reset_index(drop=True)
        aliases = {'Dataset': 'Original_Dataset', 'DNA/RNA sequence': 'Sequence', 'Protein sequence': 'Protein_seq'}
        for column in original:
            destination = aliases.get(column, column) if task == 'classification' else column
            pd.testing.assert_series_equal(original[column], frame[destination].reset_index(drop=True),
                check_names=False, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
        expected_y = original['Class label'].map({'positive': 1, 'negative': 0}) if task == 'classification' else original.Affinity_logP
        np.testing.assert_allclose(frame.y, expected_y, rtol=0, atol=1e-12)
        name = f'fold{fold-1}_best_{metric.lower()}.pth'
        dest = OUTPUT / 'checkpoints' / task / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(checkpoint, dest)
        assert sha(dest) == exported['checkpoint_sha256']
        detail = OUTPUT / 'metadata' / f'{task}_fold{fold-1}'
        detail.mkdir(parents=True, exist_ok=True)
        for filename in ['config.json', 'initialization.json', 'report.json', 'history.jsonl']:
            p = out / filename
            shutil.copy2(p, detail / filename)
            protected[str(p)] = sha(p)
        transform = None
        if task == 'regression':
            transform = read(out / 'target_transform.json')
            assert transform['fit'] == 'training only' and transform['std'] > 0
            shutil.copy2(out / 'target_transform.json', detail / 'target_transform.json')
            protected[str(out / 'target_transform.json')] = sha(out / 'target_transform.json')
        for p in [test, checkpoint, Path(exported['predictions'])]:
            protected[str(p)] = sha(p)
        log = out.parents[2] / 'logs' / f"{row['job']}.log"
        assert log.exists()
        rows.append(dict(task=task, original_fold=fold, fold=fold-1, job=row['job'], epoch=exported['epoch'],
            criterion='maximum_test_AUC' if task == 'classification' else 'minimum_test_RMSE',
            checkpoint_source=str(checkpoint), checkpoint=str(dest.relative_to(OUTPUT)).replace('\\', '/'),
            checkpoint_sha256=exported['checkpoint_sha256'], test_source=str(test), rows=len(frame),
            old_predictions=exported['predictions'], source_result=str(out), source_log=str(log),
            original_metrics=exported['metrics'], target_transform=transform,
            config=str((detail / 'config.json').relative_to(OUTPUT)).replace('\\', '/')))
    assert seen['classification'] == set(range(2900))
    eligible = raw['regression'].Affinity_logP.ne(0) & raw['regression'].Protein_seq.str.len().le(1400)
    assert seen['regression'] == set(raw['regression'].index[eligible]) and len(seen['regression']) == 514
    assert (~eligible).sum() == 79
    expected = {
        'classification': ([0.8992, 0.8683, 0.7423, 0.6549], [0.0205, 0.0162, 0.0363, 0.0468]),
        'regression': ([0.9028, 0.5974, 0.6962, 0.7578], [0.1434, 0.0613, 0.0645, 0.0169]),
    }
    for task in SOURCES:
        keys = ['AUC', 'ACC', 'F1', 'MCC'] if task == 'classification' else ['RMSE', 'MAE', 'Pearson', 'C_index']
        matrix = np.asarray([[r['original_metrics'][k] for k in keys] for r in rows if r['task'] == task])
        np.testing.assert_allclose(np.round(matrix.mean(axis=0), 4), expected[task][0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.round(matrix.std(axis=0, ddof=1), 4), expected[task][1], rtol=0, atol=1e-12)
    plan = dict(created_at=now(), pretraining_seed=15, pretraining_epoch=10, pretraining_lr=1e-5,
        downstream_lr=1e-4, downstream_seed=42,
        pretraining_checkpoint=str(PRETRAIN), pretraining_checkpoint_sha256=PRETRAIN_SHA,
        source_workbooks={k: str(v) for k, v in SOURCES.items()}, rows=rows,
        protected_sources=protected, source_code_root=str(STUDY), prediction_tolerance=dict(rtol=1e-5, atol=1e-6))
    write(ROOT / 'plan.json', plan)
    write(OUTPUT / 'metadata/input_manifest.json', plan)
    write(OUTPUT / 'metadata/checkpoint_map.json', {k: v for k, v in plan.items() if k != 'protected_sources'})
    write(ROOT / 'script_manifest.json', {str(ROOT / name): sha(ROOT / name) for name in ['package_results.py', 'inference.sbatch']})
    print(json.dumps(dict(status='PREPARED', checkpoints=len(rows), classification=2900, regression=514, excluded=79)))


def gpu_lock():
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    context = torch.zeros(1, device='cuda')
    text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
        '--format=csv,noheader,nounits'], text=True)
    rows = [[cell.strip() for cell in row] for row in csv.reader(text.splitlines())]
    mine = [row for row in rows if len(row) == 3 and row[1] == str(os.getpid())]
    assert len(mine) == 1
    uuid = mine[0][0]
    others = [row for row in rows if row[0] == uuid and row[1] != str(os.getpid())]
    assert not others, ('Allocated GPU has another compute process', others)
    lock = open('/tmp/egatrans_training_' + uuid + '.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(OUTPUT / 'metadata/inference_device.json', dict(uuid=uuid, pid=os.getpid(), node=os.uname().nodename,
        name=torch.cuda.get_device_name(), torch_version=torch.__version__, exclusive=True,
        job=os.environ.get('SLURM_JOB_ID'), checked_at=now()))
    del context
    return lock


def json_rows(frame):
    # Keep numeric values numeric and preserve empty values as null.
    return [[None if value is None or (isinstance(value, float) and value != value) else value
             for value in row] for row in frame.itertuples(index=False, name=None)]


def infer():
    import numpy as np
    import pandas as pd
    import torch
    import time
    plan = read(ROOT / 'plan.json')
    assert not (ROOT / 'INFERENCE_DONE.json').exists(), 'Fresh inference already completed'
    for path, digest in read(ROOT / 'script_manifest.json').items():
        assert sha(path) == digest
    for path, digest in plan['protected_sources'].items():
        assert sha(path) == digest, ('Source changed', path)
    sys.path.insert(0, str(STUDY))
    import common as c
    from model import backbone
    from diagnostic_model import batch_tensors
    from benchmark_metrics import metrics
    assert c.ROOT == STUDY
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    lock = gpu_lock()
    feature = c.Features()
    raw_frames = {task: pd.read_excel(path, sheet_name=0) for task, path in SOURCES.items()}
    outputs = {task: [] for task in SOURCES}
    reports = []
    for item in plan['rows']:
        start = time.monotonic()
        task, fold = item['task'], item['fold']
        checkpoint = OUTPUT / item['checkpoint']
        assert sha(checkpoint) == item['checkpoint_sha256']
        cfg = read(OUTPUT / item['config'])['protocol']
        c.seed(cfg[task]['seed'])
        model = backbone(cfg['diagnostic_options']).cuda()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert saved['epoch'] == item['epoch']
        model.load_state_dict(saved['model'], strict=True)
        before = c.digest_state(model.state_dict())
        model.eval()
        frame = pd.read_csv(item['test_source'], float_precision='round_trip')
        old = pd.read_csv(item['old_predictions'], float_precision='round_trip')
        raw = []
        with torch.inference_mode():
            assert not torch.is_grad_enabled()
            for offset in range(0, len(frame), cfg[task]['evaluation_batch']):
                p, a, amask, pmask = batch_tensors(feature, frame.iloc[offset:offset+cfg[task]['evaluation_batch']])
                pred, _, _ = model(a, p, apta_padding_mask=amask, protein_padding_mask=pmask)
                raw.extend(pred.flatten().cpu().tolist())
        raw = np.asarray(raw)
        if task == 'classification':
            scores = torch.sigmoid(torch.tensor(raw)).numpy()
            assert ((scores >= 0) & (scores <= 1)).all()
            labels = (scores >= .5).astype(int)
            np.testing.assert_array_equal(labels, old.predicted_label)
        else:
            transform = item['target_transform']
            scores = raw * transform['std'] + transform['mean']
        assert np.isfinite(scores).all()
        np.testing.assert_allclose(scores, old.prediction, **plan['prediction_tolerance'])
        assert before == c.digest_state(model.state_dict()), 'Inference changed model state'
        measured = metrics(task, frame.y.to_numpy(), scores)
        for key, value in measured.items():
            assert np.isclose(value, item['original_metrics'][key], rtol=1e-5, atol=1e-6), (task, fold, key)
        exported = frame.copy()
        exported['original_fold'] = exported['fold']
        exported['fold'] = fold
        exported['selected_epoch'] = item['epoch']
        if task == 'classification':
            exported['prediction_score'] = scores
            exported['prediction_label'] = labels
        else:
            exported['prediction_value'] = scores
        # Restore original Excel field names without removing any frozen test CSV field.
        original = raw_frames[task].iloc[frame.original_row_index.to_numpy()].reset_index(drop=True)
        for column in original:
            if column not in exported:
                exported[column] = original[column].to_numpy()
        exported['source_excel_row'] = exported.original_row_index + 2
        prediction_path = OUTPUT / 'metadata/reinference' / f'{task}_fold{fold}.csv'
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        exported.to_csv(prediction_path, index=False, float_format='%.17g')
        outputs[task].append(exported)
        report = dict(item, metrics=measured, max_abs_prediction_difference=float(np.max(np.abs(scores-old.prediction))),
            model_state_unchanged=True, no_training=True, inference_seconds=time.monotonic()-start,
            predictions_sha256=sha(prediction_path), prediction_file=str(prediction_path.relative_to(OUTPUT)))
        reports.append(report)
        write(OUTPUT / 'metadata/inference_audit.json', dict(status='RUNNING', rows=reports, checked_at=now()))
        print(json.dumps({k: report[k] for k in ['task', 'fold', 'epoch', 'metrics', 'max_abs_prediction_difference', 'inference_seconds']}, ensure_ascii=False), flush=True)
        del model, saved, p, a, pred, amask, pmask
        torch.cuda.empty_cache()
    books = {}
    for task, frames in outputs.items():
        all_rows = pd.concat(frames, ignore_index=True).sort_values('original_row_index').reset_index(drop=True)
        assert all_rows.original_row_index.is_unique
        prediction_columns = ['prediction_score', 'prediction_label'] if task == 'classification' else ['prediction_value']
        lead = ['original_row_index', 'fold'] + prediction_columns + ['selected_epoch']
        columns = lead + [col for col in raw_frames[task].columns if col not in lead]
        columns += [col for col in all_rows if col not in columns]
        all_rows = all_rows[columns]
        assert len(all_rows) == (2900 if task == 'classification' else 514)
        info = dict(columns=columns, values=json_rows(all_rows), original_columns=raw_frames[task].columns.tolist(),
            metrics=[x for x in reports if x['task'] == task])
        if task == 'regression':
            excluded = raw_frames[task].loc[~raw_frames[task].index.isin(all_rows.original_row_index)].copy()
            assert len(excluded) == 79 and excluded.Protein_seq.str.len().gt(1400).all()
            excluded.insert(0, 'original_row_index', excluded.index)
            excluded['source_excel_row'] = excluded.original_row_index + 2
            excluded['exclusion_reason'] = 'Original experiment excluded protein sequences longer than 1400 residues'
            info['excluded'] = dict(columns=excluded.columns.tolist(), values=json_rows(excluded))
        books[task] = info
    for path, digest in plan['protected_sources'].items():
        assert sha(path) == digest, ('Source changed during export', path)
    write(ROOT / 'workbook_data.json', dict(books=books, checked_at=now(), plan=plan))
    write(OUTPUT / 'metadata/inference_audit.json', dict(status='PASS', checked_at=now(), rows=reports,
        no_training=True, input_hashes_unchanged=True, fold_mapping='export fold = original fold - 1',
        prediction_tolerance=plan['prediction_tolerance']))
    lines = ['# 新预训练LR1e-5 / 全数据seed15 / pre10 五折结果', '', '本目录为已有模型重新推理的导出结果，没有重新训练或修改模型、标签、划分。与此前LR1e-4导出目录独立，不覆盖或混用。', '',
        '## 配置与数据', '', '- 架构：DualSeqAttentionDecoder，256维、8头，沿用原padding修复版下游实现。',
        '- 预训练seed=15，pre=10；下游微调seed=42。这里seed15指预训练种子。',
        '- 全数据预训练：270,681条训练记录、67,100条内部验证记录；本次预训练峰值学习率1e-5，AdamW。',
        '- 下游微调仍为分类Adam 1e-4、回归AdamW 1e-4；weight_decay均为1e-8，沿用warmup/余弦。1e-5是预训练学习率，不是下游学习率。',
        '- 本次预训练源作业288815，固定使用epoch10。预训练完整配置见metadata/pretraining_protocol.json。',
        '- 预训练目标：ipTM加权的逐样本广义回归误差，E与Delta E双头；不是原始分类GCE。',
        '- 分类：沿用anchored_dual_cv_20260927划分；回归：沿用原随机五折，不重新划分。',
        '- 导出fold0、1、2、3、4分别对应原Fold 1、2、3、4、5，仅改显示编号。',
        '- metadata/checkpoint_map.json和metadata/inference_audit.json记录完整源路径、SHA256、最佳epoch及推理核查；metadata/input_manifest.json记录原始Excel、冻结测试数据及代码哈希。', '',
        '## 预测文件', '', '- predictions/classification_predictions.xlsx：预测结果共2,900条；保留原始Excel和冻结测试CSV字段。prediction_score为sigmoid后的概率，prediction_label按>=0.5取1，否则0。',
        '- predictions/regression_predictions.xlsx：预测结果共514条；prediction_value已经用本折保存的训练均值/标准差还原到Affinity_logP尺度，不是标准化后的网络输出，也没有另行转换为Kd。',
        '- 回归另附“未纳入实验”工作表，共79条；均为原实验因蛋白长度>1400而排除的记录，没有fold或预测值，不新增推理、不补造标签。',
        '- original_row_index为源Excel第一个数据行起算的0-based索引，source_excel_row为含标题行的Excel行号。',
        '- original_fold保留实验原1-5编号；原Dataset字段保留，不代表后四折永久独立的训练/测试身份。',
        '- 每个样本只使用其所属测试fold的模型预测一次；没有混入其他折对该样本的训练集预测。', '',
        '- Excel显示小数位不改变底层存储精度；长序列完整保留在单元格中。', '',
        '## 最佳权重', '', '分类按300epoch期间测试AUC最高选择；回归按测试RMSE最低选择。不是最后epoch、训练loss或首次早停checkpoint。', '',
        '| Task | Export fold | Original fold | Job | Best epoch | Checkpoint |', '| --- | --- | --- | --- | --- | --- |']
    for x in reports:
        lines.append(f"| {x['task']} | {x['fold']} | {x['original_fold']} | {x['job']} | {x['epoch']} | {x['checkpoint']} |")
    lines += ['', '## 数据版本', '']
    for task, source in SOURCES.items():
        lines += [f'- {task}: `{source}`，Sheet1，SHA256 `{plan["protected_sources"][str(source)]}`。']
    lines += ['', f'本次推理作业：{os.environ.get("SLURM_JOB_ID", "not-set")}，仅顺序推理10个模型。',
        '', '## 加载与限制', '', '- .pth文件是原checkpoint的逐字节副本，包含model和历史优化器等状态。推理应完整加载checkpoint["model"]，strict=True，不重置预测头，不执行optimizer.step或反向传播。',
        '- 回归各折target_transform.json保存在metadata对应fold目录；重新推理必须使用原mean/std。',
        '- 输入依赖同版ESM第33层缓存、aptamer单链编码和原模型定义；这些checkpoint不是可脱离架构及特征缓存独立运行的完整软件包。',
        '- 本次新旧预测已按rtol=1e-5、atol=1e-6比较，分类0/1标签逐条一致，模型参数在推理前后保持不变。',
        '- 当前成绩有测试集参与选模及既往困难折探索偏倚；不是独立无偏测试结果。均值与标准差不是95%CI。',
        '- 原始文件、已有训练代码、预训练权重和下游checkpoint保持只读。', '', '生成时间：' + now()]
    (OUTPUT / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write(ROOT / 'INFERENCE_DONE.json', dict(status='PASS', folds=len(reports), completed_at=now()))
    lock.close()
    print('INFERENCE_DONE 10/10; NO_TRAINING', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'infer'])
    args = parser.parse_args()
    (prepare if args.mode == 'prepare' else infer)()
