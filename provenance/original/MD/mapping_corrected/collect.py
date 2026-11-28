"""Summarize independent repeat means and rank only after all 15 runs complete."""
import csv,hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
POST=ROOT.parent

def writecsv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    reports=[json.loads(p.read_text()) for p in sorted(ROOT.glob('runs/apt*/rep*/COMPLETE.json'))]
    assert len(reports)==15,('Incomplete corrected PB calculations',len(reports))
    assert {(r['task']['aptamer'],r['task']['replicate']) for r in reports}=={(a,r) for a in range(1,6) for r in range(1,4)}
    rows=[];preps=[]
    for r in reports:
        t=r['task'];folder=ROOT/'runs'/('apt%d'%t['aptamer'])/('rep%02d'%t['replicate'])
        prep=json.loads((folder/'PREPARED.json').read_text());preps.append(prep)
        for original,digest in prep['source_file_sha256'].items():
            assert hashlib.sha256(Path(original).read_bytes()).hexdigest()==digest,('Original input changed',original)
            assert hashlib.sha256((folder/Path(original).name).read_bytes()).hexdigest()==digest,('Copied input changed',original)
        original_crd=Path(t['output_dir'])/'mmpbsa/_GMXMMPBSA_complex.mdcrd.0'
        assert hashlib.sha256(original_crd.read_bytes()).hexdigest()==prep['original_complex_mdcrd_sha256']
        assert all(prep[k] for k in ['all_atoms_bijective','all_elements_match','all_residues_match','all_bonds_match'])
        assert r['frame_count']==202
        row={'aptamer':t['aptamer'],'replicate':t['replicate'],'frame_count':202,
          'corrected_binding_energy':r['statistics']['TOTAL_STP']['mean'],
          'corrected_frame_sd':r['statistics']['TOTAL_STP']['sample_sd']}
        for key in ['VDWAALS','EEL','EPB','ENPOLAR','EDISPER','INTERNAL_RESIDUAL']:row[key]=r['statistics'][key]['mean']
        old=Path(t['output_dir'])/'MMPBSA_DONE.json'
        if old.exists():
            original=json.loads(old.read_text())['statistics']['TOTAL_STP']
            row['original_binding_energy']=original['mean'];row['original_frame_sd']=original['sample_sd']
            row['corrected_minus_original']=row['corrected_binding_energy']-original['mean']
        else:
            row['original_binding_energy']=None;row['original_frame_sd']=None;row['corrected_minus_original']=None
        rows.append(row)
    ranking=[]
    for apt in range(1,6):
        rr=sorted([r for r in rows if r['aptamer']==apt],key=lambda x:x['replicate']);means=[r['corrected_binding_energy'] for r in rr]
        d={'aptamer':apt,'repeat_1':means[0],'repeat_2':means[1],'repeat_3':means[2],
          'mean':statistics.mean(means),'sample_sd_across_repeats':statistics.stdev(means)}
        if all(r['original_binding_energy'] is not None for r in rr):
            d['original_mean']=statistics.mean(r['original_binding_energy'] for r in rr)
            d['corrected_minus_original']=d['mean']-d['original_mean']
        else:d['original_mean']=None;d['corrected_minus_original']=None
        ranking.append(d)
    ranking.sort(key=lambda r:r['mean'])
    for i,r in enumerate(ranking,1):r['rank']=i
    repeat_ranks={str(rep):[r['aptamer'] for r in sorted([v for v in rows if v['replicate']==rep],key=lambda x:x['corrected_binding_energy'])] for rep in range(1,4)}
    output=ROOT/'summary';output.mkdir(exist_ok=True)
    writecsv(output/'binding_energy_per_repeat.csv',rows);writecsv(output/'candidate_ranking.csv',ranking)
    data={'complete_runs':15,'units':'kcal/mol','window_ns':[79.9,100.0],'frames_per_run':202,
      'entropy_included':False,'original_inputs_and_coordinates_preserved_sha256':True,
      'original_reference_available_runs':sum(r['original_binding_energy'] is not None for r in rows),
      'ranking_by_mean_energy':ranking,'ranking_each_repeat':repeat_ranks,
      'per_repeat':rows,'mapping_checks':[{'aptamer':p['task']['aptamer'],'replicate':p['task']['replicate'],
       'atom_count':p['atom_count'],'reordered_atoms':p['reordered_atoms'],
       'native_frame_max_alignment_error_A':p['native_frame_max_alignment_error_A']} for p in preps]}
    (output/'SUMMARY.json').write_text(json.dumps(data,indent=2))
    lines=['# 原子映射修正后的 MM/PBSA 结果','',
      '15组计算全部完成。每条轨迹保留79.9–100 ns的202帧；沿用原AMBER拓扑和PB输入，仅按验证后的原子身份重排坐标。原MD及旧能量文件保留。','',
      '单位：kcal/mol。表中±为三次独立MD重复的均值之间的样本标准差，未加入熵项。','',
      '| 排名 | 候选 | 第一次 | 第二次 | 第三次 | 三次均值 ± SD |',
      '|---|---|---:|---:|---:|---:|']
    for r in ranking:lines.append('| %d | Apt %d | %.3f | %.3f | %.3f | %.3f ± %.3f |'%(r['rank'],r['aptamer'],r['repeat_1'],r['repeat_2'],r['repeat_3'],r['mean'],r['sample_sd_across_repeats']))
    lines+=['','按三次均值由更负到更正排序：'+' > '.join('Apt %d'%r['aptamer'] for r in ranking)+'。','',
      '逐次排序：']
    for rep,order in repeat_ranks.items():lines.append('- 第%s次：%s'%(rep,' > '.join('Apt %d'%a for a in order)))
    lines+=['','Apt 4的修正前后对比（±为帧间SD）：','',
      '| 重复 | 原结果 | 修正后 |','|---|---:|---:|']
    for row in rows:
        if row['aptamer']==4 and row['original_binding_energy'] is not None:
            lines.append('| %d | %.3f ± %.3f | %.3f ± %.3f |'%(row['replicate'],row['original_binding_energy'],row['original_frame_sd'],row['corrected_binding_energy'],row['corrected_frame_sd']))
    lines+=['','映射记录见各runs/apt*/rep*/atom_mapping.csv与PREPARED.json；完整PB原始输出位于chunks子目录。',
      'binding_energy_per_repeat.csv同时列出可用旧结果、修正结果、差值、帧间标准差与能量分项。旧对照有%d/15条已完成记录，其余旧值留空；本次修正结果为15/15条完整记录。'%data['original_reference_available_runs'],
      '均值排序是描述性比较，不代表候选间差异已经达到统计显著。']
    (output/'SUMMARY_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
