import os,sys
import subprocess
import argparse
from multiprocessing import Pool, cpu_count
import shutil
from tqdm import tqdm

def single_task():
    parser = argparse.ArgumentParser(description='计算变异产生的影响')
    parser.add_argument("-pdbdir", '-pdb', default='/public/home/yangxing/code/chai1/outputs', help="mmCIF input file", )
    parser.add_argument("-outdir", default='/public/home/yangxing/project/mutation', help="mmCIF input file", )
    args = parser.parse_args()

    pdbdir = args.pdbdir
    output_dir = args.outdir

    print("当前工作目录:", os.getcwd())
    try:
        os.chdir(output_dir)  # 将'D:\\new_directory'替换为你想要更改到的目录路径
        print("工作目录已更改")
        # 打印更改后的工作目录
        print("新的工作目录:", os.getcwd())
    except FileNotFoundError:
        print("指定的目录不存在")
    except NotADirectoryError:
        print("指定的路径不是一个目录")
    except PermissionError:
        print("没有权限访问指定的目录")

    cmds = []
    for apta_file in os.listdir(pdbdir):
        if 'Apta' not in apta_file:
            continue
        root = os.path.join(pdbdir, apta_file)
        for file in os.listdir(root):
            if not file.endswith('.pdb'):
                continue
            pdbfile = os.path.join(root, file[-5])
            os.makedirs(pdbfile, exist_ok=True)
            cmd = f'/public/home/yangxing/software/foldx5/foldx --command=RNAScan --pdb={file} --complexWithRNA=true --pdb-dir={root} --output-dir={pdbfile} --output-file={file[-5]}'
            print(cmd)
            subprocess.run(cmd, shell=True)
            cmds.append(cmd)
    # print(cmds)


def run_command(cmd):
    """运行一个命令并返回其输出和返回码"""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return (cmd, result.stdout, result.returncode)
    except subprocess.CalledProcessError as e:
        return (cmd, f"Error: {e}", e.returncode)


def multi_task(pdbdir, ):

    cmds = []
    for apta_file in os.listdir(pdbdir):
        if 'Apta' not in apta_file:
            continue
        root = os.path.join(pdbdir, apta_file)
        for file in os.listdir(root):
            if not file.endswith('.pdb'):
                continue
            pdbfile = os.path.join(root, file[-5])
            if os.path.exists(pdbfile) and os.listdir(pdbfile) == 6:  # 存在才删除
                print(f'Deleting directory: {pdbfile}')
                shutil.rmtree(pdbfile)
            os.makedirs(pdbfile, exist_ok=True)
            # cmd = f'/public/home/yangxing/software/foldx5/foldx --command=RNAScan --pdb={file} --complexWithRNA=true --pdb-dir={root} --output-dir={pdbfile} --output-file={file[-5]}'
            cmd = [
                '/public/home/yangxing/software/foldx5/foldx',
                '--command=RNAScan',
                f'--pdb={file}',
                '--complexWithRNA=true',
                f'--pdb-dir={root}',
                f'--output-dir={pdbfile}',
                f'--output-file={file[-5]}',
            ]
            cmds.append(cmd)
    print(cmds)
    return cmds


def multi_task_remove(pdbdir, ):
    cmds = []
    for apta_file in os.listdir(pdbdir):
        if 'Apta' not in apta_file:
            continue
        root = os.path.join(pdbdir, apta_file)
        for file in os.listdir(root):
            if not file.endswith('.pdb'):
                continue
            pdbfile = os.path.join(root, file[-5])
            if os.path.exists(pdbfile) and (len(os.listdir(pdbfile)) >= 2):  # 存在才删除
                print(f'Deleting directory: {pdbfile}')
                shutil.rmtree(pdbfile, ignore_errors=True)
            os.makedirs(pdbfile, exist_ok=True)
            # if len(os.listdir(pdbfile)) == 0:
            # cmd = f'/public/home/yangxing/software/foldx5/foldx --command=RNAScan --pdb={file} --complexWithRNA=true --pdb-dir={root} --output-dir={pdbfile} --output-file={file[-5]}'
            cmd = [
                '/public/home/yangxing/software/foldx5/foldx',
                '--command=RNAScan',
                f'--pdb={file}',
                '--complexWithRNA=true',
                f'--pdb-dir={root}',
                f'--output-dir={pdbfile}',
                f'--output-file={file[-5]}',
            ]
            cmds.append(cmd)
    return cmds

def multi_run(pdbdir, ):
    cmds = []
    pdbfile = '/public/home/yangxing/code/Aptamer_Affinity/DataSets/RNA/PRA310/PDB_new'
    for pdb_ in os.listdir(pdbdir):
        if not pdb_.endswith('.pdb'):
            continue

        cmd = [
            '/public/home/yangxing/software/foldx5/foldx',
            '--command=RNAScan',
            f'--pdb={pdb_}',
            '--complexWithRNA=true',
            f'--pdb-dir={pdbdir}',
            f'--output-dir={pdbfile}',
            f'--output-file={pdb_[:-4]}',
        ]
        cmds.append(cmd)
    return cmds

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='计算变异产生的影响')
    parser.add_argument("-pdbdir", '-pdb', default='/public/home/yangxing/code/Aptamer_Affinity/DataSets/RNA/PRA310/PDBs', help="mmCIF input file", )
    args = parser.parse_args()

    pdbdir = args.pdbdir
    print("当前工作目录:", os.getcwd())
    try:
        os.chdir('/public/home/yangxing/software/foldx5/')  # 替换当前运行目录，这样结果才对
        print("工作目录已更改")
        print("新的工作目录:", os.getcwd())
    except FileNotFoundError:
        print("指定的目录不存在")
    except NotADirectoryError:
        print("指定的路径不是一个目录")
    except PermissionError:
        print("没有权限访问指定的目录")



    # cmds = multi_task(pdbdir)
    # cmds = multi_task_remove(pdbdir)
    cmds = multi_run(pdbdir)
    # print(cmds)
    num_processes = cpu_count()

    p = Pool(num_processes, maxtasksperchild=1)
    map_fn = p.imap_unordered if num_processes > 1 else map
    with tqdm(total=len(cmds), desc='loading foldx') as pbar:
        for cmd, output, returncode in map_fn(run_command, cmds):
            # print(cmd, returncode)
            pbar.update()

    # 创建一个进程池
    # with Pool(processes=num_processes) as pool:
    #     # 使用map函数将命令列表映射到run_command函数
    #     results = pool.map(run_command, cmds)
    #
    #     # 打印结果
    # for cmd, output, returncode in results:
    #     print(f"Command: {cmd}")
    #     print(f"Output:\n{output}")
    #     print(f"Return code: {returncode}\n")



'''
foldx --command=RNAScan --pdb=pred.model_idx_4.cif.pdb --complexWithRNA=true --pdb-dir=D:\FoldX\foldx5\test\Apta32\ --output-dir=D:\FoldX\foldx5\test\out
foldx --command=RNAScan --pdb=pred.model_idx_4.cif.pdb --complexWithRNA=true --pdb-dir=D:\FoldX\foldx5\test\test1\ --output-dir=D:\FoldX\foldx5\test\test1\out
/public/home/yangxing/software/foldx5/foldx --command=RNAScan --pdb=pred.model_idx_0.pdb --complexWithRNA=true --pdb-dir=/public/home/yangxing/code/chai1/outputs/Apta_130_P01579 --output-dir=/public/home/yangxing/code/chai1/outputs/Apta_130_P01579/0 --output-file=0
/public/home/yangxing/software/foldx5/foldx --commadn=RepairPDB --pdb=pred.model_idx_0.pdb --pdb-dir=/public/home/yangxing/code/chai1/outputs/Apta_130_P01579 --output-dir=/public/home/yangxing/code/chai1/outputs/Apta_130_P01579/0 --output-file=repairpdb
/public/home/yangxing/software/foldx5/foldx --command=RNAScan --pdb=pred_Repair.pdb --complexWithRNA=true --pdb-dir=/public/home/yangxing/code/chai1/outputs/Apta_130_P01579/0 --output-dir=/public/home/yangxing/code/chai1/outputs/Apta_130_P01579/0 --output-file=0

'''

