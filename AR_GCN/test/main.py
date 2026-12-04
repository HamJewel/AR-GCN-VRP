import os
import sys
import json
import torch
import argparse
from pprint import pprint
from torch.utils.data import DataLoader
sys.path.append('.')
from AR_GCN.model import TSP_Net, CVRP_Net
from AR_GCN.data import SVRPSet, AVRPSet, STSPLIBSet, ATSPLIBSet, SCVRPLIBSet
from AR_GCN.utils import Logger, set_seed
from tester import Tester


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', type=str, choices=['TSP', 'CVRP'])
    parser.add_argument('--d_model', type=int)
    parser.add_argument('--n_encoders', type=int)
    parser.add_argument('--max_k', type=int)
    parser.add_argument('--aggregation', type=str, choices=['sum', 'mean'])
    parser.add_argument('--baseline', type=str, choices=['lkh', 'hgs', 'concorde', 'reference'])
    parser.add_argument('--data_dirs', type=str, nargs='+', required=True)
    parser.add_argument('--data_sizes', type=int, nargs='+', required=True)
    parser.add_argument('--batch_sizes', type=int, nargs='+', required=True)
    parser.add_argument('--n_rollouts', type=int, nargs='+', required=True)
    parser.add_argument('--output_dir', type=str)
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--cfg_path', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--threads', type=int, default=0 if os.name == 'nt' else None)
    parser.add_argument('--cuda_id', type=int)
    parser.add_argument('--symmetric', action='store_true')
    parser.add_argument('--is_lib', action='store_true')
    parser.add_argument('--rewrite', action='store_true')
    args = parser.parse_args()
    if args.cfg_path and os.path.exists(args.cfg_path):
        with open(args.cfg_path) as f:
            cfg = json.load(f)
        for key, value in cfg.items():
            val = getattr(args, key, None)
            if val is None or val is False:
                setattr(args, key, value)

    if args.baseline == 'reference' and (args.problem != 'CVRP' or args.symmetric or args.is_lib):
        parser.error('--baseline reference is for synthetic ACVRP')

    Dataset = {  # (problem, symmetric, is_lib)
        ('TSP', True, False): SVRPSet,
        ('TSP', False, False): AVRPSet,
        ('CVRP', True, False): SVRPSet,
        ('CVRP', False, False): AVRPSet,
        ('TSP', True, True): STSPLIBSet,
        ('TSP', False, True): ATSPLIBSet,
        ('CVRP', True, True): SCVRPLIBSet,
        ('CVRP', False, True): None
    }[(args.problem, args.symmetric, args.is_lib)]
    model = eval(f'{args.problem}_Net')(args).cuda(args.cuda_id)
    state_dict = torch.load(args.ckpt_path, weights_only=True, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    set_seed(args.seed)
    # Keep progress on the original stderr before redirecting text output to the log.
    tester = Tester(args, model, progress_stream=sys.stderr)

    os.makedirs(args.output_dir, exist_ok=True)
    sys.stderr = sys.stdout = Logger(f'{args.output_dir}/logs_test.txt', 'w' if args.rewrite else 'a')
    pprint(vars(args))

    if args.is_lib:
        dataset = Dataset(args.data_dirs[0])
        data_size = len(dataset)
        data_loader = DataLoader(dataset, batch_size=1, num_workers=args.threads)
        pred_lens, opt_lens, opt_gaps, times = tester.test(data_loader, args.n_rollouts[0])
        for i in range(data_size):
            print(f'=======[{dataset.instances[i]}]=======')
            print(f'Pred Len:\t{pred_lens[i]:.4f}')
            print(f'Opt Len:\t{opt_lens[i]:.4f}')
            print(f'Opt Gap:\t{opt_gaps[i]:.4%}')
            print(f'Time:\t{times[i]:.4f}s')
            print('=======================')
        avg_time = times.sum() / data_size
        print('=======[Summary]=======')
        print(f'Data Size:\t{data_size}')
        print(f'Avg Pred Len:\t{pred_lens.mean():.4f}')
        print(f'Avg Opt Len:\t{opt_lens.mean():.4f}')
        print(f'Avg Opt Gap:\t{opt_gaps.mean():.4%}')
        print(f'Avg Time:\t{avg_time:.4f}s')
        print('=======================')
        sys.exit(0)

    for data_dir, data_size, batch_size, n_rollout in zip(args.data_dirs, args.data_sizes, args.batch_sizes, args.n_rollouts):
        dataset = Dataset(data_dir, data_size, args.problem, args.baseline)
        data_size = len(dataset)
        data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=args.threads)
        pred_lens, opt_lens, opt_gaps, times = tester.test(data_loader, n_rollout)
        avg_time = times.sum() / data_size
        peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024
        print('=======[Summary]=======')
        print(f'Node Scale:\t{dataset.n}')
        print(f'Data Size:\t{data_size}')
        print(f'Avg Pred Len:\t{pred_lens.mean():.4f}')
        print(f'Avg Opt Len:\t{opt_lens.mean():.4f}')
        print(f'Avg Opt Gap:\t{opt_gaps.mean():.4%}')
        print(f'Avg Time:\t{avg_time:.4f}s')
        print(f'Peak Mem:\t{peak_mem:.4f}GB')
        print('=======================')


if __name__ == '__main__':
    main()
