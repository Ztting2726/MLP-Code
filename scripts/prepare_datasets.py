import sys
import os
import json
import argparse
import numpy as np
import pandas as pd

# 允许以脚本形式运行src包
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import ensure_dir, set_global_seed
from src.data_loader import load_movielens_1m, build_implicit_signals, load_synthetic_mallows


def _sample_candidate_items_by_interactions(ratings: pd.DataFrame, max_items: int) -> list:
	counts = ratings.groupby('item_id').size().sort_values(ascending=False)
	items = counts.head(max_items).index.tolist()
	return items


def _filter_to_items(df: pd.DataFrame, item_col: str, items: list) -> pd.DataFrame:
	return df[df[item_col].isin(items)].copy()


def _write_csv(df: pd.DataFrame, path: str) -> None:
	ensure_dir(os.path.dirname(path))
	df.to_csv(path, index=False)


def _write_list(lines: list, path: str) -> None:
	ensure_dir(os.path.dirname(path))
	with open(path, 'w', encoding='utf-8') as f:
		for x in lines:
			f.write(f"{x}\n")


def _write_json(obj: dict, path: str) -> None:
	ensure_dir(os.path.dirname(path))
	with open(path, 'w', encoding='utf-8') as f:
		json.dump(obj, f, ensure_ascii=False, indent=2)


def _dataset_stats(ratings: pd.DataFrame, implicit_df: pd.DataFrame) -> dict:
	n_users = int(pd.unique(ratings['user_id']).shape[0]) if not ratings.empty else int(pd.unique(implicit_df['user_id']).shape[0])
	items_from_r = set(pd.unique(ratings['item_id'])) if 'item_id' in ratings else set()
	items_from_h = set(pd.unique(implicit_df['item_id'])) if 'item_id' in implicit_df else set()
	items_all = sorted(items_from_r.union(items_from_h))
	n_items = int(len(items_all))
	n_exp = int(ratings.shape[0])
	n_imp = int(implicit_df.shape[0])
	# 稀疏度（按显式矩阵估计）：1 - observed/(n_users*n_items)
	denom = max(1, n_users * n_items)
	sparsity = float(1.0 - (n_exp / denom))
	return {
		"num_users": n_users,
		"num_items": n_items,
		"num_explicit": n_exp,
		"num_implicit": n_imp,
		"sparsity_explicit": round(sparsity, 6)
	}


def prepare_movielens(output_dir: str, max_items: int, seed: int) -> None:
	set_global_seed(seed)
	print('[*] Loading MovieLens-1M and building implicit signals ...')
	ratings = load_movielens_1m(cache_dir='.cache')
	candidate_items = _sample_candidate_items_by_interactions(ratings, max_items=max_items)
	implicit_df = build_implicit_signals(ratings)
	# 约束到候选集
	ratings_f = _filter_to_items(ratings, 'item_id', candidate_items)
	implicit_f = _filter_to_items(implicit_df, 'item_id', candidate_items)
	# 写文件
	out_root = os.path.join(output_dir, f"movielens_m{max_items}_seed{seed}")
	print(f"[*] Writing MovieLens subset to {out_root} ...")
	_write_csv(ratings_f, os.path.join(out_root, 'ratings.csv'))
	_write_csv(implicit_f, os.path.join(out_root, 'implicit.csv'))
	_write_list(candidate_items, os.path.join(out_root, 'items.txt'))
	stats = _dataset_stats(ratings_f, implicit_f)
	_write_json(stats, os.path.join(out_root, 'stats.json'))
	print('[+] MovieLens prepared:', stats)


def prepare_synthetic(output_dir: str, n_users: int, m_items: int, phi: float, seed: int) -> None:
	set_global_seed(seed)
	print('[*] Generating synthetic dataset via Mallows ...')
	ratings, implicit_df, true_rankings = load_synthetic_mallows(n_users=n_users, m_items=m_items, phi=phi, seed=seed)
	items = list(range(1, m_items + 1))
	# 写文件
	out_root = os.path.join(output_dir, f"synthetic_n{n_users}_m{m_items}_phi{phi}_seed{seed}")
	print(f"[*] Writing Synthetic dataset to {out_root} ...")
	_write_csv(ratings, os.path.join(out_root, 'ratings.csv'))
	_write_csv(implicit_df, os.path.join(out_root, 'implicit.csv'))
	_write_list(items, os.path.join(out_root, 'items.txt'))
	# true rankings 保存为 .npy 与 .csv（行：user，列：位置，值：item_id 1..m）
	ensure_dir(out_root)
	np.save(os.path.join(out_root, 'true_rankings.npy'), true_rankings + 1)
	true_df = pd.DataFrame(true_rankings + 1)
	_write_csv(true_df, os.path.join(out_root, 'true_rankings.csv'))
	stats = _dataset_stats(ratings, implicit_df)
	_write_json(stats, os.path.join(out_root, 'stats.json'))
	print('[+] Synthetic prepared:', stats)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--output_dir', type=str, default='data', help='输出根目录')
	parser.add_argument('--seed', type=int, default=42)
	# MovieLens
	parser.add_argument('--prepare_movielens', action='store_true')
	parser.add_argument('--max_items', type=int, default=50)
	# Synthetic
	parser.add_argument('--prepare_synthetic', action='store_true')
	parser.add_argument('--n_users', type=int, default=1000)
	parser.add_argument('--m_items', type=int, default=50)
	parser.add_argument('--phi', type=float, default=0.7)
	args = parser.parse_args()

	if not args.prepare_movielens and not args.prepare_synthetic:
		print('No dataset selected. Use --prepare_movielens and/or --prepare_synthetic')
		return

	if args.prepare_movielens:
		prepare_movielens(output_dir=args.output_dir, max_items=args.max_items, seed=args.seed)

	if args.prepare_synthetic:
		prepare_synthetic(output_dir=args.output_dir, n_users=args.n_users, m_items=args.m_items, phi=args.phi, seed=args.seed)


if __name__ == '__main__':
	main()


