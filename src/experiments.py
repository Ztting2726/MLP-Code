import argparse
import os
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .utils import set_global_seed
from .data_loader import load_movielens_1m, build_implicit_signals, load_synthetic_mallows
from .preference_fusion import build_individual_preferences, load_weight_mlp, WeightLearningMLP
from .ta_aggregator import ranked_pairs, ranked_pairs_topk
from .social_choice_baselines import borda_aggregate, copeland_aggregate, kemeny_young_exact
from .evaluation import ndcg_at_k, kendall_distance, condorcet_efficiency, group_average_satisfaction


def sample_candidate_items(ratings: pd.DataFrame, max_items: int, seed: int) -> List[int]:
	# 选取最常被互动的item，限制规模以保证可计算性
	cnt = ratings.groupby('item_id').size().sort_values(ascending=False)
	items = cnt.head(max_items).index.tolist()
	# pad if needed
	return items


def build_true_orders_from_synthetic(true_rankings: np.ndarray) -> Dict[int, List[int]]:
	true_orders = {}
	for i in range(true_rankings.shape[0]):
		# true_rankings[i] 是 0..m-1，转为1..m 的item_id
		order = [int(x + 1) for x in true_rankings[i].tolist()]
		true_orders[i + 1] = order
	return true_orders


def run_experiment(dataset: str, seed: int, max_items: int = 50, committee_k: int = 1,
				  use_mlp: bool = False, mlp_model_path: Optional[str] = None,
				  mlp_hidden_dims: List[int] = [32, 16], device: str = 'cpu'):
	set_global_seed(seed)
	
	# 加载MLP模型（如果使用）
	mlp_model = None
	if use_mlp:
		if mlp_model_path is None:
			mlp_model_path = '.models/weight_mlp.pth'
		if os.path.exists(mlp_model_path):
			print(f'[*] Loading MLP model from {mlp_model_path}...')
			mlp_model = load_weight_mlp(mlp_model_path, hidden_dims=mlp_hidden_dims, device=device)
		else:
			print(f'[!] Warning: MLP model not found at {mlp_model_path}')
			print(f'[!] Falling back to rule-based method. Train MLP first with: python scripts/train_mlp_weights.py')
			use_mlp = False
	
	if dataset == 'movielens':
		print('[*] Loading MovieLens-1M ...')
		ratings = load_movielens_1m(cache_dir='.cache')
		implicit_df = build_implicit_signals(ratings)
		items = sample_candidate_items(ratings, max_items=max_items, seed=seed)
		# 构建偏好
		weight_method = "MLP" if use_mlp else "Rule-based"
		print(f'[*] Building preferences using {weight_method} weight allocation...')
		prefs = build_individual_preferences(
			ratings, implicit_df, items,
			use_mlp=use_mlp, mlp_model=mlp_model, device=device
		)
		# 无真实偏好序，只能基于显式评分构建近似true_order（高评分靠前）
		# 作为评估代理，不用于孔多塞效率（仅用于NDCG/Kendall）
		avg_r = ratings[ratings['item_id'].isin(items)].groupby('item_id')['rating'].mean()
		proxy_true = avg_r.sort_values(ascending=False).index.tolist()
		true_orders = {u: proxy_true for u in prefs.keys()}
	else:
		print('[*] Generating synthetic Mallows ...')
		ratings, implicit_df, true_rankings = load_synthetic_mallows(n_users=1000, m_items=max_items, phi=0.7, seed=seed)
		items = list(range(1, max_items + 1))
		weight_method = "MLP" if use_mlp else "Rule-based"
		print(f'[*] Building preferences using {weight_method} weight allocation...')
		prefs = build_individual_preferences(
			ratings, implicit_df, items,
			use_mlp=use_mlp, mlp_model=mlp_model, device=device
		)
		true_orders = build_true_orders_from_synthetic(true_rankings)

	# 评估个人偏好构建（对每个用户NDCG/Kendall）
	ndcgs = []
	kends = []
	for u, order in prefs.items():
		ndcgs.append(ndcg_at_k(order, true_orders[u], k=10))
		kends.append(kendall_distance(order, true_orders[u]))
	print(f"[Accuracy] NDCG@10={np.mean(ndcgs):.3f}±{np.std(ndcgs):.3f}, Kendall={np.mean(kends):.3f}±{np.std(kends):.3f}")

	# 聚合：Hybrid-TA (Ranked Pairs)
	soc_order_ta = ranked_pairs(items, prefs)
	committee_ta = soc_order_ta[:committee_k]
	winner_ta = committee_ta[0]
	ce_ta = condorcet_efficiency(winner_ta, prefs, items)
	gs_ta = group_average_satisfaction(committee_ta, true_orders)
	print(f"[Hybrid-TA] AvgSatisfaction={gs_ta:.3f}, CondorcetEff={ce_ta:.3f}")

	# 基线：Borda, Copeland
	soc_order_borda = borda_aggregate(items, prefs)
	winner_borda = soc_order_borda[0]
	gs_borda = group_average_satisfaction([winner_borda], true_orders)
	ce_borda = condorcet_efficiency(winner_borda, prefs, items)
	print(f"[Borda] AvgSatisfaction={gs_borda:.3f}, CondorcetEff={ce_borda:.3f}")

	soc_order_cop = copeland_aggregate(items, prefs)
	winner_cop = soc_order_cop[0]
	gs_cop = group_average_satisfaction([winner_cop], true_orders)
	ce_cop = condorcet_efficiency(winner_cop, prefs, items)
	print(f"[Copeland] AvgSatisfaction={gs_cop:.3f}, CondorcetEff={ce_cop:.3f}")

	# Kemeny-Young（小规模）
	if len(items) <= 12:
		soc_order_kem = kemeny_young_exact(items, prefs)
		winner_kem = soc_order_kem[0]
		gs_kem = group_average_satisfaction([winner_kem], true_orders)
		ce_kem = condorcet_efficiency(winner_kem, prefs, items)
		print(f"[Kemeny] AvgSatisfaction={gs_kem:.3f}, CondorcetEff={ce_kem:.3f}")
	else:
		print('[Kemeny] skipped (candidate size too large).')


def main():
	parser = argparse.ArgumentParser(description='Run preference aggregation experiments')
	parser.add_argument('--dataset', type=str, choices=['movielens', 'synthetic'], default='synthetic',
					   help='Dataset to use')
	parser.add_argument('--seed', type=int, default=42, help='Random seed')
	parser.add_argument('--max_items', type=int, default=50, help='Maximum number of candidate items')
	parser.add_argument('--k', type=int, default=1, help='Committee size')
	parser.add_argument('--use_mlp', action='store_true', help='Use MLP for weight learning')
	parser.add_argument('--mlp_model_path', type=str, default=None,
					 help='Path to MLP model file (default: .models/weight_mlp.pth)')
	parser.add_argument('--mlp_hidden_dims', type=int, nargs='+', default=[32, 16],
					 help='MLP hidden layer dimensions (must match training)')
	parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
					 help='Device for MLP inference')
	args = parser.parse_args()
	
	run_experiment(
		dataset=args.dataset,
		seed=args.seed,
		max_items=args.max_items,
		committee_k=args.k,
		use_mlp=args.use_mlp,
		mlp_model_path=args.mlp_model_path,
		mlp_hidden_dims=args.mlp_hidden_dims,
		device=args.device
	)


if __name__ == '__main__':
	main()
