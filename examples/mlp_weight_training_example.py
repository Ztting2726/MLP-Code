"""MLP权重学习示例

展示如何使用MLP模型学习动态权重分配。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_synthetic_mallows
from src.preference_fusion import train_weight_mlp, load_weight_mlp, build_individual_preferences
from src.experiments import build_true_orders_from_synthetic
from src.utils import set_global_seed


def main():
	# 设置随机种子
	set_global_seed(42)
	
	# 1. 加载合成数据集（有真实偏好序）
	print("=" * 60)
	print("Step 1: Loading synthetic dataset with true preferences")
	print("=" * 60)
	ratings, implicit_df, true_rankings = load_synthetic_mallows(
		n_users=1000, 
		m_items=50, 
		phi=0.7, 
		seed=42
	)
	items = list(range(1, 51))
	true_orders = build_true_orders_from_synthetic(true_rankings)
	
	print(f"Users: {len(set(ratings['user_id']))}")
	print(f"Items: {len(items)}")
	print(f"Ratings: {len(ratings)}")
	
	# 2. 训练MLP模型
	print("\n" + "=" * 60)
	print("Step 2: Training MLP model to learn optimal weights")
	print("=" * 60)
	model_save_path = ".models/weight_mlp.pth"
	
	mlp_model = train_weight_mlp(
		ratings=ratings,
		implicit_df=implicit_df,
		true_orders=true_orders,
		candidate_items=items,
		model_save_path=model_save_path,
		hidden_dims=[32, 16],
		learning_rate=0.001,
		batch_size=32,
		epochs=50,
		device='cpu'
	)
	
	# 3. 使用训练好的MLP模型构建偏好
	print("\n" + "=" * 60)
	print("Step 3: Building preferences using trained MLP model")
	print("=" * 60)
	
	prefs_mlp = build_individual_preferences(
		ratings=ratings,
		implicit_df=implicit_df,
		candidate_items=items,
		use_mlp=True,
		mlp_model=mlp_model,
		device='cpu'
	)
	
	print(f"Built preferences for {len(prefs_mlp)} users using MLP")
	
	# 4. 对比：使用基于规则的方法
	print("\n" + "=" * 60)
	print("Step 4: Building preferences using rule-based method")
	print("=" * 60)
	
	prefs_rule = build_individual_preferences(
		ratings=ratings,
		implicit_df=implicit_df,
		candidate_items=items,
		use_mlp=False,  # 使用基于规则的方法
		alpha_quality=0.4,
		alpha_temporal=0.3,
		alpha_trust=0.3
	)
	
	print(f"Built preferences for {len(prefs_rule)} users using rule-based method")
	
	# 5. 评估两种方法
	print("\n" + "=" * 60)
	print("Step 5: Evaluating both methods")
	print("=" * 60)
	
	from src.evaluation import ndcg_at_k, kendall_distance
	
	ndcgs_mlp = []
	ndcgs_rule = []
	kends_mlp = []
	kends_rule = []
	
	for u in prefs_mlp.keys():
		if u in true_orders:
			ndcgs_mlp.append(ndcg_at_k(prefs_mlp[u], true_orders[u], k=10))
			ndcgs_rule.append(ndcg_at_k(prefs_rule[u], true_orders[u], k=10))
			kends_mlp.append(kendall_distance(prefs_mlp[u], true_orders[u]))
			kends_rule.append(kendall_distance(prefs_rule[u], true_orders[u]))
	
	import numpy as np
	print(f"\nMLP Method:")
	print(f"  NDCG@10: {np.mean(ndcgs_mlp):.4f} ± {np.std(ndcgs_mlp):.4f}")
	print(f"  Kendall: {np.mean(kends_mlp):.4f} ± {np.std(kends_mlp):.4f}")
	
	print(f"\nRule-based Method:")
	print(f"  NDCG@10: {np.mean(ndcgs_rule):.4f} ± {np.std(ndcgs_rule):.4f}")
	print(f"  Kendall: {np.mean(kends_rule):.4f} ± {np.std(kends_rule):.4f}")
	
	print("\n" + "=" * 60)
	print("Example completed!")
	print("=" * 60)


if __name__ == '__main__':
	main()

