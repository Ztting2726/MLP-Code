"""训练MLP权重学习模型

在合成数据集上训练MLP模型，学习最优的动态权重分配策略。
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_synthetic_mallows
from src.preference_fusion import train_weight_mlp
from src.experiments import build_true_orders_from_synthetic
from src.utils import set_global_seed, ensure_dir


def main():
	parser = argparse.ArgumentParser(description='Train MLP model for dynamic weight learning')
	parser.add_argument('--n_users', type=int, default=1000, help='Number of users in synthetic dataset')
	parser.add_argument('--m_items', type=int, default=50, help='Number of items')
	parser.add_argument('--phi', type=float, default=0.7, help='Mallows consistency parameter')
	parser.add_argument('--seed', type=int, default=42, help='Random seed')
	parser.add_argument('--hidden_dims', type=int, nargs='+', default=[32, 16], help='MLP hidden layer dimensions')
	parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
	parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
	parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
	parser.add_argument('--model_save_path', type=str, default='.models/weight_mlp.pth', help='Path to save model')
	parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to use')
	
	args = parser.parse_args()
	
	# 设置随机种子
	set_global_seed(args.seed)
	
	# 确保模型目录存在
	ensure_dir(os.path.dirname(args.model_save_path) if os.path.dirname(args.model_save_path) else '.')
	
	print("=" * 70)
	print("MLP Weight Learning Model Training")
	print("=" * 70)
	print(f"Dataset: Synthetic Mallows")
	print(f"  Users: {args.n_users}")
	print(f"  Items: {args.m_items}")
	print(f"  Phi (consistency): {args.phi}")
	print(f"  Seed: {args.seed}")
	print(f"\nModel Configuration:")
	print(f"  Hidden dims: {args.hidden_dims}")
	print(f"  Learning rate: {args.learning_rate}")
	print(f"  Batch size: {args.batch_size}")
	print(f"  Epochs: {args.epochs}")
	print(f"  Device: {args.device}")
	print(f"  Save path: {args.model_save_path}")
	print("=" * 70)
	
	# 1. 加载合成数据集（有真实偏好序）
	print("\n[1/3] Loading synthetic dataset with true preferences...")
	ratings, implicit_df, true_rankings = load_synthetic_mallows(
		n_users=args.n_users,
		m_items=args.m_items,
		phi=args.phi,
		seed=args.seed
	)
	items = list(range(1, args.m_items + 1))
	true_orders = build_true_orders_from_synthetic(true_rankings)
	
	print(f"  ✓ Loaded {len(set(ratings['user_id']))} users, {len(items)} items")
	print(f"  ✓ {len(ratings)} explicit ratings, {len(implicit_df)} implicit signals")
	
	# 2. 训练MLP模型
	print(f"\n[2/3] Training MLP model...")
	mlp_model = train_weight_mlp(
		ratings=ratings,
		implicit_df=implicit_df,
		true_orders=true_orders,
		candidate_items=items,
		model_save_path=args.model_save_path,
		hidden_dims=args.hidden_dims,
		learning_rate=args.learning_rate,
		batch_size=args.batch_size,
		epochs=args.epochs,
		device=args.device
	)
	
	# 3. 验证模型
	print(f"\n[3/3] Model training completed!")
	print(f"  ✓ Model saved to: {args.model_save_path}")
	print(f"  ✓ Model can now be used with use_mlp=True in build_individual_preferences()")
	
	print("\n" + "=" * 70)
	print("Training completed successfully!")
	print("=" * 70)
	print("\nUsage example:")
	print(f"  from src.preference_fusion import load_weight_mlp, build_individual_preferences")
	print(f"  mlp_model = load_weight_mlp('{args.model_save_path}')")
	print(f"  prefs = build_individual_preferences(ratings, implicit_df, items, use_mlp=True, mlp_model=mlp_model)")


if __name__ == '__main__':
	main()

