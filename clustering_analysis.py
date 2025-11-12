"""
Clustering Analysis
Performs K-Means clustering with evaluation and visualization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'


def get_cluster_colors(n_clusters):
    """Get consistent color scheme for clusters."""
    if n_clusters == 2:
        return ['#FF6B6B', '#4ECDC4']  # Coral red and teal
    elif n_clusters == 3:
        return ['#FF6B6B', '#4ECDC4', '#95E1D3']  # Red, teal, mint
    else:
        return plt.cm.tab10(np.linspace(0, 1, n_clusters))


def load_and_explore_data(filepath):
    """Load dataset and perform initial exploration."""
    df = pd.read_csv(filepath)

    print("\n" + "="*80)
    print("DATASET SUMMARY")
    print("="*80)
    print(f"Shape: {df.shape[0]} samples, {df.shape[1]-1} features")
    print(f"Missing values: {df.isnull().sum().sum()}")

    kit_ids = df['kit_id_anonymized']
    X = df.drop('kit_id_anonymized', axis=1)

    # Identify feature types
    binary_features = [col for col in X.columns
                      if len(X[col].unique()) == 2 and set(X[col].unique()).issubset({0, 1})]
    continuous_features = [col for col in X.columns if col not in binary_features]

    print(f"\nFeature breakdown:")
    print(f"  Continuous: {len(continuous_features)}")
    print(f"  Binary: {len(binary_features)}")

    return X, kit_ids, continuous_features, binary_features


def evaluate_optimal_k(X, k_range=range(2, 11)):
    """Evaluate different k values using multiple metrics."""
    print("\n" + "="*80)
    print("EVALUATING OPTIMAL K")
    print("="*80)

    metrics = {
        'wcss': [],
        'silhouette': [],
        'davies_bouldin': [],
        'calinski_harabasz': []
    }

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)

        metrics['wcss'].append(kmeans.inertia_)
        metrics['silhouette'].append(silhouette_score(X, labels))
        metrics['davies_bouldin'].append(davies_bouldin_score(X, labels))
        metrics['calinski_harabasz'].append(calinski_harabasz_score(X, labels))

    # Determine optimal k
    optimal_k_sil = k_range[np.argmax(metrics['silhouette'])]
    optimal_k_db = k_range[np.argmin(metrics['davies_bouldin'])]
    optimal_k_ch = k_range[np.argmax(metrics['calinski_harabasz'])]

    # Consensus vote
    votes = [optimal_k_sil, optimal_k_db, optimal_k_ch]
    consensus_k = Counter(votes).most_common(1)[0][0]

    print(f"\nSilhouette optimal: k={optimal_k_sil}")
    print(f"Davies-Bouldin optimal: k={optimal_k_db}")
    print(f"Calinski-Harabasz optimal: k={optimal_k_ch}")
    print(f"\nConsensus: k={consensus_k}")

    return metrics, k_range, consensus_k


def perform_clustering(X, optimal_k):
    """Execute K-Means clustering with optimal k."""
    print("\n" + "="*80)
    print(f"CLUSTERING WITH K={optimal_k}")
    print("="*80)

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X)

    print(f"\nK-Means metrics:")
    print(f"  Silhouette: {silhouette_score(X, labels):.4f}")
    print(f"  Davies-Bouldin: {davies_bouldin_score(X, labels):.4f}")
    print(f"  Calinski-Harabasz: {calinski_harabasz_score(X, labels):.2f}")

    print(f"\nCluster distribution:")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster, count in zip(unique, counts):
        print(f"  Cluster {cluster}: {count} ({count/len(labels)*100:.1f}%)")

    return labels, kmeans


def analyze_features(X, labels, continuous_features, optimal_k):
    """Identify most discriminative features."""
    feature_importance = {}

    for feat in continuous_features:
        cluster_means = [X[feat][labels == i].mean() for i in range(optimal_k)]
        importance = max(cluster_means) - min(cluster_means)
        feature_importance[feat] = importance

    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

    print("\n" + "="*80)
    print("TOP DISCRIMINATIVE FEATURES")
    print("="*80)
    for i, (feat, importance) in enumerate(top_features[:10], 1):
        cluster_vals = [X[feat][labels == c].mean() for c in range(optimal_k)]
        vals_str = ', '.join([f"C{c}={v:.2f}" for c, v in enumerate(cluster_vals)])
        print(f"{i:2d}. {feat}: {vals_str}")

    return feature_importance, top_features


def create_metric_plots(metrics, k_range, optimal_k):
    """Generate evaluation metric plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Elbow plot
    axes[0, 0].plot(k_range, metrics['wcss'], 'bo-', linewidth=2, markersize=8)
    axes[0, 0].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7)
    axes[0, 0].set_xlabel('Number of Clusters (k)')
    axes[0, 0].set_ylabel('WCSS')
    axes[0, 0].set_title('Elbow Method')
    axes[0, 0].grid(alpha=0.3)

    # Silhouette
    axes[0, 1].plot(k_range, metrics['silhouette'], 'go-', linewidth=2, markersize=8)
    axes[0, 1].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7)
    axes[0, 1].set_xlabel('Number of Clusters (k)')
    axes[0, 1].set_ylabel('Silhouette Score')
    axes[0, 1].set_title('Silhouette Analysis')
    axes[0, 1].grid(alpha=0.3)

    # Davies-Bouldin
    axes[1, 0].plot(k_range, metrics['davies_bouldin'], 'ro-', linewidth=2, markersize=8)
    axes[1, 0].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7)
    axes[1, 0].set_xlabel('Number of Clusters (k)')
    axes[1, 0].set_ylabel('Davies-Bouldin Index')
    axes[1, 0].set_title('Davies-Bouldin Index')
    axes[1, 0].grid(alpha=0.3)

    # Calinski-Harabasz
    axes[1, 1].plot(k_range, metrics['calinski_harabasz'], 'mo-', linewidth=2, markersize=8)
    axes[1, 1].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7)
    axes[1, 1].set_xlabel('Number of Clusters (k)')
    axes[1, 1].set_ylabel('Calinski-Harabasz Score')
    axes[1, 1].set_title('Calinski-Harabasz Index')
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('clustering_metrics.png', dpi=300, bbox_inches='tight')
    print("\nSaved: clustering_metrics.png")
    plt.close()


def create_projection_plots(X, labels, optimal_k):
    """Generate PCA and t-SNE projections."""
    fig = plt.figure(figsize=(18, 6))
    colors = get_cluster_colors(optimal_k)

    # 2D PCA
    ax1 = plt.subplot(1, 3, 1)
    pca_2d = PCA(n_components=2, random_state=42)
    X_pca = pca_2d.fit_transform(X)

    for cluster in range(optimal_k):
        mask = labels == cluster
        ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=[colors[cluster]], label=f'Cluster {cluster}',
                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5)

    ax1.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)')
    ax1.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)')
    ax1.set_title('PCA Projection')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 3D PCA
    ax2 = plt.subplot(1, 3, 2, projection='3d')
    pca_3d = PCA(n_components=3, random_state=42)
    X_pca_3d = pca_3d.fit_transform(X)

    for cluster in range(optimal_k):
        mask = labels == cluster
        ax2.scatter(X_pca_3d[mask, 0], X_pca_3d[mask, 1], X_pca_3d[mask, 2],
                   c=[colors[cluster]], label=f'Cluster {cluster}',
                   alpha=0.6, s=30, edgecolors='black', linewidth=0.3)

    ax2.set_xlabel(f'PC1 ({pca_3d.explained_variance_ratio_[0]*100:.1f}%)')
    ax2.set_ylabel(f'PC2 ({pca_3d.explained_variance_ratio_[1]*100:.1f}%)')
    ax2.set_zlabel(f'PC3 ({pca_3d.explained_variance_ratio_[2]*100:.1f}%)')
    ax2.set_title('3D PCA Projection')
    ax2.legend()
    ax2.view_init(elev=20, azim=45)

    # t-SNE
    ax3 = plt.subplot(1, 3, 3)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    X_tsne = tsne.fit_transform(X)

    for cluster in range(optimal_k):
        mask = labels == cluster
        ax3.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=[colors[cluster]], label=f'Cluster {cluster}',
                   alpha=0.6, s=50, edgecolors='black', linewidth=0.5)

    ax3.set_xlabel('t-SNE 1')
    ax3.set_ylabel('t-SNE 2')
    ax3.set_title('t-SNE Projection')
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('clustering_projections.png', dpi=300, bbox_inches='tight')
    print("Saved: clustering_projections.png")
    plt.close()


def create_feature_analysis(X, labels, top_features, optimal_k):
    """Visualize feature distributions and importance."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    colors = get_cluster_colors(optimal_k)

    # Top discriminative features bar chart
    ax1 = axes[0, 0]
    top_15 = [f[0] for f in top_features[:15]]
    top_15_vals = [f[1] for f in top_features[:15]]

    bars = ax1.barh(range(len(top_15)), top_15_vals,
                    color=plt.cm.viridis(np.linspace(0.2, 0.8, len(top_15))),
                    edgecolor='black', linewidth=0.5)
    ax1.set_yticks(range(len(top_15)))
    ax1.set_yticklabels(top_15)
    ax1.set_xlabel('Discriminative Power')
    ax1.set_title('Top 15 Discriminative Features')
    ax1.grid(axis='x', alpha=0.3)

    # Cluster size distribution
    ax2 = axes[0, 1]
    cluster_sizes = [np.sum(labels == i) for i in range(optimal_k)]
    bars = ax2.bar(range(optimal_k), cluster_sizes, color=colors,
                   edgecolor='black', linewidth=2, alpha=0.8)

    for i, (bar, size) in enumerate(zip(bars, cluster_sizes)):
        height = bar.get_height()
        pct = size / len(labels) * 100
        ax2.text(bar.get_x() + bar.get_width()/2., height/2,
                f'{size}\n({pct:.1f}%)',
                ha='center', va='center', fontweight='bold', fontsize=11)

    ax2.set_xticks(range(optimal_k))
    ax2.set_xticklabels([f'Cluster {i}' for i in range(optimal_k)])
    ax2.set_ylabel('Number of Samples')
    ax2.set_title('Cluster Distribution')
    ax2.grid(axis='y', alpha=0.3)

    # Feature comparison for top 5
    ax3 = axes[1, 0]
    top_5 = [f[0] for f in top_features[:5]]
    x_pos = np.arange(len(top_5))
    width = 0.8 / optimal_k

    for i in range(optimal_k):
        cluster_means = [X[feat][labels == i].mean() for feat in top_5]
        ax3.barh(x_pos + i*width, cluster_means, width,
                label=f'Cluster {i}', color=colors[i],
                alpha=0.8, edgecolor='black', linewidth=0.5)

    ax3.set_yticks(x_pos + width * (optimal_k-1) / 2)
    ax3.set_yticklabels(top_5)
    ax3.set_xlabel('Mean Value')
    ax3.set_title('Top 5 Features: Cluster Comparison')
    ax3.legend()
    ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)

    # Box plots for top 3 features
    ax4 = axes[1, 1]
    top_3 = [f[0] for f in top_features[:3]]

    data_to_plot = []
    positions = []
    box_colors = []
    pos = 0

    for feat_idx, feat in enumerate(top_3):
        for cluster in range(optimal_k):
            data_to_plot.append(X[feat][labels == cluster])
            positions.append(pos)
            box_colors.append(colors[cluster])
            pos += 1
        pos += 0.5

    bp = ax4.boxplot(data_to_plot, positions=positions, widths=0.6,
                     patch_artist=True, showfliers=False)

    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor('black')

    for median in bp['medians']:
        median.set(linewidth=2, color='darkred')

    ax4.set_xticks([i + (optimal_k-1)/2 for i in range(0, len(positions), optimal_k)])
    ax4.set_xticklabels(top_3, rotation=15)
    ax4.set_ylabel('Value')
    ax4.set_title('Feature Distributions: Top 3')
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('feature_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved: feature_analysis.png")
    plt.close()


def create_summary_dashboard(X, labels, metrics, k_range, optimal_k, top_features):
    """Generate comprehensive summary visualization."""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    colors = get_cluster_colors(optimal_k)

    # Main PCA plot
    ax_main = fig.add_subplot(gs[0:2, 0:2])
    pca_2d = PCA(n_components=2, random_state=42)
    X_pca = pca_2d.fit_transform(X)

    for cluster in range(optimal_k):
        mask = labels == cluster
        ax_main.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=[colors[cluster]], label=f'Cluster {cluster}',
                       alpha=0.5, s=100, edgecolors='black', linewidth=0.8)

    ax_main.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    ax_main.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    ax_main.set_title('K-Means Clustering Results', fontsize=14, fontweight='bold')
    ax_main.legend(fontsize=11)
    ax_main.grid(alpha=0.3)

    # Cluster distribution pie
    ax_pie = fig.add_subplot(gs[0, 2])
    cluster_sizes = [np.sum(labels == i) for i in range(optimal_k)]
    wedges, texts, autotexts = ax_pie.pie(cluster_sizes,
                                           labels=[f'C{i}' for i in range(optimal_k)],
                                           colors=colors, autopct='%1.1f%%',
                                           startangle=90)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax_pie.set_title('Distribution')

    # Top features
    ax_features = fig.add_subplot(gs[1, 2])
    top_5 = [f[0] for f in top_features[:5]]
    top_5_vals = [f[1] for f in top_features[:5]]
    ax_features.barh(range(len(top_5)), top_5_vals,
                    color=plt.cm.viridis(np.linspace(0.3, 0.9, len(top_5))),
                    edgecolor='black', linewidth=1)
    ax_features.set_yticks(range(len(top_5)))
    ax_features.set_yticklabels(top_5, fontsize=9)
    ax_features.set_xlabel('Importance')
    ax_features.set_title('Top Features')
    ax_features.grid(axis='x', alpha=0.3)

    # Metrics table
    ax_table = fig.add_subplot(gs[2, :])
    ax_table.axis('tight')
    ax_table.axis('off')

    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    ch = calinski_harabasz_score(X, labels)

    table_data = [
        ['Metric', 'Value', 'Interpretation'],
        ['Silhouette Score', f'{sil:.4f}', 'Cluster separation (higher better)'],
        ['Davies-Bouldin', f'{db:.4f}', 'Cluster compactness (lower better)'],
        ['Calinski-Harabasz', f'{ch:.2f}', 'Variance ratio (higher better)'],
        ['Total Samples', f'{len(labels)}', ''],
        ['Optimal K', f'{optimal_k}', 'Based on consensus voting']
    ]

    table = ax_table.table(cellText=table_data, cellLoc='left', loc='center',
                          colWidths=[0.25, 0.25, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)

    for i in range(3):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold', color='white')

    for i in range(1, len(table_data)):
        for j in range(3):
            table[(i, j)].set_facecolor('#F0F0F0' if i % 2 == 0 else 'white')

    plt.suptitle('Clustering Analysis Summary', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig('clustering_summary.png', dpi=300, bbox_inches='tight')
    print("Saved: clustering_summary.png")
    plt.close()


def main():
    """Main execution pipeline."""
    filepath = '05_hybrid_payload_MIBFC_obfuscated_df.csv'

    # Load and explore
    X, kit_ids, continuous_features, binary_features = load_and_explore_data(filepath)

    # Determine optimal k
    metrics, k_range, optimal_k = evaluate_optimal_k(X)

    # Perform clustering
    labels, kmeans = perform_clustering(X, optimal_k)

    # Analyze features
    feature_importance, top_features = analyze_features(X, labels, continuous_features, optimal_k)

    # Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    create_metric_plots(metrics, k_range, optimal_k)
    create_projection_plots(X, labels, optimal_k)
    create_feature_analysis(X, labels, top_features, optimal_k)
    create_summary_dashboard(X, labels, metrics, k_range, optimal_k, top_features)

    # Save results
    results_df = pd.DataFrame({
        'kit_id_anonymized': kit_ids,
        'cluster': labels
    })
    results_df.to_csv('clustering_results.csv', index=False)
    print("Saved: clustering_results.csv")

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
