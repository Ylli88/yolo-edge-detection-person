import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 10

def load_data(csv_path):
    """Load the training comparison CSV file."""
    df = pd.read_csv(csv_path)
    # Remove the TOTAL row if exists
    df = df[df['Model'] != 'TOTAL'].copy()
    return df

def plot_map50_comparison(df, output_dir):
    """Create bar chart comparing mAP50 across all models."""
    plt.figure(figsize=(16, 8))
    
    # Sort by mAP50 for better visualization
    df_sorted = df.sort_values('mAP50', ascending=False)
    
    colors = ['#2ecc71' if val >= 0.97 else '#3498db' if val >= 0.96 else '#f39c12' 
              for val in df_sorted['mAP50']]
    
    bars = plt.bar(range(len(df_sorted)), df_sorted['mAP50'], color=colors, alpha=0.8, edgecolor='black')
    
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.ylabel('mAP50', fontsize=12, fontweight='bold')
    plt.title('Model Performance Comparison - mAP50', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(range(len(df_sorted)), df_sorted['Model'], rotation=45, ha='right')
    plt.ylim([0.93, 0.98])
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on top of bars
    for i, (bar, val) in enumerate(zip(bars, df_sorted['mAP50'])):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'map50_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved mAP50 comparison chart")

def plot_map50_95_comparison(df, output_dir):
    """Create bar chart comparing mAP50-95 across all models."""
    plt.figure(figsize=(16, 8))
    
    # Sort by mAP50-95 for better visualization
    df_sorted = df.sort_values('mAP50-95', ascending=False)
    
    colors = ['#e74c3c' if val >= 0.70 else '#e67e22' if val >= 0.68 else '#3498db' 
              for val in df_sorted['mAP50-95']]
    
    bars = plt.bar(range(len(df_sorted)), df_sorted['mAP50-95'], color=colors, alpha=0.8, edgecolor='black')
    
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.ylabel('mAP50-95', fontsize=12, fontweight='bold')
    plt.title('Model Performance Comparison - mAP50-95', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(range(len(df_sorted)), df_sorted['Model'], rotation=45, ha='right')
    plt.ylim([0.63, 0.71])
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on top of bars
    for i, (bar, val) in enumerate(zip(bars, df_sorted['mAP50-95'])):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'map50_95_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved mAP50-95 comparison chart")

def plot_combined_comparison(df, output_dir):
    """Create side-by-side comparison of mAP50 and mAP50-95."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Sort by mAP50-95 (more discriminative metric)
    df_sorted = df.sort_values('mAP50-95', ascending=False)
    
    x = range(len(df_sorted))
    width = 0.35
    
    # mAP50 subplot
    bars1 = ax1.bar(x, df_sorted['mAP50'], color='#3498db', alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax1.set_ylabel('mAP50', fontsize=12, fontweight='bold')
    ax1.set_title('mAP50 Scores', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_sorted['Model'], rotation=45, ha='right')
    ax1.set_ylim([0.93, 0.98])
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=7)
    
    # mAP50-95 subplot
    bars2 = ax2.bar(x, df_sorted['mAP50-95'], color='#e74c3c', alpha=0.8, edgecolor='black')
    ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax2.set_ylabel('mAP50-95', fontsize=12, fontweight='bold')
    ax2.set_title('mAP50-95 Scores', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_sorted['Model'], rotation=45, ha='right')
    ax2.set_ylim([0.63, 0.71])
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=7)
    
    fig.suptitle('Model Performance Comparison - Both Metrics', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_dir / 'combined_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved combined comparison chart")

def plot_grouped_bar_chart(df, output_dir):
    """Create grouped bar chart with both metrics side by side."""
    fig, ax = plt.subplots(figsize=(18, 8))
    
    # Sort by mAP50-95
    df_sorted = df.sort_values('mAP50-95', ascending=False)
    
    x = np.arange(len(df_sorted))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, df_sorted['mAP50'], width, label='mAP50', 
                   color='#3498db', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, df_sorted['mAP50-95'], width, label='mAP50-95', 
                   color='#e74c3c', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison - mAP50 vs mAP50-95', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted['Model'], rotation=45, ha='right')
    ax.legend(fontsize=12, loc='lower right')
    ax.set_ylim([0.60, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7, rotation=0)
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7, rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'grouped_bar_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved grouped bar chart")

def plot_scatter_comparison(df, output_dir):
    """Create scatter plot showing relationship between mAP50 and mAP50-95."""
    plt.figure(figsize=(12, 10))
    
    # Create color categories based on model type
    colors = []
    for model in df['Model']:
        if 'rgb_enh' in model:
            colors.append('#e74c3c')  # red
        elif 'gray_enh' in model:
            colors.append('#9b59b6')  # purple
        elif 'rgb' in model:
            colors.append('#3498db')  # blue
        elif 'gray' in model:
            colors.append('#2ecc71')  # green
        else:
            colors.append('#95a5a6')  # gray
    
    plt.scatter(df['mAP50'], df['mAP50-95'], c=colors, s=200, alpha=0.6, edgecolors='black', linewidth=1.5)
    
    # Add labels for each point
    for i, model in enumerate(df['Model']):
        plt.annotate(model, (df['mAP50'].iloc[i], df['mAP50-95'].iloc[i]),
                    xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.7)
    
    plt.xlabel('mAP50', fontsize=12, fontweight='bold')
    plt.ylabel('mAP50-95', fontsize=12, fontweight='bold')
    plt.title('Model Performance: mAP50 vs mAP50-95', fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='RGB Enhanced'),
        Patch(facecolor='#9b59b6', label='Gray Enhanced'),
        Patch(facecolor='#3498db', label='RGB'),
        Patch(facecolor='#2ecc71', label='Gray')
    ]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'scatter_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved scatter plot comparison")

def plot_top_models(df, output_dir, top_n=10):
    """Create comparison of top N models."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Top models by mAP50
    df_top_map50 = df.nlargest(top_n, 'mAP50')
    ax1 = axes[0]
    bars1 = ax1.barh(range(len(df_top_map50)), df_top_map50['mAP50'], color='#3498db', alpha=0.8, edgecolor='black')
    ax1.set_yticks(range(len(df_top_map50)))
    ax1.set_yticklabels(df_top_map50['Model'])
    ax1.set_xlabel('mAP50', fontsize=12, fontweight='bold')
    ax1.set_title(f'Top {top_n} Models by mAP50', fontsize=13, fontweight='bold')
    ax1.invert_yaxis()
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars1, df_top_map50['mAP50'])):
        ax1.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', ha='left', va='center', fontsize=9, fontweight='bold')
    
    # Top models by mAP50-95
    df_top_map50_95 = df.nlargest(top_n, 'mAP50-95')
    ax2 = axes[1]
    bars2 = ax2.barh(range(len(df_top_map50_95)), df_top_map50_95['mAP50-95'], color='#e74c3c', alpha=0.8, edgecolor='black')
    ax2.set_yticks(range(len(df_top_map50_95)))
    ax2.set_yticklabels(df_top_map50_95['Model'])
    ax2.set_xlabel('mAP50-95', fontsize=12, fontweight='bold')
    ax2.set_title(f'Top {top_n} Models by mAP50-95', fontsize=13, fontweight='bold')
    ax2.invert_yaxis()
    ax2.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars2, df_top_map50_95['mAP50-95'])):
        ax2.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', ha='left', va='center', fontsize=9, fontweight='bold')
    
    fig.suptitle(f'Top {top_n} Performing Models', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_dir / f'top_{top_n}_models.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved top {top_n} models comparison")

def print_statistics(df):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    print(f"\nTotal models: {len(df)}")
    
    print("\nmAP50 Statistics:")
    print(f"  Mean:   {df['mAP50'].mean():.4f}")
    print(f"  Median: {df['mAP50'].median():.4f}")
    print(f"  Std:    {df['mAP50'].std():.4f}")
    print(f"  Min:    {df['mAP50'].min():.4f} ({df.loc[df['mAP50'].idxmin(), 'Model']})")
    print(f"  Max:    {df['mAP50'].max():.4f} ({df.loc[df['mAP50'].idxmax(), 'Model']})")
    
    print("\nmAP50-95 Statistics:")
    print(f"  Mean:   {df['mAP50-95'].mean():.4f}")
    print(f"  Median: {df['mAP50-95'].median():.4f}")
    print(f"  Std:    {df['mAP50-95'].std():.4f}")
    print(f"  Min:    {df['mAP50-95'].min():.4f} ({df.loc[df['mAP50-95'].idxmin(), 'Model']})")
    print(f"  Max:    {df['mAP50-95'].max():.4f} ({df.loc[df['mAP50-95'].idxmax(), 'Model']})")
    
    print("\nTop 5 Models by mAP50-95:")
    for i, row in df.nlargest(5, 'mAP50-95').iterrows():
        print(f"  {row['Model']}: {row['mAP50-95']:.4f}")
    
    print("\n" + "="*60)

def main():
    # Paths
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    csv_path = project_dir / 'results' / 'training_comparison_20260307_100407.csv'
    output_dir = project_dir / 'visualizations'
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("MODEL PERFORMANCE VISUALIZATION")
    print("="*60)
    print(f"\nLoading data from: {csv_path.name}")
    
    # Load data
    df = load_data(csv_path)
    print(f"Loaded {len(df)} models\n")
    
    # Print statistics
    print_statistics(df)
    
    # Create visualizations
    print("\nGenerating visualizations...")
    plot_map50_comparison(df, output_dir)
    plot_map50_95_comparison(df, output_dir)
    
    print(f"\n✓ All visualizations saved to: {output_dir}")
    print("="*60)

if __name__ == '__main__':
    main()
