import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

class EDAAnalyzer:
    def __init__(self, df):
        self.df = df.copy()
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create output directory for plots
        import os
        os.makedirs('plots', exist_ok=True)
    
    def statistical_summary(self):
        """Generate comprehensive statistical summary"""
        print("=" * 50)
        print("STEP 3: EXPLORATORY DATA ANALYSIS (EDA)")
        print("=" * 50)
        
        print("\n1. Statistical Summary:")
        
        # Numerical columns summary
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            print("\nNumerical Columns Summary:")
            summary_stats = self.df[numerical_cols].describe()
            print(summary_stats)
            
            # Additional statistics
            print("\nAdditional Statistics:")
            for col in numerical_cols:
                skewness = self.df[col].skew()
                kurtosis = self.df[col].kurtosis()
                print(f"   {col}:")
                print(f"     Skewness: {skewness:.3f}")
                print(f"     Kurtosis: {kurtosis:.3f}")
        
        # Categorical columns summary
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print("\nCategorical Columns Summary:")
            for col in categorical_cols:
                print(f"\n   {col}:")
                value_counts = self.df[col].value_counts()
                print(f"     Unique values: {self.df[col].nunique()}")
                print(f"     Most frequent: {value_counts.index[0]} ({value_counts.iloc[0]} times)")
                if len(value_counts) <= 10:
                    print("     Value counts:")
                    for val, count in value_counts.items():
                        print(f"       {val}: {count}")
    
    def distribution_analysis(self):
        """Analyze distributions of numerical variables"""
        print("\n2. Distribution Analysis:")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) == 0:
            print("   No numerical columns found for distribution analysis")
            return
        
        # Create distribution plots
        n_cols = min(3, len(numerical_cols))
        n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(numerical_cols):
            if i < len(axes):
                # Histogram with KDE
                axes[i].hist(self.df[col].dropna(), bins=30, alpha=0.7, density=True)
                axes[i].set_title(f'Distribution of {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Density')
                
                # Add KDE line
                try:
                    self.df[col].dropna().plot.kde(ax=axes[i], color='red', linewidth=2)
                except:
                    pass
        
        # Remove empty subplots
        for i in range(len(numerical_cols), len(axes)):
            fig.delaxes(axes[i])
        
        plt.tight_layout()
        plt.savefig('plots/distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("   ✓ Distribution plots saved to plots/distributions.png")
    
    def correlation_analysis(self):
        """Perform correlation analysis"""
        print("\n3. Correlation Analysis:")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) < 2:
            print("   Need at least 2 numerical columns for correlation analysis")
            return
        
        # Calculate correlation matrix
        corr_matrix = self.df[numerical_cols].corr()
        
        print("   Correlation Matrix:")
        print(corr_matrix.round(3))
        
        # Find highly correlated pairs
        print("\n   Highly Correlated Pairs (|correlation| > 0.7):")
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:
                    col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                    high_corr_pairs.append((col1, col2, corr_val))
                    print(f"     {col1} ↔ {col2}: {corr_val:.3f}")
        
        if not high_corr_pairs:
            print("     No highly correlated pairs found")
        
        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title('Correlation Matrix Heatmap')
        plt.tight_layout()
        plt.savefig('plots/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("   ✓ Correlation heatmap saved to plots/correlation_heatmap.png")
        
        return corr_matrix
    
    def feature_relationships(self, target_column=None):
        """Visualize relationships between features"""
        print("\n4. Feature Relationships Visualization:")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        # Auto-detect target column if not specified
        if target_column is None:
            # Look for common target column names
            target_candidates = ['price', 'cost', 'value', 'target', 'y']
            for candidate in target_candidates:
                matching_cols = [col for col in self.df.columns if candidate.lower() in col.lower()]
                if matching_cols:
                    target_column = matching_cols[0]
                    break
            
            if target_column is None and len(numerical_cols) > 0:
                target_column = numerical_cols[-1]  # Use last numerical column as target
        
        if target_column and target_column in self.df.columns:
            print(f"   Using '{target_column}' as target variable")
            
            # Numerical features vs target
            other_numerical = [col for col in numerical_cols if col != target_column]
            if other_numerical:
                n_plots = len(other_numerical)
                n_cols = min(3, n_plots)
                n_rows = (n_plots + n_cols - 1) // n_cols
                
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
                if n_rows == 1:
                    axes = [axes] if n_cols == 1 else axes
                else:
                    axes = axes.flatten()
                
                for i, col in enumerate(other_numerical):
                    if i < len(axes):
                        axes[i].scatter(self.df[col], self.df[target_column], alpha=0.6)
                        axes[i].set_xlabel(col)
                        axes[i].set_ylabel(target_column)
                        axes[i].set_title(f'{col} vs {target_column}')
                        
                        # Add trend line
                        try:
                            z = np.polyfit(self.df[col].dropna(), 
                                         self.df[target_column][self.df[col].notna()], 1)
                            p = np.poly1d(z)
                            axes[i].plot(self.df[col], p(self.df[col]), "r--", alpha=0.8)
                        except:
                            pass
                
                # Remove empty subplots
                for i in range(len(other_numerical), len(axes)):
                    fig.delaxes(axes[i])
                
                plt.tight_layout()
                plt.savefig('plots/feature_relationships.png', dpi=300, bbox_inches='tight')
                plt.show()
                
                print("   ✓ Feature relationship plots saved to plots/feature_relationships.png")
            
            # Categorical features vs target (box plots)
            if categorical_cols.any():
                n_plots = len(categorical_cols)
                n_cols = min(2, n_plots)
                n_rows = (n_plots + n_cols - 1) // n_cols
                
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6*n_rows))
                if n_rows == 1:
                    axes = [axes] if n_cols == 1 else axes
                else:
                    axes = axes.flatten()
                
                for i, col in enumerate(categorical_cols):
                    if i < len(axes):
                        # Limit categories if too many
                        top_categories = self.df[col].value_counts().head(10).index
                        filtered_df = self.df[self.df[col].isin(top_categories)]
                        
                        sns.boxplot(data=filtered_df, x=col, y=target_column, ax=axes[i])
                        axes[i].set_title(f'{target_column} by {col}')
                        axes[i].tick_params(axis='x', rotation=45)
                
                # Remove empty subplots
                for i in range(len(categorical_cols), len(axes)):
                    fig.delaxes(axes[i])
                
                plt.tight_layout()
                plt.savefig('plots/categorical_relationships.png', dpi=300, bbox_inches='tight')
                plt.show()
                
                print("   ✓ Categorical relationship plots saved to plots/categorical_relationships.png")
        
        else:
            print("   No suitable target column found for relationship analysis")
    
    def generate_insights(self):
        """Generate key insights from the analysis"""
        print("\n5. Key Insights:")
        
        insights = []
        
        # Dataset size insights
        insights.append(f"Dataset contains {len(self.df)} records with {len(self.df.columns)} features")
        
        # Missing data insights
        missing_pct = (self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns))) * 100
        if missing_pct > 0:
            insights.append(f"Dataset has {missing_pct:.1f}% missing values")
        else:
            insights.append("Dataset has no missing values")
        
        # Feature type insights
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        insights.append(f"Features: {len(numerical_cols)} numerical, {len(categorical_cols)} categorical")
        
        # Correlation insights
        if len(numerical_cols) >= 2:
            corr_matrix = self.df[numerical_cols].corr()
            max_corr = corr_matrix.abs().unstack().sort_values(ascending=False)
            max_corr = max_corr[max_corr < 1.0].iloc[0]  # Exclude self-correlation
            if max_corr > 0.8:
                insights.append(f"Strong correlation detected (max: {max_corr:.3f})")
        
        # Print insights
        for i, insight in enumerate(insights, 1):
            print(f"   {i}. {insight}")
        
        return insights

if __name__ == "__main__":
    # Load cleaned data
    df = pd.read_csv("data/cleaned_data.csv")
    
    # Perform EDA
    eda = EDAAnalyzer(df)
    eda.statistical_summary()
    eda.distribution_analysis()
    eda.correlation_analysis()
    eda.feature_relationships()
    eda.generate_insights()