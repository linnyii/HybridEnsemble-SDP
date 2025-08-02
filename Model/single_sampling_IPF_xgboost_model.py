"""
Single Sampling + IPF + XGBoost Model Implementation

This module implements a comprehensive sampling, noise filtering and prediction system that:
1. Splits dataset into 80% training and 20% testing
2. Applies 5 different sampling techniques to training data
3. Applies IPF (Iterative-Partitioning Filter) to remove noise from sampled data
4. Trains XGBoost models for each filtered sampling method
5. Evaluates performance on testing data
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_classification
import xgboost as xgb

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE, KMeansSMOTE, SVMSMOTE
from imblearn.combine import SMOTEENN
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class single_sampling_IPF_xgboost_model:
    """
    Comprehensive sampling, IPF filtering and XGBoost modeling system
    
    This class implements multiple sampling strategies combined with IPF noise filtering
    and XGBoost to handle imbalanced and noisy datasets.
    
    Parameters:
    -----------
    test_size : float, default=0.2
        Proportion of dataset to use for testing (20%)
    random_state : int, default=42
        Random state for reproducibility
    xgb_params : dict, default=None
        XGBoost parameters. If None, uses default parameters.
    ipf_params : dict, default=None
        IPF parameters. If None, uses default parameters.
    """
    
    def __init__(self, test_size=0.2, random_state=42, xgb_params=None, ipf_params=None):
        self.test_size = test_size
        self.random_state = random_state
        self.xgb_params = xgb_params or {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'random_state': random_state
        }
        self.ipf_params = ipf_params or {
            'n_subsets': 3,
            'threshold_eta': 2
        }
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.sampling_results = {}
        self.ipf_filtered_results = {}
        self.models = {}
        self.predictions = {}
        self.evaluation_results = {}
        
        self.sampling_strategies = self._initialize_sampling_strategies()
    
    def _initialize_sampling_strategies(self):
        """Initialize all sampling strategies"""
        return {
            'Random_UnderSampling': {
                'sampler': RandomUnderSampler(random_state=self.random_state),
                'description': 'Random Under Sampling - removes random majority samples'
            },
            'SMOTE_Sampling': {
                'sampler': SMOTE(random_state=self.random_state),
                'description': 'SMOTE - generates synthetic minority samples using k-NN'
            },
            'PolySmote_Sampling': {
                'sampler': KMeansSMOTE(random_state=self.random_state),
                'description': 'Poly-SMOTE (K-means SMOTE) - clustering-based synthetic sampling'
            },
            'ProWSyn_Sampling': {
                'sampler': SVMSMOTE(random_state=self.random_state),
                'description': 'ProWSyn (SVM-SMOTE) - SVM-based boundary synthetic sampling'
            },
            'SMOTEENN_Sampling': {
                'sampler': SMOTEENN(random_state=self.random_state),
                'description': 'SMOTE-ENN - combines oversampling with edited nearest neighbors'
            }
        }
    
    def split_data(self, X, y):
        """
        Split dataset into 80% training and 20% testing
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Features
        y : array-like of shape (n_samples,)
            Target labels
        """
        print("="*60)
        print("DATA SPLITTING")
        print("="*60)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state, 
            stratify=y
        )
        
        print(f"Total dataset size: {len(X)} samples")
        print(f"Training set: {len(self.X_train)} samples ({(1-self.test_size)*100:.0f}%)")
        print(f"Testing set: {len(self.X_test)} samples ({self.test_size*100:.0f}%)")
        print(f"Original class distribution: {Counter(y)}")
        print(f"Training class distribution: {Counter(self.y_train)}")
        print(f"Testing class distribution: {Counter(self.y_test)}")
        print()
    
    def apply_sampling(self):
        """
        Apply all sampling strategies to training data
        """
        if self.X_train is None:
            raise ValueError("Data must be split first using split_data()")
        
        print("="*60)
        print("SAMPLING STRATEGIES APPLICATION")
        print("="*60)
        
        for strategy_name, strategy_info in self.sampling_strategies.items():
            print(f"\nApplying {strategy_name}...")
            print(f"Description: {strategy_info['description']}")
            
            try:
                sampler = strategy_info['sampler']
                X_resampled, y_resampled = sampler.fit_resample(
                    self.X_train, self.y_train
                )
                
                self.sampling_results[strategy_name] = {
                    'X_resampled': X_resampled,
                    'y_resampled': y_resampled,
                    'original_size': len(self.X_train),
                    'resampled_size': len(X_resampled),
                    'original_distribution': Counter(self.y_train),
                    'resampled_distribution': Counter(y_resampled)
                }
                
                print(f"Original size: {len(self.X_train)} → Resampled size: {len(X_resampled)}")
                print(f"Original distribution: {Counter(self.y_train)}")
                print(f"Resampled distribution: {Counter(y_resampled)}")
                print("✓ Successfully applied")
                
            except Exception as e:
                print(f"✗ Failed to apply {strategy_name}: {str(e)}")
                if strategy_name in self.sampling_results:
                    del self.sampling_results[strategy_name]
        
        print(f"\nSuccessfully applied {len(self.sampling_results)} sampling strategies")
    
    def apply_ipf_filtering(self):
        """
        Apply IPF filtering to all sampled datasets
        """
        if not self.sampling_results:
            raise ValueError("Sampling must be applied first using apply_sampling()")
        
        from ipf_filter import IPFFilter
        
        print("\n" + "="*60)
        print("IPF NOISE FILTERING APPLICATION")
        print("="*60)
        print(f"IPF Parameters: n_subsets={self.ipf_params['n_subsets']}, threshold_eta={self.ipf_params['threshold_eta']}")
        
        for strategy_name, sampling_result in self.sampling_results.items():
            print(f"\n{'='*50}")
            print(f"Applying IPF filtering to {strategy_name}")
            print(f"{'='*50}")
            
            X_resampled = sampling_result['X_resampled']
            y_resampled = sampling_result['y_resampled']
            
            try:
                ipf = IPFFilter(
                    n_subsets=self.ipf_params['n_subsets'],
                    threshold_eta=self.ipf_params['threshold_eta'],
                    random_state=self.random_state
                )
                
                X_filtered, y_filtered = ipf.fit_filter(X_resampled, y_resampled)
                
                samples_removed = len(X_resampled) - len(X_filtered)
                removal_rate = samples_removed / len(X_resampled) * 100
                
                self.ipf_filtered_results[strategy_name] = {
                    'X_filtered': X_filtered,
                    'y_filtered': y_filtered,
                    'pre_ipf_size': len(X_resampled),
                    'post_ipf_size': len(X_filtered),
                    'samples_removed': samples_removed,
                    'removal_rate': removal_rate,
                    'pre_ipf_distribution': Counter(y_resampled),
                    'post_ipf_distribution': Counter(y_filtered),
                    'ipf_statistics': ipf.get_filtering_statistics()
                }
                
                print(f"\nIPF Filtering Summary for {strategy_name}:")
                print(f"Pre-IPF size: {len(X_resampled)} → Post-IPF size: {len(X_filtered)}")
                print(f"Samples removed by IPF: {samples_removed} ({removal_rate:.1f}%)")
                print(f"Pre-IPF distribution: {Counter(y_resampled)}")
                print(f"Post-IPF distribution: {Counter(y_filtered)}")
                print("✓ IPF filtering completed successfully")
                
            except Exception as e:
                print(f"✗ Failed to apply IPF filtering to {strategy_name}: {str(e)}")
                if strategy_name in self.ipf_filtered_results:
                    del self.ipf_filtered_results[strategy_name]
        
        print(f"\nSuccessfully applied IPF filtering to {len(self.ipf_filtered_results)} strategies")
    
    def train_xgboost_models(self):
        """
        Train XGBoost models for each IPF-filtered sampling strategy
        """
        if not self.ipf_filtered_results:
            raise ValueError("IPF filtering must be applied first using apply_ipf_filtering()")
        
        print("\n" + "="*60)
        print("XGBOOST MODEL TRAINING (on IPF-filtered data)")
        print("="*60)
        
        for strategy_name, filtered_result in self.ipf_filtered_results.items():
            print(f"\nTraining XGBoost for {strategy_name} (IPF-filtered)...")
            
            X_filtered = filtered_result['X_filtered']
            y_filtered = filtered_result['y_filtered']
            
            try:
                model = xgb.XGBClassifier(**self.xgb_params)
                model.fit(X_filtered, y_filtered)
                
                self.models[strategy_name] = model
                
                train_pred = model.predict(X_filtered)
                train_accuracy = accuracy_score(y_filtered, train_pred)
                
                print(f"Training samples (post-IPF): {len(X_filtered)}")
                print(f"Training accuracy: {train_accuracy:.3f}")
                print(f"Data reduction: {filtered_result['removal_rate']:.1f}% by IPF")
                print("✓ Model trained successfully")
                
            except Exception as e:
                print(f"✗ Failed to train model for {strategy_name}: {str(e)}")
        
        print(f"\nSuccessfully trained {len(self.models)} XGBoost models on IPF-filtered data")
    
    def make_predictions(self):
        """
        Make predictions on test data using all trained models
        """
        if not self.models:
            raise ValueError("Models must be trained first using train_xgboost_models()")
        
        print("\n" + "="*60)
        print("MAKING PREDICTIONS ON TEST DATA")
        print("="*60)
        
        for strategy_name, model in self.models.items():
            print(f"\nMaking predictions with {strategy_name} model (IPF-filtered)...")
            
            try:
                y_pred = model.predict(self.X_test)
                y_pred_proba = model.predict_proba(self.X_test)
                
                accuracy = accuracy_score(self.y_test, y_pred)
                
                self.predictions[strategy_name] = {
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba,
                    'accuracy': accuracy
                }
                
                print(f"Test accuracy: {accuracy:.3f}")
                print("✓ Predictions completed")
                
            except Exception as e:
                print(f"✗ Failed to make predictions for {strategy_name}: {str(e)}")
        
        print(f"\nCompleted predictions for {len(self.predictions)} IPF-filtered models")
    
    def evaluate_results(self):
        """
        Comprehensive evaluation of all models
        """
        if not self.predictions:
            raise ValueError("Predictions must be made first using make_predictions()")
        
        print("\n" + "="*60)
        print("COMPREHENSIVE EVALUATION RESULTS (IPF-filtered models)")
        print("="*60)
        
        results_summary = []
        
        for strategy_name, pred_result in self.predictions.items():
            y_pred = pred_result['y_pred']
            accuracy = pred_result['accuracy']
            
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            ipf_result = self.ipf_filtered_results[strategy_name]
            
            result_dict = {
                'Strategy': strategy_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'Final_Training_Samples': ipf_result['post_ipf_size'],
                'IPF_Removal_Rate': ipf_result['removal_rate']
            }
            
            results_summary.append(result_dict)
            
            self.evaluation_results[strategy_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(self.y_test, y_pred),
                'ipf_statistics': ipf_result
            }
        
        results_df = pd.DataFrame(results_summary)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print("\nPerformance Summary (with IPF filtering):")
        print(results_df.to_string(index=False, float_format='%.3f'))
        
        best_strategy = results_df.iloc[0]['Strategy']
        best_accuracy = results_df.iloc[0]['Accuracy']
        
        print(f"\nBest Performing Strategy (IPF-filtered): {best_strategy}")
        print(f"Best Accuracy: {best_accuracy:.3f}")
        
        return results_df
    
    def get_detailed_report(self, strategy_name):
        """
        Get detailed report for a specific strategy
        """
        if strategy_name not in self.evaluation_results:
            raise ValueError(f"Strategy {strategy_name} not found in results")
        
        print(f"\n" + "="*60)
        print(f"DETAILED REPORT: {strategy_name} (IPF-filtered)")
        print("="*60)
        
        result = self.evaluation_results[strategy_name]
        
        print(f"Test Performance:")
        print(f"Accuracy: {result['accuracy']:.3f}")
        print(f"Precision: {result['precision']:.3f}")
        print(f"Recall: {result['recall']:.3f}")
        print(f"F1-Score: {result['f1_score']:.3f}")
        
        print(f"\nIPF Filtering Statistics:")
        ipf_stats = result['ipf_statistics']['ipf_statistics']
        print(f"Pre-IPF samples: {result['ipf_statistics']['pre_ipf_size']}")
        print(f"Post-IPF samples: {result['ipf_statistics']['post_ipf_size']}")
        print(f"Removal rate: {result['ipf_statistics']['removal_rate']:.1f}%")
        print(f"Samples with 0 errors: {ipf_stats['samples_with_0_errors']}")
        print(f"Samples with 1 error: {ipf_stats['samples_with_1_error']}")
        print(f"Samples with 2+ errors (removed): {ipf_stats['samples_to_remove']}")
        
        print(f"\nConfusion Matrix:")
        print(result['confusion_matrix'])
        
        print(f"\nClassification Report:")
        print(result['classification_report'])
    
    def compare_with_non_ipf_results(self, non_ipf_results):
        """
        Compare results with non-IPF filtered results
        """
        print("\n" + "="*80)
        print("COMPARISON: IPF-filtered vs Non-IPF Results")
        print("="*80)
        
        comparison_data = []
        
        for strategy_name in self.predictions.keys():
            if strategy_name in non_ipf_results.predictions:
                ipf_accuracy = self.predictions[strategy_name]['accuracy']
                non_ipf_accuracy = non_ipf_results.predictions[strategy_name]['accuracy']
                improvement = ipf_accuracy - non_ipf_accuracy
                
                ipf_samples = self.ipf_filtered_results[strategy_name]['post_ipf_size']
                non_ipf_samples = non_ipf_results.sampling_results[strategy_name]['resampled_size']
                reduction = (non_ipf_samples - ipf_samples) / non_ipf_samples * 100
                
                comparison_data.append({
                    'Strategy': strategy_name,
                    'Non_IPF_Accuracy': non_ipf_accuracy,
                    'IPF_Accuracy': ipf_accuracy,
                    'Improvement': improvement,
                    'Data_Reduction_%': reduction
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Improvement', ascending=False)
        
        print("\nComparison Summary:")
        print(comparison_df.to_string(index=False, float_format='%.3f'))
        
        avg_improvement = comparison_df['Improvement'].mean()
        avg_reduction = comparison_df['Data_Reduction_%'].mean()
        
        print(f"\nOverall IPF Effect:")
        print(f"Average accuracy improvement: {avg_improvement:+.3f}")
        print(f"Average data reduction: {avg_reduction:.1f}%")
        
        return comparison_df
    
    def run_complete_pipeline(self, X, y):
        """
        Run the complete pipeline from data splitting to evaluation
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Features
        y : array-like of shape (n_samples,)
            Target labels
            
        Returns:
        --------
        results_df : pd.DataFrame
            Summary of all results
        """
        print("Starting Complete Single Sampling + IPF + XGBoost Pipeline")
        print("="*80)
        
        self.split_data(X, y)
        
        self.apply_sampling()
        
        self.apply_ipf_filtering()
        
        self.train_xgboost_models()
        
        self.make_predictions()
        
        results_df = self.evaluate_results()
        
        print("\n" + "="*80)
        print("IPF-enhanced Pipeline completed successfully!")
        print("="*80)
        
        return results_df


def demo_single_sampling_ipf_xgboost():
    """
    Demonstration of Single Sampling + IPF + XGBoost pipeline
    """
    print("Single Sampling + IPF + XGBoost Model Demonstration")
    print("="*80)
    
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        weights=[0.7, 0.3],  # Create class imbalance
        flip_y=0.08,  # Add more noise to demonstrate IPF effect
        random_state=42
    )
    
    print("Generated imbalanced synthetic dataset with noise")
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {Counter(y)}")
    print(f"Imbalance ratio: {Counter(y)[0]/Counter(y)[1]:.2f}:1")
    print(f"Noise level: 8% (flip_y=0.08)")
    print()
    
    ipf_pipeline = single_sampling_IPF_xgboost_model(
        test_size=0.2,
        random_state=42,
        ipf_params={'n_subsets': 3, 'threshold_eta': 2}
    )
    
    ipf_results = ipf_pipeline.run_complete_pipeline(X, y)
    
    best_strategy = ipf_results.iloc[0]['Strategy']
    ipf_pipeline.get_detailed_report(best_strategy)
    
    return ipf_pipeline, ipf_results


if __name__ == "__main__":
    demo_single_sampling_ipf_xgboost()
