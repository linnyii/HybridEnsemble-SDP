"""
Hybrid Sampling Plus XGBoost Model Implementation

This module implements a comprehensive hybrid sampling and prediction system that:
1. Splits dataset into 80% training and 20% testing
2. Applies 4 different hybrid sampling techniques (Under + Over sampling combinations)
3. Trains XGBoost models for each hybrid sampling method
4. Evaluates performance on testing data

Hybrid Sampling Strategies:
1. Random Under + SMOTE Over
2. Random Under + Poly-SMOTE Over  
3. Random Under + ProWSyn Over
4. Random Under + SMOTE-IPF Over
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_classification
import xgboost as xgb

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE, KMeansSMOTE, SVMSMOTE
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class hybrid_sampling_xgboost_model:
    """
    Hybrid sampling and XGBoost modeling system
    
    This class implements hybrid sampling strategies (Under + Over sampling combinations)
    combined with XGBoost to handle imbalanced datasets.
    
    Parameters:
    -----------
    test_size : float, default=0.2
        Proportion of dataset to use for testing (20%)
    under_sampling_ratio : float, default=0.8
        Ratio for under sampling (0.8 means reduce majority class to 80% of minority class)
    random_state : int, default=42
        Random state for reproducibility
    xgb_params : dict, default=None
        XGBoost parameters. If None, uses default parameters.
    """
    
    def __init__(self, test_size=0.2, under_sampling_ratio=0.8, random_state=42, xgb_params=None):
        self.test_size = test_size
        self.under_sampling_ratio = under_sampling_ratio
        self.random_state = random_state
        self.xgb_params = xgb_params or {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'random_state': random_state
        }
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.hybrid_sampling_results = {}
        self.models = {}
        self.predictions = {}
        self.evaluation_results = {}
        
        self.hybrid_strategies = self._initialize_hybrid_strategies()
    
    def _initialize_hybrid_strategies(self):
        """Initialize all hybrid sampling strategies"""
        return {
            'RandomUnder_SMOTE': {
                'under_sampler': RandomUnderSampler(
                    sampling_strategy=self.under_sampling_ratio,
                    random_state=self.random_state
                ),
                'over_sampler': SMOTE(random_state=self.random_state),
                'description': 'Random Under + SMOTE Over - balanced hybrid approach'
            },
            'RandomUnder_PolySmote': {
                'under_sampler': RandomUnderSampler(
                    sampling_strategy=self.under_sampling_ratio,
                    random_state=self.random_state
                ),
                'over_sampler': KMeansSMOTE(random_state=self.random_state),
                'description': 'Random Under + Poly-SMOTE Over - clustering-based hybrid'
            },
            'RandomUnder_ProWSyn': {
                'under_sampler': RandomUnderSampler(
                    sampling_strategy=self.under_sampling_ratio,
                    random_state=self.random_state
                ),
                'over_sampler': SVMSMOTE(random_state=self.random_state),
                'description': 'Random Under + ProWSyn Over - SVM boundary-based hybrid'
            },
            'RandomUnder_SMOTE_IPF': {
                'under_sampler': RandomUnderSampler(
                    sampling_strategy=self.under_sampling_ratio,
                    random_state=self.random_state
                ),
                'over_sampler': None,  # Will be handled specially
                'description': 'Random Under + SMOTE + IPF - hybrid with noise filtering'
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
    
    def apply_hybrid_smote_ipf_sampling(self, X_train, y_train):
        """
        Custom implementation of Random Under + SMOTE + IPF hybrid sampling
        """
        from ipf_filter import IPFFilter
        
        under_sampler = RandomUnderSampler(
            sampling_strategy=self.under_sampling_ratio,
            random_state=self.random_state
        )
        X_under, y_under = under_sampler.fit_resample(X_train, y_train)
        
        smote = SMOTE(random_state=self.random_state)
        X_smote, y_smote = smote.fit_resample(X_under, y_under)
        
        ipf = IPFFilter(n_subsets=3, threshold_eta=2, random_state=self.random_state)
        X_filtered, y_filtered = ipf.fit_filter(X_smote, y_smote)
        
        return X_filtered, y_filtered
    
    def apply_hybrid_sampling(self):
        """
        Apply all hybrid sampling strategies to training data
        """
        if self.X_train is None:
            raise ValueError("Data must be split first using split_data()")
        
        print("="*60)
        print("HYBRID SAMPLING STRATEGIES APPLICATION")
        print("="*60)
        print(f"Under sampling ratio: {self.under_sampling_ratio}")
        print(f"Original training distribution: {Counter(self.y_train)}")
        print()
        
        for strategy_name, strategy_info in self.hybrid_strategies.items():
            print(f"\n{'='*50}")
            print(f"Applying {strategy_name}")
            print(f"{'='*50}")
            print(f"Description: {strategy_info['description']}")
            
            try:
                if strategy_name == 'RandomUnder_SMOTE_IPF':
                    X_final, y_final = self.apply_hybrid_smote_ipf_sampling(
                        self.X_train, self.y_train
                    )
                    
                    under_sampler = strategy_info['under_sampler']
                    X_under, y_under = under_sampler.fit_resample(self.X_train, self.y_train)
                    
                else:
                    under_sampler = strategy_info['under_sampler']
                    X_under, y_under = under_sampler.fit_resample(self.X_train, self.y_train)
                    
                    print(f"After under sampling: {len(X_under)} samples")
                    print(f"Under sampled distribution: {Counter(y_under)}")
                    
                    over_sampler = strategy_info['over_sampler']
                    X_final, y_final = over_sampler.fit_resample(X_under, y_under)
                
                self.hybrid_sampling_results[strategy_name] = {
                    'X_final': X_final,
                    'y_final': y_final,
                    'original_size': len(self.X_train),
                    'final_size': len(X_final),
                    'original_distribution': Counter(self.y_train),
                    'final_distribution': Counter(y_final),
                    'under_size': len(X_under) if 'X_under' in locals() else 'N/A',
                    'under_distribution': Counter(y_under) if 'y_under' in locals() else 'N/A'
                }
                
                print(f"Final result: {len(self.X_train)} → {len(X_final)} samples")
                print(f"Original distribution: {Counter(self.y_train)}")
                print(f"Final distribution: {Counter(y_final)}")
                print("Hybrid sampling completed successfully")
                
            except Exception as e:
                print(f"Failed to apply {strategy_name}: {str(e)}")
                if strategy_name in self.hybrid_sampling_results:
                    del self.hybrid_sampling_results[strategy_name]
        
        print(f"\nSuccessfully applied {len(self.hybrid_sampling_results)} hybrid sampling strategies")
    
    def train_xgboost_models(self):
        """
        Train XGBoost models for each hybrid sampling strategy
        """
        if not self.hybrid_sampling_results:
            raise ValueError("Hybrid sampling must be applied first using apply_hybrid_sampling()")
        
        print("\n" + "="*60)
        print("XGBOOST MODEL TRAINING (Hybrid Sampling)")
        print("="*60)
        
        for strategy_name, sampling_result in self.hybrid_sampling_results.items():
            print(f"\nTraining XGBoost for {strategy_name}...")
            
            X_final = sampling_result['X_final']
            y_final = sampling_result['y_final']
            
            try:
                model = xgb.XGBClassifier(**self.xgb_params)
                model.fit(X_final, y_final)
                
                self.models[strategy_name] = model
                
                train_pred = model.predict(X_final)
                train_accuracy = accuracy_score(y_final, train_pred)
                
                print(f"Final training samples: {len(X_final)}")
                print(f"Training accuracy: {train_accuracy:.3f}")
                print(f"Data transformation: {sampling_result['original_size']} → {len(X_final)}")
                print("Model trained successfully")
                
            except Exception as e:
                print(f"Failed to train model for {strategy_name}: {str(e)}")
        
        print(f"\nSuccessfully trained {len(self.models)} XGBoost models")
    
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
            print(f"\nMaking predictions with {strategy_name} model...")
            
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
                print("Predictions completed")
                
            except Exception as e:
                print(f"Failed to make predictions for {strategy_name}: {str(e)}")
        
        print(f"\nCompleted predictions for {len(self.predictions)} models")
    
    def evaluate_results(self):
        """
        Comprehensive evaluation of all models
        """
        if not self.predictions:
            raise ValueError("Predictions must be made first using make_predictions()")
        
        print("\n" + "="*60)
        print("COMPREHENSIVE EVALUATION RESULTS (Hybrid Sampling)")
        print("="*60)
        
        results_summary = []
        
        for strategy_name, pred_result in self.predictions.items():
            y_pred = pred_result['y_pred']
            accuracy = pred_result['accuracy']
            
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            result_dict = {
                'Hybrid_Strategy': strategy_name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'Final_Training_Samples': self.hybrid_sampling_results[strategy_name]['final_size'],
                'Data_Transformation': f"{self.hybrid_sampling_results[strategy_name]['original_size']}→{self.hybrid_sampling_results[strategy_name]['final_size']}"
            }
            
            results_summary.append(result_dict)
            
            self.evaluation_results[strategy_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(self.y_test, y_pred),
                'sampling_details': self.hybrid_sampling_results[strategy_name]
            }
        
        results_df = pd.DataFrame(results_summary)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print("\nHybrid Sampling Performance Summary:")
        print(results_df.to_string(index=False, float_format='%.3f'))
        
        best_strategy = results_df.iloc[0]['Hybrid_Strategy']
        best_accuracy = results_df.iloc[0]['Accuracy']
        
        print(f"\nBest Performing Hybrid Strategy: {best_strategy}")
        print(f"Best Accuracy: {best_accuracy:.3f}")
        
        return results_df
    
    def get_detailed_report(self, strategy_name):
        """
        Get detailed report for a specific hybrid strategy
        """
        if strategy_name not in self.evaluation_results:
            raise ValueError(f"Strategy {strategy_name} not found in results")
        
        print(f"\n" + "="*60)
        print(f"DETAILED REPORT: {strategy_name}")
        print("="*60)
        
        result = self.evaluation_results[strategy_name]
        sampling_details = result['sampling_details']
        
        print(f"Test Performance:")
        print(f"Accuracy: {result['accuracy']:.3f}")
        print(f"Precision: {result['precision']:.3f}")
        print(f"Recall: {result['recall']:.3f}")
        print(f"F1-Score: {result['f1_score']:.3f}")
        
        print(f"\nHybrid Sampling Details:")
        print(f"Original samples: {sampling_details['original_size']}")
        print(f"Final samples: {sampling_details['final_size']}")
        print(f"Original distribution: {sampling_details['original_distribution']}")
        print(f"Final distribution: {sampling_details['final_distribution']}")
        if sampling_details['under_size'] != 'N/A':
            print(f"After under sampling: {sampling_details['under_size']}")
            print(f"Under sampled distribution: {sampling_details['under_distribution']}")
        
        print(f"\nConfusion Matrix:")
        print(result['confusion_matrix'])
        
        print(f"\nClassification Report:")
        print(result['classification_report'])
    
    def compare_hybrid_strategies(self):
        """
        Compare the effectiveness of different hybrid strategies
        """
        if not self.evaluation_results:
            raise ValueError("Evaluation must be completed first")
        
        print("\n" + "="*80)
        print("HYBRID STRATEGIES COMPARISON")
        print("="*80)
        
        comparison_data = []
        
        for strategy_name, result in self.evaluation_results.items():
            sampling_details = result['sampling_details']
            
            original_size = sampling_details['original_size']
            final_size = sampling_details['final_size']
            size_change_ratio = final_size / original_size
            
            comparison_data.append({
                'Strategy': strategy_name,
                'Accuracy': result['accuracy'],
                'F1_Score': result['f1_score'],
                'Size_Change_Ratio': size_change_ratio,
                'Final_Samples': final_size,
                'Balance_Quality': min(sampling_details['final_distribution'].values()) / max(sampling_details['final_distribution'].values())
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        
        print("\nHybrid Strategy Effectiveness:")
        print(comparison_df.to_string(index=False, float_format='%.3f'))
        
        print(f"\nStatistical Summary:")
        print(f"Average accuracy: {comparison_df['Accuracy'].mean():.3f}")
        print(f"Best accuracy: {comparison_df['Accuracy'].max():.3f}")
        print(f"Accuracy standard deviation: {comparison_df['Accuracy'].std():.3f}")
        print(f"Average size change ratio: {comparison_df['Size_Change_Ratio'].mean():.3f}")
        
        return comparison_df
    
    def run_complete_pipeline(self, X, y):
        """
        Run the complete hybrid sampling pipeline
        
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
        print("Starting Complete Hybrid Sampling + XGBoost Pipeline")
        print("="*80)
        
        self.split_data(X, y)
        
        self.apply_hybrid_sampling()
        
        self.train_xgboost_models()
        
        self.make_predictions()
        
        results_df = self.evaluate_results()
        
        comparison_df = self.compare_hybrid_strategies()
        
        print("\n" + "="*80)
        print("Hybrid Sampling Pipeline completed successfully!")
        print("="*80)
        
        return results_df


def demo_hybrid_sampling_xgboost():
    """
    Demonstration of Hybrid Sampling + XGBoost pipeline
    """
    print("Hybrid Sampling + XGBoost Model Demonstration")
    print("="*80)
    
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        weights=[0.75, 0.25],  # Create more imbalance for hybrid sampling
        flip_y=0.05,  # Add some noise
        random_state=42
    )
    
    print("Generated imbalanced synthetic dataset")
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {Counter(y)}")
    print(f"Imbalance ratio: {Counter(y)[0]/Counter(y)[1]:.2f}:1")
    print()
    
    hybrid_pipeline = hybrid_sampling_xgboost_model(
        test_size=0.2,
        under_sampling_ratio=0.8,  # Reduce majority class to 80% of minority class size
        random_state=42
    )
    
    results = hybrid_pipeline.run_complete_pipeline(X, y)
    
    best_strategy = results.iloc[0]['Hybrid_Strategy']
    hybrid_pipeline.get_detailed_report(best_strategy)
    
    return hybrid_pipeline, results


if __name__ == "__main__":
    demo_hybrid_sampling_xgboost()
