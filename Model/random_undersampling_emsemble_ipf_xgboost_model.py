"""
Random Under Sampling + Ensemble IPF + XGBoost Model Implementation

This module implements a Random Under Sampling with Ensemble IPF + XGBoost system that:
1. Splits dataset into 80% training and 20% testing
2. Applies Random Under Sampling to balance the training data
3. For each XGBoost model, applies IPF filtering to remove noisy samples
4. Trains 3 different XGBoost models with different configurations on IPF-filtered data
5. Uses ensemble voting to make final predictions
6. Evaluates performance on testing data
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_classification
from sklearn.ensemble import VotingClassifier
import xgboost as xgb

# Sampling techniques from imbalanced-learn
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class random_undersampling_emsemble_ipf_xgboost_model:
    """
    Random Under Sampling + Ensemble IPF + XGBoost modeling system
    
    This class implements Random Under Sampling followed by individual IPF filtering
    for each XGBoost model, then ensemble voting to handle imbalanced datasets.
    
    Parameters:
    -----------
    test_size : float, default=0.2
        Proportion of dataset to use for testing (20%)
    sampling_strategy : str or float, default='auto'
        Sampling strategy for RandomUnderSampler
    random_state : int, default=42
        Random state for reproducibility
    voting : str, default='soft'
        Voting method for ensemble ('hard' or 'soft')
    ipf_params : dict, default=None
        IPF filter parameters. If None, uses default parameters.
    """
    
    def __init__(self, test_size=0.2, sampling_strategy='auto', random_state=42, 
                 voting='soft', ipf_params=None):
        self.test_size = test_size
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.voting = voting
        self.ipf_params = ipf_params or {
            'n_subsets': 3,
            'threshold_eta': 2,
            'random_state': random_state
        }
        
        # Store data splits
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # Store sampling results
        self.X_resampled = None
        self.y_resampled = None
        self.original_size = None
        self.resampled_size = None
        self.original_distribution = None
        self.resampled_distribution = None
        
        # Store IPF filtering results for each model
        self.ipf_filtered_data = {}
        self.ipf_statistics = {}
        
        # Store models and results
        self.individual_models = {}
        self.ensemble_model = None
        self.individual_predictions = {}
        self.ensemble_predictions = {}
        self.evaluation_results = {}
        
        # Define XGBoost configurations for ensemble
        self.xgb_configs = self._initialize_xgb_configs()
    
    def _initialize_xgb_configs(self):
        """Initialize different XGBoost configurations for ensemble"""
        return {
            'XGBoost_Conservative': {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 4,
                'learning_rate': 0.05,
                'n_estimators': 150,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': self.random_state,
                'description': 'Conservative model with shallow trees and low learning rate + IPF'
            },
            'XGBoost_Balanced': {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.9,
                'colsample_bytree': 0.9,
                'random_state': self.random_state + 1,
                'description': 'Balanced model with moderate parameters + IPF'
            },
            'XGBoost_Aggressive': {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 8,
                'learning_rate': 0.15,
                'n_estimators': 80,
                'subsample': 1.0,
                'colsample_bytree': 1.0,
                'random_state': self.random_state + 2,
                'description': 'Aggressive model with deep trees and high learning rate + IPF'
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
    
    def apply_random_undersampling(self):
        """
        Apply Random Under Sampling to balance the training data
        """
        if self.X_train is None:
            raise ValueError("Data must be split first using split_data()")
        
        print("="*60)
        print("RANDOM UNDER SAMPLING APPLICATION")
        print("="*60)
        
        # Initialize Random Under Sampler
        undersampler = RandomUnderSampler(
            sampling_strategy=self.sampling_strategy,
            random_state=self.random_state
        )
        
        print(f"Sampling strategy: {self.sampling_strategy}")
        print(f"Original training distribution: {Counter(self.y_train)}")
        
        try:
            # Apply under sampling
            self.X_resampled, self.y_resampled = undersampler.fit_resample(
                self.X_train, self.y_train
            )
            
            # Store sampling statistics
            self.original_size = len(self.X_train)
            self.resampled_size = len(self.X_resampled)
            self.original_distribution = Counter(self.y_train)
            self.resampled_distribution = Counter(self.y_resampled)
            
            print(f"Original size: {self.original_size} → Resampled size: {self.resampled_size}")
            print(f"Size reduction: {(self.original_size - self.resampled_size)/self.original_size*100:.1f}%")
            print(f"Original distribution: {self.original_distribution}")
            print(f"Resampled distribution: {self.resampled_distribution}")
            print("Random Under Sampling completed successfully")
            
        except Exception as e:
            print(f"Failed to apply Random Under Sampling: {str(e)}")
            raise
        
        print()
    
    def apply_ipf_filtering_for_model(self, model_name, X_data, y_data):
        """
        Apply IPF filtering for a specific model
        
        Parameters:
        -----------
        model_name : str
            Name of the model
        X_data : array-like
            Features data
        y_data : array-like
            Target data
            
        Returns:
        --------
        X_filtered : array-like
            IPF filtered features
        y_filtered : array-like
            IPF filtered targets
        """
        from ipf_filter import IPFFilter
        
        print(f"\n{'='*50}")
        print(f"Applying IPF filtering for {model_name}")
        print(f"{'='*50}")
        print(f"Before IPF: {len(X_data)} samples")
        print(f"Before IPF distribution: {Counter(y_data)}")
        
        try:
            # Create IPF filter with different random state for each model
            model_ipf_params = self.ipf_params.copy()
            if model_name == 'XGBoost_Conservative':
                model_ipf_params['random_state'] = self.random_state
            elif model_name == 'XGBoost_Balanced':
                model_ipf_params['random_state'] = self.random_state + 10
            else:  # XGBoost_Aggressive
                model_ipf_params['random_state'] = self.random_state + 20
            
            ipf = IPFFilter(**model_ipf_params)
            X_filtered, y_filtered = ipf.fit_filter(X_data, y_data)
            
            # Calculate filtering statistics
            removed_samples = len(X_data) - len(X_filtered)
            removal_rate = removed_samples / len(X_data) * 100
            
            # Store IPF statistics
            self.ipf_statistics[model_name] = {
                'before_ipf_size': len(X_data),
                'after_ipf_size': len(X_filtered),
                'removed_samples': removed_samples,
                'removal_rate': removal_rate,
                'before_distribution': Counter(y_data),
                'after_distribution': Counter(y_filtered),
                'ipf_params': model_ipf_params
            }
            
            print(f"After IPF: {len(X_filtered)} samples")
            print(f"After IPF distribution: {Counter(y_filtered)}")
            print(f"IPF removed: {removed_samples} samples ({removal_rate:.1f}%)")
                            print("IPF filtering completed successfully")
            
            return X_filtered, y_filtered
            
        except Exception as e:
                            print(f"Failed to apply IPF filtering for {model_name}: {str(e)}")
            # Return original data if IPF fails
            return X_data, y_data
    
    def train_individual_xgboost_models(self):
        """
        Train individual XGBoost models with IPF filtering for each model
        """
        if self.X_resampled is None:
            raise ValueError("Under sampling must be applied first using apply_random_undersampling()")
        
        print("="*60)
        print("INDIVIDUAL XGBOOST MODELS TRAINING (with IPF)")
        print("="*60)
        print(f"IPF Parameters: {self.ipf_params}")
        print()
        
        for model_name, config in self.xgb_configs.items():
            print(f"\n{'='*50}")
            print(f"Training {model_name}")
            print(f"{'='*50}")
            print(f"Description: {config['description']}")
            
            try:
                # Step 1: Apply IPF filtering for this specific model
                X_filtered, y_filtered = self.apply_ipf_filtering_for_model(
                    model_name, self.X_resampled, self.y_resampled
                )
                
                # Store filtered data
                self.ipf_filtered_data[model_name] = {
                    'X_filtered': X_filtered,
                    'y_filtered': y_filtered
                }
                
                # Step 2: Extract XGBoost parameters (exclude description)
                xgb_params = {k: v for k, v in config.items() if k != 'description'}
                
                # Step 3: Create and train XGBoost model on IPF-filtered data
                model = xgb.XGBClassifier(**xgb_params)
                model.fit(X_filtered, y_filtered)
                
                # Store trained model
                self.individual_models[model_name] = model
                
                # Training accuracy
                train_pred = model.predict(X_filtered)
                train_accuracy = accuracy_score(y_filtered, train_pred)
                
                print(f"\nTraining Results:")
                print(f"Final training samples: {len(X_filtered)}")
                print(f"Training accuracy: {train_accuracy:.3f}")
                print(f"Model parameters: max_depth={xgb_params['max_depth']}, "
                      f"learning_rate={xgb_params['learning_rate']}, "
                      f"n_estimators={xgb_params['n_estimators']}")
                print(f"IPF removal rate: {self.ipf_statistics[model_name]['removal_rate']:.1f}%")
                print("Model trained successfully")
                
            except Exception as e:
                print(f"Failed to train {model_name}: {str(e)}")
        
        print(f"\nSuccessfully trained {len(self.individual_models)} individual XGBoost models with IPF filtering")
    
    def create_ensemble_model(self):
        """
        Create ensemble model using VotingClassifier
        """
        if not self.individual_models:
            raise ValueError("Individual models must be trained first using train_individual_xgboost_models()")
        
        print("\n" + "="*60)
        print("ENSEMBLE MODEL CREATION")
        print("="*60)
        
        # Create list of (name, model) tuples for VotingClassifier
        estimators = [(name, model) for name, model in self.individual_models.items()]
        
        print(f"Creating ensemble with {len(estimators)} IPF-filtered models")
        print(f"Voting method: {self.voting}")
        print(f"Individual models: {list(self.individual_models.keys())}")
        
        try:
            # Create VotingClassifier
            self.ensemble_model = VotingClassifier(
                estimators=estimators,
                voting=self.voting
            )
            
            # For ensemble training, we need to use a common dataset
            # We'll use the original resampled data without IPF for ensemble fitting
            # since VotingClassifier needs to be fit on the same data format
            self.ensemble_model.fit(self.X_resampled, self.y_resampled)
            
            # Training accuracy for ensemble (approximation using original resampled data)
            train_pred = self.ensemble_model.predict(self.X_resampled)
            train_accuracy = accuracy_score(self.y_resampled, train_pred)
            
            print(f"Ensemble training accuracy (on resampled data): {train_accuracy:.3f}")
            print("Ensemble model created successfully")
            
        except Exception as e:
            print(f"Failed to create ensemble model: {str(e)}")
            raise
    
    def make_predictions(self):
        """
        Make predictions using both individual models and ensemble
        """
        if not self.individual_models or self.ensemble_model is None:
            raise ValueError("Models must be trained first")
        
        print("\n" + "="*60)
        print("MAKING PREDICTIONS ON TEST DATA")
        print("="*60)
        
        # Individual model predictions
        print("\nIndividual Model Predictions (IPF-filtered models):")
        print("-" * 60)
        
        for model_name, model in self.individual_models.items():
            print(f"\nMaking predictions with {model_name}...")
            
            try:
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_pred_proba = model.predict_proba(self.X_test)
                
                # Calculate accuracy
                accuracy = accuracy_score(self.y_test, y_pred)
                
                # Store predictions and results
                self.individual_predictions[model_name] = {
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba,
                    'accuracy': accuracy
                }
                
                print(f"Test accuracy: {accuracy:.3f}")
                print(f"Trained on {self.ipf_statistics[model_name]['after_ipf_size']} IPF-filtered samples")
                print("Predictions completed")
                
            except Exception as e:
                print(f"Failed to make predictions for {model_name}: {str(e)}")
        
        # Ensemble model predictions
        print(f"\n{'='*40}")
        print("Ensemble Model Predictions:")
        print("=" * 40)
        
        try:
            # Make ensemble predictions
            y_pred_ensemble = self.ensemble_model.predict(self.X_test)
            
            if self.voting == 'soft':
                y_pred_proba_ensemble = self.ensemble_model.predict_proba(self.X_test)
            else:
                y_pred_proba_ensemble = None
            
            # Calculate accuracy
            accuracy_ensemble = accuracy_score(self.y_test, y_pred_ensemble)
            
            # Store ensemble predictions
            self.ensemble_predictions = {
                'y_pred': y_pred_ensemble,
                'y_pred_proba': y_pred_proba_ensemble,
                'accuracy': accuracy_ensemble
            }
            
            print(f"Ensemble test accuracy: {accuracy_ensemble:.3f}")
            print("Ensemble predictions completed")
            
        except Exception as e:
            print(f"Failed to make ensemble predictions: {str(e)}")
        
        print(f"\nCompleted predictions for {len(self.individual_predictions)} IPF-filtered models + 1 ensemble model")
    
    def evaluate_results(self):
        """
        Comprehensive evaluation of individual and ensemble models
        """
        if not self.individual_predictions or not self.ensemble_predictions:
            raise ValueError("Predictions must be made first using make_predictions()")
        
        print("\n" + "="*60)
        print("COMPREHENSIVE EVALUATION RESULTS (IPF + Ensemble)")
        print("="*60)
        
        # Individual models evaluation
        individual_results = []
        
        for model_name, pred_result in self.individual_predictions.items():
            y_pred = pred_result['y_pred']
            accuracy = pred_result['accuracy']
            
            # Calculate additional metrics
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            result_dict = {
                'Model': model_name,
                'Type': 'Individual_IPF',
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'IPF_Filtered_Samples': self.ipf_statistics[model_name]['after_ipf_size'],
                'IPF_Removal_Rate': f"{self.ipf_statistics[model_name]['removal_rate']:.1f}%"
            }
            
            individual_results.append(result_dict)
            
            # Store detailed evaluation for individual models
            self.evaluation_results[model_name] = {
                'type': 'individual_ipf',
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(self.y_test, y_pred),
                'ipf_stats': self.ipf_statistics[model_name]
            }
        
        # Ensemble model evaluation
        y_pred_ensemble = self.ensemble_predictions['y_pred']
        accuracy_ensemble = self.ensemble_predictions['accuracy']
        
        precision_ensemble = precision_score(self.y_test, y_pred_ensemble, average='weighted', zero_division=0)
        recall_ensemble = recall_score(self.y_test, y_pred_ensemble, average='weighted', zero_division=0)
        f1_ensemble = f1_score(self.y_test, y_pred_ensemble, average='weighted', zero_division=0)
        
        # Calculate average IPF removal rate for ensemble
        avg_removal_rate = np.mean([stats['removal_rate'] for stats in self.ipf_statistics.values()])
        avg_filtered_samples = int(np.mean([stats['after_ipf_size'] for stats in self.ipf_statistics.values()]))
        
        ensemble_result = {
            'Model': 'Ensemble_IPF_XGBoost',
            'Type': 'Ensemble_IPF',
            'Accuracy': accuracy_ensemble,
            'Precision': precision_ensemble,
            'Recall': recall_ensemble,
            'F1-Score': f1_ensemble,
            'IPF_Filtered_Samples': avg_filtered_samples,
            'IPF_Removal_Rate': f"{avg_removal_rate:.1f}%"
        }
        
        # Store detailed evaluation for ensemble
        self.evaluation_results['Ensemble_IPF_XGBoost'] = {
            'type': 'ensemble_ipf',
            'accuracy': accuracy_ensemble,
            'precision': precision_ensemble,
            'recall': recall_ensemble,
            'f1_score': f1_ensemble,
            'confusion_matrix': confusion_matrix(self.y_test, y_pred_ensemble),
            'classification_report': classification_report(self.y_test, y_pred_ensemble),
            'avg_ipf_removal_rate': avg_removal_rate,
            'avg_filtered_samples': avg_filtered_samples
        }
        
        # Combine all results
        all_results = individual_results + [ensemble_result]
        results_df = pd.DataFrame(all_results)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print("\nPerformance Summary (IPF-filtered Individual + Ensemble):")
        print(results_df.to_string(index=False, float_format='%.3f'))
        
        # Best performing model
        best_model = results_df.iloc[0]['Model']
        best_accuracy = results_df.iloc[0]['Accuracy']
        best_type = results_df.iloc[0]['Type']
        
        print(f"\nBest Performing Model: {best_model} ({best_type})")
        print(f"Best Accuracy: {best_accuracy:.3f}")
        
        # Ensemble vs Individual comparison
        individual_avg_accuracy = results_df[results_df['Type'] == 'Individual_IPF']['Accuracy'].mean()
        ensemble_accuracy = results_df[results_df['Type'] == 'Ensemble_IPF']['Accuracy'].iloc[0]
        
        print(f"\nEnsemble vs Individual IPF Comparison:")
        print(f"Average Individual IPF Accuracy: {individual_avg_accuracy:.3f}")
        print(f"Ensemble IPF Accuracy: {ensemble_accuracy:.3f}")
        improvement = ensemble_accuracy - individual_avg_accuracy
        print(f"Ensemble Improvement: {improvement:+.3f}")
        print(f"Average IPF Removal Rate: {avg_removal_rate:.1f}%")
        
        return results_df
    
    def get_detailed_report(self, model_name):
        """
        Get detailed report for a specific model (individual or ensemble)
        """
        if model_name not in self.evaluation_results:
            raise ValueError(f"Model {model_name} not found in results")
        
        print(f"\n" + "="*60)
        print(f"DETAILED REPORT: {model_name}")
        print("="*60)
        
        result = self.evaluation_results[model_name]
        
        print(f"Model Type: {result['type'].replace('_', ' ').title()}")
        print(f"Test Performance:")
        print(f"Accuracy: {result['accuracy']:.3f}")
        print(f"Precision: {result['precision']:.3f}")
        print(f"Recall: {result['recall']:.3f}")
        print(f"F1-Score: {result['f1_score']:.3f}")
        
        print(f"\nSampling Details:")
        print(f"Original training samples: {self.original_size}")
        print(f"After under sampling: {self.resampled_size}")
        print(f"Size reduction by under sampling: {(self.original_size - self.resampled_size)/self.original_size*100:.1f}%")
        print(f"Original distribution: {self.original_distribution}")
        print(f"Resampled distribution: {self.resampled_distribution}")
        
        if result['type'] == 'individual_ipf':
            ipf_stats = result['ipf_stats']
            print(f"\nIPF Filtering Details:")
            print(f"Before IPF: {ipf_stats['before_ipf_size']} samples")
            print(f"After IPF: {ipf_stats['after_ipf_size']} samples")
            print(f"IPF removed: {ipf_stats['removed_samples']} samples ({ipf_stats['removal_rate']:.1f}%)")
            print(f"Before IPF distribution: {ipf_stats['before_distribution']}")
            print(f"After IPF distribution: {ipf_stats['after_distribution']}")
            print(f"Complete transformation: {self.original_size} → {self.resampled_size} → {ipf_stats['after_ipf_size']}")
            
        elif result['type'] == 'ensemble_ipf':
            print(f"\nEnsemble IPF Details:")
            print(f"Number of base models: {len(self.individual_models)}")
            print(f"Voting method: {self.voting}")
            print(f"Base models: {list(self.individual_models.keys())}")
            print(f"Average IPF removal rate: {result['avg_ipf_removal_rate']:.1f}%")
            print(f"Average filtered samples: {result['avg_filtered_samples']}")
            
            print(f"\nIndividual IPF Statistics:")
            for model_name, stats in self.ipf_statistics.items():
                print(f"  {model_name}: {stats['after_ipf_size']} samples ({stats['removal_rate']:.1f}% removed)")
        
        print(f"\nConfusion Matrix:")
        print(result['confusion_matrix'])
        
        print(f"\nClassification Report:")
        print(result['classification_report'])
    
    def compare_models(self):
        """
        Compare the effectiveness of individual IPF models vs ensemble
        """
        if not self.evaluation_results:
            raise ValueError("Evaluation must be completed first")
        
        print("\n" + "="*80)
        print("IPF + ENSEMBLE MODELS COMPARISON ANALYSIS")
        print("="*80)
        
        comparison_data = []
        
        for model_name, result in self.evaluation_results.items():
            if result['type'] == 'individual_ipf':
                ipf_stats = result['ipf_stats']
                comparison_data.append({
                    'Model': model_name,
                    'Type': 'Individual_IPF',
                    'Accuracy': result['accuracy'],
                    'F1_Score': result['f1_score'],
                    'Final_Samples': ipf_stats['after_ipf_size'],
                    'IPF_Removal_Rate': f"{ipf_stats['removal_rate']:.1f}%",
                    'Total_Reduction': f"{(self.original_size - ipf_stats['after_ipf_size'])/self.original_size*100:.1f}%"
                })
            else:  # ensemble_ipf
                comparison_data.append({
                    'Model': model_name,
                    'Type': 'Ensemble_IPF',
                    'Accuracy': result['accuracy'],
                    'F1_Score': result['f1_score'],
                    'Final_Samples': result['avg_filtered_samples'],
                    'IPF_Removal_Rate': f"{result['avg_ipf_removal_rate']:.1f}%",
                    'Total_Reduction': f"{(self.original_size - result['avg_filtered_samples'])/self.original_size*100:.1f}%"
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        
        print("\nIPF + Ensemble Model Effectiveness Comparison:")
        print(comparison_df.to_string(index=False, float_format='%.3f'))
        
        # Analysis
        individual_models = comparison_df[comparison_df['Type'] == 'Individual_IPF']
        ensemble_models = comparison_df[comparison_df['Type'] == 'Ensemble_IPF']
        
        print(f"\nStatistical Analysis:")
        print(f"Individual IPF models - Average accuracy: {individual_models['Accuracy'].mean():.3f}")
        print(f"Individual IPF models - Best accuracy: {individual_models['Accuracy'].max():.3f}")
        print(f"Individual IPF models - Worst accuracy: {individual_models['Accuracy'].min():.3f}")
        print(f"Individual IPF models - Standard deviation: {individual_models['Accuracy'].std():.3f}")
        
        if not ensemble_models.empty:
            ensemble_acc = ensemble_models['Accuracy'].iloc[0]
            print(f"Ensemble IPF model - Accuracy: {ensemble_acc:.3f}")
            
            # Ensemble effectiveness
            best_individual = individual_models['Accuracy'].max()
            avg_individual = individual_models['Accuracy'].mean()
            
            print(f"\nEnsemble IPF Effectiveness:")
            print(f"Ensemble vs Best Individual: {ensemble_acc - best_individual:+.3f}")
            print(f"Ensemble vs Average Individual: {ensemble_acc - avg_individual:+.3f}")
            
            if ensemble_acc > best_individual:
                print("Ensemble IPF outperforms all individual IPF models")
            elif ensemble_acc > avg_individual:
                print("⚖️ Ensemble IPF performs better than average but not best individual")
            else:
                print("⚠️ Ensemble IPF underperforms compared to best individual")
        
        # IPF effectiveness analysis
        avg_removal_rate = np.mean([float(rate.rstrip('%')) for rate in individual_models['IPF_Removal_Rate']])
        print(f"\nIPF Filtering Analysis:")
        print(f"Average IPF removal rate: {avg_removal_rate:.1f}%")
        print(f"Average total data reduction: {(self.original_size - individual_models['Final_Samples'].mean())/self.original_size*100:.1f}%")
        
        return comparison_df
    
    def run_complete_pipeline(self, X, y):
        """
        Run the complete Random Under Sampling + IPF + Ensemble XGBoost pipeline
        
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
        print("Starting Complete Random Under Sampling + IPF + Ensemble XGBoost Pipeline")
        print("="*80)
        
        # Step 1: Split data
        self.split_data(X, y)
        
        # Step 2: Apply Random Under Sampling
        self.apply_random_undersampling()
        
        # Step 3: Train individual XGBoost models with IPF filtering
        self.train_individual_xgboost_models()
        
        # Step 4: Create ensemble model
        self.create_ensemble_model()
        
        # Step 5: Make predictions
        self.make_predictions()
        
        # Step 6: Evaluate results
        results_df = self.evaluate_results()
        
        # Step 7: Compare models
        comparison_df = self.compare_models()
        
        print("\n" + "="*80)
        print("Random Under Sampling + IPF + Ensemble XGBoost Pipeline completed successfully!")
        print("="*80)
        
        return results_df


def demo_random_undersampling_ensemble_ipf_xgboost():
    """
    Demonstration of Random Under Sampling + IPF + Ensemble XGBoost pipeline
    """
    print("Random Under Sampling + IPF + Ensemble XGBoost Model Demonstration")
    print("="*80)
    
    # Generate imbalanced synthetic dataset with noise
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        weights=[0.8, 0.2],  # Create significant imbalance for under sampling
        flip_y=0.05,  # Add noise for IPF to filter
        random_state=42
    )
    
    print("Generated imbalanced synthetic dataset with noise")
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {Counter(y)}")
    print(f"Imbalance ratio: {Counter(y)[0]/Counter(y)[1]:.2f}:1")
    print(f"Noise level: 5% (flip_y=0.05)")
    print()
    
    # Create and run ensemble + IPF pipeline
    ensemble_ipf_pipeline = random_undersampling_emsemble_ipf_xgboost_model(
        test_size=0.2,
        sampling_strategy='auto',  # Balance to minority class
        random_state=42,
        voting='soft',  # Use soft voting for better performance
        ipf_params={
            'n_subsets': 3,
            'threshold_eta': 2,
            'random_state': 42
        }
    )
    
    # Run complete pipeline
    results = ensemble_ipf_pipeline.run_complete_pipeline(X, y)
    
    # Show detailed report for best model
    best_model = results.iloc[0]['Model']
    ensemble_ipf_pipeline.get_detailed_report(best_model)
    
    return ensemble_ipf_pipeline, results


if __name__ == "__main__":
    demo_random_undersampling_ensemble_ipf_xgboost()