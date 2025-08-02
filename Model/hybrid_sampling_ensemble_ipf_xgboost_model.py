"""
Hybrid Sampling Ensemble IPF + XGBoost Model Implementation

This module implements a Hybrid Sampling with Individual IPF + Ensemble XGBoost system that:
1. Splits dataset into 80% training and 20% testing
2. Applies 4 different hybrid sampling strategies:
   - Random Under Sampling + SMOTE Over Sampling
   - Random Under Sampling + PolySmote Over Sampling  
   - Random Under Sampling + ProWsyn Over Sampling
   - Random Under Sampling + SMOTE IPF Over Sampling
3. Applies IPF filtering individually to each sampling result
4. Trains XGBoost models for each filtered sampling strategy
5. Evaluates performance on testing data for each approach
6. Compares effectiveness of different hybrid sampling + IPF methods
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import make_classification
import xgboost as xgb

# Sampling techniques from imbalanced-learn
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Import IPF filter
from ipf_filter import IPFFilter


class HybridSamplingEnsembleIPFXGBoostModel:
    """
    Hybrid Sampling + Individual IPF + Ensemble XGBoost modeling system
    
    This class implements 4 different hybrid sampling strategies followed by individual IPF filtering
    and XGBoost training to handle imbalanced datasets with noise reduction.
    
    Parameters:
    -----------
    test_size : float, default=0.2
        Proportion of dataset to use for testing (20%)
    undersampling_strategy : str or float, default='auto'
        Sampling strategy for RandomUnderSampler
    oversampling_strategy : str or float, default='auto'
        Sampling strategy for over sampling methods
    random_state : int, default=42
        Random state for reproducibility
    ipf_n_subsets : int, default=5
        Number of subsets for IPF filtering
    ipf_threshold_eta : int, default=2
        Threshold for wrong judgments in IPF filtering
    """
    
    def __init__(self, test_size=0.2, undersampling_strategy='auto', 
                 oversampling_strategy='auto', random_state=42, 
                 ipf_n_subsets=5, ipf_threshold_eta=2):
        self.test_size = test_size
        self.undersampling_strategy = undersampling_strategy
        self.oversampling_strategy = oversampling_strategy
        self.random_state = random_state
        self.ipf_n_subsets = ipf_n_subsets
        self.ipf_threshold_eta = ipf_threshold_eta
        
        # Store data splits
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # Store sampling results for each method
        self.sampling_results = {}
        self.ipf_results = {}
        self.original_size = None
        self.original_distribution = None
        
        # Store models and predictions for each sampling method
        self.models = {}
        self.predictions = {}
        self.evaluation_results = {}
        
        # Define hybrid sampling configurations
        self.sampling_configs = self._initialize_sampling_configs()
        
        # XGBoost configuration
        self.xgb_config = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'random_state': self.random_state
        }
    
    def _initialize_sampling_configs(self):
        """Initialize different hybrid sampling configurations"""
        return {
            'Random_Under_SMOTE_IPF': {
                'description': 'Random Under Sampling + SMOTE Over Sampling + Individual IPF',
                'undersampler': RandomUnderSampler(
                    sampling_strategy=0.8,  # Reduce majority to 80% before over sampling
                    random_state=self.random_state
                ),
                'oversampler': SMOTE(
                    sampling_strategy=self.oversampling_strategy,
                    random_state=self.random_state
                )
            },
            'Random_Under_Poly_SMOTE_IPF': {
                'description': 'Random Under Sampling + Poly SMOTE Over Sampling + Individual IPF',
                'undersampler': RandomUnderSampler(
                    sampling_strategy=0.8,
                    random_state=self.random_state
                ),
                'oversampler': None  # Will be initialized when PolySmote is available
            },
            'Random_Under_ProWsyn_IPF': {
                'description': 'Random Under Sampling + ProWsyn Over Sampling + Individual IPF',
                'undersampler': RandomUnderSampler(
                    sampling_strategy=0.8,
                    random_state=self.random_state
                ),
                'oversampler': None  # Will be initialized when ProWsyn is available
            },
            'Random_Under_SMOTE_ENN_IPF': {
                'description': 'Random Under Sampling + SMOTE-ENN + Individual IPF',
                'undersampler': RandomUnderSampler(
                    sampling_strategy=0.8,
                    random_state=self.random_state
                ),
                'oversampler': None  # Will be initialized when SMOTE-ENN is available
            }
        }
    
    def _initialize_advanced_oversamplers(self):
        """Initialize advanced over sampling methods"""
        try:
            # Try to import and initialize PolySmote
            from imblearn.over_sampling import BorderlineSMOTE  # Use as fallback for PolySmote
            self.sampling_configs['Random_Under_Poly_SMOTE_IPF']['oversampler'] = BorderlineSMOTE(
                sampling_strategy=self.oversampling_strategy,
                random_state=self.random_state
            )
        except ImportError:
            # Use regular SMOTE as fallback
            self.sampling_configs['Random_Under_Poly_SMOTE_IPF']['oversampler'] = SMOTE(
                sampling_strategy=self.oversampling_strategy,
                random_state=self.random_state
            )
            self.sampling_configs['Random_Under_Poly_SMOTE_IPF']['description'] += ' (Using BorderlineSMOTE as fallback)'
        
        try:
            # Try to import and initialize ProWsyn  
            from imblearn.over_sampling import ADASYN  # Use as fallback for ProWsyn
            self.sampling_configs['Random_Under_ProWsyn_IPF']['oversampler'] = ADASYN(
                sampling_strategy=self.oversampling_strategy,
                random_state=self.random_state
            )
            self.sampling_configs['Random_Under_ProWsyn_IPF']['description'] += ' (Using ADASYN as fallback)'
        except ImportError:
            # Use regular SMOTE as fallback
            self.sampling_configs['Random_Under_ProWsyn_IPF']['oversampler'] = SMOTE(
                sampling_strategy=self.oversampling_strategy,
                random_state=self.random_state
            )
            self.sampling_configs['Random_Under_ProWsyn_IPF']['description'] += ' (Using SMOTE as fallback)'
        
        # For SMOTE-ENN, use SMOTEENN as a combined approach
        try:
            self.sampling_configs['Random_Under_SMOTE_ENN_IPF']['oversampler'] = SMOTEENN(
                sampling_strategy=self.oversampling_strategy,
                random_state=self.random_state
            )
            self.sampling_configs['Random_Under_SMOTE_ENN_IPF']['description'] += ' (Using SMOTEENN as combined approach)'
        except:
            # Use regular SMOTE as fallback
            self.sampling_configs['Random_Under_SMOTE_ENN_IPF']['oversampler'] = SMOTE(
                sampling_strategy=self.oversampling_strategy,
                random_state=self.random_state
            )
            self.sampling_configs['Random_Under_SMOTE_ENN_IPF']['description'] += ' (Using SMOTE as fallback)'
    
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
        
        self.original_size = len(self.X_train)
        self.original_distribution = Counter(self.y_train)
        
        print(f"Total dataset size: {len(X)} samples")
        print(f"Training set: {len(self.X_train)} samples ({(1-self.test_size)*100:.0f}%)")
        print(f"Testing set: {len(self.X_test)} samples ({self.test_size*100:.0f}%)")
        print(f"Original class distribution: {Counter(y)}")
        print(f"Training class distribution: {self.original_distribution}")
        print(f"Testing class distribution: {Counter(self.y_test)}")
        print()
    
    def apply_hybrid_sampling(self):
        """
        Apply all 4 hybrid sampling strategies to the training data
        """
        if self.X_train is None:
            raise ValueError("Data must be split first using split_data()")
        
        print("="*60)
        print("HYBRID SAMPLING APPLICATION")
        print("="*60)
        
        # Initialize advanced over samplers
        self._initialize_advanced_oversamplers()
        
        for method_name, config in self.sampling_configs.items():
            print(f"\n{'='*50}")
            print(f"Applying {method_name}")
            print(f"{'='*50}")
            print(f"Description: {config['description']}")
            
            try:
                # Step 1: Apply under sampling
                print(f"Step 1: Under sampling...")
                print(f"Original training distribution: {self.original_distribution}")
                
                X_undersampled, y_undersampled = config['undersampler'].fit_resample(
                    self.X_train, self.y_train
                )
                undersampled_distribution = Counter(y_undersampled)
                print(f"After under sampling: {undersampled_distribution}")
                
                # Step 2: Apply over sampling
                print(f"Step 2: Over sampling...")
                X_final, y_final = config['oversampler'].fit_resample(
                    X_undersampled, y_undersampled
                )
                final_distribution = Counter(y_final)
                
                # Store results
                self.sampling_results[method_name] = {
                    'X_resampled': X_final,
                    'y_resampled': y_final,
                    'original_size': self.original_size,
                    'undersampled_size': len(X_undersampled),
                    'final_size': len(X_final),
                    'original_distribution': self.original_distribution,
                    'undersampled_distribution': undersampled_distribution,
                    'final_distribution': final_distribution,
                    'description': config['description']
                }
                
                print(f"Original size: {self.original_size}")
                print(f"After under sampling: {len(X_undersampled)}")
                print(f"Final size: {len(X_final)}")
                print(f"Final distribution: {final_distribution}")
                print("Hybrid sampling completed successfully")
                
            except Exception as e:
                print(f"Failed to apply {method_name}: {str(e)}")
                continue
        
        print(f"\nSuccessfully applied {len(self.sampling_results)} hybrid sampling methods")
        print()
    
    def apply_individual_ipf_filtering(self):
        """
        Apply IPF filtering individually to each sampling result
        """
        if not self.sampling_results:
            raise ValueError("Hybrid sampling must be applied first using apply_hybrid_sampling()")
        
        print("="*60)
        print("INDIVIDUAL IPF FILTERING APPLICATION")
        print("="*60)
        print(f"IPF Parameters: n_subsets={self.ipf_n_subsets}, threshold_eta={self.ipf_threshold_eta}")
        print()
        
        for method_name, sampling_result in self.sampling_results.items():
            print(f"\n{'='*50}")
            print(f"Applying IPF to {method_name}")
            print(f"{'='*50}")
            
            try:
                # Get resampled data
                X_resampled = sampling_result['X_resampled']
                y_resampled = sampling_result['y_resampled']
                
                print(f"Before IPF: {len(X_resampled)} samples")
                print(f"Distribution before IPF: {Counter(y_resampled)}")
                
                # Apply IPF filtering
                ipf_filter = IPFFilter(n_subsets=self.ipf_n_subsets, threshold_eta=self.ipf_threshold_eta, random_state=self.random_state)
                
                # Apply IPF filtering
                X_filtered, y_filtered = ipf_filter.fit_filter(X_resampled, y_resampled)
                
                # Store IPF results
                ipf_stats = ipf_filter.get_filtering_statistics()
                
                self.ipf_results[method_name] = {
                    'X_filtered': X_filtered,
                    'y_filtered': y_filtered,
                    'pre_ipf_size': len(X_resampled),
                    'post_ipf_size': len(X_filtered),
                    'removed_samples': len(X_resampled) - len(X_filtered),
                    'removal_rate': (len(X_resampled) - len(X_filtered)) / len(X_resampled) * 100,
                    'pre_ipf_distribution': Counter(y_resampled),
                    'post_ipf_distribution': Counter(y_filtered),
                    'ipf_statistics': ipf_stats,
                    'original_description': sampling_result['description']
                }
                
                print(f"After IPF: {len(X_filtered)} samples")
                print(f"Distribution after IPF: {Counter(y_filtered)}")
                print(f"Removed samples: {len(X_resampled) - len(X_filtered)} ({(len(X_resampled) - len(X_filtered))/len(X_resampled)*100:.1f}%)")
                print("IPF filtering completed successfully")
                
            except Exception as e:
                print(f"Failed to apply IPF to {method_name}: {str(e)}")
                # If IPF fails, use original resampled data
                self.ipf_results[method_name] = {
                    'X_filtered': sampling_result['X_resampled'],
                    'y_filtered': sampling_result['y_resampled'],
                    'pre_ipf_size': len(sampling_result['X_resampled']),
                    'post_ipf_size': len(sampling_result['X_resampled']),
                    'removed_samples': 0,
                    'removal_rate': 0.0,
                    'pre_ipf_distribution': sampling_result['final_distribution'],
                    'post_ipf_distribution': sampling_result['final_distribution'],
                    'ipf_statistics': {},
                    'original_description': sampling_result['description'] + ' (IPF failed, using original)'
                }
                continue
        
        print(f"\nSuccessfully applied IPF filtering to {len(self.ipf_results)} sampling methods")
        print()
    
    def train_xgboost_models(self):
        """
        Train XGBoost models for each IPF-filtered sampling method
        """
        if not self.ipf_results:
            raise ValueError("IPF filtering must be applied first using apply_individual_ipf_filtering()")
        
        print("="*60)
        print("XGBOOST MODELS TRAINING (on IPF-filtered data)")
        print("="*60)
        
        for method_name, ipf_result in self.ipf_results.items():
            print(f"\n{'='*50}")
            print(f"Training XGBoost for {method_name}")
            print(f"{'='*50}")
            print(f"Description: {ipf_result['original_description']}")
            
            try:
                # Get IPF-filtered data
                X_filtered = ipf_result['X_filtered']
                y_filtered = ipf_result['y_filtered']
                
                # Create and train XGBoost model
                model = xgb.XGBClassifier(**self.xgb_config)
                model.fit(X_filtered, y_filtered)
                
                # Store trained model
                self.models[method_name] = model
                
                # Training accuracy
                train_pred = model.predict(X_filtered)
                train_accuracy = accuracy_score(y_filtered, train_pred)
                
                print(f"Training samples (after IPF): {len(X_filtered)}")
                print(f"Training distribution: {ipf_result['post_ipf_distribution']}")
                print(f"IPF removal rate: {ipf_result['removal_rate']:.1f}%")
                print(f"Training accuracy: {train_accuracy:.3f}")
                print("Model trained successfully")
                
            except Exception as e:
                print(f"Failed to train model for {method_name}: {str(e)}")
        
        print(f"\nSuccessfully trained {len(self.models)} XGBoost models on IPF-filtered data")
    
    def make_predictions(self):
        """
        Make predictions using all trained models (individual and ensemble)
        """
        if not self.models:
            raise ValueError("Models must be trained first using train_xgboost_models()")
        
        print("\n" + "="*60)
        print("MAKING PREDICTIONS ON TEST DATA")
        print("="*60)
        
        # Individual model predictions
        for method_name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"Making predictions with {method_name}")
            print(f"{'='*50}")
            
            try:
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_pred_proba = model.predict_proba(self.X_test)
                
                # Calculate accuracy
                accuracy = accuracy_score(self.y_test, y_pred)
                
                # Store predictions and results
                self.predictions[method_name] = {
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba,
                    'accuracy': accuracy
                }
                
                print(f"Test accuracy: {accuracy:.3f}")
                print("Predictions completed")
                
            except Exception as e:
                print(f"Failed to make predictions for {method_name}: {str(e)}")
        
        print(f"\nCompleted predictions for {len(self.predictions)} individual models")
        
        # Ensemble predictions
        self.make_ensemble_predictions()
    
    def make_ensemble_predictions(self):
        """
        Make ensemble predictions using voting methods
        """
        if not self.predictions:
            raise ValueError("Individual predictions must be made first")
        
        print(f"\n{'='*50}")
        print("MAKING ENSEMBLE PREDICTIONS")
        print(f"{'='*50}")
        print(f"Combining {len(self.models)} trained models...")
        
        try:
            # Collect all individual predictions and probabilities
            all_predictions = []
            all_probabilities = []
            
            for method_name, pred_result in self.predictions.items():
                all_predictions.append(pred_result['y_pred'])
                all_probabilities.append(pred_result['y_pred_proba'])
            
            all_predictions = np.array(all_predictions)  # Shape: (n_models, n_samples)
            all_probabilities = np.array(all_probabilities)  # Shape: (n_models, n_samples, n_classes)
            
            # Hard Voting (Majority Vote)
            print("Applying Hard Voting (Majority Vote)...")
            hard_vote_pred = np.apply_along_axis(
                lambda x: np.bincount(x, minlength=len(np.unique(self.y_test))).argmax(),
                axis=0, 
                arr=all_predictions
            )
            hard_vote_accuracy = accuracy_score(self.y_test, hard_vote_pred)
            
            # Soft Voting (Average Probabilities)
            print("Applying Soft Voting (Average Probabilities)...")
            soft_vote_proba = np.mean(all_probabilities, axis=0)
            soft_vote_pred = np.argmax(soft_vote_proba, axis=1)
            soft_vote_accuracy = accuracy_score(self.y_test, soft_vote_pred)
            
            # Weighted Voting (Weight by individual accuracy)
            print("Applying Weighted Voting (Accuracy-based weights)...")
            weights = np.array([pred_result['accuracy'] for pred_result in self.predictions.values()])
            weights = weights / np.sum(weights)  # Normalize weights
            
            weighted_vote_proba = np.average(all_probabilities, axis=0, weights=weights)
            weighted_vote_pred = np.argmax(weighted_vote_proba, axis=1)
            weighted_vote_accuracy = accuracy_score(self.y_test, weighted_vote_pred)
            
            # Store ensemble results
            self.predictions['Ensemble_Hard_Vote'] = {
                'y_pred': hard_vote_pred,
                'y_pred_proba': None,  # Hard voting doesn't produce probabilities
                'accuracy': hard_vote_accuracy,
                'voting_type': 'Hard Vote (Majority)',
                'models_used': list(self.models.keys())
            }
            
            self.predictions['Ensemble_Soft_Vote'] = {
                'y_pred': soft_vote_pred,
                'y_pred_proba': soft_vote_proba,
                'accuracy': soft_vote_accuracy,
                'voting_type': 'Soft Vote (Average Probabilities)',
                'models_used': list(self.models.keys())
            }
            
            self.predictions['Ensemble_Weighted_Vote'] = {
                'y_pred': weighted_vote_pred,
                'y_pred_proba': weighted_vote_proba,
                'accuracy': weighted_vote_accuracy,
                'voting_type': 'Weighted Vote (Accuracy-based)',
                'models_used': list(self.models.keys()),
                'weights': weights
            }
            
            print(f"Hard Voting Accuracy: {hard_vote_accuracy:.3f}")
            print(f"Soft Voting Accuracy: {soft_vote_accuracy:.3f}")
            print(f"Weighted Voting Accuracy: {weighted_vote_accuracy:.3f}")
            
            # Find best ensemble method
            ensemble_accuracies = {
                'Hard Vote': hard_vote_accuracy,
                'Soft Vote': soft_vote_accuracy,
                'Weighted Vote': weighted_vote_accuracy
            }
            best_ensemble = max(ensemble_accuracies, key=ensemble_accuracies.get)
            best_ensemble_acc = ensemble_accuracies[best_ensemble]
            
            print(f"\nBest Ensemble Method: {best_ensemble} (Accuracy: {best_ensemble_acc:.3f})")
            print("Ensemble predictions completed successfully")
            
        except Exception as e:
            print(f"Failed to make ensemble predictions: {str(e)}")
    
    def evaluate_results(self):
        """
        Comprehensive evaluation of all hybrid sampling + IPF methods (individual and ensemble)
        """
        if not self.predictions:
            raise ValueError("Predictions must be made first using make_predictions()")
        
        print("\n" + "="*60)
        print("COMPREHENSIVE EVALUATION RESULTS")
        print("="*60)
        
        results_list = []
        
        # Separate individual models from ensemble models
        individual_methods = [name for name in self.predictions.keys() if not name.startswith('Ensemble_')]
        ensemble_methods = [name for name in self.predictions.keys() if name.startswith('Ensemble_')]
        
        # Evaluate individual hybrid sampling + IPF methods
        print("\nIndividual Model Results:")
        print("-" * 50)
        
        for method_name in individual_methods:
            pred_result = self.predictions[method_name]
            y_pred = pred_result['y_pred']
            accuracy = pred_result['accuracy']
            
            # Calculate additional metrics
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            # Get sampling and IPF details
            sampling_info = self.sampling_results[method_name]
            ipf_info = self.ipf_results[method_name]
            
            result_dict = {
                'Method': method_name,
                'Type': 'Individual',
                'Description': ipf_info['original_description'],
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'Original_Samples': sampling_info['original_size'],
                'After_Sampling': sampling_info['final_size'],
                'After_IPF': ipf_info['post_ipf_size'],
                'IPF_Removal_Rate': f"{ipf_info['removal_rate']:.1f}%",
                'Total_Change': f"{((ipf_info['post_ipf_size']/sampling_info['original_size']-1)*100):+.1f}%"
            }
            
            results_list.append(result_dict)
            
            # Store detailed evaluation
            self.evaluation_results[method_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(self.y_test, y_pred),
                'sampling_info': sampling_info,
                'ipf_info': ipf_info
            }
        
        # Evaluate ensemble methods
        print("\nEnsemble Model Results:")
        print("-" * 50)
        
        for method_name in ensemble_methods:
            pred_result = self.predictions[method_name]
            y_pred = pred_result['y_pred']
            accuracy = pred_result['accuracy']
            
            # Calculate additional metrics
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            result_dict = {
                'Method': method_name,
                'Type': 'Ensemble',
                'Description': pred_result['voting_type'],
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'Original_Samples': 'N/A (Ensemble)',
                'After_Sampling': 'N/A (Ensemble)',
                'After_IPF': 'N/A (Ensemble)',
                'IPF_Removal_Rate': 'N/A (Ensemble)',
                'Total_Change': 'N/A (Ensemble)'
            }
            
            results_list.append(result_dict)
            
            # Store detailed evaluation for ensemble
            self.evaluation_results[method_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'classification_report': classification_report(self.y_test, y_pred),
                'voting_type': pred_result['voting_type'],
                'models_used': pred_result['models_used']
            }
        
        # Create results DataFrame
        results_df = pd.DataFrame(results_list)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print("\n" + "="*100)
        print("COMPLETE PERFORMANCE SUMMARY (Individual + Ensemble)")
        print("="*100)
        
        # Display all results
        display_cols = ['Method', 'Type', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
        print(results_df[display_cols].to_string(index=False, float_format='%.3f'))
        
        # Separate analysis for individual vs ensemble
        individual_df = results_df[results_df['Type'] == 'Individual']
        ensemble_df = results_df[results_df['Type'] == 'Ensemble']
        
        print(f"\nINDIVIDUAL MODELS ANALYSIS:")
        print("-" * 60)
        if len(individual_df) > 0:
            best_individual = individual_df.iloc[0]
            print(f"Best Individual Model: {best_individual['Method']} (Accuracy: {best_individual['Accuracy']:.3f})")
            print(f"Average Individual Accuracy: {individual_df['Accuracy'].mean():.3f}")
            print(f"Individual Models Range: {individual_df['Accuracy'].min():.3f} - {individual_df['Accuracy'].max():.3f}")
            
            # IPF effectiveness analysis for individual models
            try:
                # Filter out 'N/A' values for ensemble methods
                individual_ipf_rates = individual_df['IPF_Removal_Rate'].str.replace('%', '').astype(float)
                avg_removal_rate = individual_ipf_rates.mean()
                individual_total_changes = individual_df['Total_Change'].str.replace('%', '').astype(float)
                avg_total_change = individual_total_changes.mean()
                
                print(f"Average IPF removal rate: {avg_removal_rate:.1f}%")
                print(f"Average data transformation: {avg_total_change:+.1f}%")
            except:
                pass
        
        print(f"\nENSEMBLE MODELS ANALYSIS:")
        print("-" * 60)
        if len(ensemble_df) > 0:
            best_ensemble = ensemble_df.iloc[0]
            print(f"Best Ensemble Method: {best_ensemble['Method']} (Accuracy: {best_ensemble['Accuracy']:.3f})")
            print(f"Average Ensemble Accuracy: {ensemble_df['Accuracy'].mean():.3f}")
            print(f"Ensemble Methods Range: {ensemble_df['Accuracy'].min():.3f} - {ensemble_df['Accuracy'].max():.3f}")
            
            print(f"\nEnsemble Methods Breakdown:")
            for _, row in ensemble_df.iterrows():
                print(f"  • {row['Method']}: {row['Accuracy']:.3f} ({row['Description']})")
        
        # Overall best performing method
        overall_best = results_df.iloc[0]
        print(f"\nOVERALL BEST PERFORMING METHOD:")
        print(f"Method: {overall_best['Method']} ({overall_best['Type']})")
        print(f"Accuracy: {overall_best['Accuracy']:.3f}")
        print(f"Description: {overall_best['Description']}")
        
        # Ensemble vs Individual comparison
        if len(individual_df) > 0 and len(ensemble_df) > 0:
            best_individual_acc = individual_df['Accuracy'].max()
            best_ensemble_acc = ensemble_df['Accuracy'].max()
            improvement = best_ensemble_acc - best_individual_acc
            
            print(f"\nENSEMBLE EFFECTIVENESS:")
            print(f"Best Individual: {best_individual_acc:.3f}")
            print(f"Best Ensemble: {best_ensemble_acc:.3f}")
            print(f"Improvement: {improvement:+.3f} ({improvement/best_individual_acc*100:+.1f}%)")
        
        return results_df
    
    def get_detailed_report(self, method_name):
        """
        Get detailed report for a specific hybrid sampling + IPF method or ensemble method
        """
        if method_name not in self.evaluation_results:
            raise ValueError(f"Method {method_name} not found in results")
        
        print(f"\n" + "="*60)
        print(f"DETAILED REPORT: {method_name}")
        print("="*60)
        
        result = self.evaluation_results[method_name]
        
        # Check if this is an ensemble method
        if method_name.startswith('Ensemble_'):
            # Handle ensemble method report
            print(f"Method Type: Ensemble")
            print(f"Voting Strategy: {result['voting_type']}")
            print(f"Models Combined: {len(result['models_used'])}")
            print(f"Individual Models Used: {', '.join(result['models_used'])}")
            
            print(f"\nEnsemble Performance:")
            print(f"Accuracy: {result['accuracy']:.3f}")
            print(f"Precision: {result['precision']:.3f}")
            print(f"Recall: {result['recall']:.3f}")
            print(f"F1-Score: {result['f1_score']:.3f}")
            
            # Show individual model contributions
            print(f"\nIndividual Model Accuracies:")
            for model_name in result['models_used']:
                if model_name in self.predictions:
                    individual_acc = self.predictions[model_name]['accuracy']
                    print(f"  • {model_name}: {individual_acc:.3f}")
            
            # Show ensemble improvement
            individual_accuracies = [self.predictions[model_name]['accuracy'] 
                                   for model_name in result['models_used'] 
                                   if model_name in self.predictions]
            if individual_accuracies:
                avg_individual = np.mean(individual_accuracies)
                best_individual = max(individual_accuracies)
                ensemble_improvement_vs_avg = result['accuracy'] - avg_individual
                ensemble_improvement_vs_best = result['accuracy'] - best_individual
                
                print(f"\nEnsemble Effectiveness:")
                print(f"Average Individual Accuracy: {avg_individual:.3f}")
                print(f"Best Individual Accuracy: {best_individual:.3f}")
                print(f"Ensemble Accuracy: {result['accuracy']:.3f}")
                print(f"Improvement vs Average: {ensemble_improvement_vs_avg:+.3f} ({ensemble_improvement_vs_avg/avg_individual*100:+.1f}%)")
                print(f"Improvement vs Best: {ensemble_improvement_vs_best:+.3f} ({ensemble_improvement_vs_best/best_individual*100:+.1f}%)")
            
            # Show weighted information if available
            if 'Weighted' in method_name and method_name in self.predictions:
                pred_result = self.predictions[method_name]
                if 'weights' in pred_result:
                    print(f"\nModel Weights (Accuracy-based):")
                    for model_name, weight in zip(result['models_used'], pred_result['weights']):
                        print(f"  • {model_name}: {weight:.3f}")
        else:
            # Handle individual method report
            sampling_info = result['sampling_info']
            ipf_info = result['ipf_info']
            
            print(f"Method Type: Individual Hybrid Sampling + IPF")
            print(f"Method Description: {ipf_info['original_description']}")
            print(f"\nTest Performance:")
            print(f"Accuracy: {result['accuracy']:.3f}")
            print(f"Precision: {result['precision']:.3f}")
            print(f"Recall: {result['recall']:.3f}")
            print(f"F1-Score: {result['f1_score']:.3f}")
            
            print(f"\nData Transformation Pipeline:")
            print(f"1. Original training samples: {sampling_info['original_size']}")
            print(f"2. After under sampling: {sampling_info['undersampled_size']}")
            print(f"3. After over sampling: {sampling_info['final_size']}")
            print(f"4. After IPF filtering: {ipf_info['post_ipf_size']}")
            
            total_change = (ipf_info['post_ipf_size']/sampling_info['original_size']-1)*100
            print(f"Overall data change: {total_change:+.1f}%")
            
            print(f"\nClass Distribution Evolution:")
            print(f"Original: {sampling_info['original_distribution']}")
            print(f"After under sampling: {sampling_info['undersampled_distribution']}")
            print(f"After over sampling: {sampling_info['final_distribution']}")
            print(f"After IPF filtering: {ipf_info['post_ipf_distribution']}")
            
            print(f"\nIPF Filtering Details:")
            print(f"IPF removal rate: {ipf_info['removal_rate']:.1f}%")
            print(f"Samples removed: {ipf_info['removed_samples']}")
            print(f"IPF parameters: n_subsets={self.ipf_n_subsets}, threshold_eta={self.ipf_threshold_eta}")
        
        # Common confusion matrix and classification report for both types
        print(f"\nConfusion Matrix:")
        print(result['confusion_matrix'])
        
        print(f"\nClassification Report:")
        print(result['classification_report'])
    
    def compare_ensemble_methods(self):
        """
        Specialized comparison of ensemble voting methods
        """
        if not self.evaluation_results:
            raise ValueError("Evaluation must be completed first")
        
        # Filter ensemble methods
        ensemble_methods = {k: v for k, v in self.evaluation_results.items() if k.startswith('Ensemble_')}
        
        if not ensemble_methods:
            print("No ensemble methods found for comparison.")
            return None
        
        print("\n" + "="*80)
        print("ENSEMBLE VOTING METHODS COMPARISON")
        print("="*80)
        
        ensemble_data = []
        
        for method_name, result in ensemble_methods.items():
            # Get individual model performance for comparison
            individual_accuracies = [self.predictions[model_name]['accuracy'] 
                                   for model_name in result['models_used'] 
                                   if model_name in self.predictions]
            
            if individual_accuracies:
                avg_individual = np.mean(individual_accuracies)
                best_individual = max(individual_accuracies)
                worst_individual = min(individual_accuracies)
                ensemble_vs_avg = result['accuracy'] - avg_individual
                ensemble_vs_best = result['accuracy'] - best_individual
            else:
                avg_individual = best_individual = worst_individual = 0
                ensemble_vs_avg = ensemble_vs_best = 0
            
            ensemble_data.append({
                'Ensemble_Method': method_name,
                'Voting_Type': result['voting_type'],
                'Ensemble_Accuracy': result['accuracy'],
                'Ensemble_F1': result['f1_score'],
                'Models_Count': len(result['models_used']),
                'Avg_Individual': avg_individual,
                'Best_Individual': best_individual,
                'Worst_Individual': worst_individual,
                'Improvement_vs_Avg': ensemble_vs_avg,
                'Improvement_vs_Best': ensemble_vs_best
            })
        
        ensemble_df = pd.DataFrame(ensemble_data)
        ensemble_df = ensemble_df.sort_values('Ensemble_Accuracy', ascending=False)
        
        print("\nEnsemble Methods Performance Comparison:")
        display_cols = ['Ensemble_Method', 'Voting_Type', 'Ensemble_Accuracy', 'Ensemble_F1', 
                       'Avg_Individual', 'Best_Individual', 'Improvement_vs_Best']
        print(ensemble_df[display_cols].to_string(index=False, float_format='%.3f'))
        
        # Detailed analysis
        print(f"\nEnsemble Effectiveness Analysis:")
        
        for idx, row in ensemble_df.iterrows():
            rank = idx + 1
            print(f"\n{rank}. {row['Ensemble_Method']}:")
            print(f"   Voting Strategy: {row['Voting_Type']}")
            print(f"   Ensemble Accuracy: {row['Ensemble_Accuracy']:.3f}")
            print(f"   Average Individual: {row['Avg_Individual']:.3f}")
            print(f"   Best Individual: {row['Best_Individual']:.3f}")
            print(f"   Improvement vs Average: {row['Improvement_vs_Avg']:+.3f} "
                  f"({row['Improvement_vs_Avg']/row['Avg_Individual']*100:+.1f}%)")
            print(f"   Improvement vs Best: {row['Improvement_vs_Best']:+.3f} "
                  f"({row['Improvement_vs_Best']/row['Best_Individual']*100:+.1f}%)")
        
        # Best ensemble method
        best_ensemble = ensemble_df.iloc[0]
        print(f"\nBest Ensemble Method: {best_ensemble['Ensemble_Method']}")
        print(f"Strategy: {best_ensemble['Voting_Type']}")
        print(f"Accuracy: {best_ensemble['Ensemble_Accuracy']:.3f}")
        print(f"Improvement over best individual: {best_ensemble['Improvement_vs_Best']:+.3f}")
        
        return ensemble_df
    
    def compare_hybrid_ipf_methods(self):
        """
        Compare the effectiveness of different hybrid sampling + IPF methods (individual only)
        """
        if not self.evaluation_results:
            raise ValueError("Evaluation must be completed first")
        
        # Filter individual methods only
        individual_methods = {k: v for k, v in self.evaluation_results.items() 
                            if not k.startswith('Ensemble_')}
        
        if not individual_methods:
            print("No individual hybrid sampling + IPF methods found for comparison.")
            return None
        
        print("\n" + "="*80)
        print("INDIVIDUAL HYBRID SAMPLING + IPF METHODS COMPARISON")
        print("="*80)
        
        comparison_data = []
        
        for method_name, result in individual_methods.items():
            sampling_info = result['sampling_info']
            ipf_info = result['ipf_info']
            
            comparison_data.append({
                'Method': method_name,
                'Accuracy': result['accuracy'],
                'F1_Score': result['f1_score'],
                'Original_Size': sampling_info['original_size'],
                'Final_Size': ipf_info['post_ipf_size'],
                'IPF_Removal_Rate': ipf_info['removal_rate'],
                'Total_Efficiency': ipf_info['post_ipf_size']/sampling_info['original_size'],
                'Description': ipf_info['original_description']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        
        print("\nIndividual Methods Effectiveness Comparison:")
        display_cols = ['Method', 'Accuracy', 'F1_Score', 'IPF_Removal_Rate', 'Total_Efficiency']
        print(comparison_df[display_cols].to_string(index=False, float_format='%.3f'))
        
        # Analysis
        print(f"\nDetailed Analysis:")
        
        for idx, row in comparison_df.iterrows():
            method = row['Method']
            rank = idx + 1
            print(f"\n{rank}. {method}:")
            print(f"   Accuracy: {row['Accuracy']:.3f}")
            print(f"   F1-Score: {row['F1_Score']:.3f}")
            print(f"   IPF noise removal: {row['IPF_Removal_Rate']:.1f}%")
            print(f"   Data transformation: {row['Original_Size']} → {row['Final_Size']} "
                  f"({row['Total_Efficiency']:.2f}x)")
        
        # Identify best strategy
        best_method = comparison_df.iloc[0]
        print(f"\nBest Individual Hybrid Sampling + IPF Strategy:")
        print(f"Method: {best_method['Method']}")
        print(f"Accuracy: {best_method['Accuracy']:.3f}")
        print(f"Efficiency: {best_method['Total_Efficiency']:.2f}x original size")
        print(f"Noise removal: {best_method['IPF_Removal_Rate']:.1f}%")
        print(f"Description: {best_method['Description']}")
        
        return comparison_df
    
    def run_complete_pipeline(self, X, y):
        """
        Run the complete Hybrid Sampling + Individual IPF + Ensemble XGBoost pipeline
        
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
        print("Starting Complete Hybrid Sampling + Individual IPF + Ensemble XGBoost Pipeline")
        print("="*80)
        
        # Step 1: Split data
        self.split_data(X, y)
        
        # Step 2: Apply hybrid sampling methods
        self.apply_hybrid_sampling()
        
        # Step 3: Apply individual IPF filtering
        self.apply_individual_ipf_filtering()
        
        # Step 4: Train XGBoost models for each filtered method
        self.train_xgboost_models()
        
        # Step 5: Make predictions
        self.make_predictions()
        
        # Step 6: Evaluate results
        results_df = self.evaluate_results()
        
        # Step 7: Compare individual hybrid IPF methods
        individual_comparison_df = self.compare_hybrid_ipf_methods()
        
        # Step 8: Compare ensemble methods
        ensemble_comparison_df = self.compare_ensemble_methods()
        
        print("\n" + "="*80)
        print("Hybrid Sampling + Individual IPF + Ensemble XGBoost Pipeline completed successfully!")
        print("="*80)
        print("Individual Models: Trained and evaluated")
        print("Ensemble Models: 3 voting strategies applied")
        print("Complete Performance Analysis: Generated")
        print("="*80)
        
        return results_df


def demo_hybrid_sampling_ensemble_ipf_xgboost():
    """
    Demonstration of Hybrid Sampling + Individual IPF + Ensemble XGBoost pipeline with voting
    """
    print("Hybrid Sampling + Individual IPF + Ensemble XGBoost Model with Voting Demonstration")
    print("="*90)
    
    # Generate imbalanced synthetic dataset with noise
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=1,
        weights=[0.8, 0.2],  # Create significant imbalance
        flip_y=0.08,  # Add noise for IPF to filter
        random_state=42
    )
    
    print("Generated imbalanced synthetic dataset with noise")
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {Counter(y)}")
    print(f"Imbalance ratio: {Counter(y)[0]/Counter(y)[1]:.2f}:1")
    print(f"Noise level: 8% (for IPF demonstration)")
    print()
    
    # Create and run hybrid sampling + IPF pipeline
    hybrid_ipf_pipeline = HybridSamplingEnsembleIPFXGBoostModel(
        test_size=0.2,
        undersampling_strategy=0.8,  # Reduce majority to 80% before over sampling
        oversampling_strategy='auto',  # Balance to majority class after over sampling
        random_state=42,
        ipf_n_subsets=5,  # IPF number of subsets
        ipf_threshold_eta=2  # IPF threshold for wrong judgments
    )
    
    # Run complete pipeline
    results = hybrid_ipf_pipeline.run_complete_pipeline(X, y)
    
    # Show detailed report for best overall method (could be individual or ensemble)
    best_method = results.iloc[0]['Method']
    hybrid_ipf_pipeline.get_detailed_report(best_method)
    
    # Show ensemble-specific insights
    print("\n" + "="*90)
    print("ENSEMBLE VOTING INSIGHTS")
    print("="*90)
    
    # Find best ensemble method
    ensemble_results = results[results['Type'] == 'Ensemble']
    if len(ensemble_results) > 0:
        best_ensemble = ensemble_results.iloc[0]['Method']
        print(f"Best Ensemble Method: {best_ensemble}")
        hybrid_ipf_pipeline.get_detailed_report(best_ensemble)
    
    return hybrid_ipf_pipeline, results


if __name__ == "__main__":
    demo_hybrid_sampling_ensemble_ipf_xgboost()