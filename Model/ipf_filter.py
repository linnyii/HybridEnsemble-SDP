"""
IPF (Iterative-Partitioning Filter) Implementation
Based on Algorithm 1 from the research paper

This filter is used to reduce noisy examples and borderline examples
from training datasets to improve classifier performance.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')


class IPFFilter:
    """
    Iterative-Partitioning Filter for data preprocessing
    
    Parameters:
    -----------
    n_subsets : int, default=5
        Number of subsets to split the data into
    threshold_eta : int, default=2
        Threshold for wrong judgments. Samples with wrong judgments >= eta will be removed
    random_state : int, default=42
        Random state for reproducibility
    """
    
    def __init__(self, n_subsets=5, threshold_eta=2, random_state=42):
        self.n_subsets = n_subsets
        self.threshold_eta = threshold_eta
        self.random_state = random_state
        self.classifiers = []
        self.wrong_judgments_matrix = None
        
    def _split_data_by_class(self, X, y):
        """
        Split data into positive and negative class subsets
        
        Returns:
        --------
        positive_indices : list of arrays
            Indices of positive samples for each subset
        negative_indices : list of arrays  
            Indices of negative samples for each subset
        """
        # Get positive and negative sample indices
        positive_mask = (y == 1)
        negative_mask = (y == 0)
        
        positive_indices = np.where(positive_mask)[0]
        negative_indices = np.where(negative_mask)[0]
        
        # Shuffle indices
        np.random.seed(self.random_state)
        np.random.shuffle(positive_indices)
        np.random.shuffle(negative_indices)
        
        # Split into n subsets
        pos_subsets = np.array_split(positive_indices, self.n_subsets)
        neg_subsets = np.array_split(negative_indices, self.n_subsets)
        
        return pos_subsets, neg_subsets
    
    def _train_subset_classifiers(self, X, y, pos_subsets, neg_subsets):
        """
        Train classifiers on each subset pair
        """
        self.classifiers = []
        
        for i in range(self.n_subsets):
            # Combine positive and negative subsets
            subset_indices = np.concatenate([pos_subsets[i], neg_subsets[i]])
            
            if len(subset_indices) == 0:
                continue
                
            X_subset = X[subset_indices]
            y_subset = y[subset_indices]
            
            # Train CART classifier
            classifier = DecisionTreeClassifier(
                criterion='gini',
                random_state=self.random_state + i
            )
            classifier.fit(X_subset, y_subset)
            self.classifiers.append(classifier)
            
            print(f"Trained classifier {i+1} on {len(subset_indices)} samples")
    
    def _evaluate_wrong_judgments(self, X, y):
        """
        Evaluate wrong judgments for each sample using all classifiers
        """
        m = len(X)  # Total number of samples
        self.wrong_judgments_matrix = np.zeros((m, 1))
        
        for i, classifier in enumerate(self.classifiers):
            predictions = classifier.predict(X)
            
            # Count wrong judgments
            wrong_predictions = (predictions != y)
            self.wrong_judgments_matrix[wrong_predictions, 0] += 1
            
            accuracy = accuracy_score(y, predictions)
            print(f"Classifier {i+1} accuracy on full dataset: {accuracy:.3f}")
    
    def fit_filter(self, X, y):
        """
        Apply IPF filtering to the dataset
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training features
        y : array-like of shape (n_samples,)
            Training labels (should be binary: 0 and 1)
            
        Returns:
        --------
        X_filtered : array-like
            Filtered features
        y_filtered : array-like  
            Filtered labels
        """
        print("="*50)
        print("Starting IPF Filtering Process")
        print("="*50)
        
        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)
        
        print(f"Original dataset size: {len(X)} samples")
        print(f"Positive samples: {np.sum(y == 1)}")
        print(f"Negative samples: {np.sum(y == 0)}")
        print(f"Number of subsets (n): {self.n_subsets}")
        print(f"Threshold (η): {self.threshold_eta}")
        print()
        
        # Step 1: Initialize missing matrix C (wrong judgments matrix)
        print("Step 1: Initializing wrong judgments matrix...")
        
        # Step 2: Split D+ and D- into n subsets
        print("Step 2: Splitting data into subsets...")
        pos_subsets, neg_subsets = self._split_data_by_class(X, y)
        
        # Steps 3-6: Train classifiers and evaluate
        print("Steps 3-6: Training classifiers on subsets...")
        self._train_subset_classifiers(X, y, pos_subsets, neg_subsets)
        print()
        
        print("Evaluating wrong judgments...")
        self._evaluate_wrong_judgments(X, y)
        print()
        
        # Step 7: Delete samples with wrong judgments >= eta
        print("Step 7: Filtering samples...")
        keep_mask = (self.wrong_judgments_matrix[:, 0] < self.threshold_eta)
        
        X_filtered = X[keep_mask]
        y_filtered = y[keep_mask]
        
        samples_removed = len(X) - len(X_filtered)
        removal_rate = samples_removed / len(X) * 100
        
        print(f"Samples removed: {samples_removed} ({removal_rate:.1f}%)")
        print(f"Filtered dataset size: {len(X_filtered)} samples")
        print(f"Filtered positive samples: {np.sum(y_filtered == 1)}")
        print(f"Filtered negative samples: {np.sum(y_filtered == 0)}")
        
        return X_filtered, y_filtered
    
    def get_filtering_statistics(self):
        """
        Get detailed statistics about the filtering process
        """
        if self.wrong_judgments_matrix is None:
            return "No filtering has been performed yet."
        
        wrong_counts = self.wrong_judgments_matrix[:, 0]
        stats = {
            'total_samples': len(wrong_counts),
            'samples_with_0_errors': np.sum(wrong_counts == 0),
            'samples_with_1_error': np.sum(wrong_counts == 1),
            'samples_with_2_errors': np.sum(wrong_counts == 2),
            'samples_with_3+_errors': np.sum(wrong_counts >= 3),
            'max_errors': int(np.max(wrong_counts)),
            'mean_errors': np.mean(wrong_counts),
            'samples_to_remove': np.sum(wrong_counts >= self.threshold_eta)
        }
        
        return stats


def demo_ipf_filter():
    """
    Demonstration of IPF filter usage
    """
    print("IPF Filter Demonstration")
    print("="*50)
    
    # Generate synthetic dataset
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=1,
        flip_y=0.1,  # Add some noise
        random_state=42
    )
    
    print("Generated synthetic dataset with noise")
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    print()
    
    # Split data for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Train baseline classifier (without filtering)
    print("Training baseline classifier (without IPF filtering)...")
    baseline_clf = DecisionTreeClassifier(random_state=42)
    baseline_clf.fit(X_train, y_train)
    baseline_pred = baseline_clf.predict(X_test)
    baseline_accuracy = accuracy_score(y_test, baseline_pred)
    print(f"Baseline accuracy: {baseline_accuracy:.3f}")
    print()
    
    # Apply IPF filtering
    ipf = IPFFilter(n_subsets=5, threshold_eta=2, random_state=42)
    X_train_filtered, y_train_filtered = ipf.fit_filter(X_train, y_train)
    
    # Show filtering statistics
    print("\nFiltering Statistics:")
    stats = ipf.get_filtering_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    print()
    
    # Train classifier with filtered data
    print("Training classifier with IPF filtered data...")
    filtered_clf = DecisionTreeClassifier(random_state=42)
    filtered_clf.fit(X_train_filtered, y_train_filtered)
    filtered_pred = filtered_clf.predict(X_test)
    filtered_accuracy = accuracy_score(y_test, filtered_pred)
    print(f"Filtered data accuracy: {filtered_accuracy:.3f}")
    
    # Compare results
    print("\n" + "="*50)
    print("COMPARISON RESULTS")
    print("="*50)
    print(f"Baseline accuracy:     {baseline_accuracy:.3f}")
    print(f"IPF filtered accuracy: {filtered_accuracy:.3f}")
    print(f"Improvement:           {filtered_accuracy - baseline_accuracy:+.3f}")
    print(f"Data reduction:        {(1 - len(X_train_filtered)/len(X_train))*100:.1f}%")


if __name__ == "__main__":
    demo_ipf_filter()