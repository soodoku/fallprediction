import unittest

import numpy as np
import pandas as pd

from src.data_loader import FallDataLoader
from src.model_evaluation import bootstrap_metrics, evaluate_model
from src.pca_features import GaitFeaturePCA


class FixedScores:
    def predict_proba(self, x):
        return np.column_stack((1 - x, x))

    def predict(self, x):
        return (x > 0.5).astype(int)


class HoldoutTests(unittest.TestCase):
    def test_label_permutation_cannot_select_cutoff(self):
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        for labels in ([0, 0, 1, 1], [1, 1, 0, 0]):
            result = evaluate_model(
                FixedScores(),
                None,
                None,
                scores,
                np.array(labels),
                n_bootstrap=20,
            )
            self.assertIsNone(result.get("optimal_threshold"))
            self.assertEqual(result["point_estimates"]["tp"], 0)

    def test_single_class_draws(self):
        stats = bootstrap_metrics([0, 1], [0, 1], n_bootstrap=40)
        self.assertEqual(stats["sensitivity"]["mean"], 1)
        self.assertEqual(stats["specificity"]["mean"], 1)

    def test_training_median(self):
        loader = FallDataLoader()
        loader.data = pd.DataFrame(
            dict(
                ID=range(8),
                Age=[np.nan, 1, 2, 3, 4, 5, 6, 7],
                Faller=["F", "NF"] * 4,
            )
        )
        x, y = loader.prepare_features_target()
        train, test, _, _ = loader.split_data(x, y)
        median = loader.data.loc[train.index, "Age"].median()
        self.assertEqual(pd.concat([train, test]).loc[0, "Age"], median)

    def test_harmonic_ratios(self):
        names = ["HR_AP", "HR_V", "HR_ML"]
        _, nonlinear = GaitFeaturePCA().identify_feature_types(names)
        self.assertEqual(nonlinear, names)

    def test_fixed_cutoff(self):
        from src.model_evaluation import format_threshold_comparison

        scores = np.array([0.1, 0.2, 0.3, 0.4] * 4)
        results = []
        for labels in ([0, 0, 1, 1], [1, 1, 0, 0]):
            results.append(
                evaluate_model(
                    FixedScores(),
                    None,
                    None,
                    scores,
                    np.array(labels * 4),
                    n_bootstrap=10,
                    cutoff=0.3,
                )
            )
        table = format_threshold_comparison(results)
        self.assertEqual(table.TP.tolist(), [0, 8, 0, 0])
        self.assertEqual(table.FP.tolist(), [0, 0, 0, 8])

    def test_split_membership(self):
        loader = FallDataLoader()
        data = loader.get_full_pipeline(scale=False)
        self.assertEqual(len(data["feature_names"]), 61)
        test = loader.data.loc[data["y_test"].index]
        self.assertEqual(len(test), 43)
        self.assertEqual((test.Faller == "F").sum(), 9)
        self.assertFalse(data["X_test_raw"].isna().any().any())
