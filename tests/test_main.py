import unittest

from main import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    compare_models,
    create_demo_dataset,
    cross_validate_logistic_regression,
)


class ClassificationDemoTests(unittest.TestCase):
    def test_demo_dataset_has_expected_shape_and_columns(self):
        data = create_demo_dataset()

        self.assertEqual(data.shape, (8, 4))
        self.assertEqual(
            list(data.columns), FEATURE_COLUMNS + [TARGET_COLUMN]
        )
        self.assertEqual(set(data[TARGET_COLUMN]), {"No", "Yes"})

    def test_model_comparison_returns_valid_accuracies(self):
        scores = compare_models(create_demo_dataset())

        self.assertEqual(len(scores), 7)
        for score in scores.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_cross_validation_returns_two_valid_fold_scores(self):
        scores = cross_validate_logistic_regression(create_demo_dataset())

        self.assertEqual(len(scores), 2)
        self.assertTrue(((scores >= 0.0) & (scores <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
