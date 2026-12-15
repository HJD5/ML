import unittest
from pathlib import Path
import pandas as pd
from model import fit, prepare, METHODS
from preprocessing import tokenize
from evaluate import evaluate
from semantic import available


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = pd.read_csv(Path(__file__).parent/'data'/'demo_ru.csv')
        cls.result = fit(cls.demo, 5)

    def test_labels_are_not_training_features(self):
        changed = self.demo.copy()
        changed['reference_topic'] = 'arbitrary'
        other = fit(changed, 5)
        self.assertEqual(self.result.data.cluster.tolist(), other.data.cluster.tolist())

    def test_group_accounting_and_prediction(self):
        self.assertEqual(int(self.result.groups['count'].sum()), len(self.demo))
        row = self.demo.iloc[0]
        group, words, similarity = self.result.assign(row.title, row.abstract)
        self.assertEqual(group, int(self.result.data.iloc[0].cluster))
        self.assertTrue(words)
        self.assertGreater(similarity, 0)
        self.assertLessEqual(similarity, 1.000001)

    def test_cleaning_and_invalid_input(self):
        dirty = pd.concat([self.demo, self.demo.iloc[:1], pd.DataFrame([{'title': '', 'abstract': None}])])
        self.assertEqual(len(prepare(dirty)), len(self.demo))
        with self.assertRaises(ValueError):
            fit(pd.DataFrame({'text': ['a']}))
        with self.assertRaises(ValueError):
            fit(self.demo, len(self.demo))
        with self.assertRaises(ValueError):
            self.result.assign('', 'qwertyxyznonexistent')

    def test_automatic_selection(self):
        result = fit(self.demo)
        self.assertEqual(result.metrics['clusters'], int(result.scores.loc[result.scores.silhouette_cosine.idxmax(), 'k']))
        self.assertTrue(-1 <= result.metrics['silhouette_cosine'] <= 1)

    def test_russian_morphology_and_other_scripts(self):
        self.assertEqual(tokenize('металлы металлов'), ['металл', 'металл'])
        self.assertIn('қазақша', tokenize('қазақша мәтін'))
        self.assertEqual(tokenize('solar panels'), ['solar', 'panels'])
        self.assertEqual(tokenize('İklim değişikliği ve güneş ışığı'), ['iklim', 'değişikliği', 'güneş', 'ışığı'])

    def test_all_methods_inference_does_not_refit(self):
        for method in METHODS:
            if method=='semantic' and not available():
                continue
            with self.subTest(method=method):
                fitted = fit(self.demo, 5, method)
                vocabulary = fitted.vectorizer.vocabulary_.copy()
                centers = fitted.estimator.cluster_centers_.copy()
                row = self.demo.iloc[0]
                neighbors = fitted.neighbors(row.title, row.abstract)
                self.assertEqual(neighbors.iloc[0].title, row.title)
                self.assertAlmostEqual(neighbors.iloc[0].similarity, 1, places=6)
                self.assertEqual(fitted.vectorizer.vocabulary_, vocabulary)
                self.assertTrue((fitted.estimator.cluster_centers_ == centers).all())

    def test_evaluation_rejects_overlap(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            evaluate(self.demo, self.demo)

    def test_small_corpus_and_unlabeled_data(self):
        tiny = pd.DataFrame({'title': ['альфа', 'бета', 'гамма', 'дельта'],
                             'abstract': ['красный металл', 'синий металл', 'зелёный лес', 'жёлтый лес']})
        for method in METHODS:
            if method=='semantic' and not available():
                continue
            fitted = fit(tiny, 2, method)
            self.assertEqual(fitted.metrics['articles'], 4)
            self.assertNotIn('adjusted_rand_index', fitted.metrics)


if __name__ == '__main__':
    unittest.main()
